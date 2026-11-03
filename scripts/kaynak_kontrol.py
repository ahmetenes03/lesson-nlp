"""Literature metadata check against Crossref / DataCite / OpenAlex (no LLM involved).

Usage:  python scripts/kaynak_kontrol.py <in1.json> [<in2.json> ...] --cikti kontrol.json

Each input follows the researcher schema: {"kaynaklar": [{"id","baslik","yazarlar","yil","doi",...}]}.
For every source it looks the record up (by DOI first, else by title search) and compares
title similarity, year and first-author surname. Result per id:
  TUTTU         record found, title/year/author agree
  UYUSMAZLIK    record found but a field disagrees (details listed)
  BULUNAMADI    no matching record in any database (common for Turkish theses / DergiPark
                papers without DOI) -> must be settled by the human/agent verifier
"""
from __future__ import annotations

import argparse
import difflib
import json
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

UA = "lesson-nlp-kaynak-kontrol/0.1 (academic student project)"


def _get(url: str) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None
    finally:
        time.sleep(1.0)


def norm(s: str | None) -> str:
    # Turkish dotless ı has no decomposition; map it so "KILINÇ" and "Kılınç" compare equal.
    s = unicodedata.normalize("NFKD", (s or "").replace("ı", "i").casefold())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join("".join(c if c.isalnum() else " " for c in s).split())


def benzerlik(a: str | None, b: str | None) -> float:
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def soyad(isim: str | None) -> str:
    parcalar = norm(isim).split()
    return parcalar[-1] if parcalar else ""


def crossref(doi: str) -> dict | None:
    d = _get(f"https://api.crossref.org/works/{urllib.parse.quote(doi)}")
    if not d or "message" not in d:
        return None
    m = d["message"]
    tarih = (m.get("issued") or {}).get("date-parts", [[None]])[0][0]
    yazarlar = [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in m.get("author", [])]
    return {"kaynak": "crossref", "baslik": (m.get("title") or [""])[0], "yil": tarih, "yazarlar": yazarlar}


def datacite(doi: str) -> dict | None:
    d = _get(f"https://api.datacite.org/dois/{urllib.parse.quote(doi)}")
    if not d or "data" not in d:
        return None
    a = d["data"]["attributes"]
    yazarlar = [c.get("name", "") for c in a.get("creators", [])]
    baslik = (a.get("titles") or [{}])[0].get("title", "")
    return {"kaynak": "datacite", "baslik": baslik, "yil": a.get("publicationYear"), "yazarlar": yazarlar}


def _openalex_kayit(w: dict) -> dict:
    yazarlar = [x["author"]["display_name"] for x in w.get("authorships", [])]
    return {"kaynak": "openalex", "baslik": w.get("title") or "", "yil": w.get("publication_year"),
            "yazarlar": yazarlar, "doi": (w.get("doi") or "").replace("https://doi.org/", "")}


def openalex_doi(doi: str) -> dict | None:
    w = _get(f"https://api.openalex.org/works/doi:{urllib.parse.quote(doi)}")
    return _openalex_kayit(w) if w and w.get("id") else None


def openalex_baslik(baslik: str) -> dict | None:
    q = urllib.parse.urlencode({"search": baslik, "per-page": 5})
    d = _get(f"https://api.openalex.org/works?{q}")
    if not d or not d.get("results"):
        return None
    en_iyi = max(d["results"], key=lambda w: benzerlik(w.get("title"), baslik))
    return _openalex_kayit(en_iyi) if benzerlik(en_iyi.get("title"), baslik) >= 0.85 else None


def _ham_metin(url: str) -> str | None:
    """Raw page text (tags stripped), fetched directly: no model in between."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 " + UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            ham = r.read(3_000_000).decode("utf-8", errors="replace")
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError):
        return None
    finally:
        time.sleep(1.0)
    import html
    import re
    return html.unescape(re.sub(r"<[^>]+>", " ", ham))


def alinti_kontrol(url: str | None, alinti: str | None) -> str:
    """VAR: quote found verbatim (normalised) · KISMI: >=80% of its words appear in one window ·
    YOK: not on the page · SAYFA_ACILMADI: page could not be fetched (blocked/paywall)."""
    if not url or not alinti:
        return "ALINTI_YOK"
    metin = _ham_metin(url)
    if metin is None:
        return "SAYFA_ACILMADI"
    sayfa, a = norm(metin), norm(alinti.strip(" .…\"'"))
    if a and a in sayfa:
        return "VAR"
    kelimeler = a.split()
    n = len(kelimeler)
    sayfa_k = sayfa.split()
    hedef = set(kelimeler)
    for i in range(max(1, len(sayfa_k) - n + 1)):
        if len(hedef & set(sayfa_k[i:i + n + 5])) >= 0.8 * len(hedef):
            return "KISMI"
    return "YOK"


def kontrol(k: dict) -> dict:
    sonuc = _kontrol_kunye(k)
    sonuc["alinti"] = alinti_kontrol(k.get("url"), k.get("kanit_alinti"))
    return sonuc


def _kontrol_kunye(k: dict) -> dict:
    doi = (k.get("doi") or "").strip().removeprefix("https://doi.org/") or None
    kayit = None
    if doi:
        kayit = crossref(doi) or datacite(doi) or openalex_doi(doi)
    if kayit is None and k.get("baslik"):
        kayit = openalex_baslik(k["baslik"])
    if kayit is None:
        return {"id": k["id"], "durum": "BULUNAMADI", "doi": doi}

    sorunlar = []
    oran = benzerlik(k.get("baslik"), kayit["baslik"])
    if oran < 0.85:
        sorunlar.append(f"başlık benzerliği {oran:.2f}: kayıttaki '{kayit['baslik']}'")
    if k.get("yil") and kayit.get("yil") and abs(int(k["yil"]) - int(kayit["yil"])) > 1:
        sorunlar.append(f"yıl {k['yil']} ≠ kayıttaki {kayit['yil']}")
    if k.get("yazarlar") and kayit.get("yazarlar"):
        # Databases mix "Given Family" and "Family, Given": compare against every name token.
        ilk = soyad(k["yazarlar"][0])
        tum = {t for y in kayit["yazarlar"] for t in norm(y).split()}
        if ilk and ilk not in tum:
            sorunlar.append(f"ilk yazar '{k['yazarlar'][0]}' kayıtta yok: {kayit['yazarlar'][:4]}")
    if not doi and kayit.get("doi"):
        sorunlar.append(f"bilgi: kayıtta DOI var: {kayit['doi']}")
    gercek = [s for s in sorunlar if not s.startswith("bilgi:")]
    return {"id": k["id"], "durum": "UYUSMAZLIK" if gercek else "TUTTU", "veritabani": kayit["kaynak"],
            "kayit": {"baslik": kayit["baslik"], "yil": kayit["yil"], "yazarlar": kayit["yazarlar"][:6]},
            "sorunlar": sorunlar}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("girdiler", nargs="+")
    ap.add_argument("--cikti", required=True)
    a = ap.parse_args()
    sonuc = []
    for yol in a.girdiler:
        with open(yol, encoding="utf-8") as f:
            for k in json.load(f)["kaynaklar"]:
                r = kontrol(k)
                sonuc.append(r)
                print(f"{r['id']:5s} {r['durum']:11s} alıntı={r['alinti']:14s} {'; '.join(r.get('sorunlar', []))}")
    with open(a.cikti, "w", encoding="utf-8") as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
