"""Maskeli metinlerde kaçan kişisel veri ve marka ipuçlarını kaba desenlerle sayar.

    python maske_tara.py --repo ~/lesson-nlp --cikti sonuc/maske_tarama.json [--ornek]

Çıktıda metin yok: desen başına kayıt sayısı, bölüm dağılımı ve kayıt kimlikleri. `--ornek` yalnızca ekrana
(paylaşılmayacak) birkaç kısa parça basar; desenlerin yanlış alarm verip vermediğini görmek için.
Desenler kaba bir taramadır; bulunanlar elle doğrulanmalıdır.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

U, L = "A-ZÇĞİÖŞÜ", "a-zçğıöşü"
DESEN = {
    # kişisel veri
    "eposta_acik": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "telefon_acik": r"(?<!\d)0?5\d{2}[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}(?!\d)",
    "telefon_kismi": r"(?<!\d)0?5\d{1,3}\*{2,}\d{2,4}(?!\d)",
    "tc_kimlik_11hane": r"(?<!\d)[1-9]\d{10}(?!\d)",
    "iban": r"\bTR\s?\d{2}(?:\s?\d{4}){5}\s?\d{2}\b",
    "kart_16hane": r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)",
    "kart_son_hane": r"son\s*4\s*hane|sonu\s+\d{4}\s+ile",
    "ad_soyad_tanitim": rf"\b(?:Ben|Adım|İsmim|ismim)\s+[{U}][{L}]+\s+[{U}][{L}]{{2,}}",
    "ad_kismi_maske": rf"\b[{U}][{L}]{{2,}}\s+[{U}]\*{{2,}}",
    "adres_sokak": r"\b(?:Sokak|Sokağı|Sk\.|Sok\.|Caddesi|Cad\.|Bulvarı|Apartmanı|Apt\.|Daire\s*\d|No\s*:\s*\d)",
    "plaka": r"\b(?:0[1-9]|[1-7]\d|8[01])\s?[A-Z]{1,3}\s?\d{2,4}\b",
    # marka ipuçları (alt marka / ürün adı; kaynağı ele verebilir)
    "marka_ipucu": r"(?i)getirpara|miles\s*&\s*smiles|\bbonus\b(?= (?:kart|kredi))|\bpaycell\b|\bfizy\b|"
                   r"\btv\+|\bbip\b|\bgnç\b|\bplus üye|\bpremium üye|\belite üye",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--ornek", action="store_true")
    a = ap.parse_args()
    veri = [json.loads(s) for s in (a.repo / "data/processed/veri.jsonl").read_text(encoding="utf-8").splitlines()]
    sonuc = {"n": len(veri), "desenler": {}}
    for ad, d in DESEN.items():
        r = re.compile(d)
        bulunan = [(v, m) for v in veri if (m := r.search(v["metin_markasiz"] or ""))]
        sonuc["desenler"][ad] = {"kayit": len(bulunan), "bolum": dict(Counter(v["bolum"] for v, _ in bulunan)),
                                 "idler": [v["id"] for v, _ in bulunan]}
        print(f"{ad:18s} {len(bulunan):5d} kayıt  {dict(Counter(v['bolum'] for v, _ in bulunan))}")
        if a.ornek:
            for v, m in bulunan[:4]:
                print("     …", m.group(0)[:40])
    kisisel = set().union(*(set(sonuc["desenler"][k]["idler"]) for k in DESEN if k not in ("marka_ipucu", "plaka")))
    sonuc["kisisel_herhangi"] = len(kisisel)
    print(f"en az bir kişisel veri deseni: {len(kisisel)} kayıt ({len(kisisel) / len(veri):.1%})")
    a.cikti.parent.mkdir(parents=True, exist_ok=True)
    a.cikti.write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
