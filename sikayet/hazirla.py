"""Ham veriden modele hazır veri: zayıf etiket, maskeleme, tekrar grupları, bölme.

    python -m sikayet.hazirla [--girdi data/raw/sikayetvar.jsonl] [--cikti data/processed/veri.jsonl]

Bölme BİR KEZ yapılır (seed 42) ve dosyaya yazılır; sonraki her adım bu dosyayı okur.
Kararların gerekçesi: docs/kararlar.md.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from .maske import maskele_kisisel, maskele_marka

SEED = 42

# musteri_hizmetleri kaynak sayfaları gerçek bir filtre değil (2026-11-29 ölçümü: 600 kaydın
# 0'ı platformda bu koleksiyonda). Bu kayıtların zayıf etiketi platformun kendi koleksiyonundan
# türetilir; belirsiz koleksiyonlar (siparis, magaza, garanti, boş) eğitimden çıkar.
PLATFORM_ESLEME = {
    "teslim": "kargo_teslimat", "teslimat": "kargo_teslimat", "takip": "kargo_teslimat",
    "kargo": "kargo_teslimat", "kurye": "kargo_teslimat", "sube": "kargo_teslimat",
    "tazmin": "kargo_teslimat", "adres-degisikligi": "kargo_teslimat", "paketleme": "kargo_teslimat",
    "teslim-suresi": "kargo_teslimat", "transfer-merkezi": "kargo_teslimat", "aktarma-merkezi": "kargo_teslimat",
    "iade": "iade_iptal", "degisim": "iade_iptal", "iptal": "iade_iptal",
    "fatura": "fatura_ucretlendirme", "ucret": "fatura_ucretlendirme",
    "hesap": "hesap_uygulama", "uygulama": "hesap_uygulama", "uyelik": "hesap_uygulama",
    "kupon": "kampanya_indirim", "kampanya": "kampanya_indirim", "hediye-ceki": "kampanya_indirim",
    "indirim": "kampanya_indirim", "indirim-kodu": "kampanya_indirim",
    "kredi-karti": "odeme_bankacilik", "odeme": "odeme_bankacilik", "mobil-odeme": "odeme_bankacilik",
}


def zayif_etiket(kayit: dict) -> str | None:
    """Eğitimde kullanılacak zayıf konu etiketi; None = eğitim dışı."""
    if kayit["kategori"] != "musteri_hizmetleri":
        return kayit["kategori"]
    return PLATFORM_ESLEME.get(kayit.get("platform_koleksiyon") or "")


def tekrar_gruplari(metinler: list[str], esik: float = 0.9) -> list[int]:
    """Aynı ya da çok benzer metinleri (karakter n-gram TF-IDF kosinüs >= esik) aynı gruba koyar."""
    vek = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
    X = vek.fit_transform(metinler)
    benzer = (X @ X.T).tocoo()
    ebeveyn = list(range(len(metinler)))

    def kok(i: int) -> int:
        while ebeveyn[i] != i:
            ebeveyn[i] = ebeveyn[ebeveyn[i]]
            i = ebeveyn[i]
        return i

    for i, j, v in zip(benzer.row, benzer.col, benzer.data):
        if i < j and v >= esik:
            ebeveyn[kok(i)] = kok(j)
    return [kok(i) for i in range(len(metinler))]


def bol(etiketler: list[str], gruplar: list[int], seed: int = SEED) -> list[str]:
    """Gruba duyarlı, katmanlı 70/15/15 bölme: 20 kat → 14 train, 3 dev, 3 test."""
    kat = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    bolum = [""] * len(etiketler)
    for k, (_, idx) in enumerate(kat.split(np.zeros(len(etiketler)), etiketler, gruplar)):
        ad = "test" if k < 3 else "dev" if k < 6 else "train"
        for i in idx:
            bolum[i] = ad
    return bolum


def bozuk_mu(metin: str) -> bool:
    """Ayrıştırıcının şikayet yerine 'benzer şikayetler' önizlemelerini aldığı kayıtlar
    ('... ' ile kesilmiş birden çok parça). Eğitim ve değerlendirme dışında tutulur."""
    return len(re.findall(r" \.\.\. ?", metin)) >= 2


def hazirla(kayitlar: list[dict], sabit_bolum: dict | None = None) -> list[dict]:
    cikti = []
    for k in kayitlar:
        pii = maskele_kisisel(k["metin"])
        cikti.append({
            "id": k["id"],
            "marka": k["marka"],
            "kaynak": k["kaynak"],
            "kategori_kaynak": k["kategori"],
            "platform_koleksiyon": k.get("platform_koleksiyon", ""),
            "etiket_zayif": zayif_etiket(k),
            "metin": pii,                      # kişisel veri maskeli
            "metin_markasiz": maskele_marka(pii),  # + marka maskeli (ana deneyler)
            "bozuk": bozuk_mu(k["metin"]),
        })
    if sabit_bolum is not None:
        # Bölme bir kez yapılır: dondurulmuş atamalar aynen kullanılır (maskeleme değişse bile).
        for c in cikti:
            c["grup"], c["bolum"] = sabit_bolum[c["id"]]["grup"], sabit_bolum[c["id"]]["bolum"]
        return cikti
    gruplar = tekrar_gruplari([c["metin_markasiz"] for c in cikti])
    # Bölmede katman = kaynak kategori (her kayıtta var); eğitim dışı kayıtlar da test/dev'e düşebilir,
    # çünkü test etiketi insan/YZ etiketidir, zayıf etiket değil.
    bolum = bol([c["kategori_kaynak"] for c in cikti], gruplar)
    for c, g, b in zip(cikti, gruplar, bolum):
        c["grup"], c["bolum"] = int(g), b
    return cikti


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sikayet.hazirla")
    ap.add_argument("--girdi", type=Path, default=Path("data/raw/sikayetvar.jsonl"))
    ap.add_argument("--cikti", type=Path, default=Path("data/processed/veri.jsonl"))
    a = ap.parse_args(argv)
    kayitlar = [json.loads(s) for s in a.girdi.read_text(encoding="utf-8").splitlines() if s.strip()]
    sabit_yol = a.cikti.parent / "bolum.json"
    sabit = json.loads(sabit_yol.read_text(encoding="utf-8")) if sabit_yol.exists() else None
    veri = hazirla(kayitlar, sabit)
    if sabit is None:
        sabit_yol.parent.mkdir(parents=True, exist_ok=True)
        sabit_yol.write_text(json.dumps({v["id"]: {"bolum": v["bolum"], "grup": v["grup"]} for v in veri}),
                             encoding="utf-8")
    a.cikti.parent.mkdir(parents=True, exist_ok=True)
    with open(a.cikti, "w", encoding="utf-8") as f:
        for v in veri:
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
    gruplar = Counter(v["grup"] for v in veri)
    print(f"{len(veri)} kayıt; {sum(1 for n in gruplar.values() if n > 1)} tekrar grubu "
          f"({sum(n for n in gruplar.values() if n > 1)} kayıt)")
    print("bölüm:", dict(Counter(v["bolum"] for v in veri)))
    print("eğitim dışı (etiket_zayif=None):", sum(1 for v in veri if v["etiket_zayif"] is None))
    print("bozuk (önizleme yığını):", sum(1 for v in veri if v["bozuk"]))
    for b in ("train", "dev", "test"):
        print(b, dict(sorted(Counter(v["kategori_kaynak"] for v in veri if v["bolum"] == b).items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
