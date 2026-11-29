"""YZ taslak etiketlerini birleştirir: uyum ölçümü, anlaşmazlık listesi, hakem kararlarıyla nihai etiket.

    python -m sikayet.etiket uyum          # A-B uyumu + hakem için anlaşmazlık dosyası
    python -m sikayet.etiket birlestir     # A, B ve hakem kararlarından data/etiket/nihai.jsonl

Nihai etiket kuralı (test): A ve B aynıysa o; değilse hakem kararı. Dev: yalnızca A.
Bu etiketler "YZ taslak etiketi"dir; insan doğrulaması bekler (docs/kararlar.md).
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

from .olcum import uyum

KOK = Path("data/etiket")


def oku(desen: str) -> dict[str, dict]:
    sonuc = {}
    for f in sorted(glob.glob(str(KOK / "etiketler" / desen))):
        for satir in open(f, encoding="utf-8"):
            if satir.strip():
                r = json.loads(satir)
                sonuc[r["id"]] = r
    return sonuc


def metinler() -> dict[str, str]:
    m = {}
    for f in glob.glob(str(KOK / "batch" / "*.jsonl")):
        for satir in open(f, encoding="utf-8"):
            r = json.loads(satir)
            m[r["id"]] = r["metin"]
    return m


def uyum_raporu() -> dict:
    a, b = oku("A_test_*.jsonl"), oku("B_test_*.jsonl")
    ids = sorted(set(a) & set(b))
    konu = uyum([a[i]["konu"] for i in ids], [b[i]["konu"] for i in ids])
    acil = uyum([a[i]["aciliyet"] for i in ids], [b[i]["aciliyet"] for i in ids])
    # Belirsizleri dışarıda bırakan ikili (ACIL/NORMAL) uyum da raporlanır.
    ikili_ids = [i for i in ids if a[i]["aciliyet"] != "BELIRSIZ" and b[i]["aciliyet"] != "BELIRSIZ"]
    acil_ikili = uyum([a[i]["aciliyet"] for i in ikili_ids], [b[i]["aciliyet"] for i in ikili_ids])
    m = metinler()
    anlasmazlik = [
        {"id": i, "metin": m[i],
         "A": {k: a[i][k] for k in ("konu", "aciliyet", "gerekce")},
         "B": {k: b[i][k] for k in ("konu", "aciliyet", "gerekce")},
         "fark": [k for k in ("konu", "aciliyet") if a[i][k] != b[i][k]]}
        for i in ids if a[i]["konu"] != b[i]["konu"] or a[i]["aciliyet"] != b[i]["aciliyet"]
    ]
    (KOK / "hakem").mkdir(parents=True, exist_ok=True)
    with open(KOK / "hakem" / "anlasmazlik.jsonl", "w", encoding="utf-8") as f:
        for r in anlasmazlik:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"konu": konu, "aciliyet": acil, "aciliyet_belirsizsiz": acil_ikili, "anlasmazlik": len(anlasmazlik)}


def birlestir() -> dict:
    a, b, dev = oku("A_test_*.jsonl"), oku("B_test_*.jsonl"), oku("A_dev_*.jsonl")
    hakem = {}
    for f in glob.glob(str(KOK / "hakem" / "karar_*.jsonl")):
        for satir in open(f, encoding="utf-8"):
            if satir.strip():
                r = json.loads(satir)
                hakem[r["id"]] = r
    nihai, eksik = [], []
    for i in sorted(set(a) & set(b)):
        k = {}
        for alan in ("konu", "aciliyet"):
            if a[i][alan] == b[i][alan]:
                k[alan] = a[i][alan]
            elif i in hakem:
                k[alan] = hakem[i][alan]
            else:
                eksik.append(i)
        k.update({"id": i, "bolum": "test", "kaynak": "A=B" if i not in hakem else "hakem"})
        nihai.append(k)
    for i, r in dev.items():
        nihai.append({"id": i, "bolum": "dev", "konu": r["konu"], "aciliyet": r["aciliyet"], "kaynak": "A"})
    if eksik:
        raise SystemExit(f"hakem kararı eksik: {len(set(eksik))} kayıt")
    with open(KOK / "nihai.jsonl", "w", encoding="utf-8") as f:
        for r in nihai:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"test": sum(r["bolum"] == "test" for r in nihai), "dev": sum(r["bolum"] == "dev" for r in nihai)}


if __name__ == "__main__":
    komut = sys.argv[1] if len(sys.argv) > 1 else "uyum"
    sonuc = uyum_raporu() if komut == "uyum" else birlestir()
    print(json.dumps(sonuc, ensure_ascii=False, indent=1))
