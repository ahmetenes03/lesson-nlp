"""GPU makinesine taşınacak en küçük veri paketi: yalnızca maskeli metin ve etiketler.

    python -m sikayet.paketle yap [--cikti data/paket/egitim_paketi.zip]
    python -m sikayet.paketle ac <paket.zip> [--uzerine]

Paket, eğitim + değerlendirme + özet için yetenleri içerir; ham metin (`metin`), marka, kaynak URL'si
ve kişisel veri içeren hiçbir alan girmez:
- data/processed/veri.jsonl  → yalnızca ALANLAR (marka maskeli gövde, bölüm, zayıf etiket, bozuk bayrağı)
- data/etiket/nihai.jsonl    → yalnızca id, bölüm, YZ konu ve aciliyet
- outputs/tfidf_metin_markasiz/{test_tahmin.jsonl, degerlendirme.json} → özet tablosundaki taban çizgisi

Paket git'e, GitHub'a ya da herkese açık bir sürücüye konmaz (AGENTS.md veri kuralları); USB veya yerel ağla taşınır.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from .degerlendir import jsonl

ALANLAR = ("id", "bolum", "bozuk", "etiket_zayif", "metin_markasiz")
ETIKET_ALANLARI = ("id", "bolum", "konu", "aciliyet")
TABAN = ("outputs/tfidf_metin_markasiz/test_tahmin.jsonl", "outputs/tfidf_metin_markasiz/degerlendirme.json")


def suz(kayitlar: list[dict], alanlar: tuple[str, ...]) -> str:
    """Her kayıttan yalnızca izin verilen alanları alıp JSONL metni üretir."""
    return "".join(json.dumps({k: r[k] for k in alanlar if k in r}, ensure_ascii=False) + "\n" for r in kayitlar)


def icerik() -> dict[str, bytes]:
    dosyalar = {
        "data/processed/veri.jsonl": suz(jsonl("data/processed/veri.jsonl"), ALANLAR).encode("utf-8"),
        "data/etiket/nihai.jsonl": suz(jsonl("data/etiket/nihai.jsonl"), ETIKET_ALANLARI).encode("utf-8"),
    }
    for yol in TABAN:
        dosyalar[yol] = Path(yol).read_bytes()
    return dosyalar


def yap(cikti: Path) -> int:
    dosyalar = icerik()
    manifest = {yol: hashlib.sha256(b).hexdigest() for yol, b in dosyalar.items()}
    cikti.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(cikti, "w", zipfile.ZIP_DEFLATED) as z:
        for yol, b in dosyalar.items():
            z.writestr(yol, b)
        z.writestr("MANIFEST.json", json.dumps(manifest, indent=1))
    print(f"{cikti} yazıldı ({cikti.stat().st_size / 1e6:.1f} MB, {len(dosyalar)} dosya). "
          f"Yalnızca USB/yerel ağla taşıyın; GitHub'a veya açık bir sürücüye koymayın.")
    return 0


def ac(paket: Path, uzerine: bool = False, kok: Path = Path(".")) -> int:
    with zipfile.ZipFile(paket) as z:
        manifest = json.loads(z.read("MANIFEST.json"))
        for yol, ozet in manifest.items():
            b = z.read(yol)
            if hashlib.sha256(b).hexdigest() != ozet:
                raise SystemExit(f"bozuk paket: {yol} özeti tutmuyor")
            hedef = kok / yol
            if hedef.exists() and not uzerine:
                raise SystemExit(f"{hedef} zaten var; üzerine yazmak için --uzerine")
            hedef.parent.mkdir(parents=True, exist_ok=True)
            hedef.write_bytes(b)
    print(f"{len(manifest)} dosya açıldı. Sonraki adım: python -m sikayet.deney_gpu calistir --deneme")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sikayet.paketle")
    alt = ap.add_subparsers(dest="komut", required=True)
    y = alt.add_parser("yap")
    y.add_argument("--cikti", type=Path, default=Path("data/paket/egitim_paketi.zip"))
    c = alt.add_parser("ac")
    c.add_argument("paket", type=Path)
    c.add_argument("--uzerine", action="store_true")
    a = ap.parse_args(argv)
    return yap(a.cikti) if a.komut == "yap" else ac(a.paket, a.uzerine)


if __name__ == "__main__":
    raise SystemExit(main())
