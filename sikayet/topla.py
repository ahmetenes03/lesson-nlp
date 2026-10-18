"""Şikayetvar'dan kategori-dengeli şikayet toplama.

    python -m sikayet.topla kesfet <marka>
    python -m sikayet.topla calistir [--config config/kaynaklar.yaml] [--cikti data/raw/sikayetvar.jsonl]
                                     [--hedef N] [--kategori ANAHTAR ...] [--max-sayfa N]

Çıktı JSONL'dir ve git'e girmez (data/). Yarıda kesilirse aynı komut kaldığı yerden devam eder:
dosyadaki URL'ler tekrar indirilmez, kategori sayıları dosyadan okunur.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from collections import Counter
from pathlib import Path

import yaml

from . import sikayetvar as sv
from .istemci import NazikIstemci, RobotsEngeli

log = logging.getLogger("sikayet.topla")


def config_oku(yol: Path) -> dict:
    with open(yol, encoding="utf-8") as f:
        return yaml.safe_load(f)


def mevcut_oku(yol: Path) -> tuple[set[str], Counter, Counter]:
    """(görülen URL'ler, kategori sayıları, kaynak sayıları)."""
    urller: set[str] = set()
    kat: Counter = Counter()
    kay: Counter = Counter()
    if yol.exists():
        with open(yol, encoding="utf-8") as f:
            for satir in f:
                if not satir.strip():
                    continue
                k = json.loads(satir)
                urller.add(k["url"])
                kat[k["kategori"]] += 1
                kay[k["kaynak"]] += 1
    return urller, kat, kay


def kaynak_topla(istemci, kaynak: str, kategori: str, kota: int, gorulen: set[str],
                 yaz, max_sayfa: int) -> tuple[int, int]:
    """Bir (marka/koleksiyon) kaynağından en fazla `kota` yeni kayıt. (eklenen, atlanan) döner.

    Koleksiyon sayfası katı bir etiket filtresi değil, konu araması gibi davranıyor (2026-10-18 gözlemi):
    listelenen şikayetlerin platform koleksiyonu çoğu zaman boş ya da farklı. Bu yüzden etiket =
    şikayetin bulunduğu kaynak (zayıf etiket); platformun kendi koleksiyonu `platform_koleksiyon`
    alanında analiz için saklanır. Aynı şikayet birden çok kaynakta çıkarsa ilk gelen kazanır.
    """
    marka, koleksiyon = kaynak.split("/", 1)
    eklenen = atlanan = 0
    for sayfa in range(1, max_sayfa + 1):
        if eklenen >= kota:
            break
        html = istemci.getir(sv.liste_url(kaynak, sayfa))
        linkler = sv.sikayet_linkleri(html or "", marka)
        if not linkler:
            break
        for url in linkler:
            if eklenen >= kota:
                break
            if url in gorulen:
                continue
            gorulen.add(url)
            detay_html = istemci.getir(url)
            d = sv.sikayet_detay(detay_html) if detay_html else None
            if d is None:
                atlanan += 1
                continue
            yaz({
                "id": hashlib.sha1(url.encode()).hexdigest()[:16],
                "url": url,
                "kaynak": kaynak,
                "marka": marka,
                "koleksiyon": koleksiyon,
                "platform_koleksiyon": d["koleksiyon"],
                "kategori": kategori,
                "baslik": d["baslik"],
                "metin": d["metin"],
                "tarih": d["tarih"],
            })
            eklenen += 1
    return eklenen, atlanan


def calistir(config: dict, cikti: Path, istemci, hedef: int | None = None,
             secili: list[str] | None = None, max_sayfa: int = 60) -> Counter:
    hedef = hedef or config["hedef_ornek"]
    gorulen, kat_sayi, kay_sayi = mevcut_oku(cikti)
    cikti.parent.mkdir(parents=True, exist_ok=True)
    with open(cikti, "a", encoding="utf-8") as f:
        def yaz(kayit: dict) -> None:
            f.write(json.dumps(kayit, ensure_ascii=False) + "\n")
            f.flush()

        for kategori, tanim in config["kategoriler"].items():
            if secili and kategori not in secili:
                continue
            kaynaklar = tanim["kaynaklar"]
            kota = math.ceil(hedef / len(kaynaklar))
            for kaynak in kaynaklar:
                kalan = min(kota - kay_sayi[kaynak], hedef - kat_sayi[kategori])
                if kalan <= 0:
                    continue
                log.info("%s ← %s: %d hedef", kategori, kaynak, kalan)
                try:
                    eklenen, atlanan = kaynak_topla(istemci, kaynak, kategori, kalan, gorulen, yaz, max_sayfa)
                except RobotsEngeli as e:
                    log.error("robots engeli, kaynak atlandı: %s", e)
                    continue
                kat_sayi[kategori] += eklenen
                kay_sayi[kaynak] += eklenen
                log.info("%s ← %s: +%d (metni okunamayan: %d)", kategori, kaynak, eklenen, atlanan)
    return kat_sayi


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sikayet.topla")
    alt = ap.add_subparsers(dest="komut", required=True)
    k = alt.add_parser("kesfet", help="bir markanın koleksiyonlarını listele")
    k.add_argument("marka")
    c = alt.add_parser("calistir", help="config'e göre topla")
    c.add_argument("--config", type=Path, default=Path("config/kaynaklar.yaml"))
    c.add_argument("--cikti", type=Path, default=Path("data/raw/sikayetvar.jsonl"))
    c.add_argument("--hedef", type=int, help="kategori başına hedef (config'i ezer)")
    c.add_argument("--kategori", nargs="*", help="yalnızca bu kategoriler")
    c.add_argument("--max-sayfa", type=int, default=60)
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.komut == "kesfet":
        html = NazikIstemci().getir(sv.liste_url(a.marka, 1))
        if not html:
            print(f"marka sayfası alınamadı: {a.marka}", file=sys.stderr)
            return 1
        for slug in sv.koleksiyonlar(html, a.marka):
            print(f"{a.marka}/{slug}")
        return 0

    config = config_oku(a.config)
    istemci = NazikIstemci(bekleme_sn=config.get("bekleme_sn", 3.0))
    sayilar = calistir(config, a.cikti, istemci, a.hedef, a.kategori, a.max_sayfa)
    for kat in config["kategoriler"]:
        print(f"{kat:24s} {sayilar[kat]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
