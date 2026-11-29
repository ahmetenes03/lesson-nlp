"""Görülmemiş marka deneyi: seçilen markalar eğitimden tamamen çıkarılır; aynı test kayıtları
markayı görmüş ve görmemiş iki modelle puanlanır. Fark = markayı eğitimde görmenin katkısı.

    python -m sikayet.deney_marka [--markalar hepsiburada vodafone aras-kargo] [--alan metin_markasiz]

Referans: YZ hakemli etiketler (musteri_hizmetleri hariç 10 sınıf) ve zayıf etiket. Bozuk kayıtlar dışarıda.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .degerlendir import SINIFLAR, jsonl
from .model_tfidf import TfidfLR
from .olcum import rapor


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sikayet.deney_marka")
    ap.add_argument("--markalar", nargs="+", default=["hepsiburada", "vodafone", "aras-kargo"])
    ap.add_argument("--alan", default="metin_markasiz")
    ap.add_argument("--C", type=float, default=16.0)  # model_tfidf dev seçimiyle aynı
    ap.add_argument("--cikti", type=Path, default=Path("outputs/deney_marka"))
    a = ap.parse_args(argv)

    veri = [v for v in jsonl("data/processed/veri.jsonl") if not v["bozuk"]]
    yz = {r["id"]: r["konu"] for r in jsonl("data/etiket/nihai.jsonl") if r["bolum"] == "test"}
    tr_tum = [v for v in veri if v["bolum"] == "train" and v["etiket_zayif"]]
    tr_haric = [v for v in tr_tum if v["marka"] not in a.markalar]
    hedef = [v for v in veri if v["bolum"] == "test" and v["marka"] in a.markalar
             and v["id"] in yz and yz[v["id"]] != "musteri_hizmetleri"]

    sonuc = {"markalar": a.markalar, "alan": a.alan, "n_train_tum": len(tr_tum), "n_train_haric": len(tr_haric),
             "n_test_hedef": len(hedef)}
    for ad, tr in (("markayi_gormus", tr_tum), ("markayi_gormemis", tr_haric)):
        m = TfidfLR(a.C).fit([v[a.alan] for v in tr], [v["etiket_zayif"] for v in tr])
        tah = m.predict([v[a.alan] for v in hedef])
        sonuc[ad] = {
            "yz_10_sinif": rapor([yz[v["id"]] for v in hedef], tah, SINIFLAR[:-1]),
            "zayif": rapor([v["etiket_zayif"] for v in hedef if v["etiket_zayif"]],
                           [t for v, t in zip(hedef, tah) if v["etiket_zayif"]]),
        }
        print(f"{ad:18s} YZ makroF1={sonuc[ad]['yz_10_sinif']['makro_f1']:.4f} "
              f"doğruluk={sonuc[ad]['yz_10_sinif']['dogruluk']:.4f} | zayıf makroF1={sonuc[ad]['zayif']['makro_f1']:.4f}")
    a.cikti.mkdir(parents=True, exist_ok=True)
    (a.cikti / f"metrikler_{a.alan}.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"hedef test kaydı: {len(hedef)}; eğitim {len(tr_tum)} → {len(tr_haric)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
