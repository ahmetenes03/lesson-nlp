"""TF-IDF ve BERTurk'ü aynı test kayıtlarında karşılaştırır (YZ hakemli etiketlere göre).

    python -m sikayet.karsilastir [--a outputs/tfidf_metin_markasiz] [--b outputs/berturk_metin_markasiz]

- Sınıf başına F1 (11 sınıf), McNemar kesin testi (10 sınıf, musteri_hizmetleri hariç doğruluk),
- Gürültü analizi: zayıf etiketin YZ etiketinden farklı olduğu kayıtlarda hangi model zayıf etiketi tekrar ediyor.
Çıktı: outputs/karsilastirma.json. Önce her klasör için `sikayet.degerlendir` çalışmış olmalı.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scipy.stats import binomtest

from .degerlendir import jsonl


def mcnemar(dogru_a: list[bool], dogru_b: list[bool]) -> dict:
    yalniz_a = sum(a and not b for a, b in zip(dogru_a, dogru_b))
    yalniz_b = sum(b and not a for a, b in zip(dogru_a, dogru_b))
    p = binomtest(yalniz_a, yalniz_a + yalniz_b).pvalue if yalniz_a + yalniz_b else 1.0
    return {"yalniz_a_dogru": yalniz_a, "yalniz_b_dogru": yalniz_b, "p": p}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sikayet.karsilastir")
    ap.add_argument("--a", type=Path, default=Path("outputs/tfidf_metin_markasiz"))
    ap.add_argument("--b", type=Path, default=Path("outputs/berturk_metin_markasiz"))
    ap.add_argument("--cikti", type=Path, default=Path("outputs/karsilastirma.json"))
    a = ap.parse_args(argv)

    yz = {r["id"]: r["konu"] for r in jsonl("data/etiket/nihai.jsonl") if r["bolum"] == "test"}
    zayif = {v["id"]: v["etiket_zayif"] for v in jsonl("data/processed/veri.jsonl")}
    ta = {r["id"]: r["tahmin"] for r in jsonl(a.a / "test_tahmin.jsonl")}
    tb = {r["id"]: r["tahmin"] for r in jsonl(a.b / "test_tahmin.jsonl")}
    ids = [i for i in ta if i in tb and i in yz and yz[i] != "musteri_hizmetleri"]

    da, db = [ta[i] == yz[i] for i in ids], [tb[i] == yz[i] for i in ids]
    farkli = [i for i in ids if zayif.get(i) and zayif[i] != yz[i]]
    ayni = [i for i in ids if zayif.get(i) == yz[i]]
    dega = json.loads((a.a / "degerlendirme.json").read_text(encoding="utf-8"))
    degb = json.loads((a.b / "degerlendirme.json").read_text(encoding="utf-8"))
    k11 = "yz_etiketine_gore_11_sinif"
    sonuc = {
        "a": str(a.a), "b": str(a.b), "n_10_sinif": len(ids),
        "dogru_a": sum(da), "dogru_b": sum(db), "mcnemar": mcnemar(da, db),
        "model_uyumu": sum(ta[i] == tb[i] for i in ta if i in tb) / len(ta),
        "zayif_yz_farkli": {"n": len(farkli),
                            "a_zayifi_tekrar": sum(ta[i] == zayif[i] for i in farkli),
                            "b_zayifi_tekrar": sum(tb[i] == zayif[i] for i in farkli),
                            "a_yz_dogru": sum(ta[i] == yz[i] for i in farkli),
                            "b_yz_dogru": sum(tb[i] == yz[i] for i in farkli)},
        "zayif_yz_ayni": {"n": len(ayni), "a_dogru": sum(ta[i] == yz[i] for i in ayni),
                          "b_dogru": sum(tb[i] == yz[i] for i in ayni)},
        "sinif_f1_11": {s: {"a": dega[k11]["sinif"][s]["f1"], "b": degb[k11]["sinif"][s]["f1"],
                            "destek": dega[k11]["sinif"][s]["destek"]} for s in dega[k11]["sinif"]},
    }
    a.cikti.parent.mkdir(parents=True, exist_ok=True)
    a.cikti.write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    m = sonuc["mcnemar"]
    print(f"n={len(ids)} doğru A={sum(da)} B={sum(db)}; yalnız A {m['yalniz_a_dogru']}, yalnız B {m['yalniz_b_dogru']}, "
          f"McNemar p={m['p']:.4f}")
    print(f"zayıf≠YZ (n={len(farkli)}): zayıfı tekrar A={sonuc['zayif_yz_farkli']['a_zayifi_tekrar']} "
          f"B={sonuc['zayif_yz_farkli']['b_zayifi_tekrar']}")
    for s, v in sonuc["sinif_f1_11"].items():
        print(f"{s:22s} A={v['a']:.3f} B={v['b']:.3f} ({v['destek']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
