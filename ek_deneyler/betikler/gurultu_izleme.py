"""Zayıf etiketin YZ etiketinden farklı olduğu test kayıtlarında modeller hangi etikete gidiyor?

    python gurultu_izleme.py --repo ~/lesson-nlp --cikti sonuc/gurultu.json ad=GLOB ...

"Zayıfa giden" oranı yüksekse model, eğitimdeki koleksiyon gürültüsünü öğrenmiştir. Çok seed'li planlarda
seed ortalaması ± standart sapma verilir. musteri_hizmetleri hariç. Çıktıda metin yok.
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from pathlib import Path


def jl(p):
    return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("modeller", nargs="+")
    a = ap.parse_args()
    veri = {v["id"]: v for v in jl(a.repo / "data/processed/veri.jsonl")}
    yz = {r["id"]: r["konu"] for r in jl(a.repo / "data/etiket/nihai.jsonl") if r["bolum"] == "test"}
    modeller = {}
    for m in a.modeller:
        ad, yol = m.split("=", 1)
        d = sorted(glob.glob(str(Path(yol).expanduser())))
        if d:
            modeller[ad] = [{r["id"]: r["tahmin"] for r in jl(x)} for x in d]
    ortak = set.intersection(*(set(t) for ts in modeller.values() for t in ts))
    ids = [i for i in yz if i in ortak and yz[i] != "musteri_hizmetleri" and not veri[i]["bozuk"]
           and veri[i]["etiket_zayif"]]
    fark = [i for i in ids if veri[i]["etiket_zayif"] != yz[i]]
    ayni = [i for i in ids if veri[i]["etiket_zayif"] == yz[i]]
    sonuc = {"n": len(ids), "zayif_yz_farkli": len(fark), "modeller": {}}
    print(f"n={len(ids)}, zayıf≠YZ {len(fark)}\n| Model | Seed | Zayıfa giden | YZ'ye giden | Etiketler aynıyken doğruluk |"
          "\n|---|---|---|---|---|")
    for ad, ts in modeller.items():
        z = [sum(t[i] == veri[i]["etiket_zayif"] for i in fark) / len(fark) for t in ts]
        y = [sum(t[i] == yz[i] for i in fark) / len(fark) for t in ts]
        d = [sum(t[i] == yz[i] for i in ayni) / len(ayni) for t in ts]
        h = lambda x: f"{st.mean(x):.1%}" + (f" ± {st.stdev(x):.1%}" if len(x) > 1 else "")  # noqa: E731
        sonuc["modeller"][ad] = {"seed": len(ts), "zayifa_giden": z, "yzye_giden": y, "ayni_dogruluk": d}
        print(f"| {ad} | {len(ts)} | {h(z)} | {h(y)} | {h(d)} |")
    a.cikti.parent.mkdir(parents=True, exist_ok=True)
    a.cikti.write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
