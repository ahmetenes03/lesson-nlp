"""Random-removal control for the label-cleaning experiment.

TF-IDF cleaning (p<0.3) removed 462 train records and BERTurk rose from 0.787 to 0.820 on the gold set.
This control removes the SAME number of records from EACH class, but at random, so that data size and
class distribution match the cleaned variant while the choice of records carries no information.
  - score stays near 0.787  -> the gain comes from WHICH records TF-IDF removed
  - score approaches 0.820  -> much of the gain is explained by data size / class balance

    python rastgele_ayiklama.py --repo ~/lesson-nlp --cikti ~/nlp-ek/rastgele_py0.3
    # per-class counts default to ek_deneyler/temiz_py0.3/temizlik.json; --ornek-seed picks the draw

Output layout is the same as temizle.py (removed records get etiket_zayif = None), so
`sikayet.model_berturk` runs in that folder unchanged (see rastgele_kuyruk.sh). Dev and test are not touched.
No complaint text is printed or written outside the variant's own veri.jsonl.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

VARSAYILAN_OZET = Path(__file__).resolve().parents[1] / "temiz_py0.3" / "temizlik.json"


def jl(p):
    return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()]


def sec(veri: list[dict], sayilar: dict[str, int], seed: int) -> set[str]:
    """Pick, per class, `sayilar[c]` random eligible train ids (deterministic for a given seed)."""
    rng = random.Random(seed)
    cikan: set[str] = set()
    for c in sorted(sayilar):
        uygun = sorted(v["id"] for v in veri
                       if v["bolum"] == "train" and not v.get("bozuk") and v.get("etiket_zayif") == c)
        if sayilar[c] > len(uygun):
            raise SystemExit(f"class {c}: asked {sayilar[c]}, only {len(uygun)} eligible")
        cikan.update(rng.sample(uygun, sayilar[c]))
    return cikan


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--ozet", type=Path, default=VARSAYILAN_OZET, help="temizlik.json with train.sinif_cikan")
    ap.add_argument("--ornek-seed", type=int, default=2026)
    a = ap.parse_args(argv)

    sayilar = json.loads(a.ozet.read_text(encoding="utf-8"))["train"]["sinif_cikan"]
    veri = jl(a.repo / "data/processed/veri.jsonl")
    cikan = sec(veri, sayilar, a.ornek_seed)

    (a.cikti / "data/processed").mkdir(parents=True, exist_ok=True)
    (a.cikti / "data/etiket").mkdir(parents=True, exist_ok=True)
    with open(a.cikti / "data/processed/veri.jsonl", "w", encoding="utf-8") as f:
        for v in veri:
            if v["id"] in cikan:
                v = {**v, "etiket_zayif": None}
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
    bag = a.cikti / "data/etiket/nihai.jsonl"
    if not bag.exists():
        bag.write_bytes((a.repo / "data/etiket/nihai.jsonl").read_bytes())
    ozet = {"yontem": "rastgele, sınıf başına temiz_py0.3 ile aynı sayı", "ornek_seed": a.ornek_seed,
            "cikan": len(cikan), "sinif_cikan": dict(Counter(v["etiket_zayif"] for v in veri if v["id"] in cikan)),
            "cikan_idler": sorted(cikan)}
    (a.cikti / "rastgele_ayiklama.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in ozet.items() if k != "cikan_idler"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
