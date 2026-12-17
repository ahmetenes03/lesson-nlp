"""Build a data variant whose training labels are the AI labels instead of the weak labels.

    python yz_varyant.py --repo ~/lesson-nlp --etiket yz_train_etiket.jsonl --cikti ~/nlp-ek/yz_egitim
    cd ~/nlp-ek/yz_egitim && python -m sikayet.deney_gpu ...   # or sikayet.model_berturk, unchanged

- yz_train_etiket.jsonl: one line per train record, {"id", "konu", "aciliyet"}; no complaint text.
- Output: <cikti>/data/processed/veri.jsonl with etiket_zayif of train records replaced by the AI topic
  (dev and test unchanged), and <cikti>/data/etiket/nihai.jsonl copied, same layout as temizle.py,
  so the repo's training code runs in that folder without changes.
- Test is not touched; model selection stays on dev AI labels.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path


def jl(p):
    return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--etiket", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    a = ap.parse_args(argv)

    yz = {r["id"]: r["konu"] for r in jl(a.etiket)}
    veri = jl(a.repo / "data/processed/veri.jsonl")
    degisen, eksik = 0, 0
    for r in veri:
        if r["bolum"] != "train" or r.get("bozuk"):
            continue
        if r["id"] not in yz:
            eksik += 1
            continue
        degisen += r.get("etiket_zayif") != yz[r["id"]]
        r["etiket_zayif"] = yz[r["id"]]
    if eksik:
        raise SystemExit(f"{eksik} train records have no AI label; refusing to build a partial variant.")

    hedef = a.cikti / "data/processed/veri.jsonl"
    hedef.parent.mkdir(parents=True, exist_ok=True)
    hedef.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in veri), encoding="utf-8")
    (a.cikti / "data/etiket").mkdir(parents=True, exist_ok=True)
    shutil.copy2(a.repo / "data/etiket/nihai.jsonl", a.cikti / "data/etiket/nihai.jsonl")
    ozet = {"degisen_train_etiketi": degisen, "train": sum(r["bolum"] == "train" for r in veri),
            "train_sinif": Counter(r["etiket_zayif"] for r in veri if r["bolum"] == "train" and not r.get("bozuk"))}
    (a.cikti / "yz_varyant.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
