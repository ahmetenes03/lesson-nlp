"""Two extra views asked for in review: 11-class gold macro-F1 next to the 10-class one, and urgency
precision at the top of the ranking (how many of the k highest-scored complaints are really urgent).

    .venv/Scripts/python ek_deneyler/betikler/altin_11_ve_ilk_k.py --altin <altin_200.xlsx> \
        --gpu <handover>/tahminler/gpu --cikti ek_deneyler/sonuc/altin_11_ve_ilk_k.json

Inputs: gold Excel (sheet "Altin"), data/etiket/insan/anahtar.json, outputs/tfidf_yz_egitim/test_tahmin.jsonl,
GPU predictions (5 seeds per plan), outputs/aciliyet/test_tahmin.jsonl. Output has numbers only, no text.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

from openpyxl import load_workbook
from sklearn.metrics import f1_score

MH = "musteri_hizmetleri"


def jl(p):
    return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--altin", type=Path, required=True)
    ap.add_argument("--gpu", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    a = ap.parse_args(argv)

    idler = json.loads(Path("data/etiket/insan/anahtar.json").read_text(encoding="utf-8"))["idler"]
    rows = list(load_workbook(a.altin, read_only=True)["Altin"].iter_rows(values_only=True))
    h = list(rows[0])
    konu = {idler[r[h.index("Sıra")] - 1]: r[h.index("Kategori_altin")] for r in rows[1:] if r[0] is not None}
    acil = {idler[r[h.index("Sıra")] - 1]: r[h.index("Aciliyet_altin")] for r in rows[1:] if r[0] is not None}
    s11 = sorted(set(konu.values()))
    s10 = [c for c in s11 if c != MH]

    def mf(pred: dict, siniflar):
        ids = [i for i in konu if i in pred and (konu[i] in siniflar)]
        return f1_score([konu[i] for i in ids], [pred[i] for i in ids], labels=siniflar, average="macro",
                        zero_division=0)

    modeller: dict[str, list[dict]] = {}
    Y = jl("outputs/tfidf_yz_egitim/test_tahmin.jsonl")
    modeller["tfidf_zayif"] = [{r["id"]: r["zayif_egitim"] for r in Y}]
    modeller["tfidf_yz"] = [{r["id"]: r["yz_egitim"] for r in Y}]
    for ad, desen in (("berturk", "berturk_metin_markasiz_L512_yz_ce_s?"),
                      ("berturk_gce", "berturk_metin_markasiz_L512_yz_gce_s?"),
                      ("xlmr_large", "xlmrl_metin_markasiz_L512_yz_ce_s?")):
        modeller[ad] = [{r["id"]: r["tahmin"] for r in jl(p / "test_tahmin.jsonl")} for p in sorted(a.gpu.glob(desen))]
    konu_sonuc = {}
    for ad, seedler in modeller.items():
        f10 = [mf(p, s10) for p in seedler]
        f11 = [mf(p, s11) for p in seedler]
        konu_sonuc[ad] = {"seed": len(seedler), "makro_f1_10": st.mean(f10), "makro_f1_11": st.mean(f11),
                          "musteri_hizmetleri_tahmin": st.mean(sum(v == MH for v in p.values()) for p in seedler)}

    sk = {r["id"]: r["skor_metin"] for r in jl("outputs/aciliyet/test_tahmin.jsonl")}
    ids = sorted((i for i in acil if acil[i] in ("ACIL", "NORMAL") and i in sk), key=lambda i: -sk[i])
    ilk_k = {str(k): sum(acil[i] == "ACIL" for i in ids[:k]) for k in (5, 10, 15, 20, 30, 42, 60)}
    out = {"konu_altin": konu_sonuc,
           "aciliyet_ilk_k": {"n": len(ids), "acil": sum(acil[i] == "ACIL" for i in ids), "ilk_k_acil": ilk_k}}
    a.cikti.parent.mkdir(parents=True, exist_ok=True)
    a.cikti.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for ad, v in konu_sonuc.items():
        print(f"{ad:12s} seeds={v['seed']} F1-10={v['makro_f1_10']:.3f} F1-11={v['makro_f1_11']:.3f}")
    print("urgency top-k:", ilk_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
