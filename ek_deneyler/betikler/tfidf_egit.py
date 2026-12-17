"""TF-IDF + LR'yi verilen veri klasörlerinde (temiz varyantlar) aynı protokolle eğitir.

    python tfidf_egit.py --repo ~/lesson-nlp --cikti ~/nlp-ek/sonuc/tfidf  ad=VERI_KLASORU ...

- Eğitim: <klasör>/data/processed/veri.jsonl train bölümü, zayıf etiketi boş olmayanlar.
- C, dev'in YZ etiketine göre seçilir (musteri_hizmetleri hariç 10 sınıf); BERTurk GPU koşularıyla aynı protokol.
- Test yalnızca en sonda tahmin edilir. Çıktı: <cikti>/<ad>/test_tahmin.jsonl ve metrikler.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from joblib import Parallel, delayed

C_ADAYLARI = [0.03, 0.06, 0.125, 0.25, 0.5, 1, 2, 4]


def jl(p):
    return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()]


def egit_puanla(TfidfLR, rapor, C, tr, dv, yz):
    m = TfidfLR(C).fit([v["metin_markasiz"] for v in tr], [v["etiket_zayif"] for v in tr])
    sec = [v for v in dv if yz.get(v["id"], "musteri_hizmetleri") != "musteri_hizmetleri"]
    f1 = rapor([yz[v["id"]] for v in sec], m.predict([v["metin_markasiz"] for v in sec]))["makro_f1"]
    return C, f1, m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("veriler", nargs="+")
    a = ap.parse_args()
    sys.path.insert(0, str(a.repo))
    from sikayet.model_tfidf import TfidfLR
    from sikayet.olcum import rapor

    yz = {r["id"]: r["konu"] for r in jl(a.repo / "data/etiket/nihai.jsonl") if r["bolum"] == "dev"}
    for arg in a.veriler:
        ad, klasor = arg.split("=", 1)
        veri = [v for v in jl(Path(klasor).expanduser() / "data/processed/veri.jsonl") if not v["bozuk"]]
        tr = [v for v in veri if v["bolum"] == "train" and v["etiket_zayif"]]
        dv = [v for v in veri if v["bolum"] == "dev"]
        te = [v for v in veri if v["bolum"] == "test"]
        sonuclar = Parallel(n_jobs=len(C_ADAYLARI))(delayed(egit_puanla)(TfidfLR, rapor, C, tr, dv, yz)
                                                    for C in C_ADAYLARI)
        C, f1, model = max(sonuclar, key=lambda s: s[1])
        tahmin = model.predict([v["metin_markasiz"] for v in te])
        hedef = a.cikti / ad
        hedef.mkdir(parents=True, exist_ok=True)
        with open(hedef / "test_tahmin.jsonl", "w", encoding="utf-8") as f:
            for v, p in zip(te, tahmin):
                f.write(json.dumps({"id": v["id"], "tahmin": p}, ensure_ascii=False) + "\n")
        (hedef / "metrikler.json").write_text(json.dumps(
            {"veri": str(klasor), "n_train": len(tr), "C": C, "dev_yz10_makro_f1": f1,
             "C_secimi": {s[0]: s[1] for s in sonuclar}}, indent=1), encoding="utf-8")
        print(f"{ad}: n_train {len(tr)}, seçilen C={C}, dev YZ-10 makro F1 {f1:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
