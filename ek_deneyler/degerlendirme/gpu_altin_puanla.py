"""GPU (BERTurk L512, 5 seed) tahminlerini insan altın setinde puanlar; TF-IDF ve ilk CPU BERTurk ile karşılaştırır.
python gpu_altin_puanla.py altin_200.xlsx anahtar.json tfidf_test_tahmin.jsonl berturk_cpu_test_tahmin.jsonl gpu_klasoru cikti.json
"""
import sys, json, statistics as st
from pathlib import Path
import pandas as pd
from sklearn.metrics import f1_score
from scipy.stats import binomtest
altin, anahtar, tf_yol, cpu_yol, gpu_dir, cikti = sys.argv[1:7]
jl = lambda p: {r["id"]: r["tahmin"] for r in map(json.loads, Path(p).read_text(encoding="utf-8").splitlines())}
T = pd.read_excel(altin, sheet_name="Altin"); ids = json.loads(Path(anahtar).read_text())["idler"]
T["id"] = [ids[s - 1] for s in T["Sıra"]]
T10 = T[T.Kategori_altin != "musteri_hizmetleri"].copy()
S10 = sorted(T10.Kategori_altin.unique()); S11 = sorted(T.Kategori_altin.unique())
modeller = {"tfidf": jl(tf_yol), "berturk_cpu_L256": jl(cpu_yol)}
for p in sorted(Path(gpu_dir).glob("berturk_metin_markasiz_L512_yz_ce_s?/test_tahmin.jsonl")  # ce only; *_s? also matched gce and overwrote it):
    modeller["gpu_" + p.parent.name.split("_")[-1]] = jl(p)
y = T10.Kategori_altin.values; tf_dog = (T10.id.map(modeller["tfidf"]).values == y)
out = {}
for ad, m in modeller.items():
    t10, t11 = T10.id.map(m).values, T.id.map(m).values
    dog = t10 == y; b01, b10 = int((tf_dog & ~dog).sum()), int((~tf_dog & dog).sum())
    out[ad] = {"makro_f1_10": f1_score(y, t10, labels=S10, average="macro", zero_division=0),
               "makro_f1_11": f1_score(T.Kategori_altin, t11, labels=S11, average="macro", zero_division=0),
               "dogruluk_10": float(dog.mean()),
               "mcnemar_tfidf": {"yalniz_tfidf_dogru": b01, "yalniz_model_dogru": b10,
                                 "p": binomtest(min(b01, b10), b01 + b10, .5).pvalue if b01 + b10 else 1.0}}
gpu = [v for k, v in out.items() if k.startswith("gpu_")]
out["gpu_ortalama"] = {k: (st.mean(v[k] for v in gpu), st.stdev(v[k] for v in gpu)) for k in ("makro_f1_10", "makro_f1_11", "dogruluk_10")}
Path(cikti).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
for k, v in out.items():
    if k == "gpu_ortalama": print(k, {a: f"{m:.3f} ± {s:.3f}" for a, (m, s) in v.items()})
    else: print(f"{k:18s} F1_10 {v['makro_f1_10']:.3f}  F1_11 {v['makro_f1_11']:.3f}  doğ {v['dogruluk_10']:.3f}  McNemar {v['mcnemar_tfidf']}")
