"""Modelleri 200 kayıtlık insan altın setinde puanlar.
python altin_puanla.py altin_200.xlsx anahtar.json tfidf_test_tahmin.jsonl berturk_test_tahmin.jsonl aciliyet_test_tahmin.jsonl aciliyet_metrikler.json cikti_klasoru
"""
import sys, json, random
from pathlib import Path
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support, cohen_kappa_score, average_precision_score, confusion_matrix
from scipy.stats import binomtest

altin_yol, anahtar_yol, tf_yol, bt_yol, ac_yol, acm_yol, cikti = sys.argv[1:8]
cikti = Path(cikti); cikti.mkdir(parents=True, exist_ok=True)
jl = lambda p: {r["id"]: r for r in map(json.loads, Path(p).read_text(encoding="utf-8").splitlines()) if r}
T = pd.read_excel(altin_yol, sheet_name="Altin")
ids = json.loads(Path(anahtar_yol).read_text())["idler"]
T["id"] = [ids[s - 1] for s in T["Sıra"]]
tf, bt, ac = jl(tf_yol), jl(bt_yol), jl(ac_yol)
acm = json.loads(Path(acm_yol).read_text())
eksik = {n: sum(i not in d for i in T.id) for n, d in [("tfidf", tf), ("berturk", bt), ("aciliyet", ac)]}
T["tfidf"] = [tf[i]["tahmin"] for i in T.id]; T["berturk"] = [bt[i]["tahmin"] for i in T.id]
out, satir = {"eksik_kayit": eksik}, []
SIN11 = sorted(T.Kategori_altin.unique()); SIN10 = [s for s in SIN11 if s != "musteri_hizmetleri"]
T10 = T[T.Kategori_altin != "musteri_hizmetleri"]

def boot(y, a, b, n=2000, seed=0):
    r = random.Random(seed); idx = list(range(len(y))); farklar = []
    for _ in range(n):
        s = [r.choice(idx) for _ in idx]
        yy = [y[k] for k in s]
        farklar.append(f1_score(yy, [b[k] for k in s], labels=SIN10, average="macro", zero_division=0)
                       - f1_score(yy, [a[k] for k in s], labels=SIN10, average="macro", zero_division=0))
    farklar.sort(); return farklar[int(.025 * n)], farklar[int(.975 * n)]

for m in ("tfidf", "berturk"):
    out[m] = {"makro_f1_11sinif": f1_score(T.Kategori_altin, T[m], labels=SIN11, average="macro", zero_division=0),
              "makro_f1_10sinif": f1_score(T10.Kategori_altin, T10[m], labels=SIN10, average="macro", zero_division=0),
              "dogruluk_10sinif": float((T10.Kategori_altin == T10[m]).mean()), "n_10": len(T10),
              "dogruluk_oybirligi": float((T10[T10.Kategori_guven == "yüksek"].Kategori_altin == T10[T10.Kategori_guven == "yüksek"][m]).mean()),
              "dogruluk_cogunluk": float((T10[T10.Kategori_guven == "orta"].Kategori_altin == T10[T10.Kategori_guven == "orta"][m]).mean())}
    p, r_, f, d = precision_recall_fscore_support(T.Kategori_altin, T[m], labels=SIN11, zero_division=0)
    out[m]["sinif"] = {s: {"kesinlik": a, "duyarlilik": b, "f1": c, "destek": int(e)} for s, a, b, c, e in zip(SIN11, p, r_, f, d)}
    pd.DataFrame(confusion_matrix(T.Kategori_altin, T[m], labels=SIN11), index=SIN11, columns=SIN11).to_csv(cikti / f"karisiklik_{m}.csv")
a_dog = (T10.tfidf == T10.Kategori_altin).values; b_dog = (T10.berturk == T10.Kategori_altin).values
b01, b10 = int((a_dog & ~b_dog).sum()), int((~a_dog & b_dog).sum())
out["mcnemar_10sinif"] = {"yalniz_tfidf_dogru": b01, "yalniz_berturk_dogru": b10,
                          "p": binomtest(min(b01, b10), b01 + b10, .5).pvalue if b01 + b10 else 1.0}
out["makro_f1_fark_berturk_eksi_tfidf_95GA"] = boot(list(T10.Kategori_altin), list(T10.tfidf), list(T10.berturk))

# Aciliyet
A = T[T.Aciliyet_altin.isin(["ACIL", "NORMAL"])].copy()
A["yz"] = [ac[i]["gercek"] for i in A.id]
A["skor_kural"] = [ac[i]["skor_kural"] for i in A.id]; A["skor_metin"] = [ac[i]["skor_metin"] for i in A.id]
y = (A.Aciliyet_altin == "ACIL").astype(int)
for ad, sk, esik in (("kural", "skor_kural", acm["kural_konuya_gore"]["esik"]), ("tfidf_lr", "skor_metin", acm["metin_tfidf_lr"]["esik"])):
    t = (A[sk] >= esik).astype(int)
    tp, fp, fn = int((t & y).sum()), int((t & (1 - y)).sum()), int(((1 - t) & y).sum())
    k = tp / (tp + fp) if tp + fp else 0; d = tp / (tp + fn) if tp + fn else 0
    out[f"aciliyet_{ad}"] = {"n": len(A), "acil": int(y.sum()), "ortalama_kesinlik": average_precision_score(y, A[sk]),
                             "esik_devden": esik, "TP": tp, "FP": fp, "FN": fn, "kesinlik": k, "duyarlilik": d,
                             "f1": 2 * k * d / (k + d) if k + d else 0}
    A[f"tahmin_{ad}"] = t.map({1: "ACIL", 0: "NORMAL"})
out["aciliyet_rastgele_taban_AP"] = float(y.mean())
yz2 = A[A.yz.isin(["ACIL", "NORMAL"])]
out["aciliyet_insan_yz"] = {"n": len(yz2), "ham_uyum": float((yz2.yz == yz2.Aciliyet_altin).mean()),
                            "kappa": cohen_kappa_score(yz2.yz, yz2.Aciliyet_altin),
                            "yz_acil": int((yz2.yz == "ACIL").sum()), "insan_acil": int((yz2.Aciliyet_altin == "ACIL").sum()),
                            "yz_ACIL_insan_NORMAL": int(((yz2.yz == "ACIL") & (yz2.Aciliyet_altin == "NORMAL")).sum()),
                            "yz_NORMAL_insan_ACIL": int(((yz2.yz == "NORMAL") & (yz2.Aciliyet_altin == "ACIL")).sum())}
Path(cikti / "altin_metrikler.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

# Hata listesi (metin dahil, yalnız ekip içi)
H = T[(T.tfidf != T.Kategori_altin) | (T.berturk != T.Kategori_altin)][["Sıra", "Kategori_altin", "Kategori_guven", "tfidf", "berturk", "Şikayet metni (maskeli)"]]
A2 = A[(A.tahmin_tfidf_lr != A.Aciliyet_altin)][["Sıra", "Kategori_altin", "Aciliyet_altin", "yz", "skor_metin", "tahmin_tfidf_lr", "Şikayet metni (maskeli)"]]
with pd.ExcelWriter(cikti / "hata_ornekleri.xlsx") as w:
    H.to_excel(w, sheet_name="Konu hataları", index=False); A2.to_excel(w, sheet_name="Aciliyet hataları", index=False)
print(json.dumps({k: v for k, v in out.items() if k not in ("tfidf", "berturk")}, ensure_ascii=False, indent=1, default=float))
for m in ("tfidf", "berturk"): print(m, {k: v for k, v in out[m].items() if k != "sinif"})
print(pd.DataFrame({m: {s: round(v["f1"], 3) for s, v in out[m]["sinif"].items()} for m in ("tfidf", "berturk")}).assign(destek={s: v["destek"] for s, v in out["tfidf"]["sinif"].items()}))
print("konu hata satırı:", len(H), "aciliyet hata satırı:", len(A2))
