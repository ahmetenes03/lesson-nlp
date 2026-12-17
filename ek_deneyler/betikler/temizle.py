"""Zayıf eğitim etiketindeki şüpheli kayıtları güvenli öğrenme (confident learning) ile bulur.

    python temizle.py --repo ~/lesson-nlp --cikti ~/nlp-ek/temiz

Yöntem (Northcutt vd., 2021, "confident joint"):
1. train + dev kayıtları için TF-IDF + LR ile katlar dışı (out-of-fold) olasılık hesaplanır. Yakın tekrarlar
   (karakter 3-5 gram kosinüs >= 0,9; repodaki K-3 ile aynı ölçüt) aynı katta tutulur ki model metni ezberleyip
   kendi etiketini doğrulamasın.
2. Her sınıf j için eşik t_j = zayıf etiketi j olan kayıtlarda p_j ortalaması.
3. Bir kayıtta p_j >= t_j olan sınıflar arasında en olası sınıf zayıf etiketten farklıysa kayıt "şüpheli".

Doğrulama: dev kayıtlarında YZ etiketi de var. Şüpheli bayrağının ne kadar isabetli olduğu (zayıf≠YZ ile)
ölçülür. Test kümesine dokunulmaz.

Çıktı: <cikti>/data/processed/veri.jsonl (şüpheli train kayıtlarının etiket_zayif alanı boş, yani eğitimden
çıkar; dev ve test değişmez), <cikti>/data/etiket/nihai.jsonl (bağlantı), <cikti>/temizlik.json (özet).
Repodaki `sikayet.model_berturk` bu klasörde değiştirilmeden çalıştırılabilir (cwd=<cikti>).

`--oof DOSYA`: olasılıklar TF-IDF yerine bu dosyadan okunur (ör. oof_berturk.py çıktısı); bayrak kuralları aynıdır.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold


def jl(p):
    return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()]


def gruplar(metinler: list[str], esik: float = 0.9) -> np.ndarray:
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True).fit_transform(metinler)
    S = (X @ X.T).tocsr()
    S.data[S.data < esik] = 0
    S.eliminate_zeros()
    _, etiket = connected_components(S, directed=False)
    return etiket


def kat(TfidfLR, C, X, y, egit, test, siniflar):
    m = TfidfLR(C).fit([X[i] for i in egit], [y[i] for i in egit])
    p = m.predict_proba([X[i] for i in test])
    sira = [m.siniflar.index(s) for s in siniflar]
    return test, p[:, sira]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--C", type=float, default=4.0)
    ap.add_argument("--kat", type=int, default=5)
    ap.add_argument("--py-esik", type=float, default=None,
                    help="verilirse confident joint yerine: zayıf etiketin katlar dışı olasılığı bu eşiğin altındaysa şüpheli")
    ap.add_argument("--oof", type=Path, default=None, help="hazır katlar dışı olasılık dosyası (TF-IDF yerine)")
    ap.add_argument("--en-dusuk", type=int, default=0,
                    help="eşit doz: zayıf etiket olasılığı en düşük N train kaydı şüpheli (eşik dev'e de uygulanır)")
    a = ap.parse_args()
    sys.path.insert(0, str(a.repo))
    from sikayet.model_tfidf import TfidfLR

    veri = jl(a.repo / "data/processed/veri.jsonl")
    yz = {r["id"]: r["konu"] for r in jl(a.repo / "data/etiket/nihai.jsonl")}
    havuz = [v for v in veri if v["bolum"] in ("train", "dev") and not v["bozuk"] and v["etiket_zayif"]]
    X = [v["metin_markasiz"] for v in havuz]
    y = [v["etiket_zayif"] for v in havuz]
    siniflar = sorted(set(y))
    if a.oof:
        hazir = {r["id"]: r for r in jl(a.oof)}
        assert set(hazir) == {v["id"] for v in havuz}, "OOF dosyası havuzla aynı kayıtları içermiyor"
        assert all(hazir[v["id"]]["zayif"] == v["etiket_zayif"] for v in havuz)
        P = np.array([[hazir[v["id"]]["olasilik"][s] for s in siniflar] for v in havuz])
    else:
        g = gruplar(X)
        print(f"havuz {len(havuz)} kayıt; yakın tekrar grubu {len(set(g))} (en büyük {Counter(g).most_common(1)[0][1]})",
              flush=True)
        skf = StratifiedGroupKFold(n_splits=a.kat, shuffle=True, random_state=42)
        isler = Parallel(n_jobs=a.kat)(delayed(kat)(TfidfLR, a.C, X, y, e, t, siniflar)
                                        for e, t in skf.split(X, y, g))
        P = np.zeros((len(havuz), len(siniflar)))
        for t, p in isler:
            P[t] = p
    yi = np.array([siniflar.index(s) for s in y])
    esik = np.array([P[yi == j, j].mean() for j in range(len(siniflar))])
    aday = np.where(P >= esik, P, -1.0)
    tahmin = aday.argmax(1)
    supheli = (aday.max(1) >= 0) & (tahmin != yi)
    if a.py_esik is not None:
        supheli = P[np.arange(len(yi)), yi] < a.py_esik
    yontem = "confident joint" if a.py_esik is None else f"p(zayıf etiket) < {a.py_esik}"
    if a.en_dusuk:
        pz = P[np.arange(len(yi)), yi]
        tr_k = np.array([k for k, v in enumerate(havuz) if v["bolum"] == "train"])
        secilen = tr_k[np.argsort(pz[tr_k], kind="stable")[:a.en_dusuk]]  # train'de tam N kayıt
        esik_n = float(pz[secilen].max())
        supheli = pz <= esik_n  # dev doğrulaması için aynı eşik
        supheli[tr_k] = False
        supheli[secilen] = True
        yontem = f"p(zayıf etiket) en düşük {a.en_dusuk} train kaydı (eşik {esik_n:.4f})"

    # Doğrulama: dev'de YZ etiketiyle karşılaştır (musteri_hizmetleri dahil: zayıf etiket orada hep yanlış)
    dev = [k for k, v in enumerate(havuz) if v["bolum"] == "dev" and v["id"] in yz]
    yanlis = np.array([havuz[k]["etiket_zayif"] != yz[havuz[k]["id"]] for k in dev])
    bayrak = supheli[dev]
    tp = int((bayrak & yanlis).sum())
    dogrulama = {"n_dev": len(dev), "zayif_yanlis": int(yanlis.sum()), "supheli": int(bayrak.sum()),
                 "isabet": tp / max(1, bayrak.sum()), "yakalama": tp / max(1, yanlis.sum()),
                 "taban_yanlis_orani": float(yanlis.mean()),
                 "duzeltme_dogru": int(sum(siniflar[tahmin[k]] == yz[havuz[k]["id"]]
                                           for k, b in zip(dev, bayrak) if b))}
    tr = [k for k, v in enumerate(havuz) if v["bolum"] == "train"]
    cikan = {havuz[k]["id"] for k in tr if supheli[k]}
    ozet = {"yontem": yontem,
            "olasilik_kaynagi": str(a.oof) if a.oof else "TF-IDF + LR", "C": None if a.oof else a.C, "kat": a.kat,
            "esikler": dict(zip(siniflar, map(float, esik))), "dev_dogrulama": dogrulama,
            "train": {"n": len(tr), "cikan": len(cikan), "oran": len(cikan) / len(tr),
                      "sinif_cikan": dict(Counter(havuz[k]["etiket_zayif"] for k in tr if supheli[k])),
                      "sinif_kalan": dict(Counter(havuz[k]["etiket_zayif"] for k in tr if not supheli[k]))}}

    (a.cikti / "data/processed").mkdir(parents=True, exist_ok=True)
    (a.cikti / "data/etiket").mkdir(parents=True, exist_ok=True)
    with open(a.cikti / "data/processed/veri.jsonl", "w", encoding="utf-8") as f:
        for v in veri:
            if v["id"] in cikan:
                v = {**v, "etiket_zayif": None}
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
    bag = a.cikti / "data/etiket/nihai.jsonl"
    if not bag.exists():
        bag.symlink_to((a.repo / "data/etiket/nihai.jsonl").resolve())
    # Katlar dışı olasılıklar (metin yok): sonra başka analiz için
    with open(a.cikti / "oof_olasilik.jsonl", "w", encoding="utf-8") as f:
        for v, p, s in zip(havuz, P, supheli):
            f.write(json.dumps({"id": v["id"], "bolum": v["bolum"], "zayif": v["etiket_zayif"], "supheli": bool(s),
                                "olasilik": dict(zip(siniflar, np.round(p, 4).tolist()))}) + "\n")
    (a.cikti / "temizlik.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
