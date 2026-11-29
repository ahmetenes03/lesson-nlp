"""Başlangıç yöntemi: TF-IDF (kelime 1-2 gram + karakter 3-5 gram) + Lojistik Regresyon.

    python -m sikayet.model_tfidf [--alan metin_markasiz|metin] [--etiket zayif|yz]

- Eğitim: train bölümü. `--etiket zayif` → koleksiyondan türeyen zayıf etiket;
  `--etiket yz` → YZ taslak etiketleri (yalnızca dev'de var; o durumda dev'de çapraz doğrulama).
- C değeri dev'de seçilir; test yalnızca en sonda bir kez puanlanır.
- Çıktı: outputs/tfidf_<alan>/ altında metrikler ve test tahminleri;
  eğitilmiş model models/tfidf_<alan>/model.joblib (git'e girmez). Yüklemek: `model_yukle(alan)`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .olcum import rapor

SEED = 42
C_ADAYLARI = [0.5, 1, 2, 4, 8, 16]


class TfidfLR:
    def __init__(self, C: float = 4.0):
        self.kelime = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)
        self.karakter = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
        self.lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced", random_state=SEED)

    def _x(self, metinler, egit=False):
        if egit:
            return hstack([self.kelime.fit_transform(metinler), self.karakter.fit_transform(metinler)]).tocsr()
        return hstack([self.kelime.transform(metinler), self.karakter.transform(metinler)]).tocsr()

    def fit(self, metinler, etiketler):
        self.lr.fit(self._x(metinler, egit=True), etiketler)
        return self

    def predict(self, metinler):
        return list(self.lr.predict(self._x(metinler)))

    def predict_proba(self, metinler):
        return self.lr.predict_proba(self._x(metinler))

    @property
    def siniflar(self):
        return list(self.lr.classes_)


def model_kaydet(model: TfidfLR, yol: Path) -> None:
    yol.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, yol)


def model_yukle(alan: str = "metin_markasiz", yol: Path | None = None) -> TfidfLR:
    """Kaydedilmiş modeli yükler (yeniden eğitmeden tahmin için). Yalnızca kendi ürettiğimiz dosyayı açın."""
    return joblib.load(yol or Path(f"models/tfidf_{alan}/model.joblib"))


def yukle(yol: Path = Path("data/processed/veri.jsonl")) -> list[dict]:
    return [json.loads(s) for s in yol.read_text(encoding="utf-8").splitlines() if s.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sikayet.model_tfidf")
    ap.add_argument("--alan", default="metin_markasiz", choices=["metin_markasiz", "metin"])
    ap.add_argument("--cikti", type=Path, default=None)
    a = ap.parse_args(argv)
    veri = yukle()
    veri = [v for v in veri if not v.get("bozuk")]
    tr = [v for v in veri if v["bolum"] == "train" and v["etiket_zayif"]]
    dv = [v for v in veri if v["bolum"] == "dev" and v["etiket_zayif"]]
    te = [v for v in veri if v["bolum"] == "test"]
    X = lambda rs: [r[a.alan] for r in rs]  # noqa: E731
    Y = lambda rs: [r["etiket_zayif"] for r in rs]  # noqa: E731

    secim = {}
    for C in C_ADAYLARI:
        m = TfidfLR(C).fit(X(tr), Y(tr))
        secim[C] = rapor(Y(dv), m.predict(X(dv)))["makro_f1"]
        print(f"C={C:<5} dev makro F1 (zayıf) = {secim[C]:.4f}")
    C = max(secim, key=secim.get)

    t0 = time.time()
    model = TfidfLR(C).fit(X(tr), Y(tr))
    sure = time.time() - t0
    tahmin = model.predict(X(te))
    olasilik = model.predict_proba(X(te))
    te_z = [(r, p) for r, p in zip(te, tahmin) if r["etiket_zayif"]]
    sonuc = {
        "yontem": "tfidf_lr", "alan": a.alan, "C": C, "C_secimi_dev": secim, "egitim_sn": round(sure, 1),
        "n_train": len(tr), "test_zayif": rapor([r["etiket_zayif"] for r, _ in te_z], [p for _, p in te_z]),
    }
    cikti = a.cikti or Path(f"outputs/tfidf_{a.alan}")
    cikti.mkdir(parents=True, exist_ok=True)
    (cikti / "metrikler.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(cikti / "test_tahmin.jsonl", "w", encoding="utf-8") as f:
        for r, p, o in zip(te, tahmin, olasilik):
            f.write(json.dumps({"id": r["id"], "tahmin": p,
                                "olasilik": dict(zip(model.siniflar, map(float, o)))}, ensure_ascii=False) + "\n")
    model_kaydet(model, Path(f"models/tfidf_{a.alan}/model.joblib"))
    print(f"seçilen C={C}; eğitim {sure:.1f} sn; test makro F1 (zayıf etiket) = {sonuc['test_zayif']['makro_f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
