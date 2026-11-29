"""Aciliyet (acil/normal): konuya dayalı kural ile metin modelinin karşılaştırması.

    python -m sikayet.aciliyet [--konu-tahmin outputs/tfidf_metin_markasiz/test_tahmin.jsonl]

- Eğitim verisi: dev bölümündeki YZ taslak etiketleri (BELIRSIZ ve bozuk hariç). Train bölümünde
  aciliyet etiketi yok; bu bilinçli bir sınır (bkz. docs/kararlar.md).
- Eşik ve C, dev içinde 5 katlı çapraz doğrulamayla seçilir; test bir kez puanlanır.
- Kural: tahmin edilen konunun dev'deki acil oranı = skor ("konuya bakıp acil deme").
- Metin modeli: TF-IDF + LR olasılığı = skor.
- Ölçüler: ortalama kesinlik (PR eğrisi altı alan), seçilen eşikte TP/FP/FN, kesinlik, duyarlılık, F1.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold

from .degerlendir import jsonl
from .model_tfidf import TfidfLR
from .olcum import ikili

SEED = 42


def en_iyi_esik(y: np.ndarray, skor: np.ndarray) -> float:
    """F1'i en yüksek yapan eşik (yalnızca dev skorlarında)."""
    p, r, t = precision_recall_curve(y, skor)
    f1 = 2 * p * r / np.clip(p + r, 1e-9, None)
    return float(t[int(np.argmax(f1[:-1]))]) if len(t) else 0.5


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sikayet.aciliyet")
    ap.add_argument("--alan", default="metin_markasiz")
    ap.add_argument("--konu-tahmin", type=Path, default=Path("outputs/tfidf_metin_markasiz/test_tahmin.jsonl"))
    ap.add_argument("--cikti", type=Path, default=Path("outputs/aciliyet"))
    a = ap.parse_args(argv)

    veri = {v["id"]: v for v in jsonl("data/processed/veri.jsonl")}
    etk = [r for r in jsonl("data/etiket/nihai.jsonl")
           if r["aciliyet"] != "BELIRSIZ" and not veri[r["id"]]["bozuk"]]
    dev = [r for r in etk if r["bolum"] == "dev"]
    test = [r for r in etk if r["bolum"] == "test"]
    yd = np.array([r["aciliyet"] == "ACIL" for r in dev], dtype=int)
    yt = np.array([r["aciliyet"] == "ACIL" for r in test], dtype=int)
    Xd = [veri[r["id"]][a.alan] for r in dev]
    Xt = [veri[r["id"]][a.alan] for r in test]

    # --- Kural: konu → dev'deki acil oranı
    oran = {}
    for k, n in Counter(r["konu"] for r in dev).items():
        oran[k] = sum(r["aciliyet"] == "ACIL" for r in dev if r["konu"] == k) / n
    konu_tahmin = {r["id"]: r["tahmin"] for r in jsonl(a.konu_tahmin)}
    kural_dev = np.array([oran[r["konu"]] for r in dev])          # dev'de gerçek konu (eşik seçimi için)
    kural_test = np.array([oran.get(konu_tahmin[r["id"]], 0.0) for r in test])  # testte TAHMİN edilen konu
    esik_kural = en_iyi_esik(yd, kural_dev)

    # --- Metin modeli: C ve eşik dev'de 5 katlı CV ile
    kat = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    secim = {}
    for C in [0.5, 1, 2, 4, 8]:
        oof = np.zeros(len(dev))
        for tr, va in kat.split(Xd, yd):
            m = TfidfLR(C).fit([Xd[i] for i in tr], yd[tr])
            oof[va] = m.predict_proba([Xd[i] for i in va])[:, 1]
        secim[C] = (average_precision_score(yd, oof), oof)
    C = max(secim, key=lambda c: secim[c][0])
    esik_metin = en_iyi_esik(yd, secim[C][1])
    model = TfidfLR(C).fit(Xd, yd)
    metin_test = model.predict_proba(Xt)[:, 1]

    def ozet(skor, esik):
        tah = ["ACIL" if s >= esik else "NORMAL" for s in skor]
        ger = ["ACIL" if y else "NORMAL" for y in yt]
        return {"ortalama_kesinlik": float(average_precision_score(yt, skor)), "esik": esik, **ikili(ger, tah)}

    sonuc = {
        "n_dev": len(dev), "n_test": len(test), "acil_orani_dev": float(yd.mean()), "acil_orani_test": float(yt.mean()),
        "konu_acil_orani_dev": dict(sorted(oran.items(), key=lambda x: -x[1])),
        "kural_konuya_gore": ozet(kural_test, esik_kural),
        "metin_tfidf_lr": {"C": C, "cv_ortalama_kesinlik": {c: float(v[0]) for c, v in secim.items()},
                           **ozet(metin_test, esik_metin)},
        "rastgele_taban_ortalama_kesinlik": float(yt.mean()),
    }
    a.cikti.mkdir(parents=True, exist_ok=True)
    (a.cikti / "metrikler.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(a.cikti / "test_tahmin.jsonl", "w", encoding="utf-8") as f:
        for r, sk, sm in zip(test, kural_test, metin_test):
            f.write(json.dumps({"id": r["id"], "gercek": r["aciliyet"], "skor_kural": float(sk),
                                "skor_metin": float(sm)}, ensure_ascii=False) + "\n")
    for ad in ("kural_konuya_gore", "metin_tfidf_lr"):
        s = sonuc[ad]
        print(f"{ad:20s} AP={s['ortalama_kesinlik']:.3f} F1={s['f1']:.3f} kes={s['kesinlik']:.3f} "
              f"duy={s['duyarlilik']:.3f} TP={s['TP']} FP={s['FP']} FN={s['FN']}")
    print(f"taban (acil oranı) AP={sonuc['rastgele_taban_ortalama_kesinlik']:.3f}; n_test={len(test)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
