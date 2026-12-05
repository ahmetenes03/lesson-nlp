"""Ölçüm yardımcıları: makro F1, sınıf raporu, karışıklık matrisi, Cohen kappa.

Tek yerde tutulur; TF-IDF, BERTurk ve etiket uyumu aynı fonksiyonlarla ölçülür.
"""
from __future__ import annotations

from collections import Counter

from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, precision_recall_fscore_support


def rapor(gercek: list[str], tahmin: list[str], siniflar: list[str] | None = None) -> dict:
    """Makro F1 + sınıf başına kesinlik/duyarlılık/F1/destek. Gerçekte olmayan sınıflar raporlanmaz."""
    siniflar = siniflar or sorted(set(gercek))
    p, r, f, d = precision_recall_fscore_support(gercek, tahmin, labels=siniflar, zero_division=0)
    return {
        "n": len(gercek),
        "dogruluk": sum(g == t for g, t in zip(gercek, tahmin)) / len(gercek) if gercek else 0.0,
        "makro_f1": float(f1_score(gercek, tahmin, labels=siniflar, average="macro", zero_division=0)),
        "sinif": {s: {"kesinlik": float(a), "duyarlilik": float(b), "f1": float(c), "destek": int(e)}
                  for s, a, b, c, e in zip(siniflar, p, r, f, d)},
    }


def karisiklik(gercek: list[str], tahmin: list[str], siniflar: list[str]) -> list[list[int]]:
    return confusion_matrix(gercek, tahmin, labels=siniflar).tolist()


def uyum(a: list[str], b: list[str]) -> dict:
    """İki etiketleyici arasında ham uyum ve Cohen kappa."""
    return {
        "n": len(a),
        "ham_uyum": sum(x == y for x, y in zip(a, b)) / len(a) if a else 0.0,
        "kappa": float(cohen_kappa_score(a, b)) if a else 0.0,
        "dagilim_a": dict(Counter(a)),
        "dagilim_b": dict(Counter(b)),
    }


def ikili(gercek: list[str], tahmin: list[str], pozitif: str = "ACIL") -> dict:
    """İkili (acil) değerlendirme: TP/FP/FN/TN, kesinlik, duyarlılık, F1."""
    tp = sum(g == pozitif and t == pozitif for g, t in zip(gercek, tahmin))
    fp = sum(g != pozitif and t == pozitif for g, t in zip(gercek, tahmin))
    fn = sum(g == pozitif and t != pozitif for g, t in zip(gercek, tahmin))
    tn = len(gercek) - tp - fp - fn
    kes = tp / (tp + fp) if tp + fp else 0.0
    duy = tp / (tp + fn) if tp + fn else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "kesinlik": kes, "duyarlilik": duy,
            "f1": 2 * kes * duy / (kes + duy) if kes + duy else 0.0}


def fleiss(etiketler: list[list[str]]) -> dict:
    """Fleiss kappa. `etiketler[i]` = i. öğeye verilen etiketler (her öğede aynı sayıda etiketleyici, en az 2)."""
    if not etiketler:
        return {"n": 0, "etiketleyici": 0, "kappa": 0.0, "ortalama_uyum": 0.0}
    m = len(etiketler[0])
    if m < 2 or any(len(e) != m for e in etiketler):
        raise ValueError("her öğede aynı sayıda (en az 2) etiket olmalı")
    N = len(etiketler)
    sayimlar = [Counter(e) for e in etiketler]
    P_i = [(sum(c * c for c in s.values()) - m) / (m * (m - 1)) for s in sayimlar]
    P_bar = sum(P_i) / N
    toplam = Counter()
    for s in sayimlar:
        toplam.update(s)
    P_e = sum((c / (N * m)) ** 2 for c in toplam.values())
    kappa = 1.0 if P_e == 1 else (P_bar - P_e) / (1 - P_e)
    return {"n": N, "etiketleyici": m, "kappa": float(kappa), "ortalama_uyum": float(P_bar),
            "dagilim": {k: v / (N * m) for k, v in sorted(toplam.items())}}
