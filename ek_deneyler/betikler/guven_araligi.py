"""Konu modellerini iki referansta bootstrap güven aralığıyla puanlar: insan altın seti ve YZ test etiketi.

    python guven_araligi.py --repo ~/lesson-nlp --paket ~/nlp-ek/paket/dosyalar --cikti sonuc/guven.json \
        tfidf=PATH ana='GLOB' gce='GLOB' ...

- Her model `ad=yol` olarak verilir; yol bir glob olabilir (çok seed'li plan). Çok seed'li planda her
  bootstrap örneğinde seed'lerin ortalaması alınır; aralık bu ortalamanın örneklem aralığıdır (seed'ler arası
  oynama ayrıca "±" ile verilir).
- Ölçüt: makro F1 (10 sınıf, musteri_hizmetleri hariç; `--sinif11` ile 11 sınıf, iki referansta da) ve doğruluk. Aynı yeniden örnekler bütün modellerde
  kullanılır (eşleşik bootstrap); her modelin ilk modele (taban) göre farkı ve farkın > 0 olma oranı raporlanır.
- Çıktıda şikayet metni yok.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

S10 = ["abonelik_taahhut", "fatura_ucretlendirme", "hesap_uygulama", "iade_iptal", "kampanya_indirim",
       "kargo_teslimat", "odeme_bankacilik", "teknik_ariza_hizmet", "ulasim_seyahat", "urun_ariza_kalite"]
K = len(S10)
IDX = {s: i for i, s in enumerate(S10)}


def jl(p):
    return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()]


def makro_f1(y: np.ndarray, t: np.ndarray) -> float:
    """y: 0..K-1, t: -1..K-1 (-1 = 10 sınıf dışında bir tahmin). sklearn f1_score(labels=S10, average='macro')."""
    tp = np.bincount(y[t == y], minlength=K)
    gercek = np.bincount(y, minlength=K)
    tahmin = np.bincount(t[t >= 0], minlength=K)
    payda = gercek + tahmin
    f1 = np.divide(2 * tp, payda, out=np.zeros(K), where=payda > 0)
    return float(f1.mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--paket", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--sinif11", action="store_true", help="musteri_hizmetleri dahil 11 sınıf")
    ap.add_argument("modeller", nargs="+")
    a = ap.parse_args()
    global K, IDX
    siniflar = S10 + (["musteri_hizmetleri"] if a.sinif11 else [])
    K, IDX = len(siniflar), {s: i for i, s in enumerate(siniflar)}

    modeller = {}
    for m in a.modeller:
        ad, yol = m.split("=", 1)
        dosyalar = sorted(glob.glob(str(Path(yol).expanduser())))
        if not dosyalar:
            print(f"uyarı: {ad} için dosya yok ({yol}), atlandı")
            continue
        modeller[ad] = [{r["id"]: r["tahmin"] for r in jl(d)} for d in dosyalar]

    # Referans 1: insan altın seti
    T = pd.read_excel(a.paket / "veri/altin_200.xlsx", sheet_name="Altin")
    idler = json.loads((a.paket / "tahminler/anahtar.json").read_text())["idler"]
    T["id"] = [idler[s - 1] for s in T["Sıra"]]
    if not a.sinif11:
        T = T[T.Kategori_altin != "musteri_hizmetleri"]
    # Referans 2: YZ test etiketi
    veri = {v["id"]: v for v in jl(a.repo / "data/processed/veri.jsonl")}
    yz = [(r["id"], r["konu"]) for r in jl(a.repo / "data/etiket/nihai.jsonl")
          if r["bolum"] == "test" and (a.sinif11 or r["konu"] != "musteri_hizmetleri") and not veri[r["id"]]["bozuk"]]
    referanslar = {"insan_altin": list(zip(T.id, T.Kategori_altin)), "yz_test": yz}

    rng = np.random.default_rng(42)
    sonuc = {"modeller": {ad: len(s) for ad, s in modeller.items()}, "n_bootstrap": a.n}
    for rad, kayit in referanslar.items():
        ids = [i for i, _ in kayit if all(i in s for ss in modeller.values() for s in ss)]
        y = np.array([IDX[g] for i, g in kayit if i in set(ids)])
        tahmin = {ad: np.array([[IDX.get(s[i], -1) for i in ids] for s in ss]) for ad, ss in modeller.items()}
        orneklem = rng.integers(0, len(ids), size=(a.n, len(ids)))
        boot = {ad: np.empty(a.n) for ad in modeller}
        for b, o in enumerate(orneklem):
            for ad, t in tahmin.items():
                boot[ad][b] = np.mean([makro_f1(y[o], ts[o]) for ts in t])
        taban = next(iter(modeller))
        r = {"n": len(ids), "eksik": len(kayit) - len(ids), "modeller": {}}
        for ad, t in tahmin.items():
            nokta = [makro_f1(y, ts) for ts in t]
            fark = boot[ad] - boot[taban]
            r["modeller"][ad] = {
                "makro_f1": float(np.mean(nokta)), "seed_ss": float(np.std(nokta, ddof=1)) if len(nokta) > 1 else 0.0,
                "dogruluk": float(np.mean([(ts == y).mean() for ts in t])),
                "ga95": [float(np.percentile(boot[ad], 2.5)), float(np.percentile(boot[ad], 97.5))],
                f"fark_{taban}": float(np.mean(nokta) - np.mean([makro_f1(y, ts) for ts in tahmin[taban]])),
                f"fark_{taban}_ga95": [float(np.percentile(fark, 2.5)), float(np.percentile(fark, 97.5))],
                f"fark_{taban}_pozitif_oran": float((fark > 0).mean()),
            }
        sonuc[rad] = r

    a.cikti.parent.mkdir(parents=True, exist_ok=True)
    a.cikti.write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    taban = next(iter(modeller))
    for rad in referanslar:
        r = sonuc[rad]
        print(f"\n## {rad} (n={r['n']}, eksik {r['eksik']})")
        print(f"| Model | Seed | Makro F1 | %95 GA | {taban}'e göre fark [%95 GA] | P(fark>0) |\n|---|---|---|---|---|---|")
        for ad, m in r["modeller"].items():
            print(f"| {ad} | {sonuc['modeller'][ad]} | {m['makro_f1']:.3f}"
                  + (f" ± {m['seed_ss']:.3f}" if sonuc['modeller'][ad] > 1 else "")
                  + f" | {m['ga95'][0]:.3f}–{m['ga95'][1]:.3f} | {m[f'fark_{taban}']:+.3f} "
                  f"[{m[f'fark_{taban}_ga95'][0]:+.3f}, {m[f'fark_{taban}_ga95'][1]:+.3f}] | "
                  f"{m[f'fark_{taban}_pozitif_oran']:.2f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
