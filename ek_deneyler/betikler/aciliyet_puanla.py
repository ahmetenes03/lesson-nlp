"""Aciliyet skorlarını YZ test etiketinde ve insan altın setinde puanlar (ortalama kesinlik + bootstrap GA).

    python aciliyet_puanla.py --paket ~/nlp-ek/paket/dosyalar --berturk ~/nlp-ek/sonuc/aciliyet_berturk \
        --cikti ~/nlp-ek/sonuc/aciliyet_karsilastirma.json

- TF-IDF ve kural skorları paketteki `tahminler/aciliyet_test_tahmin.jsonl` dosyasından gelir.
- BERTurk: seed başına AP (ortalama ± ss) ve seed skorlarının ortalaması (topluluk) ayrı verilir.
- Altın sette BERTurk'ün seed başına dev'de seçilmiş eşiğiyle duyarlılık/kesinlik raporlanır;
  hata_ornekleri'ndeki kaçırılan 27 ACIL'in kaçının yakalandığı sayılır. Çıktıda metin yok.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def jl(p):
    return {r["id"]: r for r in map(json.loads, Path(p).read_text(encoding="utf-8").splitlines()) if r}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paket", type=Path, required=True)
    ap.add_argument("--berturk", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()

    tf = jl(a.paket / "tahminler/aciliyet_test_tahmin.jsonl")
    bt = jl(a.berturk / "test_tahmin.jsonl")
    bm = json.loads((a.berturk / "metrikler.json").read_text(encoding="utf-8"))
    seedler = [k["seed"] for k in bm["seedler"]]
    esik = {k["seed"]: k["esik"] for k in bm["seedler"]}

    def skorlar(ids):
        s = {"kural": np.array([tf[i]["skor_kural"] for i in ids]),
             "tfidf_lr": np.array([tf[i]["skor_metin"] for i in ids])}
        seed_s = {sd: np.array([bt[i][f"skor_s{sd}"] for i in ids]) for sd in seedler}
        s["berturk_topluluk"] = np.mean(list(seed_s.values()), axis=0)
        return s, seed_s

    rng = np.random.default_rng(42)
    sonuc = {}
    # 1) YZ test etiketi
    ids = [i for i in tf if i in bt]
    y = np.array([tf[i]["gercek"] == "ACIL" for i in ids], dtype=int)
    s, ss = skorlar(ids)
    sonuc["yz_test"] = {"n": len(ids), "acil": int(y.sum()),
                        **{k: float(average_precision_score(y, v)) for k, v in s.items()},
                        "berturk_seed_ap": [float(average_precision_score(y, v)) for v in ss.values()]}
    # 2) İnsan altın seti
    T = pd.read_excel(a.paket / "veri/altin_200.xlsx", sheet_name="Altin")
    idler = json.loads((a.paket / "tahminler/anahtar.json").read_text())["idler"]
    T["id"] = [idler[s_ - 1] for s_ in T["Sıra"]]
    T = T[T.Aciliyet_altin.isin(["ACIL", "NORMAL"])]
    ids = list(T.id)
    y = (T.Aciliyet_altin == "ACIL").astype(int).values
    s, ss = skorlar(ids)
    alt = {"n": len(ids), "acil": int(y.sum()), "rastgele_taban": float(y.mean()), "modeller": {}}
    orn = rng.integers(0, len(ids), size=(a.n, len(ids)))
    orn = [o for o in orn if 0 < y[o].sum() < len(o)]
    boot = {k: np.array([average_precision_score(y[o], v[o]) for o in orn]) for k, v in s.items()}
    boot["berturk_seed_ort"] = np.array([np.mean([average_precision_score(y[o], v[o]) for v in ss.values()])
                                         for o in orn])
    nokta = {k: float(average_precision_score(y, v)) for k, v in s.items()}
    nokta["berturk_seed_ort"] = float(np.mean([average_precision_score(y, v) for v in ss.values()]))
    for k in nokta:
        fark = boot[k] - boot["tfidf_lr"]
        alt["modeller"][k] = {"ap": nokta[k], "ga95": [float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))],
                              "tfidf_fark": nokta[k] - nokta["tfidf_lr"],
                              "tfidf_fark_ga95": [float(np.percentile(fark, 2.5)), float(np.percentile(fark, 97.5))],
                              "P_fark_pozitif": float((fark > 0).mean())}
    alt["berturk_seed_ap"] = [float(average_precision_score(y, v)) for v in ss.values()]
    # Dev'de seçilen eşikle duyarlılık / kesinlik (seed başına)
    esikli = []
    for sd, v in ss.items():
        t = v >= esik[sd]
        tp, fp, fn = int((t & (y == 1)).sum()), int((t & (y == 0)).sum()), int((~t & (y == 1)).sum())
        esikli.append({"seed": sd, "TP": tp, "FP": fp, "FN": fn, "kesinlik": tp / max(1, tp + fp),
                       "duyarlilik": tp / max(1, tp + fn)})
    alt["berturk_esikli"] = esikli
    # TF-IDF'in kaçırdığı 27 ACIL'den kaçı yakalanıyor?
    H = pd.read_excel(a.paket / "degerlendirme/hata_ornekleri.xlsx", sheet_name="Aciliyet hataları")
    kacan = set(idler[s_ - 1] for s_ in H["Sıra"])
    alt["tfidf_kacirilan_27_yakalanan"] = [int(sum(v[ids.index(i)] >= esik[sd] for i in kacan)) for sd, v in ss.items()]
    sonuc["insan_altin"] = alt

    a.cikti.parent.mkdir(parents=True, exist_ok=True)
    a.cikti.write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    yz = sonuc["yz_test"]
    print(f"YZ test (n={yz['n']}, ACIL {yz['acil']}): AP kural {yz['kural']:.3f} | TF-IDF {yz['tfidf_lr']:.3f} | "
          f"BERTurk seed {np.mean(yz['berturk_seed_ap']):.3f} ± {np.std(yz['berturk_seed_ap'], ddof=1):.3f} | "
          f"BERTurk topluluk {yz['berturk_topluluk']:.3f}")
    print(f"\nİnsan altın (n={alt['n']}, ACIL {alt['acil']}, taban {alt['rastgele_taban']:.2f})")
    print("| Skor | AP | %95 GA | TF-IDF'e göre fark [%95 GA] | P(fark>0) |\n|---|---|---|---|---|")
    for k, m in alt["modeller"].items():
        print(f"| {k} | {m['ap']:.3f} | {m['ga95'][0]:.2f}–{m['ga95'][1]:.2f} | {m['tfidf_fark']:+.3f} "
              f"[{m['tfidf_fark_ga95'][0]:+.3f}, {m['tfidf_fark_ga95'][1]:+.3f}] | {m['P_fark_pozitif']:.2f} |")
    print("BERTurk seed AP:", [round(x, 3) for x in alt["berturk_seed_ap"]])
    print("Eşikli (seed):", [(e["seed"], round(e["kesinlik"], 2), round(e["duyarlilik"], 2)) for e in esikli])
    print("TF-IDF'in kaçırdığı 27 ACIL'den yakalanan (seed başına):", alt["tfidf_kacirilan_27_yakalanan"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
