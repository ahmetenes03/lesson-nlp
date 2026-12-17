"""LLM sıfır atış çıktılarını puanlar: konu (dev/test YZ, 10 ve 11 sınıf) ve aciliyet (AP, TF-IDF'e göre bootstrap).

    python llm_puanla.py --repo ~/lesson-nlp --paket ~/nlp-ek/paket/dosyalar --cikti ~/nlp-ek/sonuc/llm_puan.json \
        qwen3_8b=~/nlp-ek/sonuc/llm/qwen3_8b llama31_8b=~/nlp-ek/sonuc/llm/llama31_8b

- Konu, insan altın setinde ve TF-IDF/BERTurk'e göre farkta güven aralığı için ayrıca guven_araligi.py kullanılır
  (test_tahmin.jsonl = 10 sınıf, test_tahmin11.jsonl = 11 sınıf). Burada: dev ve test YZ makro F1, müşteri hizmetleri.
- Aciliyet: TF-IDF skoru paketteki `tahminler/aciliyet_test_tahmin.jsonl`'dan. Altın sette eşleşik bootstrap.
  LLM'in kendi kararı (skor ≥ 0,5) ile kesinlik/duyarlılık ve TF-IDF'in kaçırdığı 27 ACIL'den yakalanan sayısı.
- Çıktıda metin yok.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

S11 = ["kargo_teslimat", "iade_iptal", "fatura_ucretlendirme", "abonelik_taahhut", "teknik_ariza_hizmet",
       "urun_ariza_kalite", "kampanya_indirim", "hesap_uygulama", "odeme_bankacilik", "ulasim_seyahat",
       "musteri_hizmetleri"]
S10 = S11[:-1]


def jl(p):
    return {r["id"]: r for r in map(json.loads, Path(p).expanduser().read_text(encoding="utf-8").splitlines()) if r}


def konu(tahmin: dict, yz: dict) -> dict:
    ids = [i for i in tahmin if i in yz]
    i10 = [i for i in ids if yz[i]["konu"] != "musteri_hizmetleri"]
    mh_gercek = [i for i in ids if yz[i]["konu"] == "musteri_hizmetleri"]
    mh_tahmin = [i for i in ids if tahmin[i]["tahmin11"] == "musteri_hizmetleri"]
    return {
        "n": len(ids),
        "yz10_makro_f1": float(f1_score([yz[i]["konu"] for i in i10], [tahmin[i]["tahmin"] for i in i10],
                                        labels=S10, average="macro", zero_division=0)),
        "yz10_makro_f1_11secenekli": float(f1_score([yz[i]["konu"] for i in i10], [tahmin[i]["tahmin11"] for i in i10],
                                                    labels=S10, average="macro", zero_division=0)),
        "yz11_makro_f1": float(f1_score([yz[i]["konu"] for i in ids], [tahmin[i]["tahmin11"] for i in ids],
                                        labels=S11, average="macro", zero_division=0)),
        "yz11_dogruluk": float(np.mean([yz[i]["konu"] == tahmin[i]["tahmin11"] for i in ids])),
        "musteri_hizmetleri": {"gercek": len(mh_gercek), "tahmin": len(mh_tahmin),
                               "dogru": sum(tahmin[i]["tahmin11"] == "musteri_hizmetleri" for i in mh_gercek)},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--paket", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("modeller", nargs="+")
    a = ap.parse_args()

    nihai = [json.loads(s) for s in (a.repo / "data/etiket/nihai.jsonl").read_text(encoding="utf-8").splitlines() if s]
    yz = {b: {r["id"]: r for r in nihai if r["bolum"] == b} for b in ("dev", "test")}
    tf = jl(a.paket / "tahminler/aciliyet_test_tahmin.jsonl")
    T = pd.read_excel(a.paket / "veri/altin_200.xlsx", sheet_name="Altin")
    idler = json.loads((a.paket / "tahminler/anahtar.json").read_text())["idler"]
    T["id"] = [idler[s - 1] for s in T["Sıra"]]
    T = T[T.Aciliyet_altin.isin(["ACIL", "NORMAL"])]
    H = pd.read_excel(a.paket / "degerlendirme/hata_ornekleri.xlsx", sheet_name="Aciliyet hataları")
    kacan = {idler[s - 1] for s in H["Sıra"]}
    rng = np.random.default_rng(42)

    sonuc = {}
    for m in a.modeller:
        ad, yol = m.split("=", 1)
        yol = Path(yol).expanduser()
        dv, te = jl(yol / "dev_tahmin.jsonl"), jl(yol / "test_tahmin.jsonl")
        r = {"konu_dev": konu(dv, yz["dev"]), "konu_test": konu(te, yz["test"])}
        # Aciliyet, dev (YZ): yalnız akıl sağlığı kontrolü
        di = [i for i in dv if i in yz["dev"]]
        r["aciliyet_dev_ap"] = float(average_precision_score([yz["dev"][i]["aciliyet"] == "ACIL" for i in di],
                                                             [dv[i]["acil_skor"] for i in di]))
        # Aciliyet, YZ test
        ti = [i for i in tf if i in te]
        y = np.array([tf[i]["gercek"] == "ACIL" for i in ti], dtype=int)
        r["aciliyet_yz_test"] = {"n": len(ti), "acil": int(y.sum()),
                                 "ap_llm": float(average_precision_score(y, [te[i]["acil_skor"] for i in ti])),
                                 "ap_tfidf": float(average_precision_score(y, [tf[i]["skor_metin"] for i in ti]))}
        # Aciliyet, insan altın seti: eşleşik bootstrap
        gi = list(T.id)
        y = (T.Aciliyet_altin == "ACIL").astype(int).values
        s_llm = np.array([te[i]["acil_skor"] for i in gi])
        s_tf = np.array([tf[i]["skor_metin"] for i in gi])
        orn = [o for o in rng.integers(0, len(gi), size=(a.n, len(gi))) if 0 < y[o].sum() < len(o)]
        b_llm = np.array([average_precision_score(y[o], s_llm[o]) for o in orn])
        b_tf = np.array([average_precision_score(y[o], s_tf[o]) for o in orn])
        karar = s_llm >= 0.5
        tp, fp, fn = int((karar & (y == 1)).sum()), int((karar & (y == 0)).sum()), int((~karar & (y == 1)).sum())
        r["aciliyet_altin"] = {
            "n": len(gi), "acil": int(y.sum()),
            "ap_llm": float(average_precision_score(y, s_llm)), "ap_tfidf": float(average_precision_score(y, s_tf)),
            "ap_llm_ga95": [float(np.percentile(b_llm, 2.5)), float(np.percentile(b_llm, 97.5))],
            "fark_ga95": [float(np.percentile(b_llm - b_tf, 2.5)), float(np.percentile(b_llm - b_tf, 97.5))],
            "P_fark_pozitif": float((b_llm - b_tf > 0).mean()),
            "karar_0.5": {"TP": tp, "FP": fp, "FN": fn, "kesinlik": tp / max(1, tp + fp), "duyarlilik": tp / max(1, tp + fn)},
            "tfidf_kacirilan_27_yakalanan": int(sum(te[i]["acil_skor"] >= 0.5 for i in kacan)),
        }
        sonuc[ad] = r

    a.cikti.parent.mkdir(parents=True, exist_ok=True)
    a.cikti.write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    print("| Model | dev YZ-10 | test YZ-10 | test YZ-10 (11 seçenekli) | test YZ-11 | müşteri hiz. (doğru/gerçek/tahmin) |")
    print("|---|---|---|---|---|---|")
    for ad, r in sonuc.items():
        d, t = r["konu_dev"], r["konu_test"]
        mh = t["musteri_hizmetleri"]
        print(f"| {ad} | {d['yz10_makro_f1']:.3f} | {t['yz10_makro_f1']:.3f} | {t['yz10_makro_f1_11secenekli']:.3f} | "
              f"{t['yz11_makro_f1']:.3f} | {mh['dogru']}/{mh['gercek']}/{mh['tahmin']} |")
    print("\n| Model | Aciliyet AP dev | YZ test LLM / TF-IDF | Altın LLM [%95 GA] | Altın TF-IDF | fark [%95 GA] | "
          "0,5'te kesinlik / duyarlılık | 27 kaçandan yakalanan |")
    print("|---|---|---|---|---|---|---|---|")
    for ad, r in sonuc.items():
        y, g = r["aciliyet_yz_test"], r["aciliyet_altin"]
        k = g["karar_0.5"]
        print(f"| {ad} | {r['aciliyet_dev_ap']:.3f} | {y['ap_llm']:.3f} / {y['ap_tfidf']:.3f} | {g['ap_llm']:.3f} "
              f"[{g['ap_llm_ga95'][0]:.2f}, {g['ap_llm_ga95'][1]:.2f}] | {g['ap_tfidf']:.3f} | "
              f"{g['ap_llm'] - g['ap_tfidf']:+.3f} [{g['fark_ga95'][0]:+.3f}, {g['fark_ga95'][1]:+.3f}] | "
              f"{k['kesinlik']:.2f} / {k['duyarlilik']:.2f} | {g['tfidf_kacirilan_27_yakalanan']}/27 |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
