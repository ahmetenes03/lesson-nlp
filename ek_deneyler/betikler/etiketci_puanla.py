"""Konu modellerini altın setin tek tek etiketçilerine göre puanlar (makro F1, 10 sınıf; seed ortalaması).

    ~/anaconda/bin/python -I betikler/etiketci_puanla.py --ek ~/nlp-ek --repo ~/lesson-nlp > sonuc/cuma_etiketci.txt

Denetimdeki K1 için: Ahmet'in etiketleri YZ önerilerine dayandığından, YZ etiketiyle eğitilen modellerin altın
setteki kazancının yalnız Emre'ye, yalnız Mert'e ve ikisinin uyuştuğu kayıtlara göre de tutup tutmadığına bakar.
Ekibin yalniz_insan_puanla.py sayılarını (TF-IDF 0,827 / 0,816 / 0,848; BERTurk 0,786 / 0,785 / 0,812) birebir
verir. Metin sütunu okunmaz; çıktıda yalnız skor var.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

S10 = ["abonelik_taahhut", "fatura_ucretlendirme", "hesap_uygulama", "iade_iptal", "kampanya_indirim",
       "kargo_teslimat", "odeme_bankacilik", "teknik_ariza_hizmet", "ulasim_seyahat", "urun_ariza_kalite"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ek", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    a = ap.parse_args()
    P = a.ek / "paket/dosyalar"
    T = pd.read_excel(P / "veri/altin_200.xlsx", sheet_name="Altin",
                      usecols=["Sıra", "Kategori_altin", "Kategori_Emre", "Kategori_Mert", "Kategori_Ahmet"])
    idler = json.loads((P / "tahminler/anahtar.json").read_text())["idler"]
    T["id"] = [idler[s - 1] for s in T["Sıra"]]
    G = "berturk_metin_markasiz_L512_yz_ce_s?/test_tahmin.jsonl"
    modeller = {
        "TF-IDF + LR (zayıf etiket)": a.ek / "sonuc/tfidf/temel/test_tahmin.jsonl",
        "BERTurk (ana)": a.repo / "outputs" / G,
        "BERTurk, TF-IDF ayıklaması (462)": a.ek / "temiz_py0.3/outputs" / G,
        "BERTurk, rastgele 462 (3 çekiliş)": a.ek / "rastgele_py0.3*/outputs" / G,
        "BERTurk, LLM ayıklaması (1377)": a.ek / "temizL_py0.3/outputs" / G,
        "BERTurk, rastgele 1377 (3 çekiliş)": a.ek / "rastgele_llm_c*/outputs" / G,
        "BERTurk, YZ eğitim etiketi": a.ek / "yz_egitim/outputs" / G,
    }
    refs = {"Altın (3 kişi)": T.Kategori_altin, "Yalnız Emre": T.Kategori_Emre, "Yalnız Mert": T.Kategori_Mert,
            "Yalnız Ahmet": T.Kategori_Ahmet,
            "Emre = Mert": T.Kategori_Emre.where(T.Kategori_Emre == T.Kategori_Mert)}
    nler = {r: int((y.notna() & (y != "musteri_hizmetleri")).sum()) for r, y in refs.items()}
    print("| Model (koşu) | " + " | ".join(f"{r} (n={n})" for r, n in nler.items()) + " |")
    print("|---|" + "---|" * len(refs))
    for ad, yol in modeller.items():
        kosular = [{json.loads(s)["id"]: json.loads(s)["tahmin"] for s in open(d, encoding="utf-8")}
                   for d in sorted(glob.glob(str(yol)))]
        if not kosular:
            continue
        hucre = []
        for y in refs.values():
            m = y.notna() & (y != "musteri_hizmetleri")
            ids, yy = T.id[m].tolist(), y[m].tolist()
            f = [f1_score(yy, [k[i] for i in ids], labels=S10, average="macro", zero_division=0) for k in kosular]
            hucre.append(f"{np.mean(f):.3f}")
        print(f"| {ad} ({len(kosular)}) | " + " | ".join(hucre) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
