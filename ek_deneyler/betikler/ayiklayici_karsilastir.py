"""Ayıklayıcıları (TF-IDF, BERTurk, LLM) karşılaştırır: ne kadar çıkardı, dev'de ne kadar isabetli, TF-IDF'le ne kadar
örtüşüyor, ve o veriyle eğitilen BERTurk TF-IDF'in hatalarını kopyalıyor mu.

    python ayiklayici_karsilastir.py --repo ~/lesson-nlp --ek ~/nlp-ek --cikti ~/nlp-ek/sonuc/ayiklayici.json

- Klasörler: <ek>/temiz_* (TF-IDF), temizB_* (BERTurk), temizL_* (LLM); kurallar cl, py0.3, py0.5, esit.
  "esit" (eşit doz), TF-IDF p<0,3 ile aynı sayıda kayıt çıkarır; örtüşmesi o varyantla ölçülür.
- Kopyalama sınaması (YZ test, 10 sınıf): TF-IDF (temel) yanlışken BERTurk'ün aynı yanlışı yapma oranı; TF-IDF
  doğruyken ve yanlışken BERTurk'ün doğruluğu. BERTurk 5 seed ortalaması. Çıktıda metin yok.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

AYIKLAYICI = {"TF-IDF": "temiz", "BERTurk": "temizB", "LLM": "temizL"}
KURAL = ["cl", "py0.3", "py0.5", "esit"]
B = "berturk_metin_markasiz_L512_yz_ce_s?/test_tahmin.jsonl"


def jl(p):
    return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--ek", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    a = ap.parse_args()

    veri = {v["id"]: v for v in jl(a.repo / "data/processed/veri.jsonl")}
    orj = {i for i, v in veri.items() if v["bolum"] == "train" and v["etiket_zayif"] and not v["bozuk"]}
    yz = {r["id"]: r["konu"] for r in jl(a.repo / "data/etiket/nihai.jsonl")
          if r["bolum"] == "test" and r["konu"] != "musteri_hizmetleri" and not veri[r["id"]]["bozuk"]}
    tf = {r["id"]: r["tahmin"] for r in jl(a.ek / "sonuc/tfidf/temel/test_tahmin.jsonl")}
    ids = [i for i in yz if i in tf]
    tf_y = [i for i in ids if tf[i] != yz[i]]
    tf_d = [i for i in ids if tf[i] == yz[i]]

    def bayrak(klasor: Path) -> set:
        return {r["id"] for r in jl(klasor / "data/processed/veri.jsonl") if r["id"] in orj and r["etiket_zayif"] is None}

    def kopya(glob_yolu: str) -> dict | None:
        S = [{r["id"]: r["tahmin"] for r in jl(f)} for f in sorted(glob.glob(glob_yolu))]
        if not S:
            return None
        return {"seed": len(S),
                "tfidf_ile_ayni": float(np.mean([np.mean([s[i] == tf[i] for i in ids]) for s in S])),
                "tfidf_yanlisken_ayni_yanlis": float(np.mean([np.mean([s[i] == tf[i] for i in tf_y]) for s in S])),
                "tfidf_dogruyken_dogru": float(np.mean([np.mean([s[i] == yz[i] for i in tf_d]) for s in S])),
                "tfidf_yanlisken_dogru": float(np.mean([np.mean([s[i] == yz[i] for i in tf_y]) for s in S]))}

    sonuc = {"n_test": len(ids), "tfidf_yanlis": len(tf_y), "tfidf_dogru": len(tf_d),
             "ana": kopya(str(Path.home() / "lesson-nlp/outputs" / B)), "varyantlar": {}}
    for ad, onek in AYIKLAYICI.items():
        for k in KURAL:
            d = a.ek / f"{onek}_{k}"
            if not (d / "temizlik.json").exists():
                continue
            t = json.loads((d / "temizlik.json").read_text(encoding="utf-8"))
            r = {"ayiklayici": ad, "kural": k, "yontem": t["yontem"], "cikan": t["train"]["cikan"],
                 "oran": t["train"]["oran"], "dev_isabet": t["dev_dogrulama"]["isabet"],
                 "dev_yakalama": t["dev_dogrulama"]["yakalama"], "berturk": kopya(str(d / "outputs" / B))}
            ref = a.ek / f"temiz_{'py0.3' if k == 'esit' else k}"
            if ad != "TF-IDF" and (d / "data").exists() and (ref / "data").exists():
                x, y = bayrak(ref), bayrak(d)
                r["tfidf_ile_ortak"] = len(x & y)
                r["jaccard"] = len(x & y) / len(x | y)
            sonuc["varyantlar"][f"{onek}_{k}"] = r

    a.cikti.parent.mkdir(parents=True, exist_ok=True)
    a.cikti.write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    print("| Ayıklayıcı | Kural | Train'den çıkan | Dev isabet / yakalama | TF-IDF'le ortak (Jaccard) |")
    print("|---|---|---|---|---|")
    for r in sonuc["varyantlar"].values():
        ortak = f"{r['tfidf_ile_ortak']} ({r['jaccard']:.2f})" if "jaccard" in r else "—"
        print(f"| {r['ayiklayici']} | {r['kural']} | {r['cikan']} (%{100 * r['oran']:.1f}) | "
              f"%{100 * r['dev_isabet']:.0f} / %{100 * r['dev_yakalama']:.0f} | {ortak} |")
    print(f"\nKopyalama sınaması (YZ test n={len(ids)}; TF-IDF yanlış {len(tf_y)}, doğru {len(tf_d)}; BERTurk seed ort.)")
    print("| BERTurk eğitim verisi | TF-IDF yanlışken aynı yanlış | TF-IDF doğruyken doğru | TF-IDF yanlışken doğru |")
    print("|---|---|---|---|")
    satirlar = [("ana (ayıklanmamış)", sonuc["ana"])] + [(f"{r['ayiklayici']} {r['kural']}", r["berturk"])
                                                          for r in sonuc["varyantlar"].values()]
    for ad, k in satirlar:
        if k:
            print(f"| {ad} | %{100 * k['tfidf_yanlisken_ayni_yanlis']:.1f} | %{100 * k['tfidf_dogruyken_dogru']:.1f} | "
                  f"%{100 * k['tfidf_yanlisken_dogru']:.1f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
