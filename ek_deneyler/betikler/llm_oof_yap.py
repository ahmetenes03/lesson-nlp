"""LLM'in train ve dev konu olasılıklarını temizle.py --oof biçimine çevirir (LLM'i üçüncü ayıklayıcı yapmak için).

    python llm_oof_yap.py --repo ~/lesson-nlp --train T/train_tahmin.jsonl --dev D/dev_tahmin.jsonl --cikti O/oof_olasilik.jsonl

- LLM zayıf etiketle eğitilmediği için her tahmini zaten "örneklem dışı"dır; kat gerekmez.
- Olasılıklar 11 seçenekli dağılımdan (müşteri hizmetleri dahil) alınır, 10 sınıfa yeniden normalize edilmez:
  LLM bir kaydı müşteri hizmetleri sayıyorsa o kaydın zayıf etiketi de şüphelidir (eğitimde o sınıf yok).
- Havuz temizle.py ile aynı: train + dev, bozuk değil, zayıf etiketi olan kayıtlar. Çıktıda metin yok.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def jl(p):
    return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--dev", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    a = ap.parse_args()
    veri = jl(a.repo / "data/processed/veri.jsonl")
    havuz = [v for v in veri if v["bolum"] in ("train", "dev") and not v["bozuk"] and v["etiket_zayif"]]
    siniflar = sorted({v["etiket_zayif"] for v in havuz})
    llm = {r["id"]: r for p in (a.train, a.dev) for r in jl(p)}
    eksik = [v["id"] for v in havuz if v["id"] not in llm]
    assert not eksik, f"LLM tahmini olmayan {len(eksik)} kayıt var"
    a.cikti.parent.mkdir(parents=True, exist_ok=True)
    uyum = 0
    with open(a.cikti, "w", encoding="utf-8") as f:
        for v in havuz:
            o = llm[v["id"]]["olasilik"]
            uyum += llm[v["id"]]["tahmin11"] == v["etiket_zayif"]
            f.write(json.dumps({"id": v["id"], "bolum": v["bolum"], "zayif": v["etiket_zayif"],
                                "olasilik": {s: o[s] for s in siniflar}}) + "\n")
    print(f"havuz {len(havuz)} kayıt; LLM'in zayıf etiketle uyumu (11 seçenek) {uyum / len(havuz):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
