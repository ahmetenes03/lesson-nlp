"""Zayıf etiket ayıklaması için BERTurk ile katlar dışı (out-of-fold) olasılık. TF-IDF ayıklayıcısına bağımsız ikinci görüş.

    python oof_berturk.py --repo ~/lesson-nlp --cikti ~/nlp-ek/oof_berturk

- Havuz, katlar ve yakın tekrar grupları temizle.py ile birebir aynı (train + dev, zayıf etiketli, bozuk değil;
  StratifiedGroupKFold 5 kat, random_state=42). Yani iki ayıklayıcı aynı katlarla karşılaştırılır.
- Her katta BERTurk kalan 4 kat üzerinde zayıf etiketle eğitilir, dışarıdaki kat tahmin edilir. Dev'in YZ etiketi
  hiç kullanılmaz (dev kayıtları da yalnız zayıf etiketle havuzda); test kümesine dokunulmaz.
- Epoch sayısı sabit (varsayılan 2): ana BERTurk koşularında dev-YZ ile seçilen epoch'ların ortancası. Az epoch
  gürültülü etiketi ezberlemeyi de sınırlar. Ayarlar ana koşularla aynı (L512, lr 3e-5, batch 16, bf16).
- Birden çok seed verilirse olasılıkların ortalaması alınır.

Çıktı: <cikti>/oof_olasilik.jsonl (temizle.py --oof ile aynı biçim; metin yok), <cikti>/oof_meta.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--model", default="dbmdz/bert-base-turkish-cased")
    ap.add_argument("--epoch", type=int, default=2)
    ap.add_argument("--seed", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--kat", type=int, default=5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--limit", type=int, default=0, help="duman testi: havuzdan rastgele N kayıt")
    a = ap.parse_args()
    sys.path.insert(0, str(a.repo))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch
    from sklearn.model_selection import StratifiedGroupKFold
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    from sikayet.model_berturk import kodla, tahmin_et, tohum
    from temizle import gruplar, jl

    veri = jl(a.repo / "data/processed/veri.jsonl")
    havuz = [v for v in veri if v["bolum"] in ("train", "dev") and not v["bozuk"] and v["etiket_zayif"]]
    if a.limit:
        havuz = random.Random(0).sample(havuz, a.limit)
    X = [v["metin_markasiz"] for v in havuz]
    y = [v["etiket_zayif"] for v in havuz]
    siniflar = sorted(set(y))
    yi = np.array([siniflar.index(s) for s in y])
    g = gruplar(X)
    katlar = list(StratifiedGroupKFold(n_splits=a.kat, shuffle=True, random_state=42).split(X, y, g))

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.model)
    ids, maske, kesilen = kodla(tok, X, a.max_len)
    print(f"havuz {len(havuz)}; {len(siniflar)} sınıf; kesilen {kesilen:.1%}; cihaz {cihaz}; "
          f"seed {a.seed}, {a.epoch} epoch, {a.kat} kat", flush=True)

    P = np.zeros((len(havuz), len(siniflar)))
    kayit, t0 = [], time.time()
    for seed in a.seed:
        for k, (egit, dis) in enumerate(katlar, 1):
            tohum(seed)
            model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=len(siniflar)).to(cihaz)
            yuk = DataLoader(TensorDataset(ids[egit], maske[egit], torch.tensor(yi[egit])), batch_size=a.batch,
                             shuffle=True, generator=torch.Generator().manual_seed(seed))
            adim = len(yuk) * a.epoch
            opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
            plan = get_linear_schedule_with_warmup(opt, int(0.1 * adim), adim)
            model.train()
            for _ in range(a.epoch):
                for x, m, t in yuk:
                    with torch.autocast(cihaz.type, dtype=torch.bfloat16, enabled=cihaz.type == "cuda"):
                        logit = model(input_ids=x.to(cihaz), attention_mask=m.to(cihaz)).logits
                    torch.nn.functional.cross_entropy(logit.float(), t.to(cihaz)).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    plan.step()
                    opt.zero_grad()
            p = tahmin_et(model, ids[dis], maske[dis], cihaz)
            P[dis] += p / len(a.seed)
            uyum = float((p.argmax(1) == yi[dis]).mean())
            kayit.append({"seed": seed, "kat": k, "n_egit": len(egit), "n_dis": len(dis), "zayif_uyum": uyum})
            print(f"seed {seed} kat {k}: dışarıdaki {len(dis)} kayıtta zayıf etiketle uyum {uyum:.3f}, "
                  f"geçen {(time.time() - t0) / 60:.1f} dk", flush=True)
            del model, opt
            torch.cuda.empty_cache()

    a.cikti.mkdir(parents=True, exist_ok=True)
    with open(a.cikti / "oof_olasilik.jsonl", "w", encoding="utf-8") as f:
        for v, p in zip(havuz, P):
            f.write(json.dumps({"id": v["id"], "bolum": v["bolum"], "zayif": v["etiket_zayif"],
                                "olasilik": dict(zip(siniflar, np.round(p, 4).tolist()))}) + "\n")
    meta = {"model": a.model, "epoch": a.epoch, "seed": a.seed, "kat": a.kat, "max_len": a.max_len, "lr": a.lr,
            "batch": a.batch, "n_havuz": len(havuz), "limit": a.limit, "kesilen_oran": kesilen,
            "dakika": round((time.time() - t0) / 60, 1), "katlar": kayit,
            "oof_zayif_uyum": float((P.argmax(1) == yi).mean())}
    (a.cikti / "oof_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"bitti: OOF zayıf etiketle uyum {meta['oof_zayif_uyum']:.3f}, {meta['dakika']} dk", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
