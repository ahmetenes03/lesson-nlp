"""Gelişmiş yöntem: BERTurk (dbmdz/bert-base-turkish-cased) ince ayarı — konu sınıflandırma.

    python -m sikayet.model_berturk [--alan metin_markasiz] [--epoch 3] [--max-len 256] [--limit N]

- Eğitim: train bölümü, zayıf etiket (TF-IDF ile aynı veri). Bozuk kayıtlar dışarıda.
- Her epoch sonunda dev'de (zayıf etiket) makro F1; en iyi epoch'un ağırlıkları seçilir.
- Test yalnızca en sonda bir kez tahmin edilir. Çıktı biçimi TF-IDF ile aynı → `sikayet.degerlendir`.
- CPU'da çalışır (GPU yoksa). Model sürümü (HF commit) metriklere yazılır.
- Kesme: uzun metinlerde baştan (max_len-2) token alınır; kesilen metin oranı raporlanır.
- Seçilen epoch'un modeli ve tokenizer'ı models/berturk_<alan>/ altına kaydedilir (git'e girmez);
  yüklemek: `AutoModelForSequenceClassification.from_pretrained("models/berturk_metin_markasiz")`, sınıflar config.id2label'da.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .degerlendir import jsonl
from .olcum import rapor

MODEL = "dbmdz/bert-base-turkish-cased"
SEED = 42


def tohum(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def kodla(tok, metinler, max_len):
    enc = tok(metinler, truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    tam = tok(metinler, truncation=False, add_special_tokens=True)["input_ids"]
    kesilen = sum(len(t) > max_len for t in tam) / len(tam)
    return enc["input_ids"], enc["attention_mask"], kesilen


@torch.no_grad()
def tahmin_et(model, ids, maske, batch=64):
    model.eval()
    cikti = []
    for i in range(0, len(ids), batch):
        logit = model(input_ids=ids[i:i + batch], attention_mask=maske[i:i + batch]).logits
        cikti.append(torch.softmax(logit, -1))
    return torch.cat(cikti).numpy()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sikayet.model_berturk")
    ap.add_argument("--alan", default="metin_markasiz")
    ap.add_argument("--epoch", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--limit", type=int, default=0, help="duman testi: her bölümden en fazla N kayıt")
    ap.add_argument("--cikti", type=Path, default=None)
    a = ap.parse_args(argv)
    tohum()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    veri = [v for v in jsonl("data/processed/veri.jsonl") if not v["bozuk"]]
    tr = [v for v in veri if v["bolum"] == "train" and v["etiket_zayif"]]
    dv = [v for v in veri if v["bolum"] == "dev" and v["etiket_zayif"]]
    te = [v for v in veri if v["bolum"] == "test"]
    if a.limit:
        random.shuffle(tr)
        tr, dv, te = tr[:a.limit], dv[:a.limit], te[:a.limit]
    siniflar = sorted({v["etiket_zayif"] for v in tr})
    s2i = {s: i for i, s in enumerate(siniflar)}

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=len(siniflar), id2label=dict(enumerate(siniflar)), label2id=s2i)
    surum = getattr(model.config, "_commit_hash", None)
    if not surum:  # transformers 5'te config'e yazılmıyor; önbellekteki snapshot klasörünün adı commit'tir
        from huggingface_hub import try_to_load_from_cache
        yol = try_to_load_from_cache(MODEL, "config.json")
        surum = Path(yol).parent.name if isinstance(yol, str) else None

    Xtr, Mtr, kes_tr = kodla(tok, [v[a.alan] for v in tr], a.max_len)
    Xdv, Mdv, _ = kodla(tok, [v[a.alan] for v in dv], a.max_len)
    Xte, Mte, kes_te = kodla(tok, [v[a.alan] for v in te], a.max_len)
    ytr = torch.tensor([s2i[v["etiket_zayif"]] for v in tr])
    print(f"train {len(tr)} dev {len(dv)} test {len(te)}; kesilen metin oranı train {kes_tr:.1%} test {kes_te:.1%}",
          flush=True)

    yukleyici = DataLoader(TensorDataset(Xtr, Mtr, ytr), batch_size=a.batch, shuffle=True,
                           generator=torch.Generator().manual_seed(SEED))
    adim = len(yukleyici) * a.epoch
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    plan = get_linear_schedule_with_warmup(opt, int(0.1 * adim), adim)

    en_iyi, en_iyi_f1, gecmis, t0 = None, -1.0, [], time.time()
    for ep in range(1, a.epoch + 1):
        model.train()
        for b, (x, m, y) in enumerate(yukleyici, 1):
            kayip = model(input_ids=x, attention_mask=m, labels=y).loss
            kayip.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            plan.step()
            opt.zero_grad()
            if b % 20 == 0 or b == len(yukleyici):
                gecen = time.time() - t0
                kalan = gecen / ((ep - 1) * len(yukleyici) + b) * (adim - (ep - 1) * len(yukleyici) - b)
                print(f"epoch {ep} batch {b}/{len(yukleyici)} kayıp {kayip.item():.3f} "
                      f"geçen {gecen / 60:.1f} dk, kalan ~{kalan / 60:.1f} dk", flush=True)
        olas = tahmin_et(model, Xdv, Mdv)
        f1 = rapor([v["etiket_zayif"] for v in dv], [siniflar[i] for i in olas.argmax(1)])["makro_f1"]
        gecmis.append({"epoch": ep, "dev_makro_f1_zayif": f1, "dakika": round((time.time() - t0) / 60, 1)})
        print(f"epoch {ep} dev makro F1 (zayıf) = {f1:.4f}", flush=True)
        if f1 > en_iyi_f1:
            en_iyi_f1, en_iyi = f1, copy.deepcopy(model.state_dict())

    model.load_state_dict(en_iyi)
    olas = tahmin_et(model, Xte, Mte)
    tahmin = [siniflar[i] for i in olas.argmax(1)]
    te_z = [(r, p) for r, p in zip(te, tahmin) if r["etiket_zayif"]]
    sonuc = {
        "yontem": "berturk", "model": MODEL, "model_surumu": surum, "alan": a.alan, "max_len": a.max_len,
        "epoch": a.epoch, "lr": a.lr, "batch": a.batch, "seed": SEED, "cihaz": "cpu",
        "kesilen_oran": {"train": kes_tr, "test": kes_te}, "gecmis": gecmis,
        "secilen_epoch": max(gecmis, key=lambda g: g["dev_makro_f1_zayif"])["epoch"],
        "egitim_dk": round((time.time() - t0) / 60, 1), "n_train": len(tr),
        "test_zayif": rapor([r["etiket_zayif"] for r, _ in te_z], [p for _, p in te_z]),
    }
    cikti = a.cikti or Path(f"outputs/berturk_{a.alan}" + ("_duman" if a.limit else ""))
    cikti.mkdir(parents=True, exist_ok=True)
    (cikti / "metrikler.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(cikti / "test_tahmin.jsonl", "w", encoding="utf-8") as f:
        for r, p, o in zip(te, tahmin, olas):
            f.write(json.dumps({"id": r["id"], "tahmin": p, "olasilik": dict(zip(siniflar, map(float, o)))},
                               ensure_ascii=False) + "\n")
    if not a.limit:  # duman testinde kaydetme
        kayit = Path(f"models/berturk_{a.alan}")
        model.save_pretrained(kayit)
        tok.save_pretrained(kayit)
        print(f"model kaydedildi: {kayit}", flush=True)
    print(f"bitti: seçilen epoch {sonuc['secilen_epoch']}, test makro F1 (zayıf) = {sonuc['test_zayif']['makro_f1']:.4f}, "
          f"toplam {sonuc['egitim_dk']} dk", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
