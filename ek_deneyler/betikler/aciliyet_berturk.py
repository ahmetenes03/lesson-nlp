"""Aciliyet (ACIL/NORMAL) için BERTurk ince ayarı; repodaki TF-IDF aciliyet modeliyle aynı protokol.

    cd ~/lesson-nlp && python ~/nlp-ek/betikler/aciliyet_berturk.py --cikti ~/nlp-ek/sonuc/aciliyet_berturk

- Eğitim verisi: dev'deki YZ aciliyet etiketleri (BELIRSIZ ve bozuk hariç, n≈934). Train'de aciliyet etiketi yok.
- Her seed için dev içinde 5 katlı çapraz doğrulama (StratifiedKFold, random_state=42; TF-IDF ile aynı katlar):
  katlar dışı skorlardan ortalama kesinliği (AP) en yüksek epoch ve F1'i en yüksek eşik seçilir.
- Sonra dev'in tamamıyla aynı programla eğitilir, test yalnızca seçilen epoch'ta bir kez tahmin edilir.
- Çıktı: test_tahmin.jsonl (id, YZ etiketi, seed başına skor), metrikler.json. Metin içermez.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

MODEL = "dbmdz/bert-base-turkish-cased"


def jl(p):
    return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()]


def tohum(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def en_iyi_esik(y, skor) -> float:
    p, r, t = precision_recall_curve(y, skor)
    f1 = 2 * p * r / np.clip(p + r, 1e-9, None)
    return float(t[int(np.argmax(f1[:-1]))]) if len(t) else 0.5


@torch.no_grad()
def olasilik(model, ids, maske, cihaz, batch=64) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(ids), batch):
        with torch.autocast(cihaz.type, dtype=torch.bfloat16, enabled=cihaz.type == "cuda"):
            lg = model(input_ids=ids[i:i + batch].to(cihaz), attention_mask=maske[i:i + batch].to(cihaz)).logits
        out.append(torch.softmax(lg.float(), -1)[:, 1].cpu())
    return torch.cat(out).numpy()


def kos(a, cihaz, seed, X, M, y, tr, ev_X, ev_M, tahmin_epochlari) -> dict[int, np.ndarray]:
    """tr indeksleriyle eğit; tahmin_epochlari'ndaki her epoch sonunda ev kümesinin ACIL olasılığını döndür."""
    tohum(seed)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2).to(cihaz)
    yuk = DataLoader(TensorDataset(X[tr], M[tr], torch.tensor(y[tr])), batch_size=a.batch, shuffle=True,
                     generator=torch.Generator().manual_seed(seed))
    adim = len(yuk) * a.epoch
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    plan = get_linear_schedule_with_warmup(opt, int(0.1 * adim), adim)
    sonuc = {}
    for ep in range(1, max(tahmin_epochlari) + 1):
        model.train()
        for x, m, yy in yuk:
            with torch.autocast(cihaz.type, dtype=torch.bfloat16, enabled=cihaz.type == "cuda"):
                lg = model(input_ids=x.to(cihaz), attention_mask=m.to(cihaz)).logits
            kayip = torch.nn.functional.cross_entropy(lg.float(), yy.to(cihaz))
            kayip.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            plan.step()
            opt.zero_grad()
        if ep in tahmin_epochlari:
            sonuc[ep] = olasilik(model, ev_X, ev_M, cihaz)
    del model, opt
    torch.cuda.empty_cache()
    return sonuc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--seedler", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--epoch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="duman testi: dev ve testten ilk N kayıt")
    a = ap.parse_args()
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    veri = {v["id"]: v for v in jl("data/processed/veri.jsonl")}
    etk = [r for r in jl("data/etiket/nihai.jsonl") if r["aciliyet"] != "BELIRSIZ" and not veri[r["id"]]["bozuk"]]
    dev = [r for r in etk if r["bolum"] == "dev"]
    test = [r for r in etk if r["bolum"] == "test"]
    if a.limit:
        dev, test = dev[:a.limit], test[:a.limit]
    yd = np.array([r["aciliyet"] == "ACIL" for r in dev], dtype=int)
    yt = np.array([r["aciliyet"] == "ACIL" for r in test], dtype=int)
    tok = AutoTokenizer.from_pretrained(a.model)
    kod = lambda rs: tok([veri[r["id"]]["metin_markasiz"] for r in rs], truncation=True, max_length=a.max_len,  # noqa: E731
                         padding="max_length", return_tensors="pt")
    ed, et = kod(dev), kod(test)
    Xd, Md, Xt, Mt = ed["input_ids"], ed["attention_mask"], et["input_ids"], et["attention_mask"]
    print(f"dev {len(dev)} (ACIL %{100 * yd.mean():.1f}), test {len(test)}; cihaz {cihaz}", flush=True)

    kat = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(yd)), yd))
    tum_epoch = set(range(1, a.epoch + 1))
    kayit, skorlar = [], {}
    for seed in a.seedler:
        t0 = time.time()
        oof = {e: np.zeros(len(dev)) for e in tum_epoch}
        for tr, va in kat:
            p = kos(a, cihaz, seed, Xd, Md, yd, tr, Xd[va], Md[va], tum_epoch)
            for e in tum_epoch:
                oof[e][va] = p[e]
        cv_ap = {e: float(average_precision_score(yd, oof[e])) for e in sorted(tum_epoch)}
        e_sec = max(cv_ap, key=cv_ap.get)
        esik = en_iyi_esik(yd, oof[e_sec])
        skor = kos(a, cihaz, seed, Xd, Md, yd, np.arange(len(dev)), Xt, Mt, {e_sec})[e_sec]
        skorlar[seed] = skor
        tah = skor >= esik
        tp, fp, fn = int((tah & (yt == 1)).sum()), int((tah & (yt == 0)).sum()), int((~tah & (yt == 1)).sum())
        k = {"seed": seed, "cv_ap": cv_ap, "secilen_epoch": e_sec, "esik": esik,
             "test_yz_ap": float(average_precision_score(yt, skor)), "TP": tp, "FP": fp, "FN": fn,
             "kesinlik": tp / max(1, tp + fp), "duyarlilik": tp / max(1, tp + fn), "dakika": round((time.time() - t0) / 60, 1)}
        kayit.append(k)
        print(json.dumps(k, ensure_ascii=False), flush=True)

    a.cikti.mkdir(parents=True, exist_ok=True)
    with open(a.cikti / "test_tahmin.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(test):
            f.write(json.dumps({"id": r["id"], "gercek": r["aciliyet"],
                                **{f"skor_s{s}": float(skorlar[s][i]) for s in a.seedler}}) + "\n")
    (a.cikti / "metrikler.json").write_text(json.dumps(
        {"model": a.model, "epoch": a.epoch, "lr": a.lr, "batch": a.batch, "max_len": a.max_len,
         "n_dev": len(dev), "n_test": len(test), "seedler": kayit,
         "test_yz_ap_ort": float(np.mean([k["test_yz_ap"] for k in kayit])),
         "test_yz_ap_ss": float(np.std([k["test_yz_ap"] for k in kayit], ddof=1)) if len(kayit) > 1 else 0.0},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print("bitti", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
