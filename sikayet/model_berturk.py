"""Gelişmiş yöntem: transformer ince ayarı (varsayılan BERTurk, dbmdz/bert-base-turkish-cased) — konu sınıflandırma.

    python -m sikayet.model_berturk [--model HF_ADI] [--alan metin_markasiz] [--epoch 3] [--max-len 256]
                                    [--seed 42] [--secim zayif|yz] [--kayip ce|gce] [--limit N]

- Eğitim: train bölümü, zayıf etiket (TF-IDF ile aynı veri). Bozuk kayıtlar dışarıda.
- Her epoch sonunda dev'de makro F1; en iyi epoch'un ağırlıkları seçilir. `--secim zayif` (varsayılan, ilk deney)
  dev'in zayıf etiketine, `--secim yz` dev'in YZ etiketine göre seçer (musteri_hizmetleri hariç 10 sınıf;
  model o sınıfı görmediği için). Test hiçbir seçimde kullanılmaz; en sonda bir kez tahmin edilir.
- Çıktı biçimi TF-IDF ile aynı → `sikayet.degerlendir`. Model sürümü (HF commit) metriklere yazılır.
- Cihaz: CUDA varsa GPU (bf16 autocast), yoksa CPU. `--cihaz cpu` ile zorlanabilir.
- `--kayip gce`: gürültüye dayanıklı Generalized Cross Entropy (Zhang ve Sabuncu, 2018), q=`--gce-q`.
- Kesme: uzun metinlerde baştan (max_len-2) token alınır; kesilen metin oranı raporlanır.
- Seçilen epoch'un modeli ve tokenizer'ı models/<ad>/ altına kaydedilir (git'e girmez);
  yüklemek: `AutoModelForSequenceClassification.from_pretrained("models/<ad>")`, sınıflar config.id2label'da.
- <ad> varsayılan olarak ayarlardan türetilir (`kosu_adi`); ilk deneyin ayarlarıyla `berturk_<alan>` olur.
"""
from __future__ import annotations

import argparse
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
KISA = {"dbmdz/bert-base-turkish-cased": "berturk", "dbmdz/bert-base-turkish-128k-cased": "berturk128k",
        "FacebookAI/xlm-roberta-large": "xlmrl", "microsoft/mdeberta-v3-base": "mdeberta"}


def tohum(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def kosu_adi(model: str, alan: str, max_len: int = 256, seed: int = SEED, secim: str = "zayif",
             kayip: str = "ce") -> str:
    """Çıktı/model klasör adı. İlk deneyin ayarları eski adı (`berturk_<alan>`) korur."""
    kisa = KISA.get(model, model.split("/")[-1].lower())
    ad = f"{kisa}_{alan}"
    if (max_len, seed, secim, kayip) != (256, SEED, "zayif", "ce"):
        ad += f"_L{max_len}_{secim}_{kayip}_s{seed}"
    return ad


def secim_etiketleri(dev: list[dict], yz: dict[str, str], secim: str) -> list[tuple[int, str]]:
    """Epoch seçiminde kullanılacak dev kayıtları: (dev içindeki sıra, referans etiket).

    zayif: zayıf etiketi olan kayıtlar. yz: YZ etiketi olan ve musteri_hizmetleri olmayan kayıtlar.
    """
    if secim == "zayif":
        return [(i, v["etiket_zayif"]) for i, v in enumerate(dev) if v["etiket_zayif"]]
    if secim == "yz":
        return [(i, yz[v["id"]]) for i, v in enumerate(dev)
                if v["id"] in yz and yz[v["id"]] != "musteri_hizmetleri"]
    raise ValueError(f"bilinmeyen seçim: {secim}")


def gce_kaybi(logit: torch.Tensor, y: torch.Tensor, q: float = 0.7) -> torch.Tensor:
    """Generalized Cross Entropy: (1 - p_y^q) / q. q→0 çapraz entropiye, q=1 MAE'ye yaklaşır."""
    p = torch.softmax(logit.float(), -1).gather(1, y[:, None]).squeeze(1).clamp_min(1e-7)
    return ((1 - p ** q) / q).mean()


def kodla(tok, metinler, max_len):
    enc = tok(metinler, truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    tam = tok(metinler, truncation=False, add_special_tokens=True)["input_ids"]
    kesilen = sum(len(t) > max_len for t in tam) / len(tam)
    return enc["input_ids"], enc["attention_mask"], kesilen


@torch.no_grad()
def tahmin_et(model, ids, maske, cihaz, batch=64):
    model.eval()
    cikti = []
    for i in range(0, len(ids), batch):
        with torch.autocast(cihaz.type, dtype=torch.bfloat16, enabled=cihaz.type == "cuda"):
            logit = model(input_ids=ids[i:i + batch].to(cihaz), attention_mask=maske[i:i + batch].to(cihaz)).logits
        cikti.append(torch.softmax(logit.float(), -1).cpu())
    return torch.cat(cikti).numpy()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sikayet.model_berturk")
    ap.add_argument("--model", default=MODEL, help="Hugging Face model adı")
    ap.add_argument("--alan", default="metin_markasiz")
    ap.add_argument("--epoch", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--birikim", type=int, default=1, help="gradient accumulation adımı (etkin batch = batch × birikim)")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--secim", choices=["zayif", "yz"], default="zayif", help="epoch seçimi için dev referansı")
    ap.add_argument("--kayip", choices=["ce", "gce"], default="ce")
    ap.add_argument("--gce-q", type=float, default=0.7)
    ap.add_argument("--cihaz", default=None, help="cuda / cpu (varsayılan: varsa cuda)")
    ap.add_argument("--limit", type=int, default=0, help="duman testi: her bölümden en fazla N kayıt")
    ap.add_argument("--ad", default=None, help="çıktı ve model klasör adı (varsayılan: ayarlardan türetilir)")
    ap.add_argument("--cikti", type=Path, default=None)
    ap.add_argument("--agirlik-yok", action="store_true", help="model ağırlıklarını models/ altına yazma (disk tasarrufu)")
    a = ap.parse_args(argv)
    tohum(a.seed)
    cihaz = torch.device(a.cihaz or ("cuda" if torch.cuda.is_available() else "cpu"))
    ad = a.ad or kosu_adi(a.model, a.alan, a.max_len, a.seed, a.secim, a.kayip)

    veri = [v for v in jsonl("data/processed/veri.jsonl") if not v["bozuk"]]
    tr = [v for v in veri if v["bolum"] == "train" and v["etiket_zayif"]]
    dv = [v for v in veri if v["bolum"] == "dev"]
    te = [v for v in veri if v["bolum"] == "test"]
    if a.limit:
        random.shuffle(tr)
        tr, dv, te = tr[:a.limit], dv[:a.limit], te[:a.limit]
    yz_dev = {r["id"]: r["konu"] for r in jsonl("data/etiket/nihai.jsonl") if r["bolum"] == "dev"} \
        if a.secim == "yz" else {}
    sec = secim_etiketleri(dv, yz_dev, a.secim)
    siniflar = sorted({v["etiket_zayif"] for v in tr})
    s2i = {s: i for i, s in enumerate(siniflar)}

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=len(siniflar), id2label=dict(enumerate(siniflar)), label2id=s2i).to(cihaz)
    surum = getattr(model.config, "_commit_hash", None)
    if not surum:  # transformers 5'te config'e yazılmıyor; önbellekteki snapshot klasörünün adı commit'tir
        from huggingface_hub import try_to_load_from_cache
        yol = try_to_load_from_cache(a.model, "config.json")
        surum = Path(yol).parent.name if isinstance(yol, str) else None

    Xtr, Mtr, kes_tr = kodla(tok, [v[a.alan] for v in tr], a.max_len)
    Xdv, Mdv, _ = kodla(tok, [v[a.alan] for v in dv], a.max_len)
    Xte, Mte, kes_te = kodla(tok, [v[a.alan] for v in te], a.max_len)
    ytr = torch.tensor([s2i[v["etiket_zayif"]] for v in tr])
    print(f"[{ad}] cihaz {cihaz}; train {len(tr)} dev {len(dv)} (seçim {a.secim}: {len(sec)}) test {len(te)}; "
          f"kesilen metin oranı train {kes_tr:.1%} test {kes_te:.1%}", flush=True)

    yukleyici = DataLoader(TensorDataset(Xtr, Mtr, ytr), batch_size=a.batch, shuffle=True,
                           generator=torch.Generator().manual_seed(a.seed))
    adim = -(-len(yukleyici) // a.birikim) * a.epoch
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    plan = get_linear_schedule_with_warmup(opt, int(0.1 * adim), adim)

    en_iyi, en_iyi_f1, gecmis, t0 = None, -1.0, [], time.time()
    for ep in range(1, a.epoch + 1):
        model.train()
        for b, (x, m, y) in enumerate(yukleyici, 1):
            x, m, y = x.to(cihaz), m.to(cihaz), y.to(cihaz)
            with torch.autocast(cihaz.type, dtype=torch.bfloat16, enabled=cihaz.type == "cuda"):
                logit = model(input_ids=x, attention_mask=m).logits
            kayip = (gce_kaybi(logit, y, a.gce_q) if a.kayip == "gce"
                     else torch.nn.functional.cross_entropy(logit.float(), y))
            (kayip / a.birikim).backward()
            if b % a.birikim == 0 or b == len(yukleyici):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                plan.step()
                opt.zero_grad()
            if b % 50 == 0 or b == len(yukleyici):
                gecen = time.time() - t0
                kalan = gecen / ((ep - 1) * len(yukleyici) + b) * (len(yukleyici) * a.epoch - (ep - 1) * len(yukleyici) - b)
                print(f"epoch {ep} batch {b}/{len(yukleyici)} kayıp {kayip.item():.3f} "
                      f"geçen {gecen / 60:.1f} dk, kalan ~{kalan / 60:.1f} dk", flush=True)
        olas = tahmin_et(model, Xdv, Mdv, cihaz)
        f1 = rapor([g for _, g in sec], [siniflar[olas[i].argmax()] for i, _ in sec])["makro_f1"]
        gecmis.append({"epoch": ep, f"dev_makro_f1_{a.secim}": f1, "dakika": round((time.time() - t0) / 60, 1)})
        print(f"epoch {ep} dev makro F1 ({a.secim}) = {f1:.4f}", flush=True)
        if f1 > en_iyi_f1:  # en iyi ağırlıklar CPU'da tutulur (büyük modelde GPU belleği yetsin)
            en_iyi_f1, en_iyi = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(en_iyi)
    olas = tahmin_et(model, Xte, Mte, cihaz)
    tahmin = [siniflar[i] for i in olas.argmax(1)]
    te_z = [(r, p) for r, p in zip(te, tahmin) if r["etiket_zayif"]]
    sonuc = {
        "yontem": KISA.get(a.model, a.model), "model": a.model, "model_surumu": surum, "alan": a.alan,
        "max_len": a.max_len, "epoch": a.epoch, "lr": a.lr, "batch": a.batch, "birikim": a.birikim,
        "seed": a.seed, "secim": a.secim, "kayip": a.kayip, "gce_q": a.gce_q if a.kayip == "gce" else None,
        "cihaz": str(cihaz), "gpu": torch.cuda.get_device_name(cihaz) if cihaz.type == "cuda" else None,
        "kesilen_oran": {"train": kes_tr, "test": kes_te}, "gecmis": gecmis,
        "secilen_epoch": max(gecmis, key=lambda g: g[f"dev_makro_f1_{a.secim}"])["epoch"],
        "egitim_dk": round((time.time() - t0) / 60, 1), "n_train": len(tr),
        "test_zayif": rapor([r["etiket_zayif"] for r, _ in te_z], [p for _, p in te_z]),
    }
    cikti = a.cikti or Path(f"outputs/{ad}" + ("_duman" if a.limit else ""))
    cikti.mkdir(parents=True, exist_ok=True)
    (cikti / "metrikler.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(cikti / "test_tahmin.jsonl", "w", encoding="utf-8") as f:
        for r, p, o in zip(te, tahmin, olas):
            f.write(json.dumps({"id": r["id"], "tahmin": p, "olasilik": dict(zip(siniflar, map(float, o)))},
                               ensure_ascii=False) + "\n")
    if not a.limit and not a.agirlik_yok:  # duman testinde kaydetme
        kayit = Path(f"models/{ad}")
        model.save_pretrained(kayit)
        tok.save_pretrained(kayit)
        print(f"model kaydedildi: {kayit}", flush=True)
    print(f"bitti [{ad}]: seçilen epoch {sonuc['secilen_epoch']}, test makro F1 (zayıf) = "
          f"{sonuc['test_zayif']['makro_f1']:.4f}, toplam {sonuc['egitim_dk']} dk", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
