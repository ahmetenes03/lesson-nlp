"""GPU deney koşucusu: transformer modellerini birden çok seed ile eğitir, değerlendirir ve özetler.

    python -m sikayet.deney_gpu calistir [ana gce xlmr ...] [--seedler 1 2 3 4 5] [--deneme]
    python -m sikayet.deney_gpu ozet
    python -m sikayet.deney_gpu liste

- Her koşu ayrı bir süreçte çalışır (GPU belleği koşular arasında tamamen boşalır).
- Yarıda kalırsa yeniden çalıştırmak yeterli: `degerlendirme.json`'u olan koşular atlanır.
- Disk için ağırlıklar yalnızca her planın ilk seed'inde `models/` altına yazılır.
- Epoch seçimi dev'in YZ etiketine göre (`--secim yz`); test yalnızca en sonda bir kez puanlanır.
- `ozet`: her plan için seed'ler üzerinden ortalama ± standart sapma ve TF-IDF'e karşı McNemar;
  çıktı outputs/gpu_ozet.json ve outputs/gpu_ozet.md.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

from .degerlendir import jsonl
from .karsilastir import mcnemar
from .model_berturk import kosu_adi

ALAN = "metin_markasiz"
SEEDLER = [1, 2, 3, 4, 5]
TABAN = Path("outputs/tfidf_metin_markasiz")

# Her plan model_berturk'e verilecek ayarlardır. Sürelerin kaba tahmini RTX 4090 içindir.
PLANLAR: dict[str, dict] = {
    "ana": {"aciklama": "BERTurk, max_len 512, dev YZ etiketiyle epoch seçimi (~5-10 dk/seed)",
            "model": "dbmdz/bert-base-turkish-cased", "max_len": 512, "epoch": 4, "lr": 3e-5, "batch": 16,
            "birikim": 1, "kayip": "ce"},
    "gce": {"aciklama": "BERTurk + gürültüye dayanıklı GCE kaybı (q=0.7) (~5-10 dk/seed)",
            "model": "dbmdz/bert-base-turkish-cased", "max_len": 512, "epoch": 4, "lr": 3e-5, "batch": 16,
            "birikim": 1, "kayip": "gce"},
    "xlmr": {"aciklama": "XLM-RoBERTa-large (560M), çok dilli büyük model (~20-30 dk/seed)",
             "model": "FacebookAI/xlm-roberta-large", "max_len": 512, "epoch": 4, "lr": 1e-5, "batch": 8,
             "birikim": 2, "kayip": "ce"},
    "berturk128k": {"aciklama": "BERTurk 128k sözlük (isteğe bağlı yan karşılaştırma)",
                    "model": "dbmdz/bert-base-turkish-128k-cased", "max_len": 512, "epoch": 4, "lr": 3e-5,
                    "batch": 16, "birikim": 1, "kayip": "ce"},
}
VARSAYILAN = ["ana", "gce", "xlmr"]


def kosu_ad(plan: dict, seed: int) -> str:
    return kosu_adi(plan["model"], ALAN, plan["max_len"], seed, "yz", plan["kayip"])


def komut(plan: dict, seed: int, agirlik: bool, limit: int = 0) -> list[str]:
    k = [sys.executable, "-m", "sikayet.model_berturk", "--model", plan["model"], "--alan", ALAN,
         "--max-len", str(plan["max_len"]), "--epoch", str(plan["epoch"]), "--lr", str(plan["lr"]),
         "--batch", str(plan["batch"]), "--birikim", str(plan["birikim"]), "--kayip", plan["kayip"],
         "--secim", "yz", "--seed", str(seed)]
    if not agirlik:
        k.append("--agirlik-yok")
    if limit:
        k += ["--limit", str(limit), "--epoch", "1"]
    return k


def ortalama(degerler: list[float]) -> dict:
    return {"n": len(degerler), "ort": statistics.fmean(degerler) if degerler else None,
            "ss": statistics.stdev(degerler) if len(degerler) > 1 else 0.0, "degerler": degerler}


def kosu_ozeti(deg: dict) -> dict:
    """Bir `degerlendirme.json`'dan özet metrikler."""
    return {"yz10_makro_f1": deg["yz_etiketine_gore_10_sinif"]["makro_f1"],
            "yz11_makro_f1": deg["yz_etiketine_gore_11_sinif"]["makro_f1"],
            "yz11_dogruluk": deg["yz_etiketine_gore_11_sinif"]["dogruluk"],
            "zayif_makro_f1": deg["zayif_etikete_gore"]["makro_f1"]}


def calistir(planlar: list[str], seedler: list[int], limit: int = 0) -> int:
    from .degerlendir import degerlendir
    for ad in planlar:
        plan = PLANLAR[ad]
        for n, seed in enumerate(seedler):
            kosu = kosu_ad(plan, seed) + ("_duman" if limit else "")
            klasor = Path("outputs") / kosu
            if (klasor / "degerlendirme.json").exists():
                print(f"atla: {kosu} (zaten var)", flush=True)
                continue
            print(f"\n=== {ad} seed {seed} → {klasor} ===", flush=True)
            klasor.mkdir(parents=True, exist_ok=True)
            with open(klasor / "egitim.log", "w", encoding="utf-8") as log, \
                    subprocess.Popen(komut(plan, seed, agirlik=(n == 0), limit=limit), stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as p:
                for satir in p.stdout:
                    print(satir, end="", flush=True)
                    log.write(satir)
            if p.returncode != 0:
                print(f"HATA: {kosu} çıkış kodu {p.returncode}; günlük {klasor / 'egitim.log'}", flush=True)
                return p.returncode
            if not limit:  # duman testinde test kümesinin çoğu yok; değerlendirme anlamsız
                d = degerlendir(klasor)
                (klasor / "degerlendirme.json").write_text(json.dumps(d, ensure_ascii=False, indent=1),
                                                           encoding="utf-8")
                print(f"değerlendirme: {kosu_ozeti(d)}", flush=True)
    return 0


def ozet() -> int:
    yz = {r["id"]: r["konu"] for r in jsonl("data/etiket/nihai.jsonl") if r["bolum"] == "test"}
    taban = {r["id"]: r["tahmin"] for r in jsonl(TABAN / "test_tahmin.jsonl")}
    ids = [i for i in taban if i in yz and yz[i] != "musteri_hizmetleri"]
    taban_dogru = [taban[i] == yz[i] for i in ids]
    sonuc = {"taban": {"klasor": str(TABAN), **kosu_ozeti(
        json.loads((TABAN / "degerlendirme.json").read_text(encoding="utf-8")))}, "planlar": {}}
    for ad, plan in PLANLAR.items():
        kosular = []
        for klasor in sorted(Path("outputs").glob(kosu_ad(plan, 0).rsplit("_s", 1)[0] + "_s*")):
            if klasor.name.endswith("_duman") or not (klasor / "degerlendirme.json").exists():
                continue
            d = json.loads((klasor / "degerlendirme.json").read_text(encoding="utf-8"))
            m = json.loads((klasor / "metrikler.json").read_text(encoding="utf-8"))
            t = {r["id"]: r["tahmin"] for r in jsonl(klasor / "test_tahmin.jsonl")}
            kosular.append({"klasor": klasor.name, "seed": m["seed"], "secilen_epoch": m["secilen_epoch"],
                            "egitim_dk": m["egitim_dk"], **kosu_ozeti(d),
                            "mcnemar_tfidf_e_karsi": mcnemar(taban_dogru, [t.get(i) == yz[i] for i in ids])})
        if kosular:
            sonuc["planlar"][ad] = {"aciklama": plan["aciklama"], "kosular": kosular,
                                    **{k: ortalama([x[k] for x in kosular]) for k in
                                       ("yz10_makro_f1", "yz11_makro_f1", "yz11_dogruluk", "zayif_makro_f1")}}
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/gpu_ozet.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    Path("outputs/gpu_ozet.md").write_text(tablo(sonuc), encoding="utf-8")
    print(tablo(sonuc))
    return 0


def tablo(sonuc: dict) -> str:
    def h(o):
        return f"{o['ort']:.3f} ± {o['ss']:.3f}"
    t = sonuc["taban"]
    satirlar = ["| Model | Seed | YZ makro F1 (10) | YZ makro F1 (11) | YZ doğruluk (11) | Zayıf makro F1 |"
                " McNemar p<0,05 (TF-IDF'e karşı) |", "|---|---|---|---|---|---|---|",
                f"| TF-IDF + LR | — | {t['yz10_makro_f1']:.3f} | {t['yz11_makro_f1']:.3f} | "
                f"{t['yz11_dogruluk']:.3f} | {t['zayif_makro_f1']:.3f} | — |"]
    for ad, p in sonuc["planlar"].items():
        anlamli = sum(k["mcnemar_tfidf_e_karsi"]["p"] < 0.05 for k in p["kosular"])
        satirlar.append(f"| {ad} | {len(p['kosular'])} | {h(p['yz10_makro_f1'])} | {h(p['yz11_makro_f1'])} | "
                        f"{h(p['yz11_dogruluk'])} | {h(p['zayif_makro_f1'])} | {anlamli}/{len(p['kosular'])} |")
    return "\n".join(satirlar) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sikayet.deney_gpu")
    alt = ap.add_subparsers(dest="komut", required=True)
    c = alt.add_parser("calistir")
    c.add_argument("planlar", nargs="*", help=f"plan adları (varsayılan: {' '.join(VARSAYILAN)}); bkz. `liste`")
    c.add_argument("--seedler", type=int, nargs="+", default=SEEDLER)
    c.add_argument("--deneme", action="store_true", help="duman testi: 64 kayıt, 1 epoch, tek seed")
    alt.add_parser("ozet")
    alt.add_parser("liste")
    a = ap.parse_args(argv)
    if a.komut == "liste":
        for ad, p in PLANLAR.items():
            print(f"{ad:12s} {p['aciklama']}")
        return 0
    if a.komut == "ozet":
        return ozet()
    planlar = a.planlar or VARSAYILAN
    if bilinmeyen := [p for p in planlar if p not in PLANLAR]:
        ap.error(f"bilinmeyen plan: {', '.join(bilinmeyen)} (seçenekler: {', '.join(PLANLAR)})")
    return calistir(planlar, a.seedler[:1] if a.deneme else a.seedler, limit=64 if a.deneme else 0)


if __name__ == "__main__":
    raise SystemExit(main())
