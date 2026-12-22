"""Train TF-IDF + LR on AI labels for the whole training set and compare with weak labels.

    python ek_deneyler/betikler/tfidf_yz_egitim.py <altin_200.xlsx> [--cikti outputs/tfidf_yz_egitim]

Protocol (same for both label sources, so the comparison is fair):
- Training: train split, topic label from either the weak label (collection page) or the AI label
  (data/etiket/etiketler/A_train_*.jsonl, same guideline and prompt as the dev/test AI labels).
- C is chosen on dev AI labels (10 classes, musteri_hizmetleri excluded), never on test.
- Test is scored once: AI test labels (10/11 classes) and the human gold set (majority of 3 raters).
- Urgency: TF-IDF + LR trained on AI train urgency (ACIL vs rest); threshold maximizes F1 on dev AI;
  scored on the gold set (AP, F1). Compared with the dev-trained model only through its stored gold AP.
Outputs (no complaint text): metrikler.json, test_tahmin.jsonl.
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from pathlib import Path

from openpyxl import load_workbook
from sklearn.metrics import average_precision_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sikayet.model_tfidf import TfidfLR  # noqa: E402

C_ADAYLARI = [0.03, 0.06, 0.125, 0.25, 0.5, 1, 2, 4, 8]
MH = "musteri_hizmetleri"


def jl(p):
    return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()]


def makro(y, t, siniflar):
    return f1_score(y, t, labels=siniflar, average="macro", zero_division=0)


def boot_fark(y, a, b, siniflar, n=2000, seed=0):
    """95% paired bootstrap CI of macro-F1(b) - macro-F1(a)."""
    r = random.Random(seed)
    idx = range(len(y))
    fark = []
    for _ in range(n):
        s = [r.choice(idx) for _ in idx]
        yy = [y[k] for k in s]
        fark.append(makro(yy, [b[k] for k in s], siniflar) - makro(yy, [a[k] for k in s], siniflar))
    fark.sort()
    return [fark[int(0.025 * n)], fark[int(0.975 * n)]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("altin", type=Path)
    ap.add_argument("--anahtar", type=Path, default=Path("data/etiket/insan/anahtar.json"))
    ap.add_argument("--cikti", type=Path, default=Path("outputs/tfidf_yz_egitim"))
    a = ap.parse_args(argv)

    veri = {r["id"]: r for r in jl("data/processed/veri.jsonl")}
    yz = {r["id"]: r for r in jl("data/etiket/nihai.jsonl")}
    for f in sorted(glob.glob("data/etiket/etiketler/A_train_*.jsonl")):
        for r in jl(f):
            yz[r["id"]] = {**r, "bolum": "train"}

    tr = [v for v in veri.values() if v["bolum"] == "train" and not v["bozuk"]]
    eksik = [v["id"] for v in tr if v["id"] not in yz]
    if eksik:
        print(f"UYARI: {len(eksik)} train kaydının YZ etiketi yok; bu kayıtlar YZ eğitiminden çıkarıldı.")
    dv = [v for v in veri.values() if v["bolum"] == "dev" and v["id"] in yz and not v["bozuk"]]
    te = [v for v in veri.values() if v["bolum"] == "test" and v["id"] in yz and not v["bozuk"]]
    X = lambda rs: [r["metin_markasiz"] for r in rs]  # noqa: E731

    siniflar11 = sorted({yz[v["id"]]["konu"] for v in te})
    siniflar10 = [s for s in siniflar11 if s != MH]
    dv10 = [v for v in dv if yz[v["id"]]["konu"] != MH]

    # Gold set
    ws = load_workbook(a.altin, read_only=True)["Altin"]
    satirlar = list(ws.iter_rows(values_only=True))
    baslik = list(satirlar[0])
    T = [dict(zip(baslik, r)) for r in satirlar[1:] if r[baslik.index("Sıra")] is not None]
    idler = json.loads(a.anahtar.read_text(encoding="utf-8"))["idler"]
    for r in T:
        r["id"] = idler[int(r["Sıra"]) - 1]
    altin = [(r["id"], r["Kategori_altin"]) for r in T]
    altin10 = [(i, k) for i, k in altin if k != MH]

    kaynaklar = {
        "zayif": [(v, v["etiket_zayif"]) for v in tr if v["etiket_zayif"]],
        "yz": [(v, yz[v["id"]]["konu"]) for v in tr if v["id"] in yz],
    }
    out, tahminler = {"protokol": __doc__.split("Protocol")[1].split("Outputs")[0].strip()}, {}
    for ad, ornek in kaynaklar.items():
        Xtr, Ytr = X([v for v, _ in ornek]), [y for _, y in ornek]
        secim = {}
        for C in C_ADAYLARI:
            m = TfidfLR(C).fit(Xtr, Ytr)
            secim[C] = makro([yz[v["id"]]["konu"] for v in dv10], m.predict(X(dv10)), siniflar10)
        C = max(secim, key=secim.get)
        m = TfidfLR(C).fit(Xtr, Ytr)
        t_te = dict(zip([v["id"] for v in te], m.predict(X(te))))
        t_alt = dict(zip([i for i, _ in altin], m.predict([veri[i]["metin_markasiz"] for i, _ in altin])))
        tahminler[ad] = {**t_te, **t_alt}
        te10 = [v for v in te if yz[v["id"]]["konu"] != MH]
        out[ad] = {
            "n_train": len(ornek), "egitimde_musteri_hizmetleri": Ytr.count(MH),
            "C": C, "C_secimi_dev_yz10": {str(k): round(v, 4) for k, v in secim.items()},
            "yz_test_makro_f1_10": makro([yz[v["id"]]["konu"] for v in te10], [t_te[v["id"]] for v in te10], siniflar10),
            "yz_test_makro_f1_11": makro([yz[v["id"]]["konu"] for v in te], [t_te[v["id"]] for v in te], siniflar11),
            "altin_makro_f1_10": makro([k for _, k in altin10], [t_alt[i] for i, _ in altin10], siniflar10),
            "altin_makro_f1_11": makro([k for _, k in altin], [t_alt[i] for i, _ in altin], siniflar11),
            "altin_dogruluk_11": sum(t_alt[i] == k for i, k in altin) / len(altin),
            "altin_sinif_f1": dict(zip(siniflar11, f1_score([k for _, k in altin], [t_alt[i] for i, _ in altin],
                                                            labels=siniflar11, average=None, zero_division=0).round(4).tolist())),
            "n_yz_test": len(te), "n_altin": len(altin), "n_altin_10": len(altin10),
        }
        print(ad, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[ad].items()
                   if k not in ("C_secimi_dev_yz10", "altin_sinif_f1")})

    y = [k for _, k in altin10]
    out["altin_fark_yz_eksi_zayif_10_95GA"] = boot_fark(
        y, [tahminler["zayif"][i] for i, _ in altin10], [tahminler["yz"][i] for i, _ in altin10], siniflar10)
    y11 = [k for _, k in altin]
    out["altin_fark_yz_eksi_zayif_11_95GA"] = boot_fark(
        y11, [tahminler["zayif"][i] for i, _ in altin], [tahminler["yz"][i] for i, _ in altin], siniflar11)

    # Urgency: train on AI train urgency labels
    # BELIRSIZ is excluded from training and selection, as in sikayet/aciliyet.py
    acil = lambda r: int(yz[r["id"]]["aciliyet"] == "ACIL")  # noqa: E731
    net = lambda rs: [v for v in rs if v["id"] in yz and yz[v["id"]]["aciliyet"] != "BELIRSIZ"]  # noqa: E731
    tr_a = net(tr)
    dv = net(dv)
    secim = {}
    for C in C_ADAYLARI:
        m = TfidfLR(C).fit(X(tr_a), [acil(v) for v in tr_a])
        secim[C] = average_precision_score([acil(v) for v in dv], m.predict_proba(X(dv))[:, 1])
    C = max(secim, key=secim.get)
    m = TfidfLR(C).fit(X(tr_a), [acil(v) for v in tr_a])
    s_dv = m.predict_proba(X(dv))[:, 1]
    y_dv = [acil(v) for v in dv]
    esik = max(sorted(set(s_dv.round(4))), key=lambda e: f1_score(y_dv, (s_dv >= e).astype(int), zero_division=0))
    A = [r for r in T if r["Aciliyet_altin"] in ("ACIL", "NORMAL")]
    ya = [int(r["Aciliyet_altin"] == "ACIL") for r in A]
    s_a = m.predict_proba([veri[r["id"]]["metin_markasiz"] for r in A])[:, 1]
    ta = (s_a >= esik).astype(int)
    tp = int(sum(p and g for p, g in zip(ta, ya)))
    out["aciliyet_yz_egitim"] = {
        "n_train": len(tr_a), "train_acil": sum(acil(v) for v in tr_a), "C": C,
        "C_secimi_dev_ap": {str(k): round(v, 4) for k, v in secim.items()}, "esik_devden": float(esik),
        "dev_ap": float(secim[C]), "altin_n": len(A), "altin_acil": sum(ya),
        "altin_ap": float(average_precision_score(ya, s_a)),
        "altin_kesinlik": tp / max(1, int(ta.sum())), "altin_duyarlilik": tp / max(1, sum(ya)),
        "altin_f1": float(f1_score(ya, ta, zero_division=0)),
    }
    print("aciliyet", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out["aciliyet_yz_egitim"].items()
                       if k != "C_secimi_dev_ap"})
    print("gold diff (AI - weak), 10 classes 95% CI:", [round(x, 3) for x in out["altin_fark_yz_eksi_zayif_10_95GA"]])

    a.cikti.mkdir(parents=True, exist_ok=True)
    (a.cikti / "metrikler.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    with open(a.cikti / "test_tahmin.jsonl", "w", encoding="utf-8") as f:
        for i in tahminler["yz"]:
            f.write(json.dumps({"id": i, "zayif_egitim": tahminler["zayif"][i], "yz_egitim": tahminler["yz"][i]}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
