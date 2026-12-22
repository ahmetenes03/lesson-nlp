"""Generate the report figures as dependency-free SVG files into docs/sekiller/.

Usage:  .venv/Scripts/python scripts/sekiller.py

Inputs are text-free result files that are in the repo (CSV/JSON under ek_deneyler/).
Numbers that live in several result files are collected in SOURCES below, each with
the file it was copied from, so every bar can be traced back.
"""
from __future__ import annotations

import csv
import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "sekiller"

# Reference palette (dataviz skill, light mode).
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e4e4e4"
FONT = "font-family='Segoe UI, Helvetica, Arial, sans-serif'"

# --- numbers copied from result files (file in the comment) -------------------
# Topic, macro-F1 over 10 classes. AI test n=929, human gold n=193.
MAIN = [
    # label, AI test, gold
    ("TF-IDF + LR (zayıf etiket)", 0.827, 0.820),           # ek_deneyler/NOTLAR.md §3, sonuc/tfidf/temel
    ("TF-IDF + LR (YZ etiketi)", 0.8625, 0.839),             # ek_deneyler/sonuc/tfidf_yz_egitim/metrikler.json
    ("BERTurk (YZ etiketi, 5 seed)", 0.866, 0.863),          # ek_deneyler/sonuc/cuma/cuma_guven.txt
    ("BERTurk (5 seed)", 0.788, 0.787),                     # docs/gpu_ozet.md, sonuc/guven.json
    ("BERTurk + GCE (5 seed)", 0.794, 0.794),               # docs/gpu_ozet.md, sonuc/guven.json
    ("XLM-R large (5 seed)", 0.794, 0.805),                 # docs/gpu_ozet.md, sonuc/guven.json
    ("BERTurk, TF-IDF ile ayıklanmış", 0.811, 0.820),       # ek_deneyler/NOTLAR.md §3
    ("BERTurk, LLM ile ayıklanmış", 0.849, 0.853),          # ek_deneyler/sonuc/cuma/cuma_guven.txt
    ("BERTurk, rastgele çıkarma (kontrol)", 0.796, 0.786),  # ek_deneyler/sonuc/cuma/cuma_guven.txt
    ("Qwen3-8B sıfır atış", 0.790, 0.746),                  # ek_deneyler/sonuc/llm_puan.json
    ("Llama-3.1-8B sıfır atış", 0.776, 0.757),              # ek_deneyler/sonuc/llm_puan.json
]
# Urgency, average precision on the human gold set (n=198, 42 ACIL), with 95% CI where available.
URGENCY = [
    ("Rastgele taban", 0.212, None),                         # degerlendirme/altin_metrikler.json
    ("Konuya dayalı kural", 0.316, (0.22, 0.44)),            # NOTLAR.md §5
    ("Qwen3-8B sıfır atış", 0.427, (0.33, 0.54)),            # NOTLAR.md §9
    ("Llama-3.1-8B sıfır atış", 0.480, (0.35, 0.64)),        # NOTLAR.md §9
    ("BERTurk (5 seed, seed başına)", 0.569, (0.45, 0.69)),  # NOTLAR.md §5
    ("TF-IDF + LR", 0.699, (0.58, 0.81)),                    # NOTLAR.md §5
]
# Inter-rater agreement on the 200-record sample (ek_deneyler/kappa/sonuc_3kisi_Emre_Mert_Ahmet.txt).
KAPPA = [
    ("Emre–Mert", 0.900, 0.785),
    ("Emre–Ahmet", 0.889, 0.455),
    ("Mert–Ahmet", 0.934, 0.531),
    ("Fleiss (3 kişi)", 0.908, 0.597),
]
# Share of the 205 test records where weak != AI label on which the model predicts the weak label
# (ek_deneyler/NOTLAR.md §1 and §3).
NOISE = [
    ("TF-IDF + LR", 43.4),
    ("BERTurk, YZ eğitim etiketiyle", 15.0),
    ("BERTurk, LLM ile ayıklanmış", 37.1),
    ("BERTurk, TF-IDF ile ayıklanmış", 52.0),
    ("BERTurk, rastgele çıkarma", 55.9),
    ("XLM-R large", 56.0),
    ("BERTurk + GCE", 56.5),
    ("BERTurk", 57.5),
]


def svg(w: int, h: int, body: list[str]) -> str:
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' {FONT}>"
        f"<rect width='{w}' height='{h}' fill='#ffffff'/>" + "".join(body) + "</svg>\n"
    )


def text(x, y, s, size=13, anchor="start", color=TEXT, weight="normal") -> str:
    return (f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' text-anchor='{anchor}' "
            f"fill='{color}' font-weight='{weight}'>{escape(str(s))}</text>")


def num(v: float, nd: int = 3) -> str:
    return f"{v:.{nd}f}".replace(".", ",")


def hbar(x0, y, length, height, color) -> str:
    # bar anchored at the baseline (square), rounded data end
    r = min(4, height / 2, max(length, 0) / 2)
    return (f"<path d='M{x0},{y} h{max(length - r, 0):.1f} a{r},{r} 0 0 1 {r},{r} v{height - 2 * r:.1f} "
            f"a{r},{r} 0 0 1 {-r},{r} h{-max(length - r, 0):.1f} z' fill='{color}'/>")


def legend(x, y, items) -> list[str]:
    out = []
    for label, color in items:
        out.append(f"<rect x='{x}' y='{y - 10}' width='12' height='12' rx='2' fill='{color}'/>")
        out.append(text(x + 18, y, label, 13, color=TEXT2))
        x += 30 + 7.2 * len(label)
    return out


def grouped_hbar(title, subtitle, rows, series, lo, hi, ticks, fmt, fname, label_w=250, note=None):
    """rows: [(label, v1, v2, ...)], series: [(name, color)]"""
    bar_h, gap_in, gap_out = 14, 2, 14
    group_h = len(series) * bar_h + (len(series) - 1) * gap_in
    top, left, plot_w = 92, label_w, 430
    h = top + len(rows) * (group_h + gap_out) + 50 + (20 if note else 0)
    w = left + plot_w + 70
    sx = lambda v: left + (v - lo) / (hi - lo) * plot_w
    b = [text(20, 30, title, 17, weight="600"), text(20, 52, subtitle, 13, color=TEXT2)]
    b += legend(20, 78, series)
    plot_bottom = top + len(rows) * (group_h + gap_out) - gap_out
    for t in ticks:
        b.append(f"<line x1='{sx(t):.1f}' y1='{top - 6}' x2='{sx(t):.1f}' y2='{plot_bottom + 4}' stroke='{GRID}'/>")
        b.append(text(sx(t), plot_bottom + 20, fmt(t), 12, "middle", TEXT2))
    y = top
    for row in rows:
        b.append(text(left - 10, y + group_h / 2 + 4, row[0], 13, "end"))
        for (name, color), v in zip(series, row[1:]):
            b.append(hbar(sx(lo), y, sx(v) - sx(lo), bar_h, color))
            b.append(text(sx(v) + 6, y + bar_h - 3, fmt(v), 12, color=TEXT2))
            y += bar_h + gap_in
        y += gap_out - gap_in
    b.append(f"<line x1='{sx(lo):.1f}' y1='{top - 6}' x2='{sx(lo):.1f}' y2='{plot_bottom + 4}' stroke='{TEXT2}'/>")
    if note:
        b.append(text(20, h - 14, note, 11, color=TEXT2))
    (OUT / fname).write_text(svg(w, h, b), encoding="utf-8")


def ci_hbar(title, subtitle, rows, lo, hi, ticks, fname, note):
    bar_h, gap = 16, 14
    top, left, plot_w = 74, 250, 430
    h = top + len(rows) * (bar_h + gap) + 50
    w = left + plot_w + 70
    sx = lambda v: left + (v - lo) / (hi - lo) * plot_w
    b = [text(20, 30, title, 17, weight="600"), text(20, 52, subtitle, 13, color=TEXT2)]
    bottom = top + len(rows) * (bar_h + gap) - gap
    for t in ticks:
        b.append(f"<line x1='{sx(t):.1f}' y1='{top - 6}' x2='{sx(t):.1f}' y2='{bottom + 4}' stroke='{GRID}'/>")
        b.append(text(sx(t), bottom + 20, num(t, 1), 12, "middle", TEXT2))
    y = top
    for label, v, ci in rows:
        color = BLUE if label == "TF-IDF + LR" else GREY
        b.append(text(left - 10, y + bar_h - 3, label, 13, "end"))
        b.append(hbar(sx(lo), y, sx(v) - sx(lo), bar_h, color))
        if ci:
            yc = y + bar_h / 2
            b.append(f"<line x1='{sx(ci[0]):.1f}' y1='{yc}' x2='{sx(ci[1]):.1f}' y2='{yc}' stroke='{TEXT}' stroke-width='1.5'/>")
            for c in ci:
                b.append(f"<line x1='{sx(c):.1f}' y1='{yc - 5}' x2='{sx(c):.1f}' y2='{yc + 5}' stroke='{TEXT}' stroke-width='1.5'/>")
        xl = sx(ci[1]) if ci else sx(v)
        b.append(text(xl + 6, y + bar_h - 3, num(v, 2), 12, color=TEXT2))
        y += bar_h + gap
    b.append(f"<line x1='{sx(lo):.1f}' y1='{top - 6}' x2='{sx(lo):.1f}' y2='{bottom + 4}' stroke='{TEXT2}'/>")
    b.append(text(20, h - 14, note, 11, color=TEXT2))
    (OUT / fname).write_text(svg(w, h, b), encoding="utf-8")


def heatmap(csv_path: Path, title, subtitle, fname):
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    labels = rows[0][1:]
    m = [[int(x) for x in r[1:]] for r in rows[1:]]
    n = len(labels)
    cell, left, top = 34, 190, 150
    w, h = left + n * cell + 40, top + n * cell + 60
    vmax = max(max(r) for r in m)
    b = [text(20, 30, title, 17, weight="600"), text(20, 52, subtitle, 13, color=TEXT2)]
    for j, lab in enumerate(labels):
        x = left + j * cell + cell / 2
        b.append(f"<text transform='translate({x + 4:.1f},{top - 8}) rotate(-50)' font-size='11' fill='{TEXT2}'>{escape(lab)}</text>")
    for i, lab in enumerate(labels):
        b.append(text(left - 8, top + i * cell + cell / 2 + 4, lab, 11, "end", TEXT2))
        tot = sum(m[i]) or 1
        for j in range(n):
            v = m[i][j]
            # sequential single hue: white -> blue by row share
            a = v / tot
            fill = BLUE if v else "#ffffff"
            op = 0.08 + 0.92 * a if v else 1
            stroke = TEXT if i == j else "#ffffff"
            b.append(f"<rect x='{left + j * cell + 1}' y='{top + i * cell + 1}' width='{cell - 2}' height='{cell - 2}' "
                     f"rx='3' fill='{fill}' fill-opacity='{op:.2f}' stroke='{GRID if not v else stroke}' stroke-width='{1.5 if i == j else 0.5}'/>")
            if v:
                col = "#ffffff" if a > 0.5 else TEXT
                b.append(text(left + j * cell + cell / 2, top + i * cell + cell / 2 + 4, v, 11, "middle", col))
    b.append(text(left, h - 22, "Satır: altın etiket · Sütun: model tahmini · Renk: satır içindeki pay (koyu = çok)", 11, color=TEXT2))
    _ = vmax
    (OUT / fname).write_text(svg(w, h, b), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pct = lambda v: num(v, 3)
    grouped_hbar(
        "Konu sınıflandırma: makro F1 (10 sınıf)",
        "Mavi: YZ test etiketi (n=929) · Turuncu: altın set (n=193). BERTurk/XLM-R: 5 seed ortalaması.",
        MAIN, [("YZ test etiketi", BLUE), ("Altın set", ORANGE)],
        0.70, 0.88, [0.70, 0.74, 0.78, 0.82, 0.86], pct, "1_ana_sonuc.svg",
        note="YZ etiketiyle eğitilen modellerin YZ test skoru iyimser: eğitim ve test etiketi aynı kaynaktan (Claude). Rastgele çıkarma: TF-IDF ayıklamasıyla aynı sınıf/sayıda, 3 çekiliş × 5 seed.",
    )

    yz = json.loads((ROOT / "ek_deneyler/sonuc/tfidf_yz_egitim/metrikler.json").read_text(encoding="utf-8"))
    cls = sorted(yz["zayif"]["altin_sinif_f1"], key=lambda c: yz["yz"]["altin_sinif_f1"][c] - yz["zayif"]["altin_sinif_f1"][c], reverse=True)
    grouped_hbar(
        "TF-IDF + LR: sınıf başına F1, altın set",
        "Gri: site (zayıf) etiketiyle eğitim · Mavi: YZ etiketiyle eğitim. Sıra: kazançtan kayba.",
        [(c, yz["zayif"]["altin_sinif_f1"][c], yz["yz"]["altin_sinif_f1"][c]) for c in cls],
        [("Zayıf etiketle eğitim", GREY), ("YZ etiketiyle eğitim", BLUE)],
        0.0, 1.0, [0, 0.25, 0.5, 0.75, 1.0], lambda v: num(v, 2), "2_sinif_f1_zayif_yz.svg", label_w=190,
        note="Altın sette sınıf başına 6–28 kayıt var; tek sınıftaki ±0,05'lik farklar gürültü düzeyinde.",
    )

    heatmap(ROOT / "ek_deneyler/degerlendirme/karisiklik_tfidf.csv",
            "TF-IDF + LR karışıklık matrisi (altın set, n=200)",
            "Zayıf etiketle eğitilmiş ana model. Köşegen dışı hücreler: karışan sınıflar.",
            "3_karisiklik_tfidf_altin.svg")

    grouped_hbar(
        "Etiketleyiciler arası uyum (200 kayıt)",
        "Cohen κ (çiftler) ve Fleiss κ (3 kişi). Konu çok yüksek, aciliyet orta düzeyde.",
        KAPPA, [("Konu", BLUE), ("Aciliyet (3 seçenek)", ORANGE)],
        0.0, 1.0, [0, 0.2, 0.4, 0.6, 0.8, 1.0], lambda v: num(v, 2), "4_kappa.svg", label_w=200,
        note="Landis–Koch: 0,41–0,60 orta, 0,61–0,80 önemli, 0,81+ neredeyse tam uyum.",
    )

    ci_hbar("Aciliyet: ortalama kesinlik (AP), altın set",
            "n=198, 42 ACIL. Çizgi: %95 güven aralığı (bootstrap).",
            URGENCY, 0.0, 0.9, [0, 0.2, 0.4, 0.6, 0.8], "5_aciliyet_ap.svg",
            note="Rastgele taban = ACIL oranı (0,21). TF-IDF, kural ve LLM'lerden anlamlı yüksek.")

    grouped_hbar(
        "Gürültüyü izleme: zayıf etiketi tekrar etme oranı",
        "Site etiketinin yanlış olduğu 205 test kaydında modelin yanlış (zayıf) etiketi tahmin etme yüzdesi.",
        NOISE, [("Zayıf etikete giden (%)", BLUE)],
        0, 70, [0, 10, 20, 30, 40, 50, 60, 70], lambda v: f"%{v:.0f}".replace(".", ","), "6_gurultu_izleme.svg",
        note="Düşük daha iyi. İki etiket aynıyken tüm modellerin doğruluğu ~%95.",
    )
    ilk = json.loads((ROOT / "ek_deneyler/sonuc/altin_11_ve_ilk_k.json").read_text(encoding="utf-8"))["aciliyet_ilk_k"]["ilk_k_acil"]
    grouped_hbar(
        "Aciliyet: modelin en üste koyduğu şikayetlerden kaçı gerçekten acil?",
        "Altın set (198 şikayet, 42 ACIL). TF-IDF + LR skoruna göre sıralama; çubuk = ilk k içindeki acil oranı.",
        [(f"İlk {k} şikayet ({ilk[k]}/{k} acil)", 100 * ilk[k] / int(k)) for k in ("10", "15", "20", "30", "42")],
        [("Gerçekten acil olanların payı (%)", BLUE)],
        0, 100, [0, 25, 50, 75, 100], lambda v: f"%{v:.0f}", "7_aciliyet_ilk_k.svg", label_w=220,
        note="Rastgele sıralamada her satır yaklaşık %21 olurdu (acil oranı).",
    )
    print("written:", *sorted(p.name for p in OUT.glob("*.svg")))


if __name__ == "__main__":
    main()
