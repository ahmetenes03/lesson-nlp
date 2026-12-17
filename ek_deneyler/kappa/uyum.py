"""Etiketçiler arası uyum: ikili Cohen κ (+ 3 ve üzeri dosyada Fleiss κ).
Kullanım:  python uyum.py ornek_200_Emre.xlsx ornek_200_Mert.xlsx [ornek_200_X.xlsx ...]
Etiketçi adı dosya adındaki son '_' sonrasından alınır."""
import sys, itertools, collections
from pathlib import Path
import pandas as pd

SAYFA = "Etiketle"
METIN = "Şikayet metni (maskeli)"
ALANLAR = ["Kategori", "Aciliyet"]
GECERLI = {
    "Kategori": {"kargo_teslimat", "iade_iptal", "fatura_ucretlendirme", "abonelik_taahhut",
                 "teknik_ariza_hizmet", "urun_ariza_kalite", "kampanya_indirim", "hesap_uygulama",
                 "odeme_bankacilik", "ulasim_seyahat", "musteri_hizmetleri"},
    "Aciliyet": {"ACIL", "NORMAL", "BELIRSIZ"},
}

def cohen(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n**2
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")

def fleiss(rows):  # rows: her öğe için etiket listesi (aynı sayıda etiketçi)
    n = len(rows[0]); N = len(rows); kat = sorted({x for r in rows for x in r})
    P = [(sum(r.count(k) ** 2 for k in kat) - n) / (n * (n - 1)) for r in rows]
    p = [sum(r.count(k) for r in rows) / (N * n) for k in kat]
    Pb, Pe = sum(P) / N, sum(x * x for x in p)
    return (Pb - Pe) / (1 - Pe)

# Landis & Koch 1977: <0 poor, .00-.20 slight, .21-.40 fair, .41-.60 moderate, .61-.80 substantial, .81-1 almost perfect
def lk(k):
    return ("poor" if k < 0 else "slight" if k <= .2 else "fair" if k <= .4 else
            "moderate" if k <= .6 else "substantial" if k <= .8 else "almost perfect")

def oku(yol):
    d = pd.read_excel(yol, sheet_name=SAYFA)
    for c in ALANLAR: d[c] = d[c].astype("string").str.strip()
    return d

def main(yollar):
    ad = [Path(y).stem.split("_")[-1] for y in yollar]
    D = [oku(y) for y in yollar]
    # 1) Hizalama: Sıra ve metin her dosyada aynı mı?
    ref = D[0]
    for a, d in zip(ad[1:], D[1:]):
        assert len(d) == len(ref), f"{a}: satır sayısı farklı"
        fark = (d["Sıra"] != ref["Sıra"]) | (d[METIN].astype(str).str.strip() != ref[METIN].astype(str).str.strip())
        assert not fark.any(), f"{a}: hizasız satırlar (Sıra) {ref.loc[fark,'Sıra'].tolist()}"
    print(f"Hizalama OK: {len(ref)} satır, Sıra ve metin {len(D)} dosyada aynı.\n")
    # 2) Boş / geçersiz
    gecerli = pd.Series(True, index=ref.index)
    for a, d in zip(ad, D):
        for c in ALANLAR:
            bad = d[c].isna() | ~d[c].isin(GECERLI[c])
            if bad.any(): print(f"UYARI {a}/{c}: boş/geçersiz Sıra {d.loc[bad,'Sıra'].tolist()} -> {d.loc[bad,c].tolist()}")
            gecerli &= ~bad
    print(f"Boş/geçersiz etiket: {(~gecerli).sum()} satır (hesaptan çıkarıldı).\n")
    D = [d[gecerli] for d in D]
    for c in ALANLAR:
        print(f"== {c} ==")
        for (i, a), (j, b) in itertools.combinations(enumerate(ad), 2):
            x, y = D[i][c].tolist(), D[j][c].tolist()
            po, k = cohen(x, y)
            print(f"  {a}-{b}: ham uyum %{100*po:.1f}, Cohen κ = {k:.3f} ({lk(k)}), n={len(x)}")
            if c == "Aciliyet":  # BELIRSIZ olmayan satırlarda ikili κ
                m = [(u, v) for u, v in zip(x, y) if "BELIRSIZ" not in (u, v)]
                po2, k2 = cohen(*zip(*m))
                print(f"    yalnız ACIL/NORMAL (n={len(m)}): ham %{100*po2:.1f}, κ = {k2:.3f} ({lk(k2)})")
            cift = collections.Counter(tuple(sorted(p)) for p in zip(x, y) if p[0] != p[1])
            print("    en çok karışan çiftler:", ", ".join(f"{u}↔{v} ({n})" for (u, v), n in cift.most_common(6)))
            print("    karışıklık matrisi (satır", a, "/ sütun", b + "):")
            print(pd.crosstab(pd.Series(x, name=a), pd.Series(y, name=b)).to_string().replace("\n", "\n      ").join(["      ", ""]))
        if len(D) >= 3:
            rows = [list(r) for r in zip(*[d[c].tolist() for d in D])]
            k = fleiss(rows); print(f"  Fleiss κ ({len(D)} etiketçi) = {k:.3f} ({lk(k)})")
        print()

if __name__ == "__main__":
    main(sys.argv[1:])
