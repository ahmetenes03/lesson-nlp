"""Hibrit altın etiket: N etiketçinin dosyasından çoğunluk oyu + uzlaştırma listesi.
Kullanım: python altin_etiket.py cikti.xlsx ornek_200_A.xlsx ornek_200_B.xlsx ornek_200_C.xlsx [uzlastirma_toplanti.xlsx]

Kurallar (her alan için ayrı):
 1. Oybirliği -> o etiket, guven = "yüksek".
 2. Salt çoğunluk (yarıdan fazla oy) -> çoğunluk etiketi, guven = "orta".
 3. Çoğunluk yok (hepsi farklı) -> etiket boş, durum = "uzlaştırma"; ekip karar verir.
    Kararlar isteğe bağlı uzlastirma_toplanti.xlsx (ya da .csv; sütunlar Sıra, alan, etiket) ile verilirse uygulanır, guven = "uzlaştırma".
 4. Aciliyet çoğunluğu BELIRSIZ ise etiket BELIRSIZ kalır ve aciliyet modelinin eğitim/testinden çıkarılır.
 Bayrak ve notlar bilgi için taşınır, etiketi değiştirmez.
"""
import sys, collections
from pathlib import Path
import pandas as pd

ALANLAR = ["Kategori", "Aciliyet"]
METIN = "Şikayet metni (maskeli)"
BAYRAK, NOT = "Bayrak (isteğe bağlı)", "Not (isteğe bağlı)"

def oyla(etiketler):
    c = collections.Counter(etiketler); et, n = c.most_common(1)[0]; N = len(etiketler)
    if n == N: return et, "yüksek", f"{n}/{N}"
    if n > N / 2: return et, "orta", f"{n}/{N}"
    return None, "uzlaştırma", f"{n}/{N}"

def main(cikti, yollar, uzl=None):
    ad = [Path(y).stem.split("_")[-1] for y in yollar]
    D = [pd.read_excel(y, sheet_name="Etiketle") for y in yollar]
    ref = D[0]
    for a, d in zip(ad[1:], D[1:]):  # hizalama kontrolü
        assert (d["Sıra"].tolist() == ref["Sıra"].tolist() and
                (d[METIN].astype(str).str.strip() == ref[METIN].astype(str).str.strip()).all()), f"{a} hizasız"
    kararlar = {}
    if uzl:
        U = pd.read_excel(uzl) if str(uzl).endswith(".xlsx") else pd.read_csv(uzl)
        for _, r in U.dropna(subset=["etiket"]).iterrows(): kararlar[(int(r["Sıra"]), r["alan"])] = str(r["etiket"]).strip()
    satirlar = []
    for i in range(len(ref)):
        s = int(ref.at[i, "Sıra"]); r = {"Sıra": s, METIN: ref.at[i, METIN]}
        for alan in ALANLAR:
            et, guven, oy = oyla([str(d.at[i, alan]).strip() for d in D])
            if et is None and (s, alan) in kararlar: et, guven = kararlar[(s, alan)], "uzlaştırma (karar verildi)"
            r[f"{alan}_altin"], r[f"{alan}_guven"], r[f"{alan}_oy"] = et, guven, oy
        r["aciliyet_modelinde_kullan"] = r["Aciliyet_altin"] in ("ACIL", "NORMAL")
        r["kategori_modelinde_kullan"] = r["Kategori_altin"] is not None
        r["bayraklar"] = "; ".join(f"{a}:{d.at[i, BAYRAK]}" for a, d in zip(ad, D) if pd.notna(d.at[i, BAYRAK]))
        r["notlar"] = "; ".join(f"{a}: {d.at[i, NOT]}" for a, d in zip(ad, D) if pd.notna(d.at[i, NOT]))
        for a, d in zip(ad, D):
            for alan in ALANLAR: r[f"{alan}_{a}"] = d.at[i, alan]
        satirlar.append(r)
    T = pd.DataFrame(satirlar)
    bekleyen = T[(T.Kategori_guven == "uzlaştırma") | (T.Aciliyet_guven == "uzlaştırma")]
    with pd.ExcelWriter(cikti) as w:
        T.to_excel(w, sheet_name="Altin", index=False)
        bekleyen.to_excel(w, sheet_name="Uzlastirma", index=False)
    for alan in ALANLAR:
        print(alan, T[f"{alan}_guven"].value_counts().to_dict(), "| dağılım:", T[f"{alan}_altin"].value_counts(dropna=False).to_dict())
    print("Aciliyet modelinde kullanılabilir:", int(T.aciliyet_modelinde_kullan.sum()),
          "| Kategori modelinde:", int(T.kategori_modelinde_kullan.sum()))
    print("Uzlaştırma bekleyen Sıra:", bekleyen["Sıra"].tolist())

if __name__ == "__main__":
    a = sys.argv[1:]; uzl = a.pop() if a[-1].endswith(".csv") or "uzlastirma" in Path(a[-1]).name.lower() else None
    main(a[0], a[1:], uzl)
