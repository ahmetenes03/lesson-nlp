"""Kör örneklem ve Excel okuma/karşılaştırma testleri — sentetik veri."""
from collections import Counter

from sikayet import insan


def _yz():
    sayim = {"a": 300, "b": 100, "c": 12, "d": 5}
    return {f"{s}{k:03d}": s for s, n in sayim.items() for k in range(n)}


def test_dagit_toplam_ve_alt_sinir():
    pay = insan.dagit({"a": 300, "b": 100, "c": 12, "d": 5}, 60, 10)
    assert sum(pay.values()) == 60
    assert pay["c"] == 10 and pay["d"] == 5      # alt sınır; sınıfta yeterli yoksa tamamı
    assert pay["a"] > pay["b"] > pay["c"]        # büyük sınıf orantılı olarak daha fazla


def test_ornekle_tekrarsiz_belirlenimli_ve_katmanli():
    yz = _yz()
    s1, s2 = insan.ornekle(yz, 60, seed=1), insan.ornekle(yz, 60, seed=1)
    assert s1 == s2 and len(set(s1)) == 60
    assert set(s1) <= set(yz)
    assert Counter(yz[i] for i in s1)["d"] == 5
    assert s1 != sorted(s1, key=lambda i: yz[i])  # sınıf sırasına göre dizilmemiş (kör)


def test_excel_yaz_oku_gidis_donus(tmp_path):
    yol = tmp_path / "ornek.xlsx"
    insan._excel_yaz(yol, ["metin bir", "metin iki"])
    from openpyxl import load_workbook
    wb = load_workbook(yol)
    ws = wb[insan.SAYFA]
    assert ws["B2"].value == "metin bir" and ws["C1"].value == "Kategori"
    ws["C2"], ws["D2"] = "kargo_teslimat", "ACIL"   # yalnızca ilk satır dolu
    wb.save(yol)
    et = insan.oku(yol)
    assert list(et) == [1] and et[1]["konu"] == "kargo_teslimat" and et[1]["aciliyet"] == "ACIL"
