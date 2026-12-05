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


def test_fleiss_elle_hesaplanan_ornek():
    from sikayet.olcum import fleiss
    # 3 kişi, 4 öğe: P_bar = (1 + 1/3 + 1 + 1/3) / 4 = 2/3, P_e = 0.5 → κ = 1/3
    s = fleiss([["a", "a", "a"], ["a", "a", "b"], ["b", "b", "b"], ["a", "b", "b"]])
    assert abs(s["kappa"] - 1 / 3) < 1e-9 and s["n"] == 4 and s["etiketleyici"] == 3


def test_fleiss_tam_uyum_ve_iki_kisi_cohen_ile_ayni_yon():
    from sikayet.olcum import fleiss
    assert fleiss([["a"] * 3, ["b"] * 3, ["c"] * 3])["kappa"] == 1.0
    import pytest
    with pytest.raises(ValueError):
        fleiss([["a", "a"], ["a"]])


def test_insanlar_arasi_ciftler_fleiss_cogunluk():
    k = lambda *konular: {i + 1: {"konu": c, "aciliyet": "NORMAL"} for i, c in enumerate(konular)}  # noqa: E731
    kisiler = {"k1": k("a", "a", "b", "c"), "k2": k("a", "b", "b", "c"), "k3": k("a", "a", "b", "a")}
    yz = [{"konu": c} for c in ("a", "a", "c", "c")]
    s = insan.insanlar_arasi(kisiler, yz)
    assert set(s["ciftler"]) == {"k1~k2", "k1~k3", "k2~k3"}
    assert s["fleiss"]["konu"]["n"] == 4
    # çoğunluk: a, a, b, c (hepsinde ≥2 kişi) → YZ ile uyum: a=a, a=a, b≠c, c=c → 3/4
    assert s["cogunluk_yz_konu"] == {"n": 4, "n_cogunluksuz": 0, "uyum": 0.75}
