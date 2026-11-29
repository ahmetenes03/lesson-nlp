"""Hazırlama testleri: zayıf etiket eşlemesi, tekrar grupları, sızıntısız bölme (sentetik veri)."""
from collections import Counter

from sikayet.hazirla import bol, hazirla, tekrar_gruplari, zayif_etiket


def test_zayif_etiket_musteri_hizmetleri_platformdan_eslenir():
    assert zayif_etiket({"kategori": "iade_iptal", "platform_koleksiyon": "iade"}) == "iade_iptal"
    assert zayif_etiket({"kategori": "musteri_hizmetleri", "platform_koleksiyon": "teslim"}) == "kargo_teslimat"
    assert zayif_etiket({"kategori": "musteri_hizmetleri", "platform_koleksiyon": "iade"}) == "iade_iptal"
    # Belirsiz koleksiyon → eğitim dışı
    assert zayif_etiket({"kategori": "musteri_hizmetleri", "platform_koleksiyon": "siparis"}) is None
    assert zayif_etiket({"kategori": "musteri_hizmetleri", "platform_koleksiyon": ""}) is None


def test_tekrar_gruplari_kopyalari_birlestirir():
    metinler = [
        "Kargom üç gündür dağıtımda görünüyor ama gelmedi, kimse aramadı.",
        "Kargom üç gündür dağıtımda görünüyor ama gelmedi, kimse aramadı!",  # yakın kopya
        "Faturama izinsiz ek paket ücreti yansıtıldı, iadesini istiyorum.",
        "Kargom üç gündür dağıtımda görünüyor ama gelmedi, kimse aramadı.",  # birebir kopya
    ]
    g = tekrar_gruplari(metinler)
    assert g[0] == g[1] == g[3] and g[2] != g[0]


def _sentetik(n_kat=4, n=200):
    etiket = [f"k{i % n_kat}" for i in range(n)]
    grup = [i // 2 for i in range(n)]  # her grup 2 kayıt (kopya çiftleri)
    return etiket, grup


def test_bolme_oranlari_ve_grup_sizintisi_yok():
    etiket, grup = _sentetik()
    b = bol(etiket, grup)
    c = Counter(b)
    assert set(c) == {"train", "dev", "test"}
    assert 0.6 < c["train"] / len(b) < 0.8 and 0.1 < c["test"] / len(b) < 0.2
    grup_bolum = {}
    for g, x in zip(grup, b):
        assert grup_bolum.setdefault(g, x) == x, "aynı grup iki bölüme düştü"


def test_bolme_katmanli_ve_tekrarlanabilir():
    etiket, grup = _sentetik()
    b1, b2 = bol(etiket, grup), bol(etiket, grup)
    assert b1 == b2
    test_sinif = Counter(e for e, x in zip(etiket, b1) if x == "test")
    assert max(test_sinif.values()) - min(test_sinif.values()) <= 4


def test_bozuk_onizleme_yigini_isaretlenir():
    from sikayet.hazirla import bozuk_mu
    assert bozuk_mu("Kargom gelmedi ver ... diğim ürün 16 Ekim ...\n\nBaşka şikayet ba ... şlığı")
    assert not bozuk_mu("Kargom gelmedi... üç gündür bekliyorum.")


def test_sabit_bolum_aynen_kullanilir():
    kayit = [{"id": "x1", "marka": "m", "kaynak": "m/k", "kategori": "iade_iptal",
              "platform_koleksiyon": "iade", "metin": "Ürünü iade ettim para gelmedi."}]
    v = hazirla(kayit, {"x1": {"bolum": "test", "grup": 7}})
    assert v[0]["bolum"] == "test" and v[0]["grup"] == 7


def test_hazirla_maskeler_ve_alanlari_doldurur():
    kayitlar = [{"id": str(i), "marka": "trendyol", "kaynak": "trendyol/iade", "kategori": "iade_iptal",
                 "platform_koleksiyon": "iade",
                 "metin": f"Trendyol siparişim {i} iade edilmedi, numaram 0532 123 45 67 ({'x' * i})"}
                for i in range(40)]
    v = hazirla(kayitlar)
    assert all("0532" not in r["metin"] and "[TELEFON]" in r["metin"] for r in v)
    assert all("Trendyol" in r["metin"] and "Trendyol" not in r["metin_markasiz"] for r in v)
    assert {r["bolum"] for r in v} <= {"train", "dev", "test"}


def test_tfidf_model_kaydet_yukle_ayni_tahmin(tmp_path):
    from sikayet.model_tfidf import TfidfLR, model_kaydet, model_yukle
    metin = ["kargo gelmedi kurye yok", "kargo gecikti şube kapalı", "fatura yüksek geldi ücret",
             "faturama ücret yansıdı", "kargo kayboldu takip yok", "fatura ücreti fazla"]
    m = TfidfLR(1.0).fit(metin, ["k", "k", "f", "f", "k", "f"])
    yol = tmp_path / "m" / "model.joblib"
    model_kaydet(m, yol)
    assert model_yukle(yol=yol).predict(metin) == m.predict(metin)
