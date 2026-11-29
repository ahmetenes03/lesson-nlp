"""Maskeleme testleri — sentetik örnekler (gerçek kişi verisi yok)."""
import pytest

from sikayet.maske import maskele_kisisel, maskele_marka


@pytest.mark.parametrize("girdi,beklenen", [
    ("Bana ornek.kisi@mail.com adresinden yazın", "Bana [EPOSTA] adresinden yazın"),
    ("Numaram 0532 123 45 67, arayın", "Numaram [TELEFON], arayın"),
    ("Numaram 05321234567", "Numaram [TELEFON]"),
    ("+90 532 123 45 67 hattım", "[TELEFON] hattım"),
    ("Müşteri hizmetleri 444 1 234 açılmıyor", "Müşteri hizmetleri [TELEFON] açılmıyor"),
    ("TC kimlik 12345678901 ile", "TC kimlik [NO] ile"),
    ("Gönderi kodu d1647766374 olan kargo", "Gönderi kodu [NO] olan kargo"),
    ("Sipariş no 123456789 hâlâ gelmedi", "Sipariş no [NO] hâlâ gelmedi"),
    ("IBAN TR12 0006 1000 0000 1234 5678 90 hesabıma", "IBAN [IBAN] hesabıma"),
    ("kart 4543 1234 5678 9012 ile ödedim", "kart [KART] ile ödedim"),
    ("Sayın Ayşe Yılmaz, merhaba", "Sayın [AD], merhaba"),
    ("Kurye Mehmet Bey kapıya gelmedi", "Kurye [AD] Bey kapıya gelmedi"),
    ("detay için https://ornek.com/abc bakın", "detay için [URL] bakın"),
    ("Kargo takip numaram 9070 8474 2951'dir.", "Kargo takip numaram [NO]'dir."),
    ("harcama itiraz numaram 1295887, kartım", "harcama itiraz numaram [NO], kartım"),
    ("provizyon numarası 882551 ve", "provizyon numarası [NO] ve"),
    ("adresim e**********@gmail.com’dur.", "adresim [EPOSTA]’dur."),
    ("Hesabım k***@hotmail.com adresine", "Hesabım [EPOSTA] adresine"),
    ("adresim K**@Yandex. Az, kayıtlı", "adresim [EPOSTA], kayıtlı"),
])
def test_kisisel_veri_maskelenir(girdi, beklenen):
    assert maskele_kisisel(girdi) == beklenen


@pytest.mark.parametrize("korunur", [
    "17.10.2026 tarihinde 2 gün gecikti",
    "1500 TL iade edilmedi",
    "Saat 11.53 ve 15.19'da dağıtımda",
    "3 kez aradım, 45 dakika bekledim",
])
def test_tarih_tutar_saat_korunur(korunur):
    assert maskele_kisisel(korunur) == korunur


@pytest.mark.parametrize("girdi,beklenen", [
    ("Trendyol'dan aldığım ürün", "[MARKA] aldığım ürün"),
    ("Yurtiçi Kargo şubesi", "[MARKA] şubesi"),
    ("yurtici kargo'ya verdim", "[MARKA] verdim"),
    ("Türk Telekom faturası", "[MARKA] faturası"),
    ("Turkcell Superonline hattım", "[MARKA] [MARKA] hattım"),
    ("Hepsiburada ve Getir siparişi", "[MARKA] ve [MARKA] siparişi"),
    ("Arçelik buzdolabım", "[MARKA] buzdolabım"),
    ("Ypro aboneliğim iptal olmuyor", "[MARKA] aboneliğim iptal olmuyor"),
    ("HepsiPay üyelik ücreti", "[MARKA] üyelik ücreti"),
    ("Yemekpay adı altında kesinti", "[MARKA] adı altında kesinti"),
    ("Yapı Kredi kartımla ödedim", "[MARKA] kartımla ödedim"),
    ("Türkcell ev internetim", "[MARKA] ev internetim"),
    ("TTNET’in otomatik ödeme talimatı", "[MARKA] otomatik ödeme talimatı"),
])
def test_marka_maskelenir(girdi, beklenen):
    assert maskele_marka(girdi) == beklenen


@pytest.mark.parametrize("korunur", [
    "Paketi getirmediler",          # 'getir' fiil kökü, marka değil
    "garantisi devam ediyor",       # 'garanti' kelimesi... marka sayılır mı? aşağıdaki not
])
def test_marka_benzeri_kelimeler(korunur):
    # 'getirmediler' korunmalı. 'garantisi' Garanti BBVA ile çakışır; bilinen sınır,
    # ürün garantisi metinlerinde [MARKA] olur. Bu test sınırı belgeler.
    sonuc = maskele_marka(korunur)
    if korunur.startswith("Paketi"):
        assert sonuc == korunur
    else:
        assert sonuc == "[MARKA] devam ediyor"
