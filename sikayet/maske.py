"""Kişisel veri ve marka maskeleme — modele ya da etiketleyiciye giden her metin buradan geçer.

Kural tek yerde yaşar (AGENTS.md): eğitim, test ve etiketleme aynı fonksiyonları kullanır.
Sınır: isimler yalnızca hitap kalıplarıyla yakalanır (Sayın X, X Bey/Hanım); serbest isim tespiti yok.
"""
from __future__ import annotations

import re

# Sıra önemli: geniş kalıplar (e-posta, URL, IBAN) dar kalıplardan (rakam dizileri) önce.
_PII = [
    # Yıldızlı yazım da: sitenin yarı maskelediği adresler (e*****@gmail.com) tamamen maskelenir.
    # Alan adında boşluklu yazım da ("K**@Yandex. Az") yakalanır.
    ("[EPOSTA]", re.compile(r"(?<![\w.+*-])[\w.+*-]+@[\w-]+(?:\.\s?[\w-]+)+\b")),
    ("[URL]", re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)),
    ("[IBAN]", re.compile(r"\bTR\s?\d{2}(?:\s?\d{4}){5}\s?\d{2}\b", re.IGNORECASE)),
    ("[KART]", re.compile(r"\b\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{4}\b")),
    # Cep (05xx...), sabit/0850 ve +90 biçimleri; aralarda boşluk, tire, nokta olabilir.
    # Başta \b şart: aksi halde 11 haneli TC numarasının son 10 hanesi telefon sanılır.
    ("[TELEFON]", re.compile(r"(?:\+90[\s.-]?|\b0[\s.-]?|\b)\(?[2-58]\d{2}\)?[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}\b")),
    ("[TELEFON]", re.compile(r"\b444[\s.-]?\d[\s.-]?\d{3}\b")),
    # Boşluklu rakam grupları (en az 3 grup, toplam 10+ hane): "9070 8474 2951" gibi takip no.
    ("[NO]", re.compile(r"\b\d{3,4}(?: \d{3,4}){2,}\b")),
    # 8+ haneli saf sayı: TC kimlik, sipariş/gönderi/abone no.
    ("[NO]", re.compile(r"\b\d{8,}\b")),
    # Harf+rakam karışık 6+ karakterlik kod: takip kodu, sipariş kodu, model kodu.
    ("[NO]", re.compile(r"\b(?=[A-Za-z0-9-]*\d)(?=[A-Za-z0-9-]*[A-Za-z])[A-Za-z0-9-]{6,}\b")),
]

_BUYUK = "A-ZÇĞİÖŞÜ"
_KUCUK = "a-zçğıöşü"
_AD = rf"[{_BUYUK}][{_KUCUK}]+(?:\s[{_BUYUK}][{_KUCUK}]+)?"
_ISIM = [
    re.compile(rf"\b(Sayın|Sn\.?)\s+{_AD}"),
    # "X Bey/Hanım" için tek kelime: "Kurye Mehmet Bey"de "Kurye" isim değildir.
    re.compile(rf"\b[{_BUYUK}][{_KUCUK}]+(?=\s+(?:Bey|Hanım|bey|hanım)\b)"),
]


# "no/numara/kodu" sözcüğünden sonra gelen 5-7 haneli sayı (itiraz no, provizyon no); sözcük korunur.
_NUMARA_SONRASI = re.compile(
    r"\b(no|No|NO|numaram|numarası|numarasi|numara|kodu|kodum)(:?\s)\d{5,7}\b"
)


def maskele_kisisel(metin: str) -> str:
    for etiket, rx in _PII:
        metin = rx.sub(etiket, metin)
    metin = _NUMARA_SONRASI.sub(r"\1\2[NO]", metin)
    metin = _ISIM[0].sub(lambda m: f"{m.group(1)} [AD]", metin)
    metin = _ISIM[1].sub("[AD]", metin)
    return metin


# Toplanan markalar + metinlerde sık geçen rakip/ilgili markalar. Ekler (Trendyol'dan,
# Turkcell'e) kalıbın sonundaki \w* ve kesme işaretiyle birlikte yutulur.
MARKALAR = [
    r"yurt\s?i[çc]i(?:\s+kargo)?", r"aras(?:\s+kargo)", r"mng(?:\s+kargo)?", r"ptt(?:\s+kargo)?",
    r"s[üu]rat(?:\s+kargo)", r"hepsijet", r"trendyol(?:\s?express|\s?go)?", r"hepsi\s?burada",
    r"yemek\s?sepeti", r"getir(?:\s?yemek|\s?büyük|\s?çarşı)?(?=\W|$)", r"amazon", r"n11",
    r"turkcell", r"superonline", r"s[üu]perbox", r"vodafone", r"t[üu]rk\s?telekom", r"t[üu]rksat",
    r"samsung", r"ar[çc]elik", r"beko", r"pegasus", r"ajet", r"t[üu]rk\s?hava\s?yollar[ıi]", r"thy",
    r"sunexpress", r"garanti(?:\s?bbva|\s?bankas[ıi])?", r"bbva", r"teknosa", r"migros",
    # Alt markalar ve ödeme markaları (2026-11-29 taraması: Ypro 163, HepsiPay 90, Yemekpay 33 kayıtta
    # açık kalmıştı; marka kısayolu deneyini bozarlar).
    r"t[üu]rkcell", r"ypro", r"y\s?pro(?=\W)", r"hepsi\s?pay", r"hepsıpay", r"yemek\s?pay", r"masterpass",
    r"papara", r"yap[ıi]\s?kredi", r"akbank", r"ziraat(?:\s?bankas[ıi])?", r"vak[ıi]f\s?bank",
    r"i̇?[şs]\s?bankas[ıi]", r"qnb(?:\s?finansbank)?", r"enpara", r"fibabanka", r"denizbank", r"halkbank",
    r"ttnet",  # Türk Telekom alt markası (örneklem kontrolünde 23 kayıtta açık kaldığı görüldü)
]
_MARKA_RX = re.compile(
    r"\b(?:" + "|".join(MARKALAR) + r")\w*(?:['’]\w+)?", re.IGNORECASE
)


def maskele_marka(metin: str) -> str:
    return _MARKA_RX.sub("[MARKA]", metin)
