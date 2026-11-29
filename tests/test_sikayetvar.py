"""Ayrıştırıcı testleri — tamamen sentetik HTML (gerçek şikayet / kişi verisi yok)."""
import json

from sikayet import sikayetvar as sv


def kart(href, baslik="Başlık", etiket="/ornek-kargo/teslim"):
    return (
        '<article class="x" data-ga-element="Complaint_Card">'
        f'<h3><a href="{href}">{baslik}</a></h3>'
        '<header><a href="/uye/ayse-1"><span class="font-bold">Ayşe</span></a></header>'
        '<div class="selection-share"><p>Kısa önizleme<span>...</span></p></div>'
        f'<a data-ga-element="Collection_Name_Button" href="{etiket}">#teslim</a>'
        "</article>"
    )


LISTE = (
    "<html><body>"
    '<nav><a href="/ornek-kargo/teslim">Teslim</a><a href="/ornek-kargo/teslim-suresi">Teslim Süresi</a>'
    '<a href="/ornek-kargo/musteri-hizmetleri">MH</a><a href="/baska-marka/iade">x</a></nav>'
    + kart("/ornek-kargo/kargom-uc-gundur-dagitimda-bekliyor-ve-gelmiyor")
    + kart("/ornek-kargo/sube-kargomu-teslim-etmedi-ve-yanlis-bilgi-verdi?utm=1")
    + kart("/ornek-kargo/kargom-uc-gundur-dagitimda-bekliyor-ve-gelmiyor")  # tekrar
    + kart("/baska-marka/bu-baska-markaya-ait-bir-sikayet-basligi")
    + "</body></html>"
)


def detay_html(paragraflar, koleksiyon="teslim", ld=True, ld_metin=None, once_benzer=False):
    # Gerçek sitede JSON-LD "text" alanı gövdenin kesik başıdır.
    if ld_metin is None:
        ld_metin = paragraflar[0][:30] if paragraflar and paragraflar[0].strip() else ""
    ld_json = {
        "@type": "WebPage",
        "mainEntity": {
            "@type": "DiscussionForumPosting",
            "headline": "Kargom Teslim Edilmedi",
            "datePublished": "2026-10-17T17:45:50+03:00",
            "author": {"@type": "Person", "name": "Ayşe", "url": "https://www.sikayetvar.com/uye/ayse-1"},
            "text": ld_metin,
        },
        "breadcrumb": {"itemListElement": [
            {"position": 1, "item": {"@id": "https://www.sikayetvar.com"}},
            {"position": 2, "item": {"@id": "https://www.sikayetvar.com/ornek-kargo"}},
        ]},
    }
    oge = ld_json["breadcrumb"]["itemListElement"]
    if koleksiyon:  # None → gerçek sayfadaki gibi koleksiyonsuz, 3 elemanlı breadcrumb
        oge.append({"position": 3, "item": {"@id": f"https://www.sikayetvar.com/ornek-kargo/{koleksiyon}"}})
    oge.append({"position": len(oge) + 1,
                "item": {"@id": "https://www.sikayetvar.com/ornek-kargo/kargom-teslim-edilmedi"}})
    script = f'<script type="application/ld+json">{json.dumps(ld_json, ensure_ascii=False)}</script>' if ld else ""
    govde = "".join(f"<p><span>{p}</span></p>" for p in paragraflar)
    benzer = '<div class="selection-share"><p>Benzer şikayet — alınmamalı</p></div>' if once_benzer else ""
    return (
        f"<html><head>{script}</head><body>"
        '<header><span class="font-bold">Ayşe</span></header>'
        # Gerçek sayfadaki gibi: ilk selection-share başlıktır, <p> içermez.
        '<div class="selection-share relative"><h1>Kargom Teslim Edilmedi</h1></div>'
        f"{benzer}"
        f'<div class="selection-share relative"><div class="mt-4">{govde}</div></div>'
        '<div class="selection-share"><p>Firma cevabı — alınmamalı</p></div>'
        "</body></html>"
    )


def test_liste_url_sayfalama():
    assert sv.liste_url("ornek-kargo/teslim", 1) == "https://www.sikayetvar.com/ornek-kargo/teslim"
    assert sv.liste_url("ornek-kargo/teslim", 3) == "https://www.sikayetvar.com/ornek-kargo/teslim?page=3"


def test_sikayet_linkleri_tekil_sirali_ve_markaya_ait():
    assert sv.sikayet_linkleri(LISTE, "ornek-kargo") == [
        "https://www.sikayetvar.com/ornek-kargo/kargom-uc-gundur-dagitimda-bekliyor-ve-gelmiyor",
        "https://www.sikayetvar.com/ornek-kargo/sube-kargomu-teslim-etmedi-ve-yanlis-bilgi-verdi",
    ]


def test_koleksiyonlar_sikayet_basliklarini_ve_baska_markayi_disarida_birakir():
    assert sv.koleksiyonlar(LISTE, "ornek-kargo") == ["musteri-hizmetleri", "teslim", "teslim-suresi"]


def test_detay_tam_metin_ilk_govdeden_ve_breadcrumb_koleksiyonu():
    d = sv.sikayet_detay(detay_html(["Birinci paragraf.", "İkinci   paragraf."]))
    assert d == {
        "baslik": "Kargom Teslim Edilmedi",
        "metin": "Birinci paragraf.\n\nİkinci paragraf.",
        "tarih": "2026-10-17T17:45:50+03:00",
        "marka": "ornek-kargo",
        "koleksiyon": "teslim",
    }


def test_detay_govde_ld_kesik_metniyle_eslesen_bloktan_alinir():
    html = detay_html(["Asıl şikayet metni burada başlıyor ve devam ediyor.", "Devamı."],
                      ld_metin="Asıl şikayet metni burada başlıyor ve", once_benzer=True)
    assert sv.sikayet_detay(html)["metin"].startswith("Asıl şikayet")


def test_detay_koleksiyonsuz_breadcrumb_markayi_koleksiyon_sanmaz():
    d = sv.sikayet_detay(detay_html(["Metin."], koleksiyon=None))
    assert d["marka"] == "ornek-kargo" and d["koleksiyon"] == ""


def test_detay_ld_metni_hicbir_blokla_eslesmezse_none():
    # Gövde yok, yalnızca "benzer şikayetler" önizlemesi var → yanlış metin almak yerine None.
    html = detay_html([], ld_metin="Asıl şikayet metni burada başlıyor ve", once_benzer=True)
    assert sv.sikayet_detay(html) is None


def test_detay_kullanici_bilgisi_icermez():
    d = sv.sikayet_detay(detay_html(["Metin."]))
    assert "Ayşe" not in json.dumps(d, ensure_ascii=False)
    assert not {"yazar", "author", "uye"} & set(d)


def test_detay_metin_yoksa_none():
    assert sv.sikayet_detay("<html><body><p>yok</p></body></html>") is None
    assert sv.sikayet_detay(detay_html(["   "])) is None


def test_detay_ld_yoksa_metin_yine_alinir_koleksiyon_bos():
    d = sv.sikayet_detay(detay_html(["Metin."], ld=False))
    assert d["metin"] == "Metin." and d["koleksiyon"] == ""
