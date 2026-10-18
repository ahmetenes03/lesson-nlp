import json

from sikayet import sikayetvar as sv
from sikayet.topla import calistir
from tests.test_sikayetvar import detay_html, kart

B = sv.BASE


class SahteIstemci:
    """url -> html sözlüğü; bilinmeyen URL için None (404 gibi)."""

    def __init__(self, sayfalar):
        self.sayfalar = sayfalar
        self.istekler = []

    def getir(self, url):
        self.istekler.append(url)
        return self.sayfalar.get(url)


def site(n_sikayet, kaynak="ornek-kargo/teslim", sayfa_basi=3, koleksiyonsuz=(), metinsiz=()):
    marka, kol = kaynak.split("/")
    sayfalar = {}
    linkler = [f"/{marka}/sikayet-basligi-numara-{i:03d}-uzun-slug" for i in range(n_sikayet)]
    for s in range(0, n_sikayet, sayfa_basi):
        html = "".join(kart(h) for h in linkler[s:s + sayfa_basi])
        sayfalar[sv.liste_url(kaynak, s // sayfa_basi + 1)] = f"<html>{html}</html>"
    for i, h in enumerate(linkler):
        metin = ["  "] if i in metinsiz else [f"Şikayet metni {i}."]
        sayfalar[B + h] = detay_html(metin, koleksiyon=None if i in koleksiyonsuz else kol)
    return sayfalar


def config(hedef, kaynaklar=("ornek-kargo/teslim",)):
    return {"hedef_ornek": hedef, "kategoriler": {"kargo_teslimat": {"kaynaklar": list(kaynaklar)}}}


def satirlar(yol):
    return [json.loads(s) for s in yol.read_text(encoding="utf-8").splitlines()]


def test_hedefte_durur_ve_kayit_alanlari(tmp_path):
    cikti = tmp_path / "raw.jsonl"
    sayi = calistir(config(4), cikti, SahteIstemci(site(10)))
    kayitlar = satirlar(cikti)
    assert sayi["kargo_teslimat"] == 4 and len(kayitlar) == 4
    assert set(kayitlar[0]) == {"id", "url", "kaynak", "marka", "koleksiyon", "platform_koleksiyon",
                                "kategori", "baslik", "metin", "tarih"}
    assert kayitlar[0]["kategori"] == "kargo_teslimat" and kayitlar[0]["metin"] == "Şikayet metni 0."


def test_kaldigi_yerden_devam_eder_tekrar_indirmez(tmp_path):
    cikti = tmp_path / "raw.jsonl"
    sayfalar = site(10)
    calistir(config(4), cikti, SahteIstemci(sayfalar))
    ikinci = SahteIstemci(sayfalar)
    calistir(config(6), cikti, ikinci)
    kayitlar = satirlar(cikti)
    assert len(kayitlar) == 6 and len({k["url"] for k in kayitlar}) == 6
    indirilen_detaylar = [u for u in ikinci.istekler if "numara" in u]
    assert len(indirilen_detaylar) == 2  # yalnızca yeni olanlar


def test_etiket_kaynaktan_gelir_platform_koleksiyonu_ayrica_saklanir(tmp_path):
    cikti = tmp_path / "raw.jsonl"
    calistir(config(10), cikti, SahteIstemci(site(3, koleksiyonsuz={1})))
    kayitlar = satirlar(cikti)
    assert [k["kategori"] for k in kayitlar] == ["kargo_teslimat"] * 3
    assert [k["platform_koleksiyon"] for k in kayitlar] == ["teslim", "", "teslim"]


def test_metni_okunamayan_sikayet_atlanir(tmp_path):
    cikti = tmp_path / "raw.jsonl"
    calistir(config(10), cikti, SahteIstemci(site(5, metinsiz={1, 3})))
    assert [k["metin"] for k in satirlar(cikti)] == ["Şikayet metni 0.", "Şikayet metni 2.", "Şikayet metni 4."]


def test_ayni_sikayet_iki_kategoride_cikarsa_ilk_gelen_kazanir(tmp_path):
    cikti = tmp_path / "raw.jsonl"
    ortak = site(3, "ornek-kargo/teslim")
    ikinci = {sv.liste_url("ornek-kargo/iade", 1): ortak[sv.liste_url("ornek-kargo/teslim", 1)], **ortak}
    cfg = {"hedef_ornek": 10, "kategoriler": {
        "kargo_teslimat": {"kaynaklar": ["ornek-kargo/teslim"]},
        "iade_iptal": {"kaynaklar": ["ornek-kargo/iade"]},
    }}
    sayi = calistir(cfg, cikti, SahteIstemci(ikinci))
    assert sayi["kargo_teslimat"] == 3 and sayi["iade_iptal"] == 0
    assert len(satirlar(cikti)) == 3


def test_kota_kaynaklara_esit_bolunur(tmp_path):
    cikti = tmp_path / "raw.jsonl"
    sayfalar = {**site(10, "ornek-kargo/teslim"), **site(10, "diger-kargo/kurye")}
    calistir(config(6, ("ornek-kargo/teslim", "diger-kargo/kurye")), cikti, SahteIstemci(sayfalar))
    kaynaklar = [k["kaynak"] for k in satirlar(cikti)]
    assert kaynaklar.count("ornek-kargo/teslim") == 3 and kaynaklar.count("diger-kargo/kurye") == 3


def test_sayfalar_bitince_durur(tmp_path):
    cikti = tmp_path / "raw.jsonl"
    sayi = calistir(config(100), cikti, SahteIstemci(site(5)))
    assert sayi["kargo_teslimat"] == 5
