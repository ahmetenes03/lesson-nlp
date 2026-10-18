import pytest
import requests

from sikayet.istemci import NazikIstemci, Robots, RobotsEngeli

# Şikayetvar robots.txt'sinin (2026-10-18) ilgili kuralları, kısaltılmış.
ROBOTS = """
User-agent: Googlebot-Image
Disallow: /

User-agent: *
Disallow: /member/
Disallow: /sikayet/detay/
Disallow: /*/*/*/*
Disallow: *?*
Disallow: /*k=
Allow: /*?page*
"""


@pytest.mark.parametrize("url,beklenen", [
    ("https://www.sikayetvar.com/trendyol", True),
    ("https://www.sikayetvar.com/trendyol/iade", True),
    ("https://www.sikayetvar.com/trendyol/iade?page=7", True),        # Allow daha uzun
    ("https://www.sikayetvar.com/trendyol/kargom-gelmedi", True),     # detay: 2 segment
    ("https://www.sikayetvar.com/sikayet/detay/123", False),
    ("https://www.sikayetvar.com/a/b/c/d", False),                    # 4+ segment
    ("https://www.sikayetvar.com/trendyol?k=iade", False),            # sorgu
    ("https://www.sikayetvar.com/member/ayarlar", False),
])
def test_robots_jokerler_ve_en_uzun_eslesme(url, beklenen):
    assert Robots(ROBOTS).izinli(url) is beklenen


def test_robots_baska_ua_grubu_bizi_baglamaz():
    assert Robots("User-agent: Googlebot\nDisallow: /\n").izinli("https://x.com/a")


class SahteYanit:
    def __init__(self, kod, metin=""):
        self.status_code = kod
        self.text = metin
        self.content = metin.encode("utf-8")


class SahteOturum:
    def __init__(self, yanitlar):
        self.yanitlar = yanitlar  # url -> SahteYanit | Exception
        self.headers = {}
        self.istekler = []

    def get(self, url, **_):
        self.istekler.append(url)
        y = self.yanitlar[url]
        if isinstance(y, Exception):
            raise y
        return y


class Saat:
    def __init__(self):
        self.t = 0.0
        self.uykular = []

    def __call__(self):
        return self.t

    def uyu(self, sn):
        self.uykular.append(sn)
        self.t += sn


def istemci(yanitlar, saat=None):
    saat = saat or Saat()
    return NazikIstemci(bekleme_sn=3.0, oturum=SahteOturum(yanitlar), uyku=saat.uyu, saat=saat,
                        rastgele=lambda: 0.5), saat


R = "https://www.sikayetvar.com/robots.txt"
U = "https://www.sikayetvar.com/trendyol/iade"


def test_robots_okunamazsa_hic_istek_atilmaz_fail_closed():
    i, _ = istemci({R: SahteYanit(503), U: SahteYanit(200, "x")})
    with pytest.raises(RobotsEngeli):
        i.getir(U)
    assert U not in i.oturum.istekler


def test_robots_ag_hatasi_da_fail_closed():
    i, _ = istemci({R: requests.ConnectionError("yok")})
    with pytest.raises(RobotsEngeli):
        i.getir(U)


def test_kapali_url_istenmez():
    kapali = "https://www.sikayetvar.com/sikayet/detay/1"
    i, _ = istemci({R: SahteYanit(200, ROBOTS), kapali: SahteYanit(200, "x")})
    with pytest.raises(RobotsEngeli):
        i.getir(kapali)
    assert kapali not in i.oturum.istekler


def test_istekler_arasi_bekleme_ve_404():
    yok = "https://www.sikayetvar.com/trendyol/yok"
    i, saat = istemci({R: SahteYanit(200, ROBOTS), U: SahteYanit(200, "çğüş"), yok: SahteYanit(404)})
    assert i.getir(U) == "çğüş"
    assert i.getir(yok) is None
    # robots → U → yok: her ara en az 3 + 0.5 sn
    assert saat.uykular == [3.5, 3.5]


def test_429_geri_cekilip_tekrar_dener():
    class Sirali(SahteOturum):
        def get(self, url, **kw):
            if url == U and U not in self.istekler:
                self.istekler.append(url)
                return SahteYanit(429)
            return super().get(url, **kw)

    saat = Saat()
    i = NazikIstemci(bekleme_sn=3.0, oturum=Sirali({R: SahteYanit(200, ROBOTS), U: SahteYanit(200, "ok")}),
                     uyku=saat.uyu, saat=saat, rastgele=lambda: 0.0)
    assert i.getir(U) == "ok"
    assert 30 in saat.uykular


def test_yonlendirme_takip_edilmez():
    i, _ = istemci({R: SahteYanit(200, ROBOTS), U: SahteYanit(308)})
    assert i.getir(U) is None
