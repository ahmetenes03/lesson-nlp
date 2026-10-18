"""Nazik HTTP istemcisi: robots.txt'ye uyar (fail-closed), istekler arası bekler, geri çekilir."""
from __future__ import annotations

import logging
import random
import re
import time
from urllib.parse import urlparse

import requests

log = logging.getLogger(__name__)

KULLANICI_AJANI = "lesson-nlp-akademik/0.1 (universite ogrenci projesi; dusuk hizli toplama)"


class RobotsEngeli(Exception):
    """URL robots.txt tarafından kapalı ya da robots.txt okunamadı."""


class Robots:
    """`User-agent: *` grubunu uygular; * ve $ jokerleri, en uzun eşleşme kazanır (eşitlikte Allow).

    Python'ın urllib.robotparser'ı orta-yol jokerlerini (/*/*/*/*) desteklemediği için kendimiz yazdık.
    """

    def __init__(self, metin: str):
        self.kurallar: list[tuple[bool, str, re.Pattern]] = []
        grup_bizim = False
        onceki_ua = False
        for satir in metin.splitlines():
            satir = satir.split("#", 1)[0].strip()
            if ":" not in satir:
                continue
            alan, deger = (s.strip() for s in satir.split(":", 1))
            alan = alan.lower()
            if alan == "user-agent":
                # Ardışık user-agent satırları aynı gruba aittir.
                grup_bizim = (grup_bizim and onceki_ua) or deger == "*"
                onceki_ua = True
                continue
            onceki_ua = False
            if grup_bizim and alan in ("allow", "disallow") and deger:
                self.kurallar.append((alan == "allow", deger, self._derle(deger)))

    @staticmethod
    def _derle(desen: str) -> re.Pattern:
        son = desen.endswith("$")
        govde = desen[:-1] if son else desen
        rx = "".join(".*" if c == "*" else re.escape(c) for c in govde)
        return re.compile(rx + ("$" if son else ""))

    def izinli(self, url: str) -> bool:
        p = urlparse(url)
        yol = (p.path or "/") + (f"?{p.query}" if p.query else "")
        en_iyi: tuple[int, bool] | None = None
        for izin, desen, rx in self.kurallar:
            if rx.match(yol):
                aday = (len(desen), izin)
                if en_iyi is None or aday > en_iyi:  # uzun olan; eşitse True (Allow) > False
                    en_iyi = aday
        return True if en_iyi is None else en_iyi[1]


class NazikIstemci:
    def __init__(
        self,
        bekleme_sn: float = 3.0,
        oturum: requests.Session | None = None,
        uyku=time.sleep,
        saat=time.monotonic,
        rastgele=random.random,
        deneme: int = 3,
    ):
        self.bekleme_sn = bekleme_sn
        self.oturum = oturum or requests.Session()
        self.oturum.headers["User-Agent"] = KULLANICI_AJANI
        self._uyku, self._saat, self._rastgele = uyku, saat, rastgele
        self.deneme = deneme
        self._robots: dict[str, Robots] = {}
        self._son_istek: float | None = None

    def _bekle(self) -> None:
        if self._son_istek is not None:
            hedef = self._son_istek + self.bekleme_sn + self._rastgele()
            kalan = hedef - self._saat()
            if kalan > 0:
                self._uyku(kalan)
        self._son_istek = self._saat()

    def _robots_al(self, url: str) -> Robots:
        p = urlparse(url)
        kok = f"{p.scheme}://{p.netloc}"
        if kok not in self._robots:
            self._bekle()
            try:
                r = self.oturum.get(f"{kok}/robots.txt", timeout=20)
            except requests.RequestException as e:
                raise RobotsEngeli(f"robots.txt okunamadı: {e}") from e
            if r.status_code != 200:
                raise RobotsEngeli(f"robots.txt okunamadı: HTTP {r.status_code}")
            self._robots[kok] = Robots(r.text)
        return self._robots[kok]

    def getir(self, url: str) -> str | None:
        """Sayfa HTML'i; 404'te None. robots kapalıysa RobotsEngeli."""
        if not self._robots_al(url).izinli(url):
            raise RobotsEngeli(f"robots.txt kapalı: {url}")
        for i in range(1, self.deneme + 1):
            self._bekle()
            try:
                r = self.oturum.get(url, timeout=30, allow_redirects=False)
            except requests.RequestException as e:
                log.warning("ağ hatası (%s/%s) %s: %s", i, self.deneme, url, e)
                self._uyku(10 * i)
                continue
            if r.status_code == 200:
                # Site UTF-8; başlıkta charset yoksa requests ISO-8859-1 varsayar, ona güvenmiyoruz.
                return r.content.decode("utf-8", errors="replace")
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                log.warning("HTTP %s (%s/%s), geri çekiliyor: %s", r.status_code, i, self.deneme, url)
                self._uyku(30 * i)
                continue
            # 3xx dahil beklenmeyen her şey: takip etmiyoruz (yönlendirme robots dışına çıkabilir).
            log.warning("HTTP %s, atlandı: %s", r.status_code, url)
            return None
        raise RuntimeError(f"{self.deneme} denemede alınamadı: {url}")
