"""Şikayetvar sayfalarını ayrıştıran saf fonksiyonlar (ağ erişimi yok).

Yapı (2026-10-18 itibarıyla gözlendi):
- Marka / koleksiyon liste sayfası: /<marka>[/<koleksiyon>][?page=N]
  Her şikayet bir <article data-ga-element="Complaint_Card">; başlık linki h3 > a.
- Detay sayfası: /<marka>/<baslik-slug>
  Tam metin ilk div.selection-share içindeki <p>'lerde; JSON-LD WebPage'de
  başlık, tarih ve breadcrumb (Ana Sayfa > Marka > Koleksiyon > Şikayet).
Kullanıcı adı / profil bilgisi bilerek ALINMAZ.
"""
from __future__ import annotations

import json
import re
from urllib.parse import urlparse

from bs4 import BeautifulSoup

BASE = "https://www.sikayetvar.com"
_SLUG = re.compile(r"^[a-z0-9-]+$")


def liste_url(kaynak: str, sayfa: int) -> str:
    """kaynak = 'marka/koleksiyon' ya da 'marka'."""
    url = f"{BASE}/{kaynak}"
    return url if sayfa <= 1 else f"{url}?page={sayfa}"


def sikayet_linkleri(html: str, marka: str) -> list[str]:
    """Liste sayfasındaki şikayet kartlarının tam URL'leri (sıralı, tekil)."""
    soup = BeautifulSoup(html, "html.parser")
    gorulen: dict[str, None] = {}
    for kart in soup.select('article[data-ga-element="Complaint_Card"]'):
        a = kart.select_one("h3 a[href]")
        if not a:
            continue
        href = a["href"].split("?")[0]
        parcalar = href.strip("/").split("/")
        if len(parcalar) == 2 and parcalar[0] == marka:
            gorulen[BASE + href] = None
    return list(gorulen)


def koleksiyonlar(html: str, marka: str) -> list[str]:
    """Marka sayfasında görünen koleksiyon slug'ları (keşif amaçlı, insan gözden geçirir)."""
    soup = BeautifulSoup(html, "html.parser")
    sikayetler = {u.rsplit("/", 1)[1] for u in sikayet_linkleri(html, marka)}
    bulunan: set[str] = set()
    for a in soup.select("a[href]"):
        parcalar = a["href"].split("?")[0].strip("/").split("/")
        if len(parcalar) != 2 or parcalar[0] != marka:
            continue
        slug = parcalar[1]
        # Şikayet başlık slug'ları uzun; koleksiyonlar kısa (ör. "teslim-suresi").
        if slug in sikayetler or not _SLUG.match(slug) or slug.count("-") > 3:
            continue
        bulunan.add(slug)
    return sorted(bulunan)


def _webpage_ld(soup: BeautifulSoup) -> dict | None:
    for s in soup.select('script[type="application/ld+json"]'):
        try:
            veri = json.loads(s.string or "")
        except json.JSONDecodeError:
            continue
        adaylar = veri.get("@graph", [veri]) if isinstance(veri, dict) else veri
        for x in adaylar:
            if isinstance(x, dict) and x.get("@type") == "WebPage" and "mainEntity" in x:
                return x
    return None


def sikayet_detay(html: str) -> dict | None:
    """Detay sayfasından {baslik, metin, tarih, marka, koleksiyon}; metin yoksa None."""
    soup = BeautifulSoup(html, "html.parser")
    ld = _webpage_ld(soup) or {}
    ana = ld.get("mainEntity", {})

    # Sayfada birden çok div.selection-share var (başlık, gövde, yorumlar, benzer şikayetler).
    # Gövde: JSON-LD'deki kesik metinle başlayan <p>'li blok; bulunamazsa <p>'li ilk blok.
    bloklar = [b for b in soup.select("div.selection-share") if b.find("p")]
    if not bloklar:
        return None
    on_ek = " ".join(str(ana.get("text", "")).split())[:40]
    eslesen = [b for b in bloklar if on_ek and " ".join(b.get_text(" ").split()).startswith(on_ek)]
    if on_ek and not eslesen:
        # JSON-LD metni var ama hiçbir blokla eşleşmiyor: gövde bulunamadı. İlk <p>'li bloğa düşmek
        # "benzer şikayetler" önizlemelerini şikayet sanmaya yol açıyordu (2026-11-29: 55 kayıt).
        return None
    govde = eslesen[0] if eslesen else bloklar[0]
    # Paragraf içi boşluk/satır sonu tek boşluğa indirilir; paragraf sınırı "\n\n" ile korunur.
    paragraflar = [" ".join(p.get_text(" ").split()) for p in govde.find_all("p")]
    metin = "\n\n".join(p for p in paragraflar if p)
    if not metin:
        return None

    # Breadcrumb: Ana Sayfa > Marka [> Koleksiyon] > Şikayet. Koleksiyonu olmayan şikayette 3 eleman.
    ogeler = sorted(ld.get("breadcrumb", {}).get("itemListElement", []), key=lambda e: e.get("position", 0))
    yollar = [urlparse(e.get("item", {}).get("@id", "")).path.strip("/").split("/") for e in ogeler]
    marka = yollar[1][0] if len(yollar) >= 2 and yollar[1] != [""] else ""
    koleksiyon = yollar[-2][1] if len(yollar) >= 4 and len(yollar[-2]) == 2 else ""
    return {
        "baslik": ana.get("headline", ""),
        "metin": metin,
        "tarih": ana.get("datePublished", ""),
        "marka": marka,
        "koleksiyon": koleksiyon,  # platformun atadığı birincil koleksiyon (çoğu şikayette boş)
    }
