# Veri toplama yöntemi

> Öneri metninin istediği "toplama yöntemi belgelenecek" maddesinin karşılığı. Ham veri repoda yoktur.

## Kaynak
Şikayetvar (sikayetvar.com) üzerindeki kamuya açık şikayet sayfaları. Kaynak listesi ve kategori eşlemesi `config/kaynaklar.yaml` dosyasında, gerekçesi `docs/kategoriler.md` dosyasında.

## Kurallar ve koşullar (2026-10-18 kontrolü)
- **robots.txt** (`User-agent: *`) kurallarına uyulur. Toplayıcı her isteği bu kurallara göre denetler. robots.txt okunamazsa hiç istek atılmaz (fail-closed). Kullanılan yollar şunlar: marka/koleksiyon liste sayfaları (`/marka/koleksiyon`, `?page=N`) ve şikayet detay sayfaları (`/marka/baslik-slug`). Kapalı yollara gidilmez: `/sikayet/detay/`, 4 ve daha fazla segmentli yollar, `?page` dışındaki sorgu parametreli URL'ler.
- **Kullanım şartları** (üyelik sözleşmesi) otomatik toplamayı açıkça düzenlemiyor. İçeriğin yeniden dağıtılmasına izin veren bir hüküm de yok. Bu yüzden ham metin yayımlanmaz. Repo, rapor ve sunumlarda yalnızca toplu istatistikler ve maskelenmiş kısa örnekler yer alır.
- **Nazik toplama:** istekler arasında en az 3 sn, üstüne 0–1 sn rastgele bekleme var; aynı anda tek istek atılır. 429/5xx yanıtlarında geri çekilinir. Yönlendirmeler takip edilmez. User-Agent'ta projenin akademik amaçlı olduğu yazar.

## Toplanan alanlar
`id, url, kaynak, marka, koleksiyon, platform_koleksiyon, kategori, baslik, metin, tarih`

Bilerek **toplanmayanlar:** kullanıcı adı ve profil, firma cevapları, yorumlar, görseller.

## Kişisel veri
- Metinlerde isim, telefon, sipariş/gönderi kodu gibi bilgiler olabiliyor. Bunlar modele girmeden önce maskelenecek (sıradaki dilim). Firma ve marka adları da maskelenecek, çünkü kapsam gereği modele yalnızca metin verilir ve marka adı kısayol olarak kullanılabilir.
- Ham dosya (`data/raw/`) yalnızca ekip üyelerinin makinesinde durur ve git'e girmez. Proje bitince silinir.

## Çalıştırma
```bash
python -m sikayet.topla kesfet trendyol          # markanın koleksiyonlarını listele
python -m sikayet.topla calistir                 # config'e göre topla → data/raw/sikayetvar.jsonl
python -m sikayet.topla calistir --hedef 50 --kategori iade_iptal   # küçük deneme
```
Yarıda kesilirse aynı komutla kaldığı yerden devam eder. Tahmini süre: kategori başına 600 örnekle toplam ~6.600 kayıt, istek başına ~3,5 sn, yaklaşık 7 saat.
