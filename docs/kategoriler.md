# Kategori şeması — TASLAK

> Durum: ajan taslağı (2026-10-18). Ekip tartışıp onaylayınca "TASLAK" kaldırılır ve karar `docs/kararlar.md`'ye yazılır.
> Makine okunur hali: `config/kaynaklar.yaml`.

## Etiketleme yaklaşımı
Şikayetvar'da her marka sayfasında platformun kendi alt başlıkları ("koleksiyon") bulunur: `/trendyol/iade`, `/turkcell/fatura` gibi. Her şikayet bir koleksiyona bağlıdır. Detay sayfasının breadcrumb'ında da bu koleksiyon yazar.

**Kategori = (marka, koleksiyon) çiftinin bizim şemamıza eşlenmiş hali.** Bu bir *zayıf etiket* (weak label) ve gürültülü.

**Gözlem (2026-10-18, canlı deneme):** Koleksiyon sayfası katı bir etiket filtresi değil, konu araması gibi davranıyor. `yurtici-kargo/musteri-hizmetleri` sayfasındaki 24 kartın hiçbiri `musteri-hizmetleri` etiketli değildi; 13'ü `teslim` etiketliydi. Buna karşın `trendyol/iade` ve `superonline/ariza` sayfalarından alınan 5'er örneğin başlıklarının hepsi konuyla uyumluydu; `turkcell/fatura` sayfasında 5 örneğin 3'ü uyumluydu. Bu yüzden her kayıtta iki alan tutuluyor:
- `kategori`: şikayetin bulunduğu kaynak sayfadan gelen etiket (zayıf).
- `platform_koleksiyon`: platformun şikayete atadığı birincil koleksiyon (boş olabilir). Daha kesin ama her şikayette yok.

Hangisinin kullanılacağına ya da ikisinin birleştirilmesine ilk toplu veri geldikten sonra, örneklem kontrolüyle karar verilecek. **Müşteri hizmetleri** kategorisi en gürültülü aday: bu sayfalardaki şikayetler müşteri hizmetlerinden bahsediyor ama asıl konuları çoğunlukla teslimat.

Ayrıca:
- Her kategoriden rastgele 50 örnek elle kontrol edilir. Doğru etiket oranı rapora yazılır.
- Test kümesinin etiketleri elle doğrulanır. Böylece modeller gürültülü değil, temiz etiketle karşılaştırılır.

Kategori ile marka arasında **kısayol riski** var. Örneğin `ulasim_seyahat` yalnızca Pegasus'tan gelirse model "Pegasus = ulaşım" öğrenebilir. Önlemler:
- Marka ve firma adları maskelenir. Bu zaten kapsamda var: firma adı modele verilmez.
- Her kategori mümkün olduğunca 2+ markadan beslenir.
- Hata analizinde "marka sızıntısı" ayrı bir hata türü olarak bakılır.

## Kategoriler (11)
| # | Anahtar | Ad | Öneri metnindeki karşılığı | Kaynak markalar |
|---|---|---|---|---|
| 1 | kargo_teslimat | Kargo / Teslimat | kargo/teslimat | Yurtiçi, Aras, Trendyol, Hepsiburada |
| 2 | iade_iptal | İade / İptal / Değişim | iade/iptal | Trendyol, Hepsiburada, Yemeksepeti, Getir |
| 3 | fatura_ucretlendirme | Fatura / Ücretlendirme | fatura/ücretlendirme | Turkcell, Vodafone, Türk Telekom, Superonline, Getir |
| 4 | musteri_hizmetleri | Müşteri Hizmetleri | müşteri hizmetleri | Yurtiçi (**eksik**: başka marka bulunmalı) |
| 5 | teknik_ariza_hizmet | Teknik Arıza / Hizmet Kesintisi | teknik arıza | Superonline, Türk Telekom, Turkcell |
| 6 | urun_ariza_kalite | Ürün Arızası / Kalitesi | ürün kalitesi | Arçelik, Samsung |
| 7 | kampanya_indirim | Kampanya / İndirim / Kupon | — (yeni) | Trendyol, Hepsiburada, Yemeksepeti, Getir, Turkcell |
| 8 | abonelik_taahhut | Abonelik / Taahhüt / Tarife | — (yeni) | Türk Telekom, Vodafone, Superonline, Turkcell |
| 9 | hesap_uygulama | Hesap / Üyelik / Uygulama | — (yeni) | Trendyol, Hepsiburada, Yemeksepeti, Yurtiçi |
| 10 | odeme_bankacilik | Ödeme / Kart / Bankacılık | — (yeni) | Garanti BBVA, Vodafone, Yemeksepeti |
| 11 | ulasim_seyahat | Ulaşım / Seyahat | — (yeni) | Pegasus (**tek marka**) |

Tabloda 11 satır var; öneri metni 10–15 kategori diyor. İstenirse `siparis` (eksik/yanlış ürün) 12. kategori olarak eklenebilir; aşağıdaki açık sorulara bakın.

## Ekibin karar vermesi gereken açık sorular
1. **`siparis` koleksiyonu** (Trendyol, Hepsiburada, Getir, Yemeksepeti) ayrı bir kategori mi olsun? İçeriği büyük ihtimalle eksik/yanlış ürün ve gecikme karışımı; kargo ve iade ile çok karışabilir. Öneri: önce 50 örneğe bakıp karar verelim.
2. **Müşteri hizmetleri** kategorisi tek markadan besleniyor. `kesfet` komutuyla diğer markalarda `musteri-hizmetleri` koleksiyonu aranacak.
3. **Ulaşım/seyahat** tek markadan geliyor. Ya ikinci bir havayolu ya da otobüs firması eklenecek, ya da kategori çıkarılacak.
4. **Ürün kalitesi ve teknik arıza ayrımı:** cihaz arızası (`urun_ariza_kalite`) ile hizmet kesintisi (`teknik_ariza_hizmet`) bilerek ayrıldı. Öneri metnindeki "teknik arıza" hangisi? Ekip netleştirmeli.
5. Hedef örnek sayısı: kategori başına 600 (toplam ~6.600). BERTurk ince ayarı için yeterli, toplama süresi de makul: ~3 sn/istek ile bir gecede biter.

## Kapsam dışı
Bu alanlar toplanmaz: şikayete verilen firma cevapları, görseller, kullanıcı adı ve profili.
