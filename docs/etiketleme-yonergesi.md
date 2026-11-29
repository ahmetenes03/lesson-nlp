# Etiketleme Yönergesi — Konu ve Aciliyet (v1)

> Her etiketleyici, insan ya da yapay zekâ, bu yönergeyi uygular. Etiketleyici metnin geldiği koleksiyonu, markayı ya da başka etiketleyicinin kararını **görmez**. Metinlerde kişisel veriler `[TELEFON]`, `[NO]`, `[AD]` gibi; marka adları `[MARKA]` olarak maskelidir.
> Dayanak: `docs/literatur.md` §2 ve ekip arkadaşının risk ve kalite planı (`docs/kaynaklar/`).

## 1. Ana konu
**Kural:** Şikayetin **asıl olayını**, yani müşterinin çözülmesini istediği sorunu etiketleyin. Çözüm arayışı sırasında yaşanan ikincil sorunları değil.
Örnek: *"Kargom gelmedi, müşteri hizmetlerine de ulaşamadım."* → **kargo_teslimat**. Müşteri hizmetlerine ulaşamamak yalnızca çözüm girişimidir.

| Etiket | Ne zaman |
|---|---|
| `kargo_teslimat` | Gönderinin taşınması: gecikme, kayıp, teslim edilmedi denip edilmemesi, kurye veya şube davranışı, taşımada hasar, adres sorunu, kargo takibi. |
| `iade_iptal` | İade, iptal, değişim veya para iadesi süreci: iade reddi, iade parasının yatmaması, iptal edilmeyen sipariş, yanlış/eksik ürün gönderilip iade ya da değişim istenmesi. |
| `fatura_ucretlendirme` | Faturadaki ya da tahsil edilen **tutarın** yanlış veya beklenmedik olması: aşım ücreti, çift fatura, haberi olmadan yansıyan ücret. |
| `abonelik_taahhut` | Sözleşme ve tarife: taahhüt, cayma bedeli, tarife veya paket değişikliği, hat ya da numara taşıma, abonelik iptali, nakil. (Tutar sözleşmeden kaynaklanıyorsa bu etiketi verin.) |
| `teknik_ariza_hizmet` | **Hizmetin** çalışmaması: internet kesintisi, düşük hız, şebeke/çekim sorunu, altyapı, arıza kaydının çözülmemesi. |
| `urun_ariza_kalite` | **Fiziksel ürünün** arızası ya da kalitesizliği: beyaz eşya, televizyon, telefon; servis ve garanti süreci de dahil. |
| `kampanya_indirim` | Vaat edilen indirim, kupon, puan, hediye çeki ya da kampanyanın uygulanmaması. |
| `hesap_uygulama` | Hesap, üyelik, giriş/şifre, hesabın kapatılması, uygulama veya site hatası. |
| `odeme_bankacilik` | Ödeme, kart ve bankacılık: kart işlemi, harcama itirazı, yetkisiz çekim, kredi, ödeme alınamaması, mobil ödeme. |
| `ulasim_seyahat` | Uçuş rötarı veya iptali, bagaj, bilet, check-in, kayıp eşya. |
| `musteri_hizmetleri` | **Yalnızca** temsilcinin davranışı ya da çağrı merkezinin kendisi asıl sorunsa: kaba davranış, yanlış bilgi verilmesi, kişisel bilginin başkasına iletilmesi, ulaşılamamanın kendisinin şikayet konusu olması. |

**Bayraklar** (gerekirse konuya ek olarak verilir):
- `COK_KONULU`: İki sorun eşit ağırlıkta. Daha baskın olanı `konu`, diğerini `ek_konu` olarak yazın.
- `DIGER`: Hiçbir etiket uymuyor. `konu` alanına en yakın etiketi yazın ve gerekçede nedenini belirtin.
- `BELIRSIZ`: Metin konuyu anlamaya yetmiyor.

## 2. Aciliyet: acil mi, normal mi?
**Temel soru:** Bu şikayet bugün ele alınmazsa, metinde anlatılan **somut zarar artacak ya da geri dönülmez hâle gelecek mi?**

Öfke, büyük harf, ünlem ya da "acil" kelimesi tek başına aciliyet değildir. Sakin yazılmış bir metin de acil olabilir.

**ACIL** — metinde aşağıdakilerden en az biri açıkça anlatılıyor:
1. **Süren para kaybı:** Devam eden yetkisiz çekim, kartın hâlâ açık olması, tekrarlayan haksız tahsilat, dolandırıcılık şüphesi.
2. **Güvenlik veya kişisel veri:** Kişisel bilgilerin başkasına gitmesi, hesabın ele geçirilmesi.
3. **Sağlık ya da güvenlik riski:** İlaç, tıbbi cihaz, bebek ürünü, gaz kaçağı, yangın veya elektrik tehlikesi taşıyan arıza.
4. **Yakın son tarih:** Yarınki uçuş, bozulacak ürün, sınav veya ameliyat gibi, ertelenemeyecek bir tarih ve kaçırılırsa ortaya çıkacak sonuç belli.
5. **Temel hizmetin tamamen kesilmesi ve ağır sonucu:** Örneğin günlerdir internet yok ve kişi işini yapamıyor; buzdolabı bozuk ve yiyecekler bozuluyor.
6. **Savunmasız kişi:** Yaşlı, hasta ya da bebek etkileniyor ve gecikme zararı büyütüyor.

**NORMAL** — örnekler:
- Kapanmış, geçmişte kalmış bir zarar için iade veya tazmin talebi.
- Somut sonucu belirtilmeyen gecikme.
- Bilgi talebi.
- Kampanya ya da kupon anlaşmazlığı.
- Rutin arıza bildirimi.
- Öfkeli ama rutin şikayetler.

**BELIRSIZ:** Zarar sürüyor mu, bilinemiyor. Bu durumda tahmin yürütüp "normal" demeyin.

## 3. Kayıt biçimi
Her metin için şu alanlar doldurulur:
- `konu`: zorunlu
- `ek_konu`: yalnızca `COK_KONULU` ise
- `bayrak`: `YOK` / `COK_KONULU` / `DIGER` / `BELIRSIZ`
- `aciliyet`: `ACIL` / `NORMAL` / `BELIRSIZ`
- `gerekce`: Kararı destekleyen, metinden **birebir kopyalanmış** en fazla 15 kelimelik bir parça.

## 4. Örnekler (kurgu metinler)
| Metin | Konu | Aciliyet | Neden |
|---|---|---|---|
| "Kargom iki gün gecikti. Müşteri hizmetlerini de aradım. Ne zaman gelecek?" | kargo_teslimat | NORMAL | Gecikmenin somut bir sonucu anlatılmıyor. |
| "Kargodaki ilacın yarın sabahki dozuna yetişmesi gerek, başka yerden bulamıyorum." | kargo_teslimat | ACIL | Sağlık riski ve yakın son tarih var. |
| "Kartımı kapattım ama dün gelen bildirimlerin yeni mi eski mi olduğunu anlayamadım." | odeme_bankacilik | BELIRSIZ | Çekimin sürüp sürmediği bilinmiyor. |
| "Ücret iade edildi ama temsilci kart bilgilerimi başka müşteriye gönderdi, kart hâlâ açık." | musteri_hizmetleri | ACIL | Asıl sorun temsilcinin davranışı; güvenlik riski sürüyor. |
| "İade ettiğim ürünün parası 3 haftadır yatmadı." | iade_iptal | NORMAL | Kapanmamış ama artmayan bir alacak. |
| "Faturama her ay izinsiz 150 TL ek paket yansıyor, bu ay da kesildi." | fatura_ucretlendirme | ACIL | Tekrarlayan, süren tahsilat. |

## 5. Uyum ölçümü
- Uyum (Cohen κ ve ham uyum) konu ve aciliyet için ayrı ayrı hesaplanır. Hesap, hakem uzlaştırmasından **önceki** bağımsız kararlardan yapılır.
- Ayrıca şunlar raporlanır: her etiketleyicinin kaç kez "acil" dediği ve kaç kaydın belirsiz kaldığı.
