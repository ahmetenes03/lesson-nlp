# Sonuçlar (ara rapor)

> Durum: 2026-11-29. Bu belgedeki her sayı repodaki bir komutla yeniden üretilebilir (en altta).
> **Önemli sınır:** Test ve dev kümelerindeki "YZ etiketleri" iki bağımsız yapay zekâ etiketleyicisinden (Sonnet) ve Opus hakemden gelen **taslak** etiketlerdir. Raporda "insan etiketi" diye sunulmadan önce ekip tarafından doğrulanmalıdır. Bkz. `docs/kararlar.md` K-6.

## 1. Veri
| | Sayı |
|---|---|
| Toplanan şikayet | 6.345 (14 marka, 11 kaynak kategori) |
| Bozuk kayıt (ayrıştırıcı hatası; dışarıda) | 55 |
| Yakın tekrar grubu | 13 grup / 27 kayıt (aynı bölüme atanır) |
| Bölme (sabit, seed 42, gruba duyarlı, katmanlı) | train 4.441 · dev 951 · test 953 |
| Eğitim dışı (zayıf etiketi belirsiz) | 81 |

**Zayıf etiketin kalitesi:** Koleksiyondan türeyen zayıf etiket, hakemli YZ etiketiyle **%76,4** örtüşüyor (n=945 test kaydı). Yani şikayetlerin yaklaşık dörtte biri, platformda listelendiği konudan farklı bir asıl konuya sahip.
- "Müşteri hizmetleri" koleksiyonundaki 600 şikayetin hiçbiri platformda gerçekten o koleksiyonda değil; çoğu teslimat ve iade şikayeti. Bu sınıfın zayıf etiketi tamamen kullanılamaz (bkz. K-2).

## 2. Etiket uyumu (test, n=953)
| | Ham uyum | Cohen κ |
|---|---|---|
| Konu (11 sınıf) | 0,975 | 0,972 |
| Aciliyet (ACIL/NORMAL/BELIRSIZ) | 0,962 | 0,833 |
| Aciliyet (belirsizler hariç, n=937) | 0,971 | 0,860 |

- Anlaşmazlık: 57 kayıt. Hakem konu farklarında 10 kez A'ya, 14 kez B'ye; aciliyette 18'e 18 katıldı.
- Acil oranı: A %12,0, B %11,3.
- **Yorum:** İki etiketleyici aynı model olduğu için bu uyum insan–insan uyumundan yüksek görünür. YZ tutarlılığının ölçüsü olarak raporlanmalı, insan uyumunun yerine geçmez.

## 3. Konu sınıflandırma — TF-IDF + Lojistik Regresyon
Eğitim: train, zayıf etiket. C dev'de seçildi (iki varyantta da C=16). Test bir kez puanlandı.

| Metin | Zayıf etikete göre makro F1 | YZ etiketine göre makro F1 (10 sınıf) | YZ, 11 sınıf | YZ doğruluk (11) |
|---|---|---|---|---|
| **Marka maskeli (ana)** | 0,849 | **0,819** | 0,738 | 0,813 |
| Marka açık (C=8) | **0,874** | 0,814 | 0,734 | 0,806 |

**Bulgu 1 — değerlendirme etiketi sonucu değiştiriyor.** Aynı tahminler zayıf etikete göre 0,849, YZ etiketine göre 0,819 makro F1 alıyor.

**Bulgu 2 — marka kısayolu.** Marka adları açıkken model zayıf etikete göre daha iyi (+2,5 puan), ama gerçek konuya göre daha kötü (−0,5 puan). Model marka adından kaynağı tahmin etmeyi öğreniyor. Bu, kısayol öğrenme literatürünün (Geirhos vd., 2020) bu veride görülen bir örneği.

**Bulgu 3 — müşteri hizmetleri.** Bu sınıfın eğitimde zayıf etiketi olmadığı için model onu hiç tahmin edemiyor (F1 = 0; testte 16 kayıt). 11 sınıflı skorun 10 sınıflıdan düşük olmasının nedeni bu.

### Sınıf başına F1 (marka maskeli)
| Sınıf | Zayıf etikete göre | YZ etiketine göre (destek) |
|---|---|---|
| ulasim_seyahat | 0,983 | 0,959 (83) |
| teknik_ariza_hizmet | 0,917 | 0,946 (95) |
| kargo_teslimat | 0,870 | 0,942 (137) |
| urun_ariza_kalite | 0,955 | 0,853 (108) |
| kampanya_indirim | 0,809 | 0,805 (70) |
| abonelik_taahhut | 0,832 | 0,785 (118) |
| odeme_bankacilik | 0,807 | 0,756 (78) |
| hesap_uygulama | 0,803 | 0,727 (67) |
| fatura_ucretlendirme | 0,805 | 0,685 (69) |
| iade_iptal | 0,712 | 0,664 (104) |
| musteri_hizmetleri | — | 0,000 (16) |

**En çok karışan çiftler** (gerçek → tahmin, YZ etiketine göre):
- ürün arızası → iade: 22
- iade → kampanya: 14
- abonelik → fatura: 14
- ödeme → hesap: 11
- hesap → ödeme: 8

## 3b. Konu sınıflandırma — BERTurk ince ayarı
Model `dbmdz/bert-base-turkish-cased` (HF commit `b6e1de16`). TF-IDF ile aynı eğitim verisi kullanıldı: train, zayıf etiket, marka maskeli gövde, bozuk kayıtlar hariç (n=4.342). Ayarlar: max_len 256 (baştan kesme), batch 16, lr 3e-5, AdamW, %10 ısınma, 3 epoch, seed 42. Eğitim CPU'da yapıldı ve 174 dakika sürdü. En iyi epoch dev'deki zayıf etiket makro F1'ine göre seçildi: epoch 1–3 için 0,830 / 0,859 / 0,862, seçilen epoch 3. Test bir kez puanlandı.

> **Sürüm notu:** BERTurk, 127 metinde maskeleme düzeltmesinden (K-10: yıldızlı e-posta, TTNET) önceki metinlerle eğitildi; yeniden eğitilmedi. TF-IDF sayıları düzeltilmiş metinlerle. Düzeltme öncesi TF-IDF ile karşılaştırma da aynı sonucu veriyordu (46'ya 22, p = 0,005).

| Model (marka maskeli) | Zayıf etikete göre makro F1 | YZ etiketine göre makro F1 (10 sınıf) | YZ, 11 sınıf | YZ doğruluk (11) |
|---|---|---|---|---|
| TF-IDF + LR | 0,849 | **0,819** | **0,738** | **0,813** |
| BERTurk | **0,857** | 0,792 | 0,713 | 0,787 |

**Bulgu 4 — BERTurk zayıf etikete daha iyi uyuyor, gerçek konuya daha kötü.** YZ etiketine göre 10 sınıflı test kümesinde (n=929) TF-IDF 768 kaydı, BERTurk 744 kaydı doğru biliyor. Yalnızca TF-IDF'in doğru bildiği 47 kayıt, yalnızca BERTurk'ün doğru bildiği 23 kayıt var. Fark anlamlı: McNemar kesin testi p = 0,006. İki model kayıtların %90'ında aynı tahmini veriyor.

**Neden: gürültüyü ezberleme.** Zayıf etiketin YZ etiketinden farklı olduğu 205 test kaydına bakıldı.
- BERTurk bu kayıtların 118'inde zayıf (yanlış) etiketi tekrar ediyor; TF-IDF 99'unda.
- Zayıf etiketin YZ etiketiyle aynı olduğu 717 kayıtta da TF-IDF önde: 686'ya karşı 678.

Yani daha güçlü model, eğitimdeki koleksiyon gürültüsünü daha çok öğreniyor. Bu, literatürle uyumlu: derin ağlar gürültülü etiketleri ezberleyebilir (Song vd., 2023) ve BERT'te gürültü etkisi her zaman kendiliğinden kaybolmaz (Zhu vd., 2022). Şikayet önceliklendirmede de TF-IDF + LR, BERT'e yetişmişti (Blümel ve Zaki, 2022).

**Sınıf başına F1 (YZ etiketine göre, 11 sınıf):** BERTurk hiçbir sınıfta TF-IDF'i geçmiyor.

| Sınıf (destek) | TF-IDF | BERTurk |
|---|---|---|
| ulasim_seyahat (83) | 0,959 | 0,959 |
| teknik_ariza_hizmet (95) | 0,946 | 0,936 |
| kargo_teslimat (137) | 0,942 | 0,901 |
| urun_ariza_kalite (108) | 0,853 | 0,840 |
| kampanya_indirim (70) | 0,805 | 0,777 |
| abonelik_taahhut (118) | 0,785 | 0,752 |
| odeme_bankacilik (78) | 0,756 | 0,730 |
| hesap_uygulama (67) | 0,727 | 0,690 |
| fatura_ucretlendirme (69) | 0,685 | 0,611 |
| iade_iptal (104) | 0,664 | 0,648 |
| musteri_hizmetleri (16) | 0,000 | 0,000 |

**Sınırlar:**
- Metinlerin %29,5'i 256 token'dan uzun ve sonları kesiliyor. Şikayetçinin talebi çoğu zaman metnin sonunda yer alıyor.
- Tek seed ile tek bir çalıştırma yapıldı; hiperparametre araması yapılmadı (CPU süresi).
- Epoch seçimi dev'deki zayıf etikete göre yapıldı. Dev'deki YZ etiketleriyle seçim ya da gürültüye dayanıklı eğitim, test kümesine dokunmadan denenebilecek sonraki adımlar.

## 4. Görülmemiş marka (TF-IDF, marka maskeli)
Hepsiburada, Vodafone ve Aras Kargo eğitimden tamamen çıkarıldı (eğitim 4.342 → 3.546). Ardından bu markaların 144 test kaydı iki modelle puanlandı.

| Model | YZ doğruluk | YZ makro F1 | Zayıf makro F1 |
|---|---|---|---|
| Markayı görmüş | 0,854 | 0,651 | 0,864 |
| Markayı görmemiş | 0,840 | 0,727 | 0,772 |

**Yorum:**
- Gerçek konuda (YZ etiketi) yeni markaya geçiş kaybı küçük: doğrulukta −1,4 puan.
- Zayıf etikete göre kayıp −9 puan görünüyor. Bunun büyük kısmı, zayıf etiketin kendisinin kaynağa ve markaya bağlı olmasından geliyor.
- Makro F1, 144 kayıt ve az örnekli sınıflar yüzünden oynak; doğruluk daha güvenilir bir gösterge.
- Marka açık metinde YZ doğruluğu 0,847 → 0,826, zayıf makro F1 0,887 → 0,768 düşüyor.

## 5. Aciliyet (test, belirsizler hariç n=938, acil oranı %12,3)
Eğitim: dev'deki YZ aciliyet etiketleri (n=934). C ve karar eşiği dev içinde 5 katlı çapraz doğrulamayla seçildi.

| Yöntem | Ortalama kesinlik (AP) | Kesinlik | Duyarlılık | F1 | TP / FP / FN |
|---|---|---|---|---|---|
| Rastgele taban | 0,123 | — | — | — | — |
| Konuya dayalı kural (tahmin edilen konunun acil oranı) | 0,202 | 0,217 | 0,304 | 0,254 | 35 / 126 / 80 |
| **TF-IDF + LR (metin)** | **0,566** | 0,640 | 0,478 | **0,547** | 55 / 31 / 60 |

**Bulgu 4 — aciliyet konunun ötesinde metinde taşınıyor.** Metin modeli, "konuya bakıp acil deme" kuralının yaklaşık 2,8 katı AP alıyor.
- Dev'de konuya göre acil oranları: ödeme %33,8, fatura %18,8, teknik %13,5 … iade %0,8, müşteri hizmetleri %0.
- Model acil vakaların yaklaşık yarısını yakalıyor (58 kaçırma). Bu da sistemin tek başına karar verici değil, **önceliklendirme yardımcısı** olarak sunulması gerektiğini gösteriyor.

## 6. Hata analizi (36 konu hatası, sınıflara dağıtılmış örneklem)
Hata analizi, alt marka maskelemesi eklenmeden önceki model sürümünün tahminleri üzerinde yapıldı (o sürümde 173/945 hata). Sınıflara dağıtılmış rastgele 36 hatanın türleri:

| Hata türü | Sayı | Not |
|---|---|---|
| Kategori sınırı | 27 | iade↔kargo (yemek siparişi gelmedi, para iadesi isteniyor), iade↔ürün (arızalı ürünün iadesi reddedildi), ödeme↔hesap↔abonelik↔fatura (platform üyelik ücretleri: Ypro, Plus, Premium, HepsiPay) |
| Görülmemiş sınıf (müşteri hizmetleri) | 4 | Asıl sorun temsilcinin davranışı; model bu sınıfı hiç görmedi |
| Çok konulu anlatı | 4 | Çekim sorunu + yüksek fatura; sipariş iptali + cüzdan + kupon |
| Kısa ve öfkeli metin | 1 | 355 karakter, konuyu belirten tek ipucu "çekim zayıf" |

- **36 hatanın 25'inde tahmin, kaydın kendi zayıf etiketiyle aynı.** Model koleksiyon etiketini öğrenmiş. "Hata", koleksiyon ile asıl konu arasındaki farktan doğuyor.
- **Şemaya iki ders:**
  - Platform üyelik ücretleri tek bir kurala bağlanmalı. Öneri: izinsiz ya da iptal edilemeyen üyelik ücreti → `abonelik_taahhut`.
  - Satıcı/işletme şikayetleri (restoranın platforma şikayeti) tüketici şemasının dışında kalıyor.
- Hata türü ayrıntıları: `outputs/hata_analizi_ids.json` (id listesi). Açıklamalar bu belgede.

## 7. Bekleyenler
- **BERTurk ek deneyleri (isteğe bağlı):** marka açık varyant, görülmemiş marka testi, dev YZ etiketiyle epoch seçimi. Her biri CPU'da yaklaşık 3 saat sürüyor.
- **Hata analizi BERTurk için:** iki modelin ayrıştığı 68 kayıt incelenebilir.
- **İnsan doğrulaması:** 200 kayıtlık kör örneklem hazır: `data/etiket/insan/ornek_200.xlsx` (`sikayet.insan ornekle`, seed 42, YZ konusuna göre katmanlı). Doldurulunca `sikayet.insan uyum` insan–YZ uyumunu hesaplar.

## Yeniden üretmek için
```bash
.venv/Scripts/python -m sikayet.hazirla                       # veri (dondurulmuş bölme kullanılır)
.venv/Scripts/python -m sikayet.model_tfidf --alan metin_markasiz
.venv/Scripts/python -m sikayet.model_tfidf --alan metin
.venv/Scripts/python -m sikayet.etiket uyum                   # A-B uyumu
.venv/Scripts/python -m sikayet.etiket birlestir              # nihai YZ etiketleri
.venv/Scripts/python -m sikayet.degerlendir outputs/tfidf_metin_markasiz outputs/tfidf_metin
.venv/Scripts/python -m sikayet.aciliyet
.venv/Scripts/python -m sikayet.deney_marka --alan metin_markasiz
.venv/Scripts/python -m sikayet.model_berturk --alan metin_markasiz --epoch 3   # CPU, ~3 saat
.venv/Scripts/python -m sikayet.degerlendir outputs/berturk_metin_markasiz
.venv/Scripts/python -m sikayet.karsilastir                   # TF-IDF ↔ BERTurk, McNemar
```
