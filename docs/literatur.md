# Literatür Taraması — Nihai Birleşik Belge

> **Durum:** 2026-11-29. Bu belge iki taramayı tek belgede birleştirir: ajan taraması (3 Kasım, 31 kaynak) ve ekip arkadaşının taraması (20 Kasım, 42 kaynak). Ortak kaynaklar tek kayda indirildi. İki taramadaki bütün iddialar yeniden doğrulandı; düzeltilen bilgiler düzeltilmiş halleriyle yer alıyor. Doğrulama yöntemi en sonda anlatılıyor.
> Kaynaklar metin içinde APA biçiminde (Yazar, yıl) gösteriliyor. **★** işaretli kaynaklar, raporda mutlaka atıf yapılması önerilen çekirdek kaynaklar.

## Kısa sonuç
- **Projenin yönü korunabilir.** Hem konu sınıflandırma hem öncelik/aciliyet tahmini için Türkiye'de emsaller var. Ancak incelenen hiçbir çalışma şu dört unsuru birlikte ele almıyor:
    1. çok sektörlü Şikayetvar metinleri,
    2. koleksiyondan türeyen zayıf konu etiketleri ile insan etiketlerinin karşılaştırılması,
    3. her metne yazılı bir yönergeyle ayrı ayrı verilen acil/normal kararı,
    4. TF-IDF ile BERTurk'ün aynı test kümesinde karşılaştırılması.
- **En doğrudan emsal:** Koruyan ve Ekeryılmaz (2022). Aynı platformda (Şikayetvar) konu sınıflandırması yapılmış; en iyi yöntem Lojistik Regresyon, doğruluk %80.
- **Öncelik/aciliyet Türkçede çalışılmış ama farklı biçimde.** Banka bildirimlerinde (Akgümüş ve Boyacı, 2023) ve şirket içi yardım masası kayıtlarında (Türkmenoğlu, 2023) öncelik tahmin edilmiş. Bu çalışmalarda öncelik etiketi kurumun kendi kayıtlarından geliyor. Bizim projede ise ekip her metne aynı yönergeyi uyguluyor. *(Önceki taslaktaki "Türkçe aciliyet için hakemli çalışma yok" ifadesi yanlıştı ve düzeltildi.)*
- **"Acil" tanımı çalışmadan çalışmaya değişiyor.** Bazı çalışmalarda öncelik duygu ve konudan, bazılarında anahtar kelime kurallarından, bazılarında ise çok ölçütlü ağırlıklandırmadan türetiliyor. Bu yüzden başka çalışmaların skorları bizim için geçme eşiği değildir.
- **Basit yöntemler güçlü rakip.** Şikayet önceliklendirmede TF-IDF + Lojistik Regresyon ile BERT aynı makro F1'e ulaşmış (Blümel ve Zaki, 2022). Türkçe şikayet çalışmalarında da en iyi sonuç sıklıkla klasik yöntemlerden geliyor.
- **Etiket gürültüsü ve kısayollar iyi belgelenmiş riskler.** Bu riskler projenin iki tasarım kararını doğrudan gerekçelendiriyor: insan doğrulamalı test kümesi ve görülmemiş marka testi.

## 1. Türkiye'deki doğrudan emsaller

### 1.1 Aynı platform: Şikayetvar verisiyle yapılan çalışmalar
| Çalışma | Veri | Ne yapıldı / sonuç | Projeyle ilişkisi |
|---|---|---|---|
| ★ Koruyan ve Ekeryılmaz (2022) | Şikayetvar'dan üç tüketici elektroniği perakendecisi; toplam 21.660 kayıt (firmalar makalede A, B, C diye anonimleştirilmiş) | Rastgele seçilen bir kısım, dört kategoriye eşit dağılacak biçimde etiketlendi: iade/değişim, teslimat/kargo, müşteri ilişkileri, garanti/servis. Lojistik Regresyon, doğrusal SVM ve SGD karşılaştırıldı; en iyisi LR, %80 doğruluk. | En doğrudan emsal. Kategorileri bizimkilerle örtüşüyor. Fark: tek sektör, 4 kategori. Etiketlenen altkümenin büyüklüğü makalede belirtilmemiş. |
| Koruyan (2022) | Şikayetvar'da Teknosa hakkında 7.743 şikayet (2020) | BERTopic ile 58 konu çıktı. En büyük konu kargo (%26); ardından ürün türleri geliyor. | Konuların doğal dağılımını gösteriyor: kargo baskın. |
| Öztürk ve Cece (2026) | Şikayetvar'da Netflix, Exxen ve Gain hakkında 2.005 şikayet | TF-IDF + NMF ile yedi tema çıktı. Ki-kare testine göre tema dağılımları platformlar arasında anlamlı biçimde farklı. | Marka ile konu arasında ilişki olduğunu gösteriyor. Bu, "marka kısayolu" riskinin aynı platformdan bir dayanağı. |
| Sağlam (2026) | Şikayetvar ile Google Play ve App Store yorumları; Trendyol, Hepsiburada, Amazon Türkiye; 118.173 metin (%71 Türkçe, %29 İngilizce), 2019–2025 | BERTopic ile e-ticaret pazaryerlerindeki şikayet konuları incelendi. | Güncel konu yelpazesi. Veri yalnızca Şikayetvar'dan gelmiyor ve tek dilli değil. |

### 1.2 Türkçe şikayet ve talep sınıflandırma (başka kaynaklar)
| Çalışma | Veri | Ne yapıldı / sonuç |
|---|---|---|
| ★ Bozyiğit, Doğan ve Kılınç (2022) | Paketli gıda ürünleri hakkında Türkçe müşteri şikayetleri | TF-IDF + XGBoost en iyisi oldu (F-ölçütü %86; ki-kare özellik seçimiyle %88). Word2vec, TF-IDF'in gerisinde kaldı. |
| ★ Anagün, Bolel, Işık ve Özkan (2022) | Finans kuruluşlarına gelen Türkçe şikayetler | Şikayetleri kategorilere ayırıp ilgili birime yönlendiren bir sistem; Türkçeye özgü ön işlemeyle %96 doğruluk. Model türü ve veri ayrıntısı özetten doğrulanamadı. |
| Ayanoğlu, Çolak, Tanyel, Sarıoğlu ve Diri (2023) | Trendyol'dan 103.303 ürün yorumu (17 Mart – 9 Nisan 2022) | İki aşamalı yaklaşım. Önce şikayet var mı yok mu tespit edildi; ardından şikayetler 5 kategoriye (kumaş/dikiş, model/beden, renk, görsel uyumu, kargo/teslimat) çok etiketli olarak ayrıldı. Kategori adımında Word2Vec anahtar kelime benzerliği BERT'ten iyi sonuç verdi (tek etikette yaklaşık %82,5). |
| Özdemir ve Ortakcı (2024) | Ticaret Bakanlığı çağrı merkezi; 20.000 çağrı dökümü, bakanlığın 10 birimine eşit dağılmış | TF-IDF, Word2Vec ve GloVe temsilleri ile 6 sınıflandırıcı karşılaştırıldı. **Dikkat:** Özet en iyi model olarak RF + Word2Vec'i gösteriyor, makale gövdesinde ise SVM + TF-IDF en yüksek doğruluğu veriyor (0,957). Raporda bu çelişki belirtilmeli. Gerçek birime yönlendirme için en yakın kurumsal örnek. |
| Bitirim vd. (2026) | Gazimağusa Türk Belediyesi şikayet ve talep kayıtları; 7 sınıf, 12.971 benzersiz kayıt | Altı klasik sınıflandırıcı karşılaştırıldı; en yüksek doğruluk LinearSVC ile %90,83 (makro F1 %87,24). |
| Karagöz (2023), yüksek lisans tezi | Telekom şikayetleri: 3 milyon tweet içinden 5.000 etiketli | GRU, LSTM ve N-gram tabanlı modeller karşılaştırıldı; LSTM tabanlılar daha iyi sonuç verdi. |
| Parlak (2026) | LLM'lerle üretilmiş 1.870 **sentetik** kurumsal şikayet e-postası, elle etiketlenmiş | Çok etiketli sınıflandırma (ürün türü, paket türü, şikayet türü, sorumlu kişi); 10 algoritma, ortalama F1 %87,75. Veri gerçek değil; bu yüzden sonuçlar bizimkiyle doğrudan karşılaştırılamaz. |
| Tuna ve Görmez (2024) | Türkçe makale, ama veri ABD CFPB tüketici şikayetleri (Kaggle; 162.421 örnek, 5 sınıf) | CNN tabanlı modelle %85,83 doğruluk. **Türkçe metin değil**; Türkçe emsal olarak sunulmamalı. |
| Güllü, Atagün, Biroğul ve Barışçı (2025) | İki şikayet veri seti (özette veri dili belirtilmemiş) | LSTM, CNN, BERT, RoBERTa ve LLM'ler (GPT-2, Llama 3.1-8B) karşılaştırıldı; ince ayarlı LLM'ler en yüksek sonucu verdi. |
| Kilinc (2026) | Türk e-ticaret uygulama yorumları | BERTopic ile tekrar eden şikayet temaları bulundu: teslimat gecikmesi, zayıf müşteri hizmeti, ödeme, sipariş takibi. Kategori şemamızla örtüşüyor. |

### 1.3 Kategori ve önceliği birlikte tahmin eden Türkçe çalışmalar
- ★ **Türkmenoğlu (2023), yüksek lisans tezi (Gazi Üniversitesi):** Bir şirketin yardım masası kayıtlarında biletler üst alan, alt alan ve öncelik bakımından sınıflandırıldı. Üst alanda SVM ile %94,4, öncelikte k-NN ile %97,35 doğruluk elde edildi. İki çıktılı hedef açısından bize en yakın yerli çalışma. Ancak etiketleri kurumun kendi kayıtlarından geliyor.
- ★ **Akgümüş ve Boyacı (2023):** Bir bankanın 6 ayda farklı kanallardan aldığı 3.020 müşteri bildirimi altı sınıfa ayrıldı: talep 1.320, şikayet 865, problem 415, soru 250, öneri 75, memnuniyet 65. Ardından sınıflar önceliklendirildi. İki aşamalı yaklaşımla doğruluk %70'in üzerine çıktı. Aynı yazar ve danışmanın yüksek lisans tezi de var (Akgümüş, 2023). Tezde altı öncelik sınıfında yaklaşık %59 doğruluk bildiriliyor ve yazar bu sonucu başarısız olarak niteliyor.
- **Kamu ihtiyacı:** SEDDK'nın yapay zekâ projesinin teknik isterleri (5. madde), sigorta ve emeklilik başvurularının önce branş ve ana/alt konuya ayrılmasını, ardından metindeki ifadelerden şikayetin **şiddet derecesinin ve aciliyet durumunun** belirlenmesini istiyor. Başvurular E-Şikayet, CİMER ve doğrudan intikalden geliyor. Proje TÜBİTAK 1007 programında 11 Mart 2024'te sonuçlanan çağrıda Databoss Bilişim'e verildi. Bu belgeler gerçek bir kamu ihtiyacını gösteriyor, ama karşılaştırılabilir bir model sonucu sunmuyor.

## 2. Aciliyet ve öncelik: "acil" nasıl tanımlanıyor?
Aynı şikayet, kullanılan ölçüte göre farklı öncelik alabilir. Bu yüzden bir çalışmanın skoru yalnızca kendi tanımı içinde anlamlıdır.

| Öncelik nasıl tanımlanmış? | Örnekler | Bu proje için anlamı |
|---|---|---|
| İnsan etiketlerinden türetme | Nugumanova, Rakhimzhanov ve Mansurova (2025): Astana'da yaklaşık 58.000 toplu taşıma şikayetinden 2.400'ü elle etiketlendi (Rusça/Kazakça). Etiketler: hizmet yönü, örtük hayal kırıklığı, açık talep. Dört öncelik düzeyi, hayal kırıklığı × talep düzleminin dört çeyreğinden türetildi. | Bizim yaklaşımımıza en yakın örnek. Fark: bizde öncelik doğrudan, yönergeyle veriliyor. |
| Duygu + konu puanı | Blümel ve Zaki (2022): Öncelik; öznellik, kutupluluk ve konu sıklığından hesaplanan bir skorla üç sınıfa bölündü (Almanca veri). Marshan, Joshi, Ioannou ve Spanaki (2023): CFPB şikayetlerinden konu (LDA) ve duygu durumu çıkarılıp önceden tanımlı bir öncelik matrisiyle öncelik atandı. | Kuralla üretilmiş etiketi öğrenen bir model, kuralın izlerini tanıyarak yüksek skor alabilir. Bağımsız insan kararı bu riski ortadan kaldırır. |
| Anahtar kelime kuralı | Selvi vd. (2025): Finans şikayetlerinde (78.313 kayıt) kategoriler NMF ile çıkarıldı; öncelik ise aciliyet ve etki anahtar kelimelerinin eşleştirilmesiyle belirlendi. Support Radar AI (GitHub): Türkçe e-ticaret yorumlarında 0–100 arası bir aciliyet skoru; duygu, sert ifade, problem kelimeleri ve kritik konu eşleşmelerinden toplanıyor. | Yazılım örneği ürün fikrine yakın, ama insan etiketine karşı bir değerlendirme sunmuyor. |
| Çok ölçütlü ağırlıklandırma | Vairetti, Aránguiz, Maldonado, Karmy ve Leal (2024): İki öncelik sınıfı tanımlandı (acil şikayetler / diğer talepler). Eğitim etiketleri basit bir çok ölçütlü ağırlıklandırmayla verildi, sınıflandırma transformer tabanlı modelle yapıldı. | İkili çıktı bizimkine benziyor, ama "acil" tanımı farklı. |
| Şikayetin şiddeti | Jin ve Aletras (2021): Sosyal medya şikayetlerine dört şiddet düzeyi eklendi; şikayet tespiti ve şiddet birlikte modellendi. Singh vd. (2026): Çok kipli (metin + görsel) destek diyaloglarında şikayet yönü ve şiddeti ince taneli sınıflandırıldı (VALOR çerçevesi). Filgueiras vd. (2019): Portekiz Ekonomik ve Gıda Güvenliği Kurumu şikayetlerinde ihlalin ciddiyeti ve kurumun yetkisi sınıflandırıldı. | Şikayetin öfkesi, olayın ciddiyeti ve beklemenin yol açacağı zarar farklı şeyler. Yönergemiz yalnızca üçüncüsüne bakmalı. |
| Kriz mesajlarında aciliyet | Sarioglu Kayi, Nan, Qu, Diab ve McKeown (2020): Doğal afetlerle ilgili İngilizce tweet'lerde aciliyet veri seti; düşük kaynaklı dillere sıfır örnekli aktarım. Trabelsi, Soussilane ve Helbert (2023): Sesli mesajlarda acil/acil değil sınıflandırması. | İkili aciliyet tespitinin emsalleri, ama alanları farklı. |

**Yönerge için çıkarım:** Aciliyet duyguya değil, metinde anlatılan **beklemenin yol açacağı somut zarara** bağlanmalı. Örneğin kızgın bir müşteri rutin bir iade isteyebilir; bu acil değildir. Sakin bir cümle ise süren bir yetkisiz çekimi anlatabilir; bu acildir.

## 3. Yöntem: TF-IDF ve BERTurk
- ★ **BERT** (Devlin, Chang, Lee ve Toutanova, 2019): Etiketsiz metinden çift yönlü temsiller öğrenir. Göreve uyarlamak için yalnızca bir ek çıktı katmanıyla ince ayar yeterlidir.
- ★ **BERTurk** (Schweter, 2020): Projede kullanılan model (`dbmdz/bert-base-turkish-cased`). Atıf Zenodo kaydına yapılır; bu kayıt bir makale değil, model kaydı.
- **İnce ayar pratikleri:**
    - Sun, Qiu, Xu ve Huang (2019): BERT'in metin sınıflandırma için ince ayarını sistematik olarak inceledi. *(Ön baskı.)*
    - Yildirim (2024): BERTurk'ü ince ayarlayarak Türkçe NER, duygu analizi, soru yanıtlama ve metin sınıflandırmada mevcut başlangıç yöntemlerini geçtiğini bildirdi. *(Ön baskı.)*
- **Türkçe kısa metinlerde karşılaştırmalar:**
    - Şahinuç, Toraman ve Koç (2021): Tweet konu tespitinde ağırlıklı F1 0,807–0,854 aralığında; en yüksek BERTurk.
    - Öztürk, Yılmaz ve Köksal (2023): Türkçe hata raporlarında en iyi model BERTurk.
    - Kavi (2021): Türkçe metin sınıflandırmada en iyi önceden eğitilmiş transformer; model adı belirtilmiyor. *(Ön baskı.)*
    - Marangoz (2023), tez: Türkçe duygu analizinde TF-IDF klasik yöntemlerle en iyi sonucu verdi.
- **Basit yöntemlerin gücü:**
    - ★ Blümel ve Zaki (2022): Şikayet önceliklendirmede önceden eğitilmiş BERT ile TF-IDF + Lojistik Regresyon **aynı** en yüksek makro F1'e (%67) ulaştı; derin öğrenme daha fazla hesaplama gerektirdi.
    - Wang ve Manning (2012): n-gram tabanlı basit yöntemlerin güçlü başlangıç noktaları olduğunu savunur.

    Bu iki bulgu, baseline'ımızı ciddiye almamızın gerekçesi.
- **Türkçede tokenization:**
    - Keren, Avinari, Tsarfaty ve Levy (2022): Anlamsal görevlerde alt kelime modelleri karakter tabanlı modellerden belirgin biçimde üstün çıktı. *(Ön baskı.)*
    - Toraman, Yilmaz, Şahinuç ve Ozcelik (2023): Türkçede morfolojik tokenizer, standart BPE/WordPiece tokenizer'lardan daha düşük performans gösterdi.

    Bu bulgular BERTurk'ün alt kelime yaklaşımını dolaylı olarak destekliyor. İki çalışma da BERTurk'ü değil, kendi modellerini kullanıyor.

## 4. Zayıf etiket, gürültü ve test kümesi
- **Etiket gürültüsü üzerine derlemeler:** Frénay ve Verleysen (2014) ile Song, Kim, Park, Shin ve Lee (2023). İkisi de etiket gürültüsünün sınıflandırmada önemli bir sorun olduğunu ve derin ağların genellemesini bozduğunu anlatıyor.
- **BERT ve gürültü:** Zhu, Hedderich, Zhai, Adelani ve Klakow (2022), BERT gibi modellerde mevcut gürültü giderme yöntemlerinin performansı her zaman iyileştirmediğini, hatta bozabildiğini gösterdi.
- **Zayıf denetim:** Ratner vd. (2017), elle etiketleme darboğazını zayıf denetimle aşan bir sistem önerdi (Snorkel). Zhu, Shen, Mosbach, Stephan ve Klakow (2023) ise zayıf denetimli yöntemlerin faydasının büyük ölçüde temiz doğrulama örneklerine dayandığını gösterdi. Bu temiz örneklerle doğrudan eğitim yapmak, zayıf denetimin avantajını çoğunlukla ortadan kaldırıyor (sınıf başına beş örnekle bile).

    **Çıkarım:** Elle doğruladığımız küçük kümeyi doğrudan eğitimde de denemek anlamlı.
- ★ **Test kümesindeki etiket hataları:** Northcutt, Athalye ve Mueller (2021), yaygın benchmark test kümelerinde ortalama en az %3,3 etiket hatası olduğunu tahmin etti. Bu hatalar model sıralamasını değiştirebiliyor. **Test kümemizi elle doğrulamamızın gerekçesi bu.**
- **Önerilen ölçüm:** Aynı model tahminleri iki kez puanlanmalı: bir kez koleksiyon etiketine, bir kez insan etiketine göre. Aradaki makro F1 farkı, değerlendirme etiketinin etkisini gösterir. Ancak bu fark eğitim gürültüsünün etkisini tek başına ölçmez; o etkiyi ölçmek için aynı metinlerle farklı etiketlerle yeniden eğitim gerekir.

## 5. Genelleme ve kısayol öğrenme
- ★ **Kısayol öğrenme:** Geirhos vd. (2020), kısayolları standart testte iyi, zor koşullarda kötü sonuç veren karar kuralları olarak tanımlar. Bu alandaki iki örnek:
    - McCoy, Pavlick ve Linzen (2019): BERT dahil modeller yüzeysel sezgilere dayandığı için HANS veri setinde çok kötü sonuç verdi.
    - Gururangan vd. (2018): Veri toplama süreci etikete dair ipuçları bırakıyor; SNLI'de etiket yalnızca hipotez cümlesinden %67 doğrulukla tahmin edilebiliyor.

    Bizim "marka adı kısayolu" hipotezimiz bu çalışmalara benzetme yoluyla dayanıyor. Öztürk ve Cece (2026) de aynı platformda tema dağılımının markaya göre değiştiğini gösteriyor.
- **Dağılım kayması:**
    - Hendrycks vd. (2020): Önceden eğitilmiş Transformer'larda dağılım dışı performans düşüşü çok daha küçük.
    - Koh vd. (2021, WILDS): Standart eğitimle dağılım dışı performans, dağılım içi performanstan belirgin biçimde düşük çıkıyor.
    - Preoţiuc-Pietro, Găman ve Aletras (2019): Dokuz alanlı şikayet tespiti veri setinde bir alanda eğitip diğer alanlarda test etti (Tablo 9).

    **Görülmemiş marka testi** bu alan dışı test fikrinin bizim projeye uyarlanmış hali. Marka değişince sektör, üslup ve konu dağılımı da değişebilir. Bu yüzden sonuç seçilen markayla sınırlı yorumlanmalı.
- **Davranışsal test:** Ribeiro, Wu, Guestrin ve Singh (2020, CheckList), bekletilen test kümesindeki doğruluğun başarıyı olduğundan iyi gösterebileceğini gösterdi. Marka maskeleme deneyi, bu yöntemin basit bir uygulaması sayılabilir.

## 6. Değerlendirme, veri ve uluslararası şikayet çalışmaları
- ★ **Etiketleyiciler arası uyum:**
    - Cohen (1960): kappa katsayısının birincil kaynağı.
    - Landis ve Koch (1977): kappa değerlerini yorumlama ölçeği.
    - Artstein ve Poesio (2008): hesaplamalı dilbilimde uyum ölçümünün standart derlemesi.

    Uyum, üçüncü kişinin uzlaştırmasından **önce**, bağımsız kararlardan hesaplanmalı.
- **Dengesiz aciliyet sınıfı:** Saito ve Rehmsmeier (2015), dengesiz ikili sınıflandırmada PR eğrisinin ROC'tan daha bilgilendirici olduğunu gösterdi. Acil sınıfı için kesinlik, duyarlılık ve TP/FP/FN sayıları birlikte raporlanmalı.
- **Tekrarlar:** Lee vd. (2022), standart veri setlerinde eğitim–test örtüşmesinin doğrulama kümelerinin %4'ünden fazlasını etkilediğini gösterdi. Yakın tekrarlar bölmeden önce gruplanmalı.
- **Veri toplama:** RFC 9309 (Koster, Illyes, Zeller ve Sassman, 2022), robots.txt standardıdır. Standart, robots.txt kurallarının bir erişim yetkilendirmesi olmadığını açıkça belirtiyor. Toplama yöntemimiz `docs/veri.md`'de anlatılıyor.
- **Mevcut Türkçe veri setleri ve neden yetmedikleri:**
    - nanelimon: Şikayetvar ve Trendyol kaynaklı 6.914 kayıt, ikili etiket.
    - erenfazlioglu/sikayetler: belediye konularında 11 sınıf.
    - TrBanking77: Banking77'nin Google Translate ile çevrilmiş hali; 10.003 eğitim ve 3.080 test örneği, CC BY-NC-SA 4.0 lisanslı.

    Hiçbiri bizim tüketici konularımızı ve metin başına aciliyeti birlikte sağlamıyor.
- **Uluslararası şikayet ve talep sınıflandırma:**
    - Mandal vd. (2018): Helpdesk e-postalarını doğru ekibe yönlendiren sistem; ayda yaklaşık 40.000 e-posta, yaklaşık %90 doğruluk. *(Ön baskı.)*
    - Airani, Pipada ve Shah (2025): 162.000'den fazla bankacılık şikayetinde LLM tabanlı ensemble.
    - Gopinathan ve Manzoor (2025): Dondurulmuş MiniLM gömmeleriyle TF-IDF ve Word2Vec baseline'larını geçti.
    - Dobrucalı Yelkenci, Özdağoğlu ve İlter (2023): 297.000 şikayet tweet'inde metnin yanında kullanıcı profili ve etkileşim bilgisini de kullandı. Bu, bizim yalnızca metin kullanan kapsamımızın dışında.
    - Vaishnav vd. (2024): CFPB'de kategori değil, yanıt süresi ve yanıt türü tahmini yaptı; dolaylı ilgili. *(Ön baskı.)*

## Literatürdeki boşluk ve projenin özgün değeri
1. **Çok sektörlü Şikayetvar verisi:** Şikayetvar çalışmaları ya tek firmaya ya da tek sektöre odaklanıyor (Koruyan ve Ekeryılmaz, 2022; Koruyan, 2022; Öztürk ve Cece, 2026) ya da konu modelleme yapıyor. Bu proje 11 kategoride ve 10'dan fazla markada denetimli sınıflandırma yapıyor.
2. **Zayıf etiket ile insan etiketi karşılaştırması:** Koleksiyon etiketiyle eğitilen modellerin, insanın belirlediği ana konuyu ne kadar doğru tahmin ettiği Türkçe şikayet verisinde ölçülmemiş.
3. **Metin başına, yönergeye dayalı aciliyet:** Türkçe öncelik çalışmalarında etiket kurum kayıtlarından ya da sınıf düzeyinden geliyor (Türkmenoğlu, 2023; Akgümüş ve Boyacı, 2023). Bu projede aynı konudaki iki şikayet farklı aciliyet alabiliyor ve etiketleyiciler arası uyum ölçülüyor.
4. **Görülmemiş marka testi:** Türkçe şikayet sınıflandırmada markalar arası genelleme ölçülmemiş.

Sonuç erişilebilen kayıtlarla sınırlıdır. Kurum içinde kalan sistemler, indekslenmemiş ders projeleri ve erişilemeyen tam metinler için kesin bir "yokluk" iddiası kurulamaz.

## Rapora alınabilecek araştırma soruları
1. Koleksiyon etiketleriyle eğitilen TF-IDF + LR ve BERTurk, insanların belirlediği ana şikayet konusunu ne kadar doğru tahmin ediyor? Aynı tahminleri koleksiyon etiketiyle puanlamak sonucu ne kadar değiştiriyor?
2. Aynı konuyu paylaşan metinlerde, beklemenin yol açacağı zararı anlatan ifadeler acil vakaları ayırmaya yardım ediyor mu? Metin modeli, "konuya bakıp acil deme" kuralını geçebiliyor mu?
3. (Vakit kalırsa) Eğitimde görülmemiş bir markada başarı ne kadar düşüyor?

Bu soruların olumsuz yanıtlanması da raporlanabilir bir bulgudur.

## Kaynakça
Biçim APA 7. Köşeli parantezde kaynağın nereden doğrulandığı yazıyor. **Ön baskı** etiketli kaynaklar hakemli yayın değil. ★ = çekirdek kaynak.

1. Airani, P., Pipada, N., & Shah, P. (2025). Classification of complaints text data by ensembling large language models. *Proceedings of ICAART 2025, Vol. 3*, 679–686. https://doi.org/10.5220/0013173900003890 [SciTePress + Crossref]
2. ★ Akgümüş, M. M., & Boyacı, A. (2023). Bankacılık sektörü için topluluk öğrenimini kullanan iki aşamalı bir müşteri şikayet yönetimi. *Türkiye Bilişim Vakfı Bilgisayar Bilimleri ve Mühendisliği Dergisi, 16*(1), 45–52. https://doi.org/10.54525/tbbmd.1163852 [Crossref + tam metin]
3. Akgümüş, M. M. (2023). *Duygu analiziyle müşteri profili oluşturma ve şikayet önceliklendirme* [Yüksek lisans tezi]. İstanbul Ticaret Üniversitesi. https://acikerisim.ticaret.edu.tr/items/3499e3f6-f070-4b93-9a4c-1fc33260e3ce [Kurumsal depo]
4. ★ Anagün, Y., Bolel, N. S., Işık, Ş., & Özkan, Ş. E. (2022). Deep learning-based customer complaint management. *Journal of Organizational Computing and Electronic Commerce, 32*(3–4), 217–231. https://doi.org/10.1080/10919392.2023.2210049 [Crossref + ESOGÜ AVESİS]
5. ★ Artstein, R., & Poesio, M. (2008). Inter-coder agreement for computational linguistics. *Computational Linguistics, 34*(4), 555–596. https://doi.org/10.1162/coli.07-034-R2 [ACL Anthology + Crossref]
6. Ayanoğlu, E., Çolak, Z., Tanyel, T., Sarıoğlu, H. Y., & Diri, B. (2023). Detection and classification of customer comments containing complaints. *Avrupa Bilim ve Teknoloji Dergisi, 52*, 37–45. https://dergipark.org.tr/en/pub/ejosat/article/1263011 [DergiPark]
7. Bitirim, Y., Alptuğ, A., Kırgız, N., Muti, M. S., Coşkun, K. C., Ertuğrul, D. Ç., & Toygar, Ö. (2026). Machine learning-based classification of Turkish municipal complaint and request records. *IEEE COMPSAC 2026*, 2314–2318. https://doi.org/10.1109/COMPSAC69091.2026.00345 [Crossref + DBLP]
8. ★ Blümel, J. H., & Zaki, M. (2022). Comparative analysis of classical and deep learning-based natural language processing for prioritizing customer complaints. *Proceedings of the 55th Hawaii International Conference on System Sciences*. https://doi.org/10.24251/HICSS.2022.236 [Crossref + Cambridge deposu]
9. ★ Bozyiğit, F., Doğan, O., & Kılınç, D. (2022). Categorization of customer complaints in food industry using machine learning approaches. *Journal of Intelligent Systems: Theory and Applications, 5*(1), 85–91. https://doi.org/10.38016/jista.954098 [Crossref + DergiPark]
10. ★ Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement, 20*(1), 37–46. https://doi.org/10.1177/001316446002000104 [Crossref, yalnızca künye]
11. ★ Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *Proceedings of NAACL-HLT 2019*, 4171–4186. https://doi.org/10.18653/v1/N19-1423 [ACL Anthology + Crossref]
12. Dobrucalı Yelkenci, B., Özdağoğlu, G., & İlter, B. (2023). Online complaint handling: A text analytics-based classification framework. *Marketing Intelligence & Planning, 41*(5), 557–573. https://doi.org/10.1108/MIP-05-2022-0188 [Crossref + DEÜ AVESİS]
13. Filgueiras, J., Barbosa, L., Rocha, G., Lopes Cardoso, H., Reis, L. P., Machado, J. P., & Oliveira, A. M. (2019). Complaint analysis and classification for economic and food safety. *Proceedings of the Second Workshop on Economics and Natural Language Processing*, 51–60. https://doi.org/10.18653/v1/D19-5107 [ACL Anthology + Crossref]
14. Frénay, B., & Verleysen, M. (2014). Classification in the presence of label noise: A survey. *IEEE Transactions on Neural Networks and Learning Systems, 25*(5), 845–869. https://doi.org/10.1109/TNNLS.2013.2292894 [Crossref + OpenAlex]
15. ★ Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., & Wichmann, F. A. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence, 2*(11), 665–673. https://doi.org/10.1038/s42256-020-00257-z [Crossref + arXiv]
16. Gopinathan, S. V., & Manzoor, M. F. (2025). Efficient multi-class analysis of consumer complaints using frozen MiniLM embeddings and neural networks. *International Journal of Advanced Computer Science and Applications, 16*(12). https://doi.org/10.14569/IJACSA.2025.0161202 [Crossref + yayıncı]
17. Güllü, M., Atagün, E., Biroğul, S., & Barışçı, N. (2025). Customer complaint classification with large language models. *2025 International Conference on Artificial Intelligence, Computer, Data Sciences and Applications (ACDSA)*, 1–6. https://doi.org/10.1109/ACDSA65407.2025.11166338 [Crossref + Düzce deposu]
18. Gururangan, S., Swayamdipta, S., Levy, O., Schwartz, R., Bowman, S., & Smith, N. A. (2018). Annotation artifacts in natural language inference data. *Proceedings of NAACL-HLT 2018, Vol. 2*, 107–112. https://doi.org/10.18653/v1/N18-2017 [ACL Anthology + Crossref]
19. Hendrycks, D., Liu, X., Wallace, E., Dziedzic, A., Krishnan, R., & Song, D. (2020). Pretrained transformers improve out-of-distribution robustness. *Proceedings of ACL 2020*, 2744–2751. https://doi.org/10.18653/v1/2020.acl-main.244 [ACL Anthology + Crossref]
20. Jin, M., & Aletras, N. (2021). Modeling the severity of complaints in social media. *Proceedings of NAACL-HLT 2021*, 2264–2274. https://doi.org/10.18653/v1/2021.naacl-main.180 [ACL Anthology + Crossref]
21. Karagöz, S. (2023). *Sosyal medya mesajları üzerinde telekomünikasyon sektörüne ait müşteri şikayetlerinin sınıflandırılması* [Yüksek lisans tezi, Tez no. 881110]. Bandırma Onyedi Eylül Üniversitesi. https://tezara.org/theses/881110 [Tez kaydı]
22. Kavi, D. (2021). Turkish text classification: From lexicon analysis to bidirectional transformer. *arXiv:2104.11642*. **Ön baskı.** https://doi.org/10.48550/arXiv.2104.11642 [arXiv + DataCite]
23. Keren, O., Avinari, T., Tsarfaty, R., & Levy, O. (2022). Breaking character: Are subwords good enough for MRLs after all? *arXiv:2204.04748*. **Ön baskı.** https://doi.org/10.48550/arXiv.2204.04748 [arXiv + DataCite]
24. Kilinc, M. (2026). What do users complain about? A BERTopic study on Turkish e-commerce app reviews. *Electronic Commerce Research*. Çevrimiçi önce yayın. https://doi.org/10.1007/s10660-026-10182-9 [Crossref + KTÜ AVESİS]
25. Koh, P. W., Sagawa, S., Marklund, H., Xie, S. M., Zhang, M., Balsubramani, A., et al. (2021). WILDS: A benchmark of in-the-wild distribution shifts. *Proceedings of ICML 2021, PMLR 139*, 5637–5664. https://proceedings.mlr.press/v139/koh21a.html [PMLR + OpenAlex]
26. Koruyan, K. (2022). BERTopic konu modelleme tekniği kullanılarak müşteri şikayetlerinin sınıflandırılması. *İzmir Sosyal Bilimler Dergisi, 4*(2), 66–79. https://doi.org/10.47899/ijss.1167719 [Crossref + tam metin]
27. ★ Koruyan, K., & Ekeryılmaz, A. (2022). Makine öğrenmesi ile müşteri şikayetlerinin sınıflandırılması. *AJIT-e: Academic Journal of Information Technology, 13*(50), 168–183. https://doi.org/10.5824/ajite.2022.03.004.x [Crossref + DergiPark özet + tam metin]
28. Koster, M., Illyes, G., Zeller, H., & Sassman, L. (2022). *Robots Exclusion Protocol* (RFC 9309). IETF. https://www.rfc-editor.org/rfc/rfc9309.html [RFC Editor]
29. ★ Landis, J. R., & Koch, G. G. (1977). The measurement of observer agreement for categorical data. *Biometrics, 33*(1), 159–?. https://doi.org/10.2307/2529310 [Crossref, yalnızca künye; bitiş sayfasını makaleden ekleyin]
30. Lee, K., Ippolito, D., Nystrom, A., Zhang, C., Eck, D., Callison-Burch, C., & Carlini, N. (2022). Deduplicating training data makes language models better. *Proceedings of ACL 2022*, 8424–8445. https://doi.org/10.18653/v1/2022.acl-long.577 [ACL Anthology + Crossref]
31. Mandal, A., Malhotra, N., Agarwal, S., Ray, A., & Sridhara, G. (2018). Cognitive system to achieve human-level accuracy in automated assignment of helpdesk email tickets. *arXiv:1808.02636*. **Ön baskı.** https://doi.org/10.48550/arXiv.1808.02636 [arXiv + DataCite]
32. Marangoz, K. (2023). *Türkçe metinlerde farklı temsil modelleri ve öğrenme yöntemleri ile duygu analizi karşılaştırması* [Lisansüstü tez]. Bursa Teknik Üniversitesi. https://acikerisim.btu.edu.tr/items/af4d5548-3d15-47d1-b829-2bb5d3f7a724 [Kurumsal depo]
33. Marshan, A., Joshi, N., Ioannou, A., & Spanaki, K. (2023). Customer complaints response priority recommendation engine: A hybrid NLP model. *AMCIS 2023 Proceedings*. https://aisel.aisnet.org/amcis2023/sig_dsa/sig_dsa/17/ [AIS eLibrary + DBLP]
34. McCoy, R. T., Pavlick, E., & Linzen, T. (2019). Right for the wrong reasons: Diagnosing syntactic heuristics in natural language inference. *Proceedings of ACL 2019*, 3428–3448. https://doi.org/10.18653/v1/P19-1334 [ACL Anthology + Crossref]
35. ★ Northcutt, C. G., Athalye, A., & Mueller, J. (2021). Pervasive label errors in test sets destabilize machine learning benchmarks. *NeurIPS 2021 Datasets and Benchmarks Track*. https://arxiv.org/abs/2103.14749 [arXiv + OpenAlex]
36. Nugumanova, A., Rakhimzhanov, D., & Mansurova, A. (2025). Global embeddings, local signals: Zero-shot sentiment analysis of transport complaints. *Informatics, 12*(3), 82. https://doi.org/10.3390/informatics12030082 [Crossref + MDPI]
37. Öztürk, C. E., Yılmaz, E. H., & Köksal, Ö. (2023). Transformer-based bug/feature classification. *31st Signal Processing and Communications Applications Conference (SIU)*, 1–4. https://doi.org/10.1109/SIU59756.2023.10223806 [Crossref + Bilkent deposu]
38. Öztürk, E., & Cece, S. (2026). Consumer complaints, loyalty risk, and cancellation intention in digital subscription platforms: A text mining analysis. *Bilişim Teknolojileri Dergisi, 19*(4), 391–402. https://doi.org/10.17671/gazibtd.1865103 [Crossref + DergiPark]
39. Özdemir, M., & Ortakcı, Y. (2024). An analysis of intelligent Turkish text classification models for routing calls in call centers: A case study on the Republic of Türkiye Ministry of Trade call center. *Sakarya University Journal of Computer and Information Sciences, 7*(1), 46–60. https://doi.org/10.35377/saucis...1402414 [Crossref + DergiPark; DOI kayıtlı haliyle, içinde "..." var]
40. Parlak, İ. E. (2026). Kurumsal şikayet yönetimi için makine öğrenmesi tabanlı otomatik e-posta sınıflandırma sistemi. *Journal of Intelligent Systems: Theory and Applications, 9*, 1–10. https://doi.org/10.38016/jista.1806772 [Crossref + tam metin]
41. Preoţiuc-Pietro, D., Găman, M., & Aletras, N. (2019). Automatically identifying complaints in social media. *Proceedings of ACL 2019*, 5008–5019. https://doi.org/10.18653/v1/P19-1495 [ACL Anthology + Crossref]
42. Ratner, A., Bach, S. H., Ehrenberg, H., Fries, J., Wu, S., & Ré, C. (2017). Snorkel: Rapid training data creation with weak supervision. *Proceedings of the VLDB Endowment, 11*(3), 269–282. https://doi.org/10.14778/3157794.3157797 [Crossref + PMC]
43. Ribeiro, M. T., Wu, T., Guestrin, C., & Singh, S. (2020). Beyond accuracy: Behavioral testing of NLP models with CheckList. *Proceedings of ACL 2020*, 4902–4912. https://doi.org/10.18653/v1/2020.acl-main.442 [ACL Anthology + Crossref]
44. Sağlam, M. H. (2026). From delivery delays to AI-mediated escalation failures: A BERTopic analysis of complaints about risk and trust in e-commerce marketplaces (2019–2025). *Journal of Theoretical and Applied Electronic Commerce Research, 21*(4), 116. https://doi.org/10.3390/jtaer21040116 [Crossref + MDPI]
45. Şahinuç, F., Toraman, Ç., & Koç, A. (2021). Topic detection based on deep learning language model in Turkish microblogs. *29th Signal Processing and Communications Applications Conference (SIU)*, 1–4. https://doi.org/10.1109/SIU53274.2021.9477781 [Crossref + Bilkent deposu]
46. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432 [Crossref + PLOS]
47. Sarioglu Kayi, E., Nan, L., Qu, B., Diab, M., & McKeown, K. (2020). Detecting urgency status of crisis tweets: A transfer learning approach for low resource languages. *Proceedings of COLING 2020*, 4693–4703. https://doi.org/10.18653/v1/2020.coling-main.414 [ACL Anthology + Crossref]
48. ★ Schweter, S. (2020). *BERTurk – BERT models for Turkish* (Version 1.0.0) [Model]. Zenodo. https://doi.org/10.5281/zenodo.3770924 [Zenodo + DataCite]
49. Selvi, C. S. K., Shri, S. J., Prasshanthini, R., Neelamegan, & Sanjay, R. (2025). Customer support ticket categorization and prioritization using natural language processing. *Proceedings of INCOFT 2025, Vol. 3*, 690–698. https://doi.org/10.5220/0013640400004664 [Crossref + SciTePress]
50. Sigortacılık ve Özel Emeklilik Düzenleme ve Denetleme Kurumu. (t.y.). *Yapay zekâ teknolojileri ile sigortacılık ve özel emeklilik sektörlerinin hizmet kalitesinin ölçülmesi ve güçlendirilmesi projesi* [Teknik isterler]. TÜBİTAK. https://tubitak.gov.tr/sites/default/files/1776/seddk_yapayzeka.pdf [Belgenin kendisi, madde 5]
51. Singh, R. K., Shreya, N., Das, S., Singh, A., & Saha, S. (2026). Talk, snap, complain: Validation-aware multimodal expert framework for fine-grained customer grievances. *Proceedings of the AAAI Conference on Artificial Intelligence, 40*(46), 39268–39276. https://doi.org/10.1609/aaai.v40i46.41275 [Crossref + AAAI]
52. Song, H., Kim, M., Park, D., Shin, Y., & Lee, J.-G. (2023). Learning from noisy labels with deep neural networks: A survey. *IEEE Transactions on Neural Networks and Learning Systems, 34*(11), 8135–8153. https://doi.org/10.1109/TNNLS.2022.3152527 [Crossref]
53. Sun, C., Qiu, X., Xu, Y., & Huang, X. (2019). How to fine-tune BERT for text classification? *arXiv:1905.05583*. **Ön baskı.** https://doi.org/10.48550/arXiv.1905.05583 [arXiv + DataCite]
54. TÜBİTAK. (2024, 11 Mart). *1007 Programı yapay zekâ alanında kamu yapay zekâ ekosistem – 2023 çağrısı sonuçları açıklandı* [Duyuru]. https://tubitak.gov.tr/tr/duyuru/1007-programi-yapay-zeka-alaninda-kamu-yapay-zeka-ekosistem-2023-cagrisi-sonuclari-aciklandi [Duyurunun kendisi]
55. Toraman, C., Yilmaz, E. H., Şahinuç, F., & Ozcelik, O. (2023). Impact of tokenization on language models: An analysis for Turkish. *ACM Transactions on Asian and Low-Resource Language Information Processing, 22*(4), 1–21. https://doi.org/10.1145/3578707 [Crossref + arXiv]
56. Trabelsi, A., Soussilane, S., & Helbert, E. (2023). Voicemail urgency detection using context dependent and independent NLP techniques. *Proceedings of ICAART 2023, Vol. 3*, 450–456. https://doi.org/10.5220/0011685800003393 [SciTePress + Crossref]
57. Tuna, M. F., & Görmez, Y. (2024). Evrişimsel sinir ağları tabanlı derin öğrenme yöntemiyle müşteri şikayetlerinin sınıflandırılması. *Bingöl Üniversitesi İİBF Dergisi, 8*(1), 31–46. https://doi.org/10.33399/biibfad.1362160 [Crossref + tam metin]
58. ★ Türkmenoğlu, B. K. (2023). *Makine öğrenmesi ile etkileşimli yardım masası sistemi tasarımı* [Yüksek lisans tezi]. Gazi Üniversitesi. https://avesis.gazi.edu.tr/yonetilen-tez/92d3e994-c2e6-4449-902f-1ffb7984cfa2/makine-ogrenmesi-ile-etkilesimli-yardim-masasi-sistemi-tasarimi [Gazi AVESİS, tez özeti]
59. Vaishnav, D., Neethinayagam, M., Khaire, A., & Woo, J. (2024). Predictive analysis of CFPB consumer complaints using machine learning. *arXiv:2407.06399*. **Ön baskı.** https://arxiv.org/abs/2407.06399 [arXiv + DataCite]
60. ★ Vairetti, C., Aránguiz, I., Maldonado, S., Karmy, J. P., & Leal, A. (2024). Analytics-driven complaint prioritisation via deep learning and multicriteria decision-making. *European Journal of Operational Research, 312*(3), 1108–1118. https://doi.org/10.1016/j.ejor.2023.08.027 [Crossref + kurumsal depo]
61. Wang, S., & Manning, C. (2012). Baselines and bigrams: Simple, good sentiment and topic classification. *Proceedings of ACL 2012 (Vol. 2: Short Papers)*, 90–94. https://aclanthology.org/P12-2018/ [ACL Anthology, yalnızca künye]
62. Yildirim, S. (2024). Fine-tuning transformer-based encoder for Turkish language understanding tasks. *arXiv:2401.17396*. **Ön baskı.** https://doi.org/10.48550/arXiv.2401.17396 [arXiv + DataCite]
63. Zhu, D., Hedderich, M. A., Zhai, F., Adelani, D. I., & Klakow, D. (2022). Is BERT robust to label noise? A study on learning with noisy labels in text classification. *Proceedings of the Third Workshop on Insights from Negative Results in NLP*, 62–67. https://doi.org/10.18653/v1/2022.insights-1.8 [ACL Anthology + Crossref]
64. Zhu, D., Shen, X., Mosbach, M., Stephan, A., & Klakow, D. (2023). Weaker than you think: A critical look at weakly supervised learning. *Proceedings of ACL 2023*, 14229–14253. https://doi.org/10.18653/v1/2023.acl-long.796 [ACL Anthology + Crossref]

**Veri setleri ve yazılım** (atıf gerekirse):
- nanelimon. *Complaint classification dataset*. Hugging Face. https://huggingface.co/datasets/nanelimon/complaint-classification-dataset
- erenfazlioglu. *sikayetler*. Hugging Face. https://huggingface.co/datasets/erenfazlioglu/sikayetler
- Alkan, K., Erden, M., & Arslan, L. M. *TrBanking77* (TDD-C-202208-CC-002). Türkçe Doğal Dil İşleme veri dokümantasyonu. https://github.com/tdd-ai/tdd-dataset-doc/blob/main/docs/TDD-C-202208-CC-002.md
- egeyasar0. *Support Radar AI* [Yazılım]. GitHub. https://github.com/egeyasar0/support-radar-ai
- Consumer Financial Protection Bureau. *Consumer complaint database*. https://www.consumerfinance.gov/data-research/consumer-complaints/

## Kullanırken dikkat edilecekler
- **Bulguyu okuduğunuz yerden yazın.** Bulguların çoğu özetlerden doğrulandı. Raporda bir sayı kullanmadan önce makalenin kendisine bakın.
- **Bazı sayılar ve ifadeler yalnızca kısmen doğrulanabildi:**
    - Koruyan ve Ekeryılmaz (2022): etiketlenen altkümenin büyüklüğü makalede yok.
    - Özdemir ve Ortakcı (2024): özet ile gövde, en iyi model konusunda çelişiyor.
    - Akgümüş ve Boyacı (2023): "topluluk öğrenimi" ifadesi yalnızca başlıkta görüldü.
    - Filgueiras vd. (2019): tablo ayrıntıları görülemedi.
    - Singh vd. (2026): tam metne erişilemedi. Önceki taslaktaki "CIViL" adı sayfada geçmiyor; çerçevenin adı VALOR.
- **Dolaylı kaynaklar doğrudan kanıt gibi sunulmamalı.** Bunlar: İngilizce/NLI çalışmaları (McCoy, Gururangan, Hendrycks, WILDS), BERTurk kullanmayan tokenization çalışmaları (Keren, Toraman), başka dildeki veriler (Tuna ve Görmez: CFPB; Blümel ve Zaki: Almanca; Nugumanova: Rusça/Kazakça) ve sentetik veri (Parlak).
- **Eksik kalan iki künye bilgisi:** Landis ve Koch'un bitiş sayfası eksik; SEDDK belgesinin yayın tarihi belirsiz ("t.y.").

## Bu belge nasıl hazırlandı (raporun yöntem bölümü için)
1. **İki bağımsız tarama yapıldı:**
    - Ajan taraması (3 Kasım 2026): 4 tema, 31 kaynak.
    - Ekip arkadaşının taraması (5 ve 20 Kasım 2026): DergiPark, tez arşivleri, yayıncı sayfaları, ACL Anthology, TÜBİTAK, GitHub ve Hugging Face'te Türkçe ve İngilizce sorgularla 42 kaynak.
2. **Künye kontrolü** (`scripts/kaynak_kontrol.py`): Akademik kaynakların hepsi Crossref, DataCite ve OpenAlex'te sorgulandı; başlık, yıl ve ilk yazar karşılaştırıldı. Bu veritabanlarında bulunmayan tezler ve bildiriler, kurum depolarında ve DergiPark/DBLP/AIS sayfalarında tek tek bulundu.
3. **İçerik kontrolü:** Her kaynak hakkındaki iddia, kaynağı yazmamış bağımsız doğrulayıcılarca kaynağın kendi sayfasında (özet, tam metin, tablo) kontrol edildi. Ayrıca iddiaların sayfada birebir geçen bir alıntıyla desteklenmesi istendi.
    - Ajan taraması: 31 kaynağın 31'i gerçek; 14'ü düzeltildi. En önemlisi, bir kaynağın bulgusu ters yazılmıştı.
    - Arkadaşın taraması: 34 iddianın 23'ü tamamen, 11'i kısmen doğrulandı; reddedilen yok. Kısmen doğrulananlar bu belgeye yalnızca doğrulanan halleriyle alındı.
4. **Birleştirme:** Ortak kaynaklar tek kayda indirildi, toplamda 64 kaynak oldu. Önceki taslaktaki yanlış "boşluk" iddiası düzeltildi.
