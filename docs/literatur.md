# Literatür Taraması

> Durum: 2026-11-03, ajan taraması + bağımsız doğrulama. Bu belge rapordaki "Literatür Özeti" ve "Özgün Değer" bölümlerinin hammaddesidir. Ekip makaleleri okuyup kendi cümleleriyle yazmalıdır. Taramanın nasıl yapıldığı ve doğrulandığı en sonda anlatılıyor.
> Köşeli parantezli kodlar ([A2] gibi) en sondaki kaynakçaya işaret eder.

## Kısa sonuç
- **Türkçe şikayet sınıflandırma çalışılmış ama az.** Bulunan iki doğrudan çalışma tek bir alanda (gıda [A2], finans [A3]). İkisi de kamuya açık bir veri seti paylaşmıyor.
- **Türkçede iki yöntem arasındaki fark tutarlı ama küçük.** TF-IDF + klasik sınıflandırıcılar güçlü bir başlangıç noktası; BERTurk birkaç Türkçe görevde bunları geçiyor [A1, A4, B4].
- **Türkçe şikayetlerde aciliyet tespiti için hakemli çalışma bulunamadı.** En yakın Türkçe örnek, başarısız sonuç bildiren bir yüksek lisans tezi [A6]. Uluslararası literatürde de aciliyet, şikayet dışı alanlarda çalışılmış [C6].
- **Gürültülü etiket ve kısayol öğrenme iyi belgelenmiş riskler** [D1–D8]. Bu bulgular projenin "zayıf etiket" ve "marka kısayolu" deneylerini doğrudan gerekçelendiriyor.

## 1. Türkçe şikayet ve metin sınıflandırma

**Doğrudan şikayet sınıflandırma çalışmaları:**
- **Bozyiğit, Doğan ve Kılınç (2022) [A2]:** Paketli gıda ürünleriyle ilgili Türkçe müşteri şikayetlerini sınıflandırdı. TF-IDF ile XGBoost en iyi sonucu verdi (F-ölçütü %86; ki-kare özellik seçimiyle %88). Word2vec temsilleri TF-IDF'in gerisinde kaldı.
- **Anagün vd. (2022) [A3]:** Finans kuruluşlarına gelen Türkçe şikayetleri kategorilere ayırıp ilgili birime yönlendiren bir sistem önerdi. Türkçeye özgü ön işleme birleşimleriyle %96 doğruluk bildirdi. Bu çalışma, bizim problemimize (kategori → birim yönlendirme) en yakın Türkçe örnek. Ancak model türü ve veri kaynağı özetten doğrulanamadı; bu ayrıntılar rapora yazılmamalı.

**Türkçe kısa metinlerde TF-IDF ile BERTurk karşılaştırmaları:**
- **Şahinuç, Toraman ve Koç (2021) [A1]:** Türkçe tweet'lerde konu tespitinde TF-IDF+SVM, BERT ve BERTurk'ü karşılaştırdı. Ağırlıklı F1 değerleri 0,807–0,854 aralığında, en yüksek değer BERTurk'te. Fark yaklaşık 5 puan.
- **Öztürk, Yılmaz ve Köksal (2023) [A4]:** Türkçe yazılım hata raporlarında SVM, KNN, CNN ve transformer modellerini karşılaştırdı; en iyisi BERTurk oldu. Konusu şikayet değil, ama kısa ve gürültülü kullanıcı metni olması bakımından benzer.
- **Marangoz (2023) [A5]:** Türkçe duygu analizinde TF-IDF, kelime gömmeleri ve BERT temsillerini karşılaştırdı. TF-IDF klasik sınıflandırıcılarla en iyi sonucu verdi; ön işlemenin başarıya etkisi küçük bulundu. Bu bir yüksek lisans tezi ve görev duygu analizi.

**Aciliyet ve öncelik:** Akgümüş (2023) [A6], banka müşterilerinin şikayet, talep ve sorularını 6 öncelik sınıfına ayırmayı denedi (LR, LSTM, MNB, SVM). Yaklaşık %59 doğrulukla yazar bu sonucu başarısız olarak değerlendiriyor. Bu sayı kullanılacaksa yazarın bu nitelemesiyle birlikte verilmeli.

**Kategori şemasına destek:** Kilinc (2026) [A7], Türk e-ticaret uygulama yorumlarında konu modellemesi yaptı. Teslimat gecikmesi, zayıf müşteri hizmeti, ödeme ve sipariş takibi tekrar eden şikayet temaları olarak çıktı. Bu temalar bizim kategori şemamızla örtüşüyor. Ancak çalışma sınıflandırma değil, konu modelleme.

## 2. Önceden eğitilmiş dil modelleri ve Türkçe
- **BERT [B1]:** Etiketsiz metinden çift yönlü temsiller öğrenir. Göreve uyarlamak için yalnızca bir ek çıktı katmanıyla ince ayar yeterlidir. Makale on bir NLP görevinde en iyi sonuçları bildirdi.
- **BERTurk [B2]:** Projede kullanılan model (`dbmdz/bert-base-turkish-cased`). Atıf Zenodo kaydına yapılır; bu kayıt bir makale değil, model kaydı.
- **İnce ayar pratikleri:** Sun vd. (2019) [B3], BERT'in metin sınıflandırma için ince ayarını sistematik olarak inceledi ve sekiz veri setinde en iyi sonucu veren genel bir yaklaşım önerdi. Yildirim (2024) [B4], BERTurk'ü ince ayarlayarak Türkçe NER, duygu analizi, soru yanıtlama ve metin sınıflandırmada mevcut başlangıç yöntemlerini geçtiğini bildirdi. B3 ve B4 hakemli yayın değil, preprint.
- **Türkçe ve tokenization:** Türkçe gibi morfolojik açıdan zengin dillerde iki bulgu öne çıkıyor:
  - Keren vd. (2022) [B5]: Karakter tabanlı model yüzeysel görevlerde küçük kazanç sağladı, anlamsal görevlerde (NER, soru yanıtlama) ise alt kelime modelleri belirgin biçimde üstün çıktı.
  - Toraman vd. (2023) [B6]: Türkçede morfolojik düzey tokenizer, standart BPE/WordPiece tokenizer'lardan daha düşük performans gösterdi.

  Bu iki bulgu, BERTurk'ün alt kelime yaklaşımını dolaylı olarak destekliyor. İki çalışma da BERTurk'ü değil, kendi modellerini kullanıyor.
- **Ek örnek:** Kavi (2021) [B7], Türkçe metin sınıflandırmada sözlük tabanlı yöntem, SVM, XGBoost ve önceden eğitilmiş bir transformer sınıflandırıcıyı karşılaştırdı; en iyisi transformer oldu. Kullanılan model adı sayfada yok. Bu yüzden "BERTurk üstündür" kanıtı olarak kullanılmamalı.

## 3. Uluslararası literatür: şikayet ve talep sınıflandırma, aciliyet, uyum ölçümü
- **Güçlü başlangıç yöntemleri:** Wang ve Manning (2012) [C1], n-gram tabanlı basit yöntemlerin duygu ve konu sınıflandırmada güçlü başlangıç noktaları olduğunu savunur. Bu kaynağın yalnızca künyesi doğrulandı; içerik iddiası başlığa dayanıyor.
- **Talep yönlendirme:** Mandal vd. (2018) [C5], helpdesk e-postalarını okuyup doğru çözüm ekibine yönlendiren bir sistem sundu. Sistem bir ensemble sınıflandırıcıyı kural motoruyla birleştiriyor. Yazarlar sistemin ayda yaklaşık 40.000 e-postayı yaklaşık %90 doğrulukla işlediğini bildiriyor. Bu da bir preprint.
- **Şikayet sınıflandırma:**
  - Airani vd. (2025) [C10]: 162.000'den fazla bankacılık şikayetinde LLM tabanlı sınıflandırıcıları güven skorlarıyla birleştiren bir ensemble önerdi.
  - Gopinathan ve Manzoor (2025) [C8]: Dondurulmuş MiniLM gömmeleri ve ek özelliklerle TF-IDF ve Word2Vec başlangıç yöntemlerini geçtiklerini bildirdi (doğruluk 0,8653, F1 0,8668). Veri setleri özette belirtilmediği için CFPB olduğu iddia edilmemeli.
  - Vaishnav vd. (2024) [C7]: CFPB şikayetlerinde kategori değil, firmanın yanıt süresini ve yanıt türünü tahmin etti. Bu yüzden ilgisi dolaylı.
- **Aciliyet:** Trabelsi, Soussilane ve Helbert (2023) [C6], sesli mesajların içeriğinden acil/acil değil sınıflandırması yaptı ve farklı vektörleme–sınıflandırıcı birleşimlerini karşılaştırdı. Kurgusu bizim TF-IDF/BERTurk karşılaştırmamıza benziyor. Ama alan şikayet değil, sesli mesaj; dolaylı emsal olarak sunulmalı.
- **Etiketleyiciler arası uyum:**
  - Cohen (1960) [C3]: iki etiketleyici için kappa katsayısının birincil kaynağı.
  - Landis ve Koch (1977) [C4]: kappa değerlerini yorumlama ölçeği.
  - Artstein ve Poesio (2008) [C2]: hesaplamalı dilbilimde uyum ölçümünün standart derlemesi.

  Aciliyet etiketlemesinin raporlanmasında bu üçü birlikte kullanılmalı.

## 4. Gürültülü etiket, kısayol öğrenme ve genelleme
- **Etiket gürültüsü:**
  - Frénay ve Verleysen (2014) [D1] ve Song vd. (2023) [D2]: Etiket gürültüsünün sınıflandırmada önemli bir sorun olduğunu ve derin ağların genellemesini bozduğunu derleyen iki çalışma.
  - Northcutt, Athalye ve Mueller (2021) [D3]: Yaygın benchmark test kümelerinde ortalama en az %3,3 etiket hatası olduğunu tahmin etti. Bu hataların model sıralamasını değiştirebildiğini gösterdi.

  D3, test kümemizi elle doğrulama kararımızın doğrudan gerekçesi.
- **Zayıf denetim:** Ratner vd. (2017) [D4], elle etiketlemenin darboğaz olduğu durumlarda eğitim verisinin zayıf denetimle üretilmesini önerdi (Snorkel). Bizim etiketlerimizin kaynağı, şikayetin listelendiği platform konu sayfası. Bu da bir zayıf denetim örneği.
- **Kısayol öğrenme:**
  - Geirhos vd. (2020) [D5]: Kısayolları, standart testlerde iyi ama zor koşullarda kötü sonuç veren karar kuralları olarak tanımlar.
  - McCoy, Pavlick ve Linzen (2019) [D6]: BERT dahil modellerin yüzeysel sezgilere dayandığını ve bu sezgilerin işe yaramadığı HANS veri setinde çok kötü sonuç verdiğini gösterdi.
  - Gururangan vd. (2018) [D7]: Veri toplama sürecinin etikete dair ipuçları bıraktığını gösterdi. SNLI'de etiket yalnızca hipotez cümlesinden %67, MNLI'de %53 doğrulukla tahmin edilebiliyor.

  Bizim "marka adı kısayolu" hipotezimiz bu çalışmalara benzetme yoluyla dayanıyor. Kaynaklar marka adından söz etmiyor.
- **Dağılım dışı genelleme:** Hendrycks vd. (2020) [D8], dağılım kayması altında önceden eğitilmiş Transformer'lardaki performans düşüşünün çok daha küçük olduğunu bildirdi. Bu bulgu "görülmemiş markaya genelleme" deneyinde BERTurk'ün TF-IDF'e göre avantajlı olabileceği beklentisini destekliyor. Çalışma İngilizce; Türkçe için doğrudan kanıt değil.

## Literatürdeki boşluk ve projenin özgün değeri
1. **Kamuya açık, çok alanlı Türkçe şikayet veri seti yok.** Mevcut Türkçe çalışmalar tek alanlı (gıda [A2], finans [A3]) ve verilerini paylaşmıyor. Bu proje 11 kategori ve 10'dan fazla markadan 6.345 şikayetle çok alanlı bir set kuruyor.
2. **Türkçe şikayetlerde aciliyet tespiti çalışılmamış.** Bulunan tek Türkçe öncelik çalışması başarısız sonuç bildiriyor [A6]. Uluslararası emsal ise başka bir alandan [C6]. Yazılı yönergeyle elle etiketlenmiş ve kappa ile ölçülmüş bir aciliyet etiketi literatüre katkı olur.
3. **Zayıf etiketin ve kısayolların etkisi Türkçe şikayet verisinde ölçülmemiş.** Gürültülü etiket [D1–D4] ve kısayol öğrenme [D5–D7] genel literatürde iyi belgelenmiş. Bu proje bunları Türkçe şikayet verisinde iki deneyle somut olarak ölçebilir: marka maskeli/maskesiz eğitim ve görülmemiş markada test.

## Kaynakça
Biçim APA 7'ye yakın tutuldu. "Doğrulama" sütunu kaynağın nereden kontrol edildiğini gösteriyor. **Ön baskı** etiketli kaynaklar hakemli yayın değil; raporda bu şekilde belirtilmeli.

| Kod | Kaynak | Doğrulama |
|---|---|---|
| A1 | Şahinuç, F., Toraman, Ç., & Koç, A. (2021). Topic detection based on deep learning language model in Turkish microblogs [Türkçe mikroblog metinlerinde derin öğrenme dil modeli tabanlı konu tespiti]. *29th Signal Processing and Communications Applications Conference (SIU)*, 1–4. https://doi.org/10.1109/SIU53274.2021.9477781 | Crossref + Bilkent deposu |
| A2 | Bozyiğit, F., Doğan, O., & Kılınç, D. (2022). Categorization of customer complaints in food industry using machine learning approaches. *Journal of Intelligent Systems: Theory and Applications, 5*(1), 85–91. https://doi.org/10.38016/jista.954098 | Crossref + DergiPark (yazar sırası düzeltildi) |
| A3 | Anagün, Y., Bolel, N. S., Işık, Ş., & Özkan, Ş. E. (2022). Deep learning-based customer complaint management. *Journal of Organizational Computing and Electronic Commerce, 32*(3–4), 217–231. https://doi.org/10.1080/10919392.2023.2210049 | Crossref + ESOGÜ AVESİS (çevrimiçi 2023) |
| A4 | Öztürk, C. E., Yılmaz, E. H., & Köksal, Ö. (2023). Transformer-based bug/feature classification. *31st Signal Processing and Communications Applications Conference (SIU)*, 1–4. https://doi.org/10.1109/SIU59756.2023.10223806 | Crossref + Bilkent deposu (başlık ve adlar düzeltildi) |
| A5 | Marangoz, K. (2023). *Türkçe metinlerde farklı temsil modelleri ve öğrenme yöntemleri ile duygu analizi karşılaştırması* [Lisansüstü tez]. Bursa Teknik Üniversitesi. https://acikerisim.btu.edu.tr/items/af4d5548-3d15-47d1-b829-2bb5d3f7a724 | Yalnızca kurumsal depo (veritabanı kaydı yok) |
| A6 | Akgümüş, M. M. (2023). *Duygu analiziyle müşteri profili oluşturma ve şikayet önceliklendirme* [Lisansüstü tez]. İstanbul Ticaret Üniversitesi. https://acikerisim.ticaret.edu.tr/items/3499e3f6-f070-4b93-9a4c-1fc33260e3ce | Yalnızca kurumsal depo (veritabanı kaydı yok) |
| A7 | Kilinc, M. (2026). What do users complain about? A BERTopic study on Turkish e-commerce app reviews. *Electronic Commerce Research*. Çevrimiçi önce yayın. https://doi.org/10.1007/s10660-026-10182-9 | Crossref + KTÜ AVESİS |
| B1 | Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *Proceedings of NAACL-HLT 2019*, 4171–4186. https://doi.org/10.18653/v1/N19-1423 | ACL Anthology + Crossref |
| B2 | Schweter, S. (2020). *BERTurk – BERT models for Turkish* (Version 1.0.0) [Model]. Zenodo. https://doi.org/10.5281/zenodo.3770924 | Zenodo + DataCite |
| B3 | Sun, C., Qiu, X., Xu, Y., & Huang, X. (2019). How to fine-tune BERT for text classification? *arXiv:1905.05583*. **Ön baskı.** https://doi.org/10.48550/arXiv.1905.05583 | arXiv + DataCite |
| B4 | Yildirim, S. (2024). Fine-tuning transformer-based encoder for Turkish language understanding tasks. *arXiv:2401.17396*. **Ön baskı.** https://doi.org/10.48550/arXiv.2401.17396 | arXiv + DataCite |
| B5 | Keren, O., Avinari, T., Tsarfaty, R., & Levy, O. (2022). Breaking character: Are subwords good enough for MRLs after all? *arXiv:2204.04748*. **Ön baskı.** https://doi.org/10.48550/arXiv.2204.04748 | arXiv + DataCite |
| B6 | Toraman, C., Yilmaz, E. H., Şahinuç, F., & Ozcelik, O. (2023). Impact of tokenization on language models: An analysis for Turkish. *ACM Transactions on Asian and Low-Resource Language Information Processing, 22*(4), 1–21. https://doi.org/10.1145/3578707 | Crossref + arXiv (bulgu düzeltildi) |
| B7 | Kavi, D. (2021). Turkish text classification: From lexicon analysis to bidirectional transformer. *arXiv:2104.11642*. **Ön baskı.** https://doi.org/10.48550/arXiv.2104.11642 | arXiv + DataCite (yıl düzeltildi) |
| C1 | Wang, S., & Manning, C. (2012). Baselines and bigrams: Simple, good sentiment and topic classification. *Proceedings of the 50th Annual Meeting of the ACL (Volume 2: Short Papers)*, 90–94. https://aclanthology.org/P12-2018/ | ACL Anthology (yalnızca künye) |
| C2 | Artstein, R., & Poesio, M. (2008). Inter-coder agreement for computational linguistics. *Computational Linguistics, 34*(4), 555–596. https://doi.org/10.1162/coli.07-034-R2 | ACL Anthology + Crossref |
| C3 | Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement, 20*(1), 37–46. https://doi.org/10.1177/001316446002000104 | Crossref (yalnızca künye) |
| C4 | Landis, J. R., & Koch, G. G. (1977). The measurement of observer agreement for categorical data. *Biometrics, 33*(1), 159–?. https://doi.org/10.2307/2529310 | Crossref (yalnızca künye; Crossref yalnızca başlangıç sayfasını veriyor, bitiş sayfasını makaleden ekleyin) |
| C5 | Mandal, A., Malhotra, N., Agarwal, S., Ray, A., & Sridhara, G. (2018). Cognitive system to achieve human-level accuracy in automated assignment of helpdesk email tickets. *arXiv:1808.02636*. **Ön baskı.** https://doi.org/10.48550/arXiv.1808.02636 | arXiv + DataCite |
| C6 | Trabelsi, A., Soussilane, S., & Helbert, E. (2023). Voicemail urgency detection using context dependent and independent NLP techniques. *Proceedings of ICAART 2023, Vol. 3*, 450–456. https://doi.org/10.5220/0011685800003393 | SciTePress + Crossref |
| C7 | Vaishnav, D., Neethinayagam, M., Khaire, A., & Woo, J. (2024). Predictive analysis of CFPB consumer complaints using machine learning. *arXiv:2407.06399*. **Ön baskı.** https://arxiv.org/abs/2407.06399 | arXiv + DataCite |
| C8 | Gopinathan, S. V., & Manzoor, M. F. (2025). Efficient multi-class analysis of consumer complaints using frozen MiniLM embeddings and neural networks. *International Journal of Advanced Computer Science and Applications, 16*(12). https://doi.org/10.14569/IJACSA.2025.0161202 | Crossref + yayıncı |
| C10 | Airani, P., Pipada, N., & Shah, P. (2025). Classification of complaints text data by ensembling large language models. *Proceedings of ICAART 2025, Vol. 3*, 679–686. https://doi.org/10.5220/0013173900003890 | SciTePress + Crossref |
| D1 | Frénay, B., & Verleysen, M. (2014). Classification in the presence of label noise: A survey. *IEEE Transactions on Neural Networks and Learning Systems, 25*(5), 845–869. https://doi.org/10.1109/TNNLS.2013.2292894 | Crossref + OpenAlex |
| D2 | Song, H., Kim, M., Park, D., Shin, Y., & Lee, J.-G. (2023). Learning from noisy labels with deep neural networks: A survey. *IEEE Transactions on Neural Networks and Learning Systems, 34*(11), 8135–8153. https://doi.org/10.1109/TNNLS.2022.3152527 | Crossref (dergi künyesi eklendi) |
| D3 | Northcutt, C. G., Athalye, A., & Mueller, J. (2021). Pervasive label errors in test sets destabilize machine learning benchmarks. *NeurIPS 2021 Datasets and Benchmarks Track*. https://arxiv.org/abs/2103.14749 | arXiv + OpenAlex |
| D4 | Ratner, A., Bach, S. H., Ehrenberg, H., Fries, J., Wu, S., & Ré, C. (2017). Snorkel: Rapid training data creation with weak supervision. *Proceedings of the VLDB Endowment, 11*(3), 269–282. https://doi.org/10.14778/3157794.3157797 | Crossref + PMC |
| D5 | Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., & Wichmann, F. A. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence, 2*(11), 665–673. https://doi.org/10.1038/s42256-020-00257-z | Crossref + arXiv |
| D6 | McCoy, R. T., Pavlick, E., & Linzen, T. (2019). Right for the wrong reasons: Diagnosing syntactic heuristics in natural language inference. *Proceedings of ACL 2019*, 3428–3448. https://doi.org/10.18653/v1/P19-1334 | ACL Anthology + Crossref |
| D7 | Gururangan, S., Swayamdipta, S., Levy, O., Schwartz, R., Bowman, S., & Smith, N. A. (2018). Annotation artifacts in natural language inference data. *Proceedings of NAACL-HLT 2018, Vol. 2*, 107–112. https://doi.org/10.18653/v1/N18-2017 | ACL Anthology + Crossref |
| D8 | Hendrycks, D., Liu, X., Wallace, E., Dziedzic, A., Krishnan, R., & Song, D. (2020). Pretrained transformers improve out-of-distribution robustness. *Proceedings of ACL 2020*, 2744–2751. https://doi.org/10.18653/v1/2020.acl-main.244 | ACL Anthology + Crossref |

C9 kodu B3 ile aynı makale olduğu için birleştirildi.

## Kullanırken dikkat edilecekler
- **Bulguyu yalnızca okuduğunuz yerden yazın.** Buradaki bulgular makalelerin özetlerinden doğrulandı, tam metinler okunmadı. Raporda bir sayıyı ya da yöntem ayrıntısını kullanmadan önce makalenin kendisine bakın.
- **C4'ün bitiş sayfası eksik.** Crossref yalnızca başlangıç sayfasını (159) veriyor. Bitiş sayfasını makalenin kendisinden ekleyin.
- **Bazı kaynaklar yalnızca dolaylı destek veriyor:** A4 (hata raporu), A5 (duygu analizi), A7 (konu modelleme), B5–B6 (BERTurk değil), C6 (sesli mesaj), C7 (yanıt süresi), D6–D8 (İngilizce). Bunlar "doğrudan kanıt" gibi sunulmamalı.
- **Elenen ama değerli olabilecek iki aday var.** Koruyan ve Ekeryılmaz (2022) ile TR Dizin'deki COVID dönemi kargo şikayetleri çalışması (kayıt 1146592) Şikayetvar verisiyle yapılmış görünüyor. Ama sayfaları açılamadığı için doğrulanamadı. Ekipten biri kütüphane erişimiyle bakmalı; doğrulanırsa bu proje için en yakın emsaller olurlar.

## Tarama nasıl yapıldı (raporun yöntem bölümü için)
1. **Planlama:** Dört tema belirlendi: Türkçe şikayet ve metin sınıflandırma, dil modelleri, uluslararası şikayet/aciliyet/uyum çalışmaları, gürültülü etiket ve kısayol öğrenme. Her tema için arama alanları seçildi: DergiPark, TR Dizin, YÖK Tez, ACL Anthology, IEEE Xplore, arXiv, Semantic Scholar, OpenAlex.
2. **Arama:** Her tema ayrı bir yapay zekâ ajanıyla tarandı. Kural şuydu: her kaynağın sayfası gerçekten açılacak, künye yalnızca sayfada görüneni yazacak, sayfadan birebir kısa bir alıntı alınacak. Toplam 32 aday listeye girdi; 17 aday doğrulanamadığı için baştan elendi.
3. **Otomatik kontrol** (`scripts/kaynak_kontrol.py`): Her kaynak Crossref, DataCite ve OpenAlex veritabanlarında sorgulandı; başlık, yıl ve ilk yazar karşılaştırıldı. Ayrıca alıntının sayfanın ham metninde gerçekten geçip geçmediği, araya hiçbir model girmeden kontrol edildi.
4. **Bağımsız doğrulama:** Kaynakları bulmamış ayrı ajanlar her kaynağı yeniden açtı. Künyeyi (yazar sırası dahil) ve bulgu iddiasının sayfada desteklenip desteklenmediğini kontrol ettiler. Sonuç: 31 tekil kaynağın tamamı gerçek çıktı; 14'ünde düzeltme gerekti. En önemlisi, bir kaynağın (B6) bulgusu ters yazılmıştı.
5. **Sentez:** Bu belge yalnızca doğrulanmış ve düzeltilmiş bilgilerden yazıldı.
