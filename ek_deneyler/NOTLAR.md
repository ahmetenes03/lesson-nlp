# Ek deneyler (17 Aralık 2026)

> **Devir paketindeki kopya:** `paket/dosyalar` = paketteki `dosyalar/`. `temiz_*/data` ve `temizB_*/data` metin içerdiği için pakete konmadı; `betikler/temizle.py` ile yeniden üretilir. LLM'i üçüncü ayıklayıcı yapan deney (`betikler/llm_ayiklama.sh`) 17 Aralık 15.00'te 4090'da başlatıldı; **sonuçları bu kopyada yok** (bitince `~/Downloads/llm_ayiklama_*.zip`).

Bu klasör repo dışındadır. `~/lesson-nlp`'de (GitHub'a bağlı olmayan zip kopyası) yalnızca `python -m sikayet.deney_gpu ozet` çalıştırıldı; bu, `outputs/gpu_ozet.md/json`'u GCE ve XLM-R satırlarıyla güncelledi. Repodaki kod (`sikayet` paketi)
değiştirilmeden kullanıldı. Bulgular ekip onaylarsa rapora ve (Ahmet eklerse) repoya taşınır.
**Gizlilik:** `paket/` ve `temiz_*/data/` maskeli şikayet metni içerir; paylaşmayın. `sonuc/` altındaki
JSON/MD dosyalarında metin yoktur.

## Klasörler
- `paket/` — devir paketinin kopyası (altın set, tahminler).
- `betikler/` — bu nottaki her sonucu üreten betikler (çalıştırma komutu her dosyanın başında).
- `temiz_cl`, `temiz_py0.3`, `temiz_py0.5` — şüpheli zayıf etiketleri çıkarılmış veri (aşağıda).
- `temizB_*`, `oof_berturk/` — aynı ayıklama BERTurk olasılıklarıyla (§4b). `temizB_*/data/` de metin içerir.
- `sonuc/` — sonuç dosyaları ve loglar.

## 1. Ana bulgu doğrudan görünüyor (gürültü izleme)
Zayıf etiketin YZ etiketinden farklı olduğu 205 test kaydı (musteri_hizmetleri hariç):

| Model | Seed | Zayıfa giden | YZ'ye giden | Etiketler aynıyken doğruluk |
|---|---|---|---|---|
| TF-IDF + LR (C dev-YZ ile seçildi) | 1 | %43,4 | %41,5 | %95,1 |
| BERTurk (ana) | 5 | %57,5 ± 2,7 | %29,7 ± 2,7 | %94,6 ± 0,9 |
| BERTurk + GCE | 5 | %56,5 ± 2,8 | %31,0 ± 2,0 | %94,8 ± 0,5 |

İki etiket aynıyken modeller eşit; fark tamamen gürültülü kayıtlarda. (`sonuclar.md` §3b'de CPU koşusu için
aynı analiz vardı; burada GPU'nun 5 seed'i ve GCE eklendi.) BERTurk'ün dev skoru 4 epoch boyunca düşmüyor;
"ezberleme" yerine "zayıf etiketin sistematik hatasını (koleksiyon→kategori) öğreniyor" demek daha doğru.

## 2. Güven aralıkları (eşleşik bootstrap, 2000 örnek; makro F1, 10 sınıf)
İnsan altın seti (n=193): TF-IDF 0,815 [0,753–0,867]; BERTurk ana 0,787 ± 0,015 [0,730–0,834];
BERTurk GCE 0,794. BERTurk − TF-IDF farkı −0,028 [−0,066, +0,010]: altın sette fark **anlamlı değil**
(n küçük). YZ test etiketinde (n=929) aynı fark −0,032 [−0,047, −0,016]: **anlamlı**.

## 3. Ana sonuç tablosu (makro F1, 10 sınıf; 5 seed ortalaması ± ss; köşeli parantez %95 GA)

| Model | YZ test (n=929) | İnsan altın (n=193) | Zayıf≠YZ kayıtlarında zayıfa giden |
|---|---|---|---|
| TF-IDF + LR | 0,827 | 0,820 | %43 |
| TF-IDF + LR, temiz (p<0,5) | 0,826 | 0,821 | %47 |
| BERTurk (ana) | 0,788 ± 0,007 | 0,787 ± 0,015 | %57 |
| BERTurk + GCE | 0,794 ± 0,007 | 0,794 ± 0,015 | %56 |
| XLM-R large | 0,794 ± 0,008 | 0,805 ± 0,015 | %56 |
| BERTurk, temiz (confident joint, %3,6 çıkarıldı) | 0,800 ± 0,011 | 0,795 ± 0,029 | %55 |
| **BERTurk, temiz (p<0,3, %10,6 çıkarıldı)** | **0,811 ± 0,004** | **0,820 ± 0,010** | **%52** |
| BERTurk, temiz (p<0,5, %17,8 çıkarıldı) | 0,809 ± 0,005 | 0,820 ± 0,010 | %52 |

TF-IDF satırı, BERTurk ile aynı protokolle (C dev'in YZ etiketiyle seçildi) yeniden eğitildi; Ahmet'in
koşusu (C zayıf dev etiketiyle) 0,819 / 0,815 veriyordu. Bulgular ikisinde de aynı.

**Temizliğin BERTurk'e kazancı (aynı seed'ler, eşleşik bootstrap):**
- YZ test: confident joint +0,012 [+0,005, +0,019]; p<0,3 +0,023 [+0,014, +0,034]; p<0,5 +0,021 [+0,012, +0,031].
- İnsan altın: confident joint +0,008 [−0,011, +0,027]; p<0,3 +0,032 [+0,010, +0,057]; p<0,5 +0,033 [+0,009, +0,057].
- TF-IDF'in aynı temizlikten kazancı: ≈0 (−0,001 / +0,001).

**Yorum (rapora):**
1. Gürültülü etiket BERTurk'ü TF-IDF'ten çok daha fazla etkiliyor. Aynı temizlik BERTurk'e 2–3 puan
   kazandırıyor, TF-IDF'e hiçbir şey kazandırmıyor. Ana bulgunun en doğrudan sınavı bu ve bulgu tutuyor;
   ama kazanç ayıklayıcıya bağlı: BERTurk kendi ayıkladığı veriden kazanmıyor (§4b).
2. Doz-yanıt: %3,6 çıkarınca küçük kazanç, %10,6'da büyük kazanç, %17,8'de doyuyor. Zayıf etikete gitme
   oranı da %57'den %52'ye iniyor.
3. Temiz veriyle altın sette BERTurk TF-IDF'i yakalıyor (0,820'ye 0,820). YZ testinde hâlâ 1,5–2 puan
   geride (fark sınırda anlamlı).
4. Daha büyük model (XLM-R large, 560M) ve gürültüye dayanıklı kayıp (GCE) yalnızca küçük fark yaratıyor
   (+0,006/+0,007, anlamlı değil); ikisi de zayıf etiketi BERTurk kadar izliyor. Sorun model kapasitesi değil,
   etiket. GCE rastgele gürültü için tasarlandı; buradaki gürültü sistematik (koleksiyon→kategori).
5. **Sınır:** Ayıklamayı TF-IDF yaptı. Bağımsız ayıklayıcıyla (BERTurk) tekrarlandı: kazanç büyük ölçüde
   kayboluyor, ama TF-IDF ayıklamasının kazancı TF-IDF'in hatalarını kopyalamaktan da gelmiyor (§4b).
   Eşikler (0,3 ve 0,5) teste bakılmadan önceden seçildi.

## 4. Temizlenmiş eğitim etiketi
TF-IDF'in katlar dışı olasılığıyla (yakın tekrarlar aynı katta, 5 kat) şüpheli zayıf etiketler bulundu.
Dev'de YZ etiketiyle ölçülen ayıklama kalitesi:

| Varyant | Train'den çıkan | Dev'de isabet | Dev'de yakalama |
|---|---|---|---|
| `temiz_cl` (confident joint) | 157 (%3,6) | %90 | %18 |
| `temiz_py0.3` (p(zayıf) < 0,3) | 462 (%10,6) | %83 | %39 |
| `temiz_py0.5` (p(zayıf) < 0,5) | 774 (%17,8) | %70 | %61 |

TF-IDF'i temiz veriyle eğitmek pek değiştirmiyor (YZ test 0,826–0,828, altın 0,819–0,826; temel 0,827 /
0,820). Beklenen: ayıklamayı TF-IDF'in kendisi yaptı. Yan bulgu: dev-YZ'ye göre en iyi C gürültülü veride
0,125 (güçlü düzenlileştirme), en geniş temizlikte 1'e çıkıyor. TF-IDF'in gürültüye dayanıklılığının bir
kaynağı düzenlileştirme. BERTurk sonuçları §3'te.

## 4b. Bağımsız ayıklayıcı: BERTurk ile aynı ayıklama (2 ayıklayıcı × 2 model)
Soru: "BERTurk temiz veriyle TF-IDF'e yetişti" bulgusu, temiz verinin TF-IDF'in görüşüne yaklaşmasından mı
geliyor? Aynı ayıklama, aynı katlar ve aynı kurallarla, bu kez BERTurk'ün katlar dışı olasılığıyla yapıldı
(`betikler/oof_berturk.py`: 5 kat × 3 seed, sabit 2 epoch = ana koşularda seçilen epoch'ların ortancası;
dev-YZ ve test kullanılmadı). `temizle.py --oof`, eski TF-IDF olasılıklarıyla eski verileri bayt bayt aynı üretti.

| Ayıklayıcı, kural | Train'den çıkan | Dev isabet / yakalama | TF-IDF bayraklarıyla ortak (Jaccard) |
|---|---|---|---|
| TF-IDF, p<0,3 | 462 (%10,6) | %83 / %39 | — |
| BERTurk, CL | 238 (%5,5) | %79 / %24 | 97 ortak (0,33) |
| BERTurk, p<0,3 | 429 (%9,9) | %77 / %35 | 302 ortak (0,51) |
| BERTurk, p<0,5 | 576 (%13,3) | %70 / %43 | 457 ortak (0,51) |

Makro F1 (10 sınıf; BERTurk 5 seed; köşeli parantez: temizlenmemiş haline göre fark, %95 GA):

| Model ← ayıklayıcı | YZ test | İnsan altın |
|---|---|---|
| BERTurk ← yok (ana) | 0,788 | 0,787 |
| BERTurk ← TF-IDF p<0,3 | 0,811 [+0,014, +0,034] | 0,820 [+0,010, +0,057] |
| BERTurk ← BERTurk CL | 0,789 [−0,006, +0,009] | 0,786 [−0,021, +0,017] |
| BERTurk ← BERTurk p<0,3 | 0,792 [−0,004, +0,013] | 0,788 [−0,019, +0,020] |
| BERTurk ← BERTurk p<0,5 | 0,796 [−0,001, +0,018] | 0,797 [−0,015, +0,035] |
| TF-IDF ← yok | 0,827 | 0,820 |
| TF-IDF ← BERTurk (üç kural) | 0,826–0,827 (fark ≈0) | 0,814–0,828 (anlamlı değil) |

Zayıf≠YZ kayıtlarında BERTurk'ün zayıf etikete gitme oranı: BERTurk ayıklamasıyla %58–59 (ana %57,5), TF-IDF
ayıklamasıyla %52.

"Kopyalama" sınaması (YZ test, n=929; TF-IDF'in yanlış olduğu 156, doğru olduğu 773 kayıt; 5 seed ortalaması):

| BERTurk eğitim verisi | TF-IDF yanlışken aynı yanlışı yapan | TF-IDF doğruyken doğru | TF-IDF yanlışken doğru |
|---|---|---|---|
| ana | %67,7 | %92,5 | %16,8 |
| TF-IDF ayıkladı p<0,3 | %69,1 | %94,6 | %19,5 |
| TF-IDF ayıkladı p<0,5 | %71,0 | %94,9 | %16,0 |
| BERTurk ayıkladı p<0,3 | %68,5 | %93,1 | %15,6 |

**Yorum (rapora):**
1. Kazanç ayıklayıcıdan bağımsız değil: BERTurk kendi olasılıklarıyla ayıklanmış veriden anlamlı kazanmıyor;
   TF-IDF'in ayıklamasından kazanıyor. TF-IDF iki ayıklamadan da kazanmıyor.
2. Ama TF-IDF ayıklamasının kazancı TF-IDF'in hatalarını kopyalamaktan gelmiyor: p<0,3'te BERTurk'ün TF-IDF'le
   aynı yanlışı yapma oranı yalnız %67,7 → %69,1; kazanç TF-IDF'in doğru bildiği kayıtlarda (%92,5 → %94,6) ve
   TF-IDF'in yanlış bildiği kayıtlarda bile (%16,8 → %19,5) geliyor. p<0,5'te kopyalama biraz daha belirgin (%71,0).
   TF-IDF'in yanlış olduğu altküme küçük (156); bu farklar yaklaşık okunmalı.
3. Olası açıklama: bir model, kendi zorlandığı kayıtları işaretler; onları çıkarmak ona yeni bir şey öğretmez.
   Farklı tümevarım yanlılığı olan bir ayıklayıcı (TF-IDF), BERTurk'ün ezberleyeceği sistematik gürültüyü
   buluyor. İki ayıklayıcı bayrakların yalnız yarısında ortak (Jaccard ≈0,5); TF-IDF dev'de daha isabetli
   (%83'e %77). Gürültüyü başka bir ağın seçtiği "co-teaching" (Han vd., 2018) yaklaşımı aynı fikre dayanır;
   **kaynak rapora konmadan doğrulanmalı.**
4. Rapordaki ifade şöyle olmalı: "Ayrı bir model (TF-IDF) ile ayıklanmış etiketler BERTurk'e 2–3 puan
   kazandırıyor; BERTurk kendi ayıklamasından kazanmıyor." "Temiz etiket her durumda kazandırır" denmemeli.

## 5. Aciliyet için BERTurk
Aynı protokol: dev YZ etiketi (n=934, %10,7 ACIL), 5 katlı CV ile epoch ve eşik, test bir kez.
Betik: `betikler/aciliyet_berturk.py`, puanlama `betikler/aciliyet_puanla.py`.

**Deneme 1 (en fazla 4 epoch):**

| Skor | YZ test AP (n=938) | İnsan altın AP (n=198) [%95 GA] |
|---|---|---|
| Konuya dayalı kural | 0,202 | 0,316 [0,22–0,44] |
| TF-IDF + LR | 0,566 | **0,699** [0,58–0,81] |
| BERTurk (5 seed, seed başına) | 0,533 ± 0,067 | 0,569 [0,45–0,69] (TF-IDF'ten anlamlı düşük) |
| BERTurk (5 seed skor ortalaması) | 0,590 | 0,642 [0,50–0,77] (fark anlamlı değil) |

- BERTurk seed'ler arasında kararsız (altın AP 0,52–0,60). Eşikli kullanımda kesinliği düşük
  (0,45–0,68), duyarlılığı benzer (0,21–0,50).
- TF-IDF'in kaçırdığı 27 ACIL'in seed'e göre 3–12'sini yakalıyor, ama daha çok yanlış alarm pahasına.
- Yorum: 934 eğitim örneğiyle bağlamsal model aciliyette TF-IDF'i geçemiyor. Darboğaz model değil;
  aciliyet etiketinin az ve YZ kaynaklı olması (insan eşiğiyle uyumu κ 0,63).
- Dev CV skoru 4. epoch'ta hâlâ yükseliyordu. Bu yüzden 8 epoch'luk tek bir ek deneme yapıldı (yine dev'de
  seçim). İki deneme de raporda "planlanan/yapılan" kısmında yazılmalı.

**Deneme 2 (en fazla 8 epoch; seçilen epoch çoğunlukla 6):** YZ test AP 0,549 ± 0,025 (topluluk 0,597);
altın AP seed başına 0,557 [0,44–0,69] (TF-IDF'ten anlamlı düşük), topluluk 0,585. Seed'ler arasında
altın AP 0,45–0,74. Daha uzun eğitim sonucu değiştirmedi. **Sonuç: aciliyette TF-IDF + LR en iyi ve en
kararlı model.** Konu sınıflamasıyla birlikte "az ve gürültülü etiketle basit model daha sağlam" bulgusunu
destekliyor (`sonuc/aciliyet_karsilastirma*.json`).

## 6. Maskeleme taraması (6.345 kayıt, kaba desenler; `sonuc/maske_tarama.json`)
Açık e-posta, açık telefon, TC kimlik, IBAN, 16 haneli kart: **0**. Kısmen maskeli telefon (sitenin kendi
maskesi gibi) 374; kartın son 4 hanesi 114; yalnız soyadı maskeli ad 111 (bir kısmı yanlış alarm);
sokak/cadde/apartman/No içeren adres 154; "Ben/Adım + ad soyad" 5 (ikisi gerçek ad, gerisi yanlış alarm).
Rapora öneri: "Otomatik maskeleme yüksek riskli tanımlayıcıları (e-posta, telefon, kimlik no, IBAN, kart)
temizledi; kısmen maskeli numaralar, kartın son haneleri ve bazı adres parçaları kaldı."

## 7. robots.txt (açık konu kapandı)
Canlı dosyada (17 Aralık) ve repodaki 18 Ekim kaydında (`tests/test_istemci.py`) `Disallow: *?*` ile
birlikte `Allow: /*?page*` var. En uzun eşleşme kuralına (RFC 9309) göre `?page=N` izinli; toplayıcı bu
kuralı uyguluyor ve testi var. Önceki "?'li URL'ler yasak" notu Allow satırını atlamıştı.

## 8. Kaynak kontrolü
- Doğrulandı (künye + özet): Ayanoğlu vd. 2023 (DergiPark), Karagöz 2023 tezi (Tez no 881110),
  Akgümüş 2023 tezi (İstanbul Ticaret Ü. deposu; derece sayfada yazmıyor), TrBanking77 (sayılar ve
  lisans tutuyor).
- Blümel ve Zaki 2022: künye Crossref/OpenAlex ile doğrulandı; özet "BERT ve TF-IDF+LR en yüksek makro
  F1" diyor. **%67 değeri ve verinin Almanca olduğu doğrulanamadı** (PDF'e erişim engelli). Raporda yalnız
  özetteki ifade kullanılmalı ya da PDF'i biriniz tarayıcıdan açıp kontrol etmeli.
- Ayanoğlu'ndaki 103.303 yorum ve kategori adları, Karagöz'deki sayısal sonuçlar özetle doğrulanamadı.

## 9. Yerel LLM ile sıfır atış (Qwen3-8B, Llama-3.1-8B-Instruct)
**Yöntem:** İstem = ekibin etiketleme yönergesi (konu kuralı, 11 seçenek, aciliyet ölçütleri, yönergedeki kurgu
örnekler). Eğitim ve etiketli örnek yok. Cevap tek harf; üretim yapılmadan ilk token'daki harf olasılıkları
okunur (belirlenimci). Konu iki türlü puanlandı: 10 seçeneğe sınırlı (eğitilmiş modellerle aynı etiket kümesi;
ana satır) ve 11 seçenekli. Llama'ya "Cevap:" ön eki verildi: ön eksiz cevaba "Cevap: A" diye başlıyordu
(yalnız biçim; dev'in ilk 40 kaydında görüldü). Harflere düşen olasılık Qwen 0,999, Llama 0,97. İstem teste
bakılarak değiştirilmedi. Betikler `llm_sifir_atis.py`, `llm_puanla.py`; sonuçlar `sonuc/llm_puan.*`,
`sonuc/guven_llm.*`.

**Konu (makro F1, 10 sınıf; köşeli parantez: TF-IDF'e göre fark, %95 GA)**

| Model | YZ test (n=929) | İnsan altın (n=193) |
|---|---|---|
| TF-IDF + LR | 0,827 | 0,820 |
| BERTurk (ana) | 0,788 | 0,787 |
| BERTurk, TF-IDF ile ayıklanmış etiketle | 0,811 | 0,820 |
| Qwen3-8B, sıfır atış | 0,790 [−0,067, −0,003] | 0,746 [−0,155, +0,007] |
| Llama-3.1-8B, sıfır atış | 0,776 [−0,081, −0,020] | 0,757 [−0,137, +0,011] |

11 seçenekli: Qwen 0,784 / 0,721; Llama 0,769 / 0,744. Müşteri hizmetleri (YZ test, 16 kayıt): Qwen 12'sini,
Llama 13'ünü buluyor ama bu etiketi 43 ve 53 kayda veriyor (çoğu yanlış alarm). Eğitilmiş modeller bu sınıfı
hiç tahmin edemiyor. Dev YZ'de ikisi de 0,745; testten düşük (TF-IDF'te dev ve test yakın).

**Aciliyet (ortalama kesinlik, AP)**

| Skor | YZ test | İnsan altın [%95 GA] | Altında 0,5 eşiğinde kesinlik / duyarlılık | TF-IDF'in kaçırdığı 27 ACIL'den yakalanan |
|---|---|---|---|---|
| TF-IDF + LR | 0,566 | 0,699 [0,58–0,81] | (dev eşiğiyle 1,0 / 0,36) | — |
| Qwen3-8B | 0,255 | 0,427 [0,33–0,54], TF-IDF'ten anlamlı düşük | 0,37 / 0,88 | 23 |
| Llama-3.1-8B | 0,356 | 0,480 [0,35–0,64], TF-IDF'ten anlamlı düşük | 0,34 / 0,79 | 21 |

**Yorum (rapora):**
1. Hiç eğitim verisi görmeden 8B LLM'ler konu sınıflamada YZ testinde BERTurk (ana) düzeyine geliyor
   (0,78–0,79), ama TF-IDF'in gerisinde (anlamlı). İnsan altın setinde 0,75–0,76; TF-IDF'e göre fark sınırda
   (GA 0'ı zar zor içeriyor). Yani 4.300 zayıf etiketli kayıtla eğitilen basit model, yönergeyle yönlendirilen
   8B LLM'den daha iyi: etiketli veri hâlâ değerli.
2. Qwen YZ etiketine insan etiketinden daha çok uyuyor (0,790'a 0,746); Llama'da fark küçük (0,776'ya 0,757);
   eğitilmiş modellerde fark yok. Olası açıklama: YZ test etiketleri de bir LLM'den (Claude) geldi ve LLM'ler
   benzer yorumlar paylaşıyor. İnsan altın setinin gerekliliğini destekleyen bir **ipucu**; n küçük ve dev
   sonucu (0,745) bu tabloyla tam uyuşmuyor, kesin bulgu olarak yazılmamalı.
3. Aciliyette LLM'ler kayıtların yaklaşık yarısına ACIL diyor (YZ'de %12, insan altında %21); yönergedeki
   "öfke tek başına aciliyet değildir" kuralına rağmen aşırı hassas. Sıralama gücü (AP) TF-IDF'ten anlamlı
   düşük; ama TF-IDF'in kaçırdığı ACIL'lerin çoğunu yakalıyor (yüksek duyarlılık, düşük kesinlik). Altın AP'nin
   YZ AP'sinden yüksek olması, LLM'in ACIL eşiğinin insanlarınkine YZ etiketinden daha yakın olduğunu gösteriyor.
4. Sınırlılık: tek istem, örneksiz (sıfır atış), 8B boyut, tek koşu. Daha büyük model ya da örnekli istem
   denenmedi. Raporda "planlanan/yapılan" kısmında ek deney olarak yazılmalı.
