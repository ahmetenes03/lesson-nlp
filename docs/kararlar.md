# Karar Kaydı

> Her karar: tarih, karar, neden, reddedilen alternatif. Kullanıcı "insan iş yükünü hesaba katmadan projeyi uçtan uca yürüt" dediği için (2026-11-29) aşağıdaki kararları ajan verdi. Hepsi geri alınabilir; ekip itiraz ederse değiştirilir.

## K-1 · 2026-11-29 · Modele yalnızca şikayet gövdesi girer, marka adları maskelenir
- **Karar:** Şikayetin başlığı modele verilmez; yalnızca gövde verilir. Ana deneylerde marka adları `[MARKA]` olarak maskelenir. Marka açık metin yalnızca karşılaştırma deneyinde kullanılır.
- **Neden:** Öneri metni "firma adı modele verilmez" diyor. Ayrıca Şikayetvar başlıkları çoğu zaman marka adı ve konu özeti içeriyor, bu da sızıntı yaratır. Marka adı kısayol olarak kullanılabiliyor; sonuçlar bunu doğruladı (`docs/sonuclar.md` Bulgu 2).
- **Reddedilen:** Başlık + gövde birlikte (sızıntı riski); marka açık ana deney.

## K-2 · 2026-11-29 · `musteri_hizmetleri` kaynaklı kayıtların zayıf etiketi platform koleksiyonundan türetilir
- **Karar:** Bu 600 kayıt, platformun atadığı koleksiyon aracılığıyla eşlenir (ör. `teslim` → `kargo_teslimat`, `iade` → `iade_iptal`). Belirsiz koleksiyonlar (`siparis`, `magaza`, `garanti`, boş) eğitime alınmaz. Sonuç: müşteri hizmetleri sınıfının zayıf etiketli eğitim verisi yok. Sınıf yalnızca etiketleme yönergesinde ve değerlendirmede yer alıyor.
- **Neden:** Ölçüm, bu kaynak sayfaların bir filtre olmadığını gösterdi: 600 kaydın 0'ı platformda bu koleksiyonda. Diğer 9 kategoride bu oran %100.
- **Reddedilen:** Bu kayıtları "müşteri hizmetleri" diye eğitmek (etiketin neredeyse tamamı yanlış olurdu); kategoriyi şemadan tamamen çıkarmak (asıl sorunun temsilci davranışı olduğu gerçek şikayetler var).

## K-3 · 2026-11-29 · Bölme bir kez yapıldı ve donduruldu
- **Karar:** Bölme gruba duyarlı ve katmanlıdır (`StratifiedGroupKFold`, 20 kat → 14/3/3, seed 42). Yakın tekrarlar (karakter n-gram kosinüs ≥ 0,9) aynı gruptadır. Atamalar `data/processed/bolum.json` dosyasına yazıldı; `hazirla` bu dosya varsa onu kullanır.
- **Neden:** Maskeleme kuralları sonradan düzeltildi (96 metin değişti). Bölmenin değişmemesi gerekiyordu, çünkü test kümesi önceden etiketlenmişti.
- **Reddedilen:** Her çalıştırmada yeniden bölmek.

## K-4 · 2026-11-29 · Bozuk 55 kayıt dışarıda bırakılır, yeniden indirilmez
- **Karar:** Ayrıştırıcının "benzer şikayetler" önizlemelerini şikayet sandığı 55 kayıt `bozuk` olarak işaretlendi ve eğitimle değerlendirmeden çıkarıldı. Ayrıştırıcı düzeltildi: gövde doğrulanamazsa artık `None` döner. Bunun için bir test de eklendi.
- **Neden:** Kullanıcının internet kotası kısıtlı. Kayıp verinin %0,9'u.
- **Reddedilen:** 55 sayfayı yeniden indirmek.

## K-5 · 2026-11-29 · Kategori şemasındaki açık sorular
- **Karar:** Şema 11 kategoride kalıyor. `siparis` ayrı kategori olmadı: eksik/yanlış ürün → `iade_iptal`, teslim edilmeyen sipariş → `kargo_teslimat`. "Teknik arıza", hizmet kesintisi (`teknik_ariza_hizmet`) ve cihaz arızası (`urun_ariza_kalite`) olarak ikiye ayrılmış durumda kalıyor. Ulaşım tek markadan geliyor ama kalıyor; bu sınırlılık raporda belirtilecek.
- **Neden:** Etiketleme sırasında `DIGER` bayrağı yalnızca birkaç kez kullanıldı. Şema metinleri büyük ölçüde karşılıyor.
- **Açık kalan:** Platform üyelik ücretleri (Ypro, Plus, Premium) dört kategoriye dağılıyor ve en çok karışan küme bu. Yönergeye "izinsiz ya da iptal edilemeyen üyelik ücreti → `abonelik_taahhut`" kuralı eklenmesi öneriliyor (v2, ekip onayıyla).

## K-6 · 2026-11-29 · Dev ve test etiketleri YZ taslak etiketi olarak üretildi
- **Karar:** Test (953) iki bağımsız Sonnet etiketleyiciyle etiketlendi; 57 anlaşmazlığa Opus hakemlik etti. Dev (951) tek Sonnet etiketleyiciyle etiketlendi. Etiketleyiciler kaynağı, markayı ve birbirlerinin kararlarını görmedi. Metinler kişisel veri ve marka maskeli olarak verildi. Her gerekçenin metinde birebir geçtiği makineyle doğrulandı (2.857 etiketten 3 istisna).
- **Neden:** Kullanıcı insan iş yükünü hesaba katmadan ilerlenmesini istedi. Yönergeye bağlı, belgelenmiş bir taslak, insan doğrulamasını hızlandırır.
- **Sınır:** Öneri metni, aciliyetin ekip tarafından elle verilmesini ve etiketleyiciler arası uyumun ölçülmesini istiyor. Bu etiketler **insan etiketi değildir**. Raporda kullanılmadan önce en az bir örneklem ekip tarafından kör olarak etiketlenmeli ve insan–YZ uyumu (κ) raporlanmalıdır. YZ–YZ uyumu (κ 0,97 / 0,83), aynı model kullanıldığı için olduğundan yüksek görünür.
- **Veri notu:** Maskelenmiş metinler etiketleme için yapay zekâ modeline (Anthropic) gönderildi. Ham veri ve kişisel veri gönderilmedi; maskeleme testli.
- **Reddedilen:** Etiketleri insan etiketi gibi sunmak; maskelemeden göndermek.

## K-7 · 2026-11-29 · Aciliyet modeli dev etiketleriyle eğitilir
- **Karar:** Train bölümünde aciliyet etiketi yok. Aciliyet modeli dev'deki YZ etiketleriyle (n=934) eğitildi; C ve eşik dev içinde 5 katlı çapraz doğrulamayla seçildi. Test bir kez puanlandı.
- **Neden:** 4.441 train kaydını da etiketlemek maliyetli olurdu ve konu modeli zaten zayıf etiketle eğitiliyor. Ayrıca dev'in, model seçimi için ayrılmış etiketli küme olarak kullanılması standart bir yaklaşım.
- **Reddedilen:** Train'in tamamını etiketlemek (bir sonraki adım olabilir; kazanç ölçülmeli).

## K-8 · 2026-11-29 · Alt markalar ve banka/ödeme markaları da maskelenir
- **Karar:** Marka sözlüğüne toplanan markaların alt markaları (Ypro, HepsiPay, Yemekpay, Türkcell yazımı) ile banka ve ödeme markaları (Yapı Kredi, Akbank, Ziraat, VakıfBank, İş Bankası, QNB, Enpara, Masterpass…) eklendi. Bütün deneyler yeniden çalıştırıldı; bölme değişmedi.
- **Neden:** Taramada Ypro 163, HepsiPay 90, Yemekpay 33 kayıtta açık kalmıştı. Bunlar kaynağı ele veren kısayollar olduğu için marka deneyini bozuyordu. Öneri metni de "firma adı modele verilmez" diyor.
- **Sınır:** Sözlük tabanlı maskeleme yeni ya da az geçen markaları kaçırabilir. Hata analizi bu düzeltmeden önceki model sürümünde yapıldı.

## K-9 · 2026-11-29 · BERTurk Windows'ta CPU ile eğitildi; bağımlılıklar sabitlendi
- **Karar:** BERTurk ince ayarı Windows `.venv`'de, torch'un CPU sürümüyle yapıldı (kullanıcı seçimi: "Yerelde CPU ile"). 3 epoch 174 dakika sürdü. `regex` paketi 2025.11.3 sürümüne sabitlendi.
- **Neden:** WSL'de venv kurulumu kullanıcı işlemi bekliyordu; CPU eğitimi tek gecede bitiyor. `regex` paketinin daha yeni sürümünün DLL'i Windows Uygulama Denetimi tarafından engellendi. Güvenlik ayarı değiştirilmedi.
- **Reddedilen:** Uygulama Denetimini kapatmak; Colab (veriyi dışarı taşımak gerekirdi).

## K-10 · 2026-11-29 · Yıldızlı e-posta ve TTNET maskelenir; BERTurk yeniden eğitilmedi
- **Karar:** İnsan doğrulama örneklemi kontrol edilirken sitenin yarı maskelediği e-postaların (`e*****@gmail.com`, 89 kayıt; ilk harf ve alan adı açık) ve TTNET marka adının (23 kayıt) açık kaldığı görüldü. İkisi de maskeleme fonksiyonuna testleriyle eklendi. Veri yeniden üretildi (127 metin değişti, bölme değişmedi). TF-IDF, aciliyet ve marka deneyleri yeniden çalıştırıldı; sayılar en fazla 1,5 puan değişti, bulguların hiçbiri değişmedi.
- **Neden:** Kişisel veri, ekip içinde paylaşılacak dosyaya girmemeli; marka adı kısayol oluşturur.
- **Sınır:** BERTurk düzeltme öncesi metinlerle eğitildi (kullanıcı kararı: 3 saatlik yeniden eğitime gerek yok). Fark 127 metindeki e-posta/TTNET parçalarıyla sınırlı.

## K-11 · 2026-12-14 · Transformer deneyleri 4090'da, çok seed'li ve dev YZ etiketiyle seçilerek tekrarlanır
- **Karar:** Ekipteki RTX 4090 makinesinde üç plan koşulur, her biri 5 seed (`sikayet.deney_gpu`): (1) BERTurk, max_len 512; (2) aynı model + gürültüye dayanıklı GCE kaybı (q=0,7); (3) XLM-RoBERTa-large. Epoch seçimi dev'in YZ etiketine göre (musteri_hizmetleri hariç 10 sınıf) yapılır; test yalnızca en sonda bir kez puanlanır. Sonuç seed'ler üzerinden ortalama ± standart sapma olarak, her koşu için TF-IDF'e karşı McNemar ile raporlanır. İlk CPU koşusu (K-9) karşılaştırma için olduğu gibi kalır.
- **Neden:** İlk BERTurk koşusunun sınırları (256 token ile metinlerin %29,5'inin kesilmesi, tek seed, zayıf etiketle epoch seçimi, K-10 öncesi metin) CPU süresinden kaynaklanıyordu. GPU'da bir koşu dakikalar sürüyor. GCE ve büyük model, ana bulguyu (güçlü modelin etiket gürültüsünü ezberlemesi) doğrudan sınıyor.
- **Veri:** GPU makinesine yalnızca `sikayet.paketle` paketi (maskeli gövde, bölüm, zayıf etiket, YZ konu/aciliyet; ham metin ve marka yok) elden taşınır. Testli.
- **Reddedilen:** Türkçe bir LLM'i (7-8B, QLoRA) sınıflandırıcı olarak ince ayarlamak — öneri kapsamının (TF-IDF ↔ BERTurk) dışında ve süreye sığmıyor; Colab (veriyi dış servise taşır).

## K-12 · 2026-12-16 · Altın set: 3 ekip üyesi, kör örneklem, çoğunluk oyu
- **Karar:** Testten seçilen 200 kayıtlık kör örneklemi (`sikayet.insan ornekle`, seed 42, YZ konusuna göre katmanlı) üç ekip üyesi (Emre, Mert, Ahmet) etiketledi. Ahmet etiketlerken YZ önerilerinden yararlandı (`data/etiket/insan/kisi3_kaynak.json`); bu, üretken YZ beyanında yazılır. Excel'de yalnızca sıra no ve maskeli metin vardı; YZ etiketi, kaynak ve marka yoktu. Altın etiket çoğunluk oyudur. Üç kişinin farklı dediği 2 kayıt (#62, #88) toplantıda uzlaştırıldı. Model tahminleri altın sete bakılarak değiştirilmedi.
- **Neden:** Dev/test etiketleri YZ taslağıdır (K-6). Öneri metni insan etiketi ve etiketleyiciler arası uyum istiyor.
- **Sonuç:** İnsan–insan uyumu yalnızca Emre–Mert çiftinden ölçülür: konu κ 0,900; aciliyet κ ilk turda 0,655, Emre 14 BELIRSIZ etiketini NORMAL'e çevirdikten sonra 0,785. Bağımsız tur (0,655) birincil değer olarak verilir.
- **Duyarlılık:** Bütün skorlar tek tek etiketçilere göre de hesaplandı; sıralama ve bulgular değişmedi (`docs/sonuclar.md` §3.1b).
- **Sınır:** n=200 olduğu için güven aralıkları geniş (±4–6 puan). Altın setteki 4 kaydın (#9, #65, #82, #124) metninde maskeleme izi var; bu metinler rapora alıntılanmaz.

## K-13 · 2026-12-17 · Ek deneyler (4090) repoya metinsiz olarak eklenir; seçimler dev-YZ ile
- **Karar:** 17 Aralık ek deneylerinin (güven aralıkları, gürültü izleme, etiket ayıklama, aciliyet için BERTurk, yerel LLM sıfır atış) betikleri ve metinsiz sonuçları `ek_deneyler/` altına eklendi. Metin içeren dosyalar (`*.jsonl`, `*.xlsx`, maskeleme taraması id listesi) eklenmedi. TF-IDF'in C değeri artık BERTurk ile aynı protokolle, dev-YZ'ye göre seçiliyor. Eski koşu (C zayıf dev'e göre) 0,819 / 0,815 veriyordu; yenisi 0,827 / 0,820. Bulgular değişmedi.
- **Neden:** Rapordaki her sayı repodan yeniden üretilebilmeli.
- **Sınır:** Betiklerdeki yollar 4090'daki klasör düzenine göre yazıldı (`ek_deneyler/README.md`).

## K-14 · 2026-12-17 · Eğitim setinin tamamı YZ ile etiketlendi (deney)
- **Karar:** Train'deki 4.402 kayıt, dev/test ile aynı yönerge ve istemle Claude Sonnet'e etiketletildi (kullanıcı onayıyla; maskeli metin). TF-IDF bu etiketle aynı protokolle yeniden eğitildi. Değerlendirme yalnızca insan altın setinde geçerli sayılır, çünkü YZ test etiketi aynı kaynaktan geliyor.
- **Sonuç:** Altın sette 10 sınıf: 0,820 → 0,839 (anlamlı değil). 11 sınıf: 0,732 → 0,809 (anlamlı). Aciliyet AP değişmedi (0,699).
- **Neden:** Zayıf etiketin yaklaşık %24'ü hatalı ve `musteri_hizmetleri` sınıfının eğitim örneği yok. YZ etiketi ucuz bir alternatif.
- **Reddedilen:** Ana sonuçları YZ eğitim etiketine göre değiştirmek. Projenin konusu zayıf etiketle karşılaştırma; bu deney ek bulgu olarak raporlanır. BERTurk eğitimi 4090'da yapıldı (18 Aralık): altın 0,863 / 11 sınıf 0,846; YZ etiketli TF-IDF'e farkı anlamlı değil (`ek_deneyler/sonuc/cuma/`).
