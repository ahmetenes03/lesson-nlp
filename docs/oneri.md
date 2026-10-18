# Proje Önerisi — Türkçe Şikayet Metinlerinin Otomatik Sınıflandırılması ve İlgili Birime Yönlendirilmesi

> Ekibin proje önerisi metni (kaynak belge). Kapsam değişirse burada güncellenir ve `docs/kararlar.md`'ye not düşülür.

## Problem
Şirketler ve kurumlar her gün yüzlerce serbest metinli şikayet alıyor. Bu şikayetler önce bir çalışan tarafından okunup ilgili birime (kargo, müşteri hizmetleri, teknik destek, faturalama vb.) aktarılıyor. Bu manuel süreç yavaş, hataya açık ve maliyetli. Projede amaç, şikayet metnini okuyup hangi kategoriye ait olduğunu ve ne kadar acil olduğunu otomatik belirleyen bir doğal dil işleme sistemi geliştirmek.

## Girdi ve çıktı
- Girdi: Kullanıcının yazdığı tek bir Türkçe şikayet metni.
- Çıktı: (1) şikayetin kategorisi, örneğin kargo/teslimat, ürün kalitesi, iade/iptal, fatura/ücretlendirme, müşteri hizmetleri, teknik arıza; (2) aciliyet etiketi (acil/normal).

## Kapsam
Yalnızca metin kullanılacak; firma adı, kullanıcı bilgisi gibi alanlar modele verilmeyecek. 10–15 kategoriyle sınırlı, yorum düzeyinde sınıflandırma yapılacak. Görsel ekler ve şikayete verilen cevaplar kapsam dışı.

## Veri
Kamuya açık Türkçe şikayet platformlarındaki, kategorisi belli şikayet metinleri. Her kategoriden dengeli sayıda örnek alınacak, kişisel veriler temizlenecek, ham veri GitHub'a yüklenmeyecek; yalnızca toplama yöntemi belgelenecek. Aciliyet etiketi ekip tarafından yazılı bir yönergeyle elle verilecek, etiketleyiciler arası uyum ölçülecek.

## Yöntem
Önce basit bir başlangıç yöntemi: TF-IDF vektörleri + Lojistik Regresyon. Ardından gelişmiş yöntem: Türkçe için önceden eğitilmiş BERTurk modelinin bu veriyle ince ayarı. İki yöntem aynı test kümesinde karşılaştırılacak.

## Değerlendirme
Sınıf başına F1, Macro-F1 ve karışıklık matrisi. Hangi kategorilerin birbirine karıştığı (örneğin kargo ↔ e-ticaret) incelenecek; yanlış sınıflanan en az 30 örnek elle analiz edilip hata türleri (kısa metin, birden fazla sorun içeren şikayet, yazım bozukluğu, alaycı ifade) raporlanacak.

## Beklenen sonuç
Eğitilmiş sınıflandırma modeli, başlangıç yöntemiyle karşılaştırmalı sonuç tabloları, hata analizi, çalıştırma adımlarını içeren GitHub deposu ve TÜBİTAK 2209-A formatında sonuç raporu.

## Kullanım alanı
Çağrı merkezleri, e-ticaret satıcıları ve belediye/kurum şikayet masaları; şikayetin doğru birime insan müdahalesi olmadan düşmesini sağlar.
