# AGENTS.md — lesson-nlp

> Repo anayasası. Her ajan seansının (Claude Code, Codex, …) ilk okuduğu dosya. `CLAUDE.md` yalnızca bunu içe aktarır.
> Genel kurallar: `C:/Projects/ajan-sistemi/yazilim/STANDART.md`. Burada yalnızca BU projeye özgü olanlar yazılır.

**Mod:** deneme  <!-- okul projesi (TÜBİTAK 2209-A); canlıya çıkmaz -->

## Ne bu?
Türkçe serbest metinli şikayetleri otomatik sınıflandıran bir NLP sistemi: girdi tek bir şikayet metni, çıktı (1) kategori (10–15 sınıf: kargo/teslimat, ürün kalitesi, iade/iptal, fatura/ücretlendirme, müşteri hizmetleri, teknik arıza …) ve (2) aciliyet (acil/normal). Başlangıç yöntemi TF-IDF + Lojistik Regresyon, gelişmiş yöntem BERTurk ince ayarı; ikisi aynı test kümesinde karşılaştırılır. Çıktı: eğitilmiş model, karşılaştırma tabloları, hata analizi, çalıştırma adımlı depo ve TÜBİTAK 2209-A formatında rapor.

- Ekip: 3 kişi · Süre: 2 ay (hedef bitiş ~2026-12-18)
- Proje önerisi metni: `docs/oneri.md` · Kararlar: `docs/kararlar.md` (oluşturulunca)

## Kapsam sınırları (öneriden, bağlayıcı)
- Modele **yalnızca metin** girer; firma adı, kullanıcı adı, tarih vb. alanlar verilmez.
- Görsel ekler ve şikayete verilen cevaplar kapsam dışı.
- Aciliyet etiketi ekip tarafından yazılı yönergeyle (`docs/aciliyet-yonergesi.md`) elle verilir; etiketleyiciler arası uyum (Cohen/Fleiss kappa) ölçülür ve raporlanır.

## Stack ve sürümler
- Python {{sürüm}} · scikit-learn · PyTorch + CUDA · Hugging Face `transformers` / `datasets` · BERTurk (`dbmdz/bert-base-turkish-cased` — {{kesinleşecek}})
- Ortam: **WSL2 Ubuntu + yerel RTX GPU**. Kod Windows'ta `C:\Projects\lesson-nlp`, WSL'den `/mnt/c/Projects/lesson-nlp` olarak çalıştırılır ({{venv/uv kararı}}).

## Komutlar
```bash
# Ortam kurulumu
{{komut}}

# Testler
{{test komutu}}

# Pipeline adımları (ilk dilimlerde netleşir)
{{veri hazırlama}} · {{baseline eğitimi}} · {{BERTurk eğitimi}} · {{değerlendirme}}
```

## Veri kuralları (bağlayıcı)
- **Ham veri, kişisel veri içeren her dosya ve eğitilmiş model ağırlıkları git'e girmez** (`data/`, `models/` `.gitignore`'da). Repoda yalnızca toplama/hazırlama yöntemi ve kodu belgelenir.
- Kişisel veri temizliği (isim, telefon, e-posta, TC no, sipariş/takip no, adres) modele girmeden önce tek bir fonksiyonda yapılır ve testlidir.
- Veri kaynağının lisansı / kullanım koşulları `docs/veri.md`'de kaynağıyla yazılır; koşulları kontrol edilmemiş siteden otomatik veri çekilmez.
- Train/val/test bölünmesi **bir kez**, sabit seed ile, stratified yapılır ve kaydedilir; iki yöntem aynı test kümesini kullanır. Test kümesi model seçimi/ayarı için kullanılmaz (yalnızca val).
- Yinelenen/çok benzer metinler bölünmeden önce temizlenir (train↔test sızıntısı).

## Deney kuralları
- Her deneyin seed'i, hiperparametreleri ve metrikleri kaydedilir; rapordaki her sayı bir komutla yeniden üretilebilir olmalı.
- Metrikler: sınıf başına F1, Macro-F1, karışıklık matrisi. Hata analizi: en az 30 yanlış sınıflanmış örnek elle etiketlenir (kısa metin, çoklu sorun, yazım bozukluğu, alay …).

## Yasaklar
- Ham veri / kişisel veri içeren çıktıyı commit'lemek, GitHub'a veya dış servise göndermek.
- Test kümesine bakarak hiperparametre ya da kategori seçmek.
- Sır (`.env`, HF/Kaggle token) commit'e, dokümana, loga yazılmaz.

## Test ortamı ve bitti tanımı (deneme modu)
- Testler riskli yerlerde zorunlu: kişisel veri temizliği, veri bölme (sızıntı yok, sınıf oranları korunuyor), etiket eşleme, metrik hesabı.
- Testler gerçek ham veriyle değil, repodaki küçük sentetik örneklerle çalışır.
- Bitti: ilgili testler çalıştırılıp geçtiği gösterildi · atomik commit · gerekiyorsa `docs/` güncellendi. **Push kullanıcının işi** (deploy yok).
