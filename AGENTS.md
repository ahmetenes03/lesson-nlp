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
- Aciliyet etiketi ekip tarafından yazılı yönergeyle (`docs/etiketleme-yonergesi.md`, bölüm 2) elle verilir; etiketleyiciler arası uyum (Cohen/Fleiss kappa) ölçülür ve raporlanır.

## Stack ve sürümler
- Python 3.13 · scikit-learn · PyTorch + CUDA · Hugging Face `transformers` / `datasets` · BERTurk (`dbmdz/bert-base-turkish-cased`, commit `b6e1de16`)
- **Veri toplama ve testler:** Windows, Python 3.13, `.venv` (requirements.txt). GPU gerekmez.
- **Eğitim:** WSL2 Ubuntu + yerel GPU (RTX 3050 Laptop, **4 GB VRAM**). BERTurk-base için fp16, kısa max_len (128–256), küçük batch ve gradient accumulation gerekir. Yetmezse Colab. WSL'deki Python 3.14'te `venv/ensurepip` eksik: `sudo apt install python3.14-venv` gerekli (kullanıcı yapar). **Mevcut karar (K-9):** ilk BERTurk eğitimi Windows `.venv`'de CPU ile yapıldı (torch CPU, ~3 saat). **K-11:** sonraki transformer deneyleri ekipteki RTX 4090 makinesinde `sikayet.deney_gpu` ile; veri oraya yalnızca `sikayet.paketle` paketiyle, elden taşınır. torch requirements'ta değil, README'ye göre ayrı kurulur.

## Komutlar
```bash
# Ortam kurulumu (Windows)
python -m venv .venv && .venv/Scripts/python -m pip install -r requirements.txt

# Testler (ağa çıkmaz; sentetik HTML)
.venv/Scripts/python -m pytest -q

# Veri toplama (ayrıntı: docs/veri.md) — canlı siteye istek atar
.venv/Scripts/python -m sikayet.topla kesfet <marka>
.venv/Scripts/python -m sikayet.topla calistir [--hedef N] [--kategori ...]

# Veri hazırlama → modeller → değerlendirme (sıra ve ayrıntı: docs/sonuclar.md "Yeniden üretmek için")
.venv/Scripts/python -m sikayet.hazirla              # maskeleme, tekrar grupları, DONDURULMUŞ bölme
.venv/Scripts/python -m sikayet.model_tfidf --alan metin_markasiz
.venv/Scripts/python -m sikayet.etiket uyum|birlestir
.venv/Scripts/python -m sikayet.degerlendir outputs/<model>
.venv/Scripts/python -m sikayet.aciliyet
.venv/Scripts/python -m sikayet.deney_marka
.venv/Scripts/python -m sikayet.model_berturk --alan metin_markasiz --epoch 3   # CPU, ~3 saat
.venv/Scripts/python -m sikayet.karsilastir          # TF-IDF ↔ BERTurk
.venv/Scripts/python -m sikayet.paketle yap|ac        # GPU makinesine maskeli veri paketi (elden taşınır)
python -m sikayet.deney_gpu liste|calistir [plan] [--deneme]|ozet   # GPU: çok seed'li BERTurk/GCE/XLM-R + özet
.venv/Scripts/python -m sikayet.insan ornekle          # kör insan doğrulama örneklemi (Excel, data/etiket/insan/)
.venv/Scripts/python -m sikayet.insan uyum <dolu.xlsx> [ikinci.xlsx]   # insan–YZ ve insan–insan κ
```

- Bölme `data/processed/bolum.json` ile dondurulmuştur; silinmez, yeniden üretilmez (docs/kararlar.md K-3).
- Dev/test etiketleri **YZ taslak etiketidir**, insan etiketi diye sunulmaz (K-6). Yönerge: `docs/etiketleme-yonergesi.md`.

## Veri kuralları (bağlayıcı)
- **Ham veri, kişisel veri içeren her dosya ve eğitilmiş model ağırlıkları git'e girmez** (`data/`, `models/` `.gitignore`'da). Repoda yalnızca toplama/hazırlama yöntemi ve kodu belgelenir.
- Kişisel veri temizliği (isim, telefon, e-posta, TC no, sipariş/takip no, adres) modele girmeden önce tek bir fonksiyonda yapılır ve testlidir.
- Veri kaynağının lisansı / kullanım koşulları `docs/veri.md`'de kaynağıyla yazılır; koşulları kontrol edilmemiş siteden otomatik veri çekilmez.
- Toplayıcı robots.txt'ye uyar ve fail-closed çalışır; bekleme süresi 3 sn'nin altına indirilmez, paralel istek atılmaz.
- Testler canlı siteye istek atmaz; yalnızca sentetik HTML kullanılır. Gerçek sayfa HTML'i fixture olarak repoya konmaz, çünkü kişi verisi içerir.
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
