# Türkçe Şikayet Metinlerinin Otomatik Sınıflandırılması

Serbest metinli Türkçe bir şikayeti okuyup **konusunu** (11 kategori: kargo/teslimat, iade/iptal, fatura, abonelik, teknik arıza, ürün arızası, kampanya, hesap/uygulama, ödeme/bankacılık, ulaşım, müşteri hizmetleri) ve **aciliyetini** (acil/normal) belirleyen bir NLP sistemi. Başlangıç yöntemi TF-IDF + Lojistik Regresyon, gelişmiş yöntem transformer ince ayarı (BERTurk, XLM-RoBERTa). Hepsi aynı, dondurulmuş test kümesinde karşılaştırılır.

- Proje önerisi: [docs/oneri.md](docs/oneri.md)
- Sonuçlar (ara rapor): [docs/sonuclar.md](docs/sonuclar.md)
- Kararlar ve gerekçeleri: [docs/kararlar.md](docs/kararlar.md)
- Etiketleme yönergesi: [docs/etiketleme-yonergesi.md](docs/etiketleme-yonergesi.md)
- Veri toplama yöntemi ve kullanım koşulları: [docs/veri.md](docs/veri.md)
- Literatür taraması: [docs/literatur.md](docs/literatur.md)

## Veri bu repoda yok (bilerek)

Şikayet metinleri gerçek kişilerin yazdığı metinlerdir. Ham veri, kişisel veri içeren dosyalar ve model ağırlıkları **git'e girmez** (`data/`, `outputs/`, `models/`, `paylasim/` `.gitignore`'da). Eğitim için gereken maskeli veri paketi ekip içinde **elden** (USB / yerel ağ) paylaşılır; GitHub'a, açık bir Drive linkine ya da herhangi bir dış servise konmaz.

## Kurulum

Python 3.13 önerilir.

```bash
git clone <repo-adresi> && cd lesson-nlp
python -m venv .venv
# Windows:  .venv\Scripts\activate      Linux/WSL:  source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch ayrı kurulur, çünkü CPU ve GPU sürümleri farklıdır:

- **GPU (NVIDIA, ör. RTX 4090):** https://pytorch.org/get-started/locally/ sayfasında işletim sisteminizi, `pip` ve sürücünüze uyan CUDA sürümünü seçip verilen komutu çalıştırın. Sonra kontrol: `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"` → `True NVIDIA GeForce RTX 4090` görmelisiniz.
- **Yalnızca CPU:** `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`

Testler (ağa çıkmaz, GPU gerekmez, yalnızca sentetik veri):

```bash
python -m pytest -q
```

## GPU'da model eğitimi (4090 makinesi)

1. **Veri paketini al.** Ahmet kendi makinesinde paketi üretir ve size elden verir:
   ```bash
   python -m sikayet.paketle yap          # → data/paket/egitim_paketi.zip (yalnızca maskeli metin + etiketler)
   ```
   GPU makinesinde repo kökünde açın:
   ```bash
   python -m sikayet.paketle ac egitim_paketi.zip
   ```
2. **Duman testi** (birkaç dakika; kurulumun ve GPU'nun çalıştığını gösterir):
   ```bash
   python -m sikayet.deney_gpu calistir ana --deneme
   ```
3. **Deneyler.** Planları görmek için `python -m sikayet.deney_gpu liste`. Varsayılan üç plan, her biri 5 seed:
   ```bash
   python -m sikayet.deney_gpu calistir                 # ana + gce + xlmr (4090'da toplam ~3-4 saat)
   python -m sikayet.deney_gpu calistir ana             # yalnızca BERTurk, 5 seed (~1 saat)
   python -m sikayet.deney_gpu calistir xlmr --seedler 1 2 3
   ```
   | Plan | Ne | Neden |
   |---|---|---|
   | `ana` | BERTurk, max_len 512, epoch seçimi dev'in YZ etiketine göre | İlk BERTurk koşusunun sınırlarını kaldırır: CPU'da 256 token (metinlerin %29,5'i kesiliyordu), tek seed, zayıf etiketle epoch seçimi |
   | `gce` | Aynı BERTurk + gürültüye dayanıklı GCE kaybı | Ana bulgu: zayıf etiket her 4 kayıttan 1'inde yanlış ve BERTurk bu gürültüyü ezberliyor. GCE bunu azaltıyor mu? |
   | `xlmr` | XLM-RoBERTa-large (560M) | Daha büyük model gürültüyü daha mı çok ezberliyor, yoksa daha mı iyi genelliyor? |
   | `berturk128k` | BERTurk 128k sözlük (isteğe bağlı) | Sözlük büyüklüğünün etkisi |

   Yarıda kesilirse aynı komutu yeniden çalıştırın; bitmiş koşular atlanır. Her koşunun günlüğü `outputs/<koşu>/egitim.log`.
4. **Özet tablo:**
   ```bash
   python -m sikayet.deney_gpu ozet       # → outputs/gpu_ozet.md ve gpu_ozet.json
   ```
   Seed'ler üzerinden ortalama ± standart sapma ve her koşu için TF-IDF'e karşı McNemar testi verir.
5. **Sonuçları geri getirin:** `outputs/` klasörünü (tahminler ve metrikler; metin içermez) Ahmet'e elden verin. Model ağırlıkları (`models/`) büyüktür ve gerekmedikçe taşınmaz.

Tek bir koşuyu elle çalıştırmak için: `python -m sikayet.model_berturk --help` (model, max_len, seed, epoch seçimi, kayıp, batch, gradient accumulation).

## Tüm hattı baştan üretmek (ham verisi olan makinede)

Sıra ve ayrıntı [docs/sonuclar.md](docs/sonuclar.md) → "Yeniden üretmek için" bölümünde.

```bash
python -m sikayet.topla calistir                     # veri toplama (canlı siteye istek atar; bkz. docs/veri.md)
python -m sikayet.hazirla                            # maskeleme, tekrar grupları, DONDURULMUŞ bölme
python -m sikayet.model_tfidf --alan metin_markasiz  # başlangıç yöntemi
python -m sikayet.degerlendir outputs/tfidf_metin_markasiz
python -m sikayet.aciliyet                           # aciliyet modeli
python -m sikayet.karsilastir                        # TF-IDF ↔ BERTurk, McNemar
python -m sikayet.insan uyum <dosya1.xlsx> <dosya2.xlsx> ...   # etiketleyiciler arası uyum (Cohen, Fleiss κ)
```

## Kurallar (kısa)

- Test kümesi model seçimi ya da ayarı için **kullanılmaz**; seçimler dev'de yapılır, test en sonda bir kez puanlanır.
- Bölme `data/processed/bolum.json` ile dondurulmuştur; yeniden üretilmez (K-3).
- Dev/test konu etiketleri YZ taslak etiketidir (K-6); insan doğrulama örneklemi ve uyumu `sikayet.insan` ile ölçülür.
- Ayrıntılı proje kuralları: [AGENTS.md](AGENTS.md).

## Ekip

TÜBİTAK 2209-A öğrenci projesi, 3 kişilik ekip.
