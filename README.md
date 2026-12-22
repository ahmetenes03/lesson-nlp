# Türkçe Şikayet Metinlerinin Otomatik Sınıflandırılması

Serbest metinli Türkçe bir şikayeti okuyup **konusunu** (11 kategori: kargo/teslimat, iade/iptal, fatura, abonelik, teknik arıza, ürün arızası, kampanya, hesap/uygulama, ödeme/bankacılık, ulaşım, müşteri hizmetleri) ve **aciliyetini** (acil/normal) belirleyen bir NLP sistemi. Başlangıç yöntemi TF-IDF + Lojistik Regresyon, gelişmiş yöntem transformer ince ayarı (BERTurk, XLM-RoBERTa). Hepsi aynı, dondurulmuş test kümesinde karşılaştırılır.

- Proje önerisi: [docs/oneri.md](docs/oneri.md)
- Sonuçlar (nihai): [docs/sonuclar.md](docs/sonuclar.md) · Şekiller: [docs/sekiller/](docs/sekiller/)
- Kararlar ve gerekçeleri: [docs/kararlar.md](docs/kararlar.md)
- Etiketleme yönergesi: [docs/etiketleme-yonergesi.md](docs/etiketleme-yonergesi.md)
- Veri toplama yöntemi ve kullanım koşulları: [docs/veri.md](docs/veri.md)
- Literatür taraması: [docs/literatur.md](docs/literatur.md)

## Sonuçlar (özet)

Konu sınıflandırma, makro-F1. "Altın" = 200 test kaydında üç ekip üyesinin (Emre, Mert, Ahmet) çoğunluk oyu (konu Fleiss κ 0,908). Yalnız Emre'nin ya da yalnız Mert'in etiketleriyle de en yüksek skoru aynı model alıyor; birbirine çok yakın modellerin sırası değişebiliyor ([sonuclar.md §3.1b](docs/sonuclar.md)). BERTurk / XLM-R satırları 5 seed ortalaması. **11 sınıf** asıl görevdir; 10 sınıflı skor, zayıf etiketle eğitimde hiç örneği olmayan `musteri_hizmetleri` sınıfını dışarıda bırakır.

| Model | YZ test, 10 sınıf (n=929) | YZ test, 11 sınıf (n=945) | Altın, 10 sınıf (n=193) | Altın, 11 sınıf (n=200) |
|---|---|---|---|---|
| **TF-IDF + Lojistik Regresyon** | **0,827** | 0,745 | **0,820** | 0,732 |
| BERTurk (max_len 512) | 0,788 | 0,710 | 0,787 | 0,704 |
| BERTurk + GCE (gürültüye dayanıklı kayıp) | 0,794 | 0,716 | 0,794 | 0,710 |
| XLM-RoBERTa-large | 0,794 | 0,716 | 0,805 | 0,720 |
| BERTurk, TF-IDF ile ayıklanmış eğitim etiketiyle | 0,811 | — | 0,820 | — |
| BERTurk, LLM ile ayıklanmış eğitim etiketiyle | 0,849 | — | 0,853 | — |
| Qwen3-8B, eğitimsiz (yönerge istem olarak) | 0,790 | 0,748† | 0,746 | 0,708† |
| **TF-IDF + LR, eğitim setinin tamamı YZ etiketli** | 0,862* | 0,829* | **0,839** | **0,809** |
| **BERTurk, eğitim setinin tamamı YZ etiketli** | 0,866* | 0,844* | **0,863** | **0,846** |

† LLM'nin 11 sınıflı skorları, `musteri_hizmetleri` seçeneği de verilen istemle.

- **Bir sınıf hiç öğrenilemiyor:** Zayıf etiketle eğitilen her model `musteri_hizmetleri`'ni hiç tahmin etmiyor; 11 sınıfa geçince skorlar 8–9 puan düşüyor (TF-IDF 0,820 → 0,732). Neden: bu koleksiyondaki şikayetlerin hiçbiri gerçekte o konuda değil (K-2). Veri toplama tercihi bir sınıfı öğrenilemez yaptı; YZ etiketiyle eğitim bunu düzeltiyor (0,809).
- **Ana bulgu:** Eğitim etiketi gürültülü (koleksiyon sayfasından türetildi; her 4 kayıttan ~1'i yanlış). Güçlü modeller bu gürültüyü izliyor: zayıf etikete göre BERTurk önde, doğru etikete göre TF-IDF önde. Ayrı bir modelle ayıklanan etiketler BERTurk'e 2–3 puan (TF-IDF ile) ve 6–7 puan (LLM ile) kazandırıyor; aynı sayıda kaydı rastgele çıkarmak kazandırmıyor (0,786–0,788), yani kazanç hangi kayıtların çıkarıldığından geliyor. BERTurk kendi ayıklamasından kazanmıyor.
- **Eğitim etiketini YZ'ye verdirmek** (4.402 kayıt): TF-IDF'te altın 10 sınıfta +1,9 puan (anlamlı değil), 11 sınıfta +7,7 puan (anlamlı; `musteri_hizmetleri` ilk kez öğreniliyor). BERTurk'te +7,6 / +14,3 puan (anlamlı) ve **sıralama tersine dönüyor**: temiz etiketle BERTurk (0,863) TF-IDF'i (0,839) geçiyor; fark anlamlı değil. Yalnız Emre'ye ya da yalnız Mert'e göre de aynı (0,869 / 0,866). *Eğitim ve test etiketi aynı kaynaktan, iyimser. Ayrıntı: [ek_deneyler/YZ_EGITIM.md](ek_deneyler/YZ_EGITIM.md).
- **Aciliyet** (altın set, n=198, 42 ACIL): ortalama kesinlik TF-IDF + LR 0,70, BERTurk 0,57, konuya dayalı kural 0,32, rastgele 0,21. Pratikte: modelin en acil bulduğu **ilk 15 şikayetin 15'i, ilk 20'nin 17'si gerçekten acil.** En iyi kullanım, temsilcinin hangi şikayeti önce okuyacağını sıralamak; tek başına karar vermek değil.
![Ana sonuç](docs/sekiller/1_ana_sonuc.svg)

- Ayrıntı: [docs/sonuclar.md](docs/sonuclar.md), GPU özeti [docs/gpu_ozet.md](docs/gpu_ozet.md), ek deneyler [ek_deneyler/](ek_deneyler/README.md).

## Örnek girdi ve çıktı

Metinler uydurmadır; çıktılar eğitilmiş TF-IDF + LR modellerinindir (`ek_deneyler/sonuc/ornek_tahmin.json`).

![Örnek girdi ve çıktı](docs/sekiller/9_ornek_girdi_cikti.svg)

## Veri bu repoda yok (bilerek)

Şikayet metinleri gerçek kişilerin yazdığı metinlerdir. Ham veri, kişisel veri içeren dosyalar ve model ağırlıkları **git'e girmez** (`data/`, `outputs/`, `models/`, `paylasim/` `.gitignore`'da). Eğitim için gereken maskeli veri paketi ekip içinde **elden** (USB / yerel ağ) paylaşılır; GitHub'a, açık bir Drive linkine ya da herhangi bir dış servise konmaz.

Veri olmadan da kod okunabilir, kurulum yapılabilir ve testler çalıştırılabilir (testler sentetik örnek kullanır). Modelleri eğitmek ve sonuç tablolarını yeniden üretmek için veri gerekir; metin içermeyen metrik dosyaları `ek_deneyler/` altındadır.

## Kurulum

Python 3.13 önerilir.

```bash
git clone https://github.com/ahmetenes03/lesson-nlp.git && cd lesson-nlp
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

Doğal Dil İşleme dersi projesi, 3 kişilik ekip.
