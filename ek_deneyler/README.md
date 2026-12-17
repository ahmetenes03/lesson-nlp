# Ek deneyler (17 Aralık 2026, RTX 4090)

Bu klasör, ekipteki RTX 4090 makinesinde yürütülen ek deneylerin **betiklerini ve metin içermeyen sonuçlarını** içerir. Ayrıntılı notlar, bütün sayılar ve güven aralıkları: [NOTLAR.md](NOTLAR.md).

Deneyler repodaki `sikayet` paketini **değiştirmeden** kullandı. Eşikler ve ayarlar teste bakılmadan, dev kümesinin YZ etiketiyle seçildi.

## İçerik

| Klasör | Ne |
|---|---|
| `kappa/` | Etiketleyiciler arası uyum (Cohen, Fleiss κ) ve altın etiket kuralı (`altin_etiket.py`); sonuç metinleri |
| `degerlendirme/` | Modelleri 200'lük insan altın setinde puanlayan betikler; `altin_metrikler.json`, `gpu_altin_metrikler.json`, karışıklık matrisleri |
| `betikler/` | Ek deney betikleri; her betiğin başında çalıştırma komutu var |
| `sonuc/` | Güven aralıkları (eşleşik bootstrap), gürültü izleme, aciliyet karşılaştırması, TF-IDF yeniden eğitim, yerel LLM sıfır atış puanları |
| `temiz_*`, `temizB_*` | Etiket ayıklama deneyleri: `temiz_` = TF-IDF ile ayıklama, `temizB_` = BERTurk ile ayıklama; `py0.3`/`py0.5` = olasılık eşiği, `cl` = confident learning. Her birinde `temizlik.json` (kaç kayıt çıktı) ve 5 seed'in `metrikler.json`'u |
| `oof_berturk/` | Katlar dışı (out-of-fold) BERTurk olasılıklarının meta bilgisi |
| `YZ_EGITIM.md` | Eğitim setinin tamamını YZ ile etiketleyip TF-IDF'i yeniden eğitme deneyi (bu repoda yapıldı) |
| `hata_analizi/` | Hata analizi taslağı (tür tablosu; ekip onayı bekliyor) |

## Repoda olmayanlar (bilerek)

- **Test tahminleri ve katlar dışı olasılıklar** (`*.jsonl`): Toplam ~40 MB. Metin içermezler, ama boyut yüzünden ekip paketiyle elden taşınır.
- **Şikayet metni içeren her şey**: etiketleme Excel'leri, altın set, `hata_ornekleri.xlsx`, ayıklanmış eğitim verisi. Ayıklanmış veri `betikler/temizle.py` ile yeniden üretilir.
- **`maske_tarama.json`**: Kısmen maskelenmemiş kişisel veri içeren kayıtların kimlik listesi. Özet sayılar NOTLAR §6'da.

## Yollar

Betiklerdeki yollar 4090 makinesindeki düzene göredir:

| Betikteki yol | Karşılığı |
|---|---|
| `~/lesson-nlp` | Bu repo |
| `~/nlp-ek` | Bu klasör (`ek_deneyler/`) |
| `~/nlp-ek/paket/dosyalar` | Ekip paketindeki `dosyalar/` klasörü (etiketler, altın set, tahminler) |

GPU makinesinde `export HF_HUB_DISABLE_IMPLICIT_TOKEN=1` ile çalıştırıldı.

## Üretken YZ kullanımı

Betikler ve hata türü önerileri Claude ile hazırlandı. Hata analizi türleri ekip onayı bekliyor.
