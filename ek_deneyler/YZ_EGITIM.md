# Eğitim setinin tamamını YZ ile etiketlemek (17 Aralık 2026)

**Soru:** Eğitim etiketi koleksiyon sayfasından değil, test etiketleriyle aynı yönergeyle YZ'den gelirse ne olur? YZ etiketlemesi insan etiketlemesinin ucuz bir yerine geçer mi?

**Yöntem**
- Eğitim setinin 4.402 kaydı (bozuk olmayanların tamamı), dev/test YZ etiketlerinde kullanılan yönerge ve istemle etiketlendi (Claude Sonnet, tek etiketleyici, 160'lık 28 parti). Her parti kimlik eşleşmesi, geçerli etiket ve gerekçenin metinde birebir geçmesi bakımından denetlendi.
- Zayıf etiket ile YZ etiketi eğitim setinde %72,2 uyuşuyor (n=4.342); 1.265 eğitim etiketi değişti. YZ etiketinde `musteri_hizmetleri` ilk kez eğitimde var (90 kayıt).
- TF-IDF + LR iki kez, aynı protokolle eğitildi: C dev'in YZ etiketine göre (10 sınıf) seçildi; test bir kez puanlandı. Betik: `betikler/tfidf_yz_egitim.py`. Sonuç: `sonuc/tfidf_yz_egitim/metrikler.json`.

**Sonuç (makro F1)**

| Eğitim etiketi | İnsan altın, 10 sınıf (n=193) | İnsan altın, 11 sınıf (n=200) | YZ test, 10 sınıf |
|---|---|---|---|
| Zayıf (koleksiyon) | 0,820 | 0,732 | 0,826 |
| YZ | **0,839** | **0,809** | 0,863 |
| Fark, %95 GA (eşleşik bootstrap) | +0,019 [−0,039, +0,078] | **+0,077 [+0,004, +0,144]** | — |

- 10 sınıfta kazanç küçük ve altın sette anlamlı değil (200 kayıt bu büyüklükte farkı ayırt etmeye yetmiyor).
- 11 sınıfta kazanç anlamlı: model artık `musteri_hizmetleri`'ni öğrenebiliyor (altın F1 0 → 0,57). Sınıf bazında en büyük artış `fatura_ucretlendirme` (0,62 → 0,76) ve `odeme_bankacilik` (0,69 → 0,79), yani zayıf etiketin en çok karıştırdığı sınır.
- YZ test sütunu iyimser okunmalı: eğitim ve test etiketi aynı kaynaktan (YZ) geliyor. Raporda karar için insan altın sütunu kullanılmalı.
- Aciliyet: TF-IDF + LR'yi 4.402 YZ aciliyet etiketiyle eğitmek altın setteki sıralama gücünü değiştirmedi (AP 0,699, dev'le eğitilen modelde de 0,699). Dev eşiğinde kesinlik 0,80, duyarlılık 0,29. Darboğaz veri miktarı değil, YZ'nin ACIL eşiğinin insan çoğunluğundan katı olması (bkz. NOTLAR §aciliyet).

**Sınırlılık:** Eğitim etiketlerini tek bir YZ etiketleyici verdi (dev/test'te iki etiketleyici + hakem vardı); eğitim etiketleri insanca denetlenmedi. Etiketleme metinleri Anthropic API'sine gönderilerek yapıldı (maskeli metin; dev/test için K-6 ile aynı koşul).

**BERTurk:** Aynı karşılaştırma 4090'da: `betikler/yz_varyant.py` YZ etiketli veri klasörünü üretir; `sikayet.deney_gpu` o klasörde değiştirilmeden çalışır. Etiket dosyası (`yz_train_etiket.jsonl`, metin içermez) ekip paketinde.
