# Eğitim setinin tamamını YZ ile etiketlemek (17 Aralık 2026)

**Soru:** Eğitim etiketi koleksiyon sayfasından değil, test etiketleriyle aynı yönergeyle YZ'den gelirse ne olur? YZ etiketlemesi insan etiketlemesinin ucuz bir yerine geçer mi?

**Yöntem**
- Eğitim setinin 4.402 kaydı (bozuk olmayanların tamamı), dev/test YZ etiketlerinde kullanılan yönerge ve istemle etiketlendi (Claude Sonnet, tek etiketleyici, 160'lık 28 parti). Her parti kimlik eşleşmesi, geçerli etiket ve gerekçenin metinde birebir geçmesi bakımından denetlendi.
- Zayıf etiket ile YZ etiketi eğitim setinde %72,2 uyuşuyor (n=4.342); 1.265 eğitim etiketi değişti. YZ etiketinde `musteri_hizmetleri` ilk kez eğitimde var (90 kayıt).
- 17 Aralık düzeltmesi: dev/test bozuk kayıtları çıkarıldı (YZ test n=929), aciliyette BELIRSIZ ana modeldeki gibi dışarıda; etkisi ≤0,001.
- TF-IDF + LR iki kez, aynı protokolle eğitildi: C dev'in YZ etiketine göre (10 sınıf) seçildi; test bir kez puanlandı. Betik: `betikler/tfidf_yz_egitim.py`. Sonuç: `sonuc/tfidf_yz_egitim/metrikler.json`.

**Sonuç (makro F1)**

| Eğitim etiketi | Altın, 10 sınıf (n=193) | Altın, 11 sınıf (n=200) | YZ test, 10 sınıf |
|---|---|---|---|
| Zayıf (koleksiyon) | 0,820 | 0,732 | 0,827 |
| YZ | **0,839** | **0,809** | 0,862 |
| Fark, %95 GA (eşleşik bootstrap) | +0,019 [−0,039, +0,078] | **+0,077 [+0,004, +0,144]** | — |

- 10 sınıfta kazanç küçük ve altın sette anlamlı değil (200 kayıt bu büyüklükte farkı ayırt etmeye yetmiyor).
- 11 sınıfta kazanç anlamlı: model artık `musteri_hizmetleri`'ni öğrenebiliyor (altın F1 0 → 0,57). Sınıf bazında en büyük artış `fatura_ucretlendirme` (0,62 → 0,76) ve `odeme_bankacilik` (0,69 → 0,79), yani zayıf etiketin en çok karıştırdığı sınır.
- YZ test sütunu iyimser okunmalı: eğitim ve test etiketi aynı kaynaktan (YZ) geliyor. Raporda karar için altın sütunu kullanılmalı.
- Aciliyet: TF-IDF + LR'yi 4.402 YZ aciliyet etiketiyle eğitmek altın setteki sıralama gücünü değiştirmedi (AP 0,698, dev'le eğitilen modelde 0,699; BELIRSIZ eğitimden çıkarıldı). Dev eşiğinde kesinlik 0,81, duyarlılık 0,31. Darboğaz veri miktarı değil, YZ'nin ACIL eşiğinin insan çoğunluğundan katı olması (bkz. NOTLAR §aciliyet).

**Sınırlılık:** Eğitim etiketlerini tek bir YZ etiketleyici verdi (dev/test'te iki etiketleyici + hakem vardı); eğitim etiketleri insanca denetlenmedi. Etiketleme metinleri Anthropic API'sine gönderilerek yapıldı (maskeli metin; dev/test için K-6 ile aynı koşul).

**BERTurk (18 Aralık, 4090, 5 seed, `sonuc/cuma/`):** `betikler/yz_varyant.py` ile kurulan klasörde, ana planla aynı ayarla. Altın 10 sınıf 0,863 ± 0,004, 11 sınıf 0,846 ± 0,009, YZ test 0,866* ± 0,004. Zayıf etiketli BERTurk'e göre altın +0,076 [+0,018, +0,137] ve 11 sınıfta +0,143 [+0,081, +0,204], ikisi de anlamlı. YZ etiketli TF-IDF'e göre +0,024 [−0,019, +0,071], anlamlı değil. Tek etiketçilere göre: yalnız Emre 0,869, yalnız Mert 0,866, Emre = Mert 0,900 (`cuma_etiketci.txt`). Zayıfa giden oranı %57,5'ten %15'e iniyor.
