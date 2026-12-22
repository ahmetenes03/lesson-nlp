# Sonuçlar (nihai)

> Durum: 2026-12-17. Bu belge 29 Kasım ara raporunun yerini alır; ara rapor git geçmişinde duruyor.
> Her sayının kaynağı yanında yazılıdır. Kaynaklar repodaki metinsiz sonuç dosyalarıdır (`ek_deneyler/`, `docs/gpu_ozet.md`); her biri yazıldığı betikle yeniden üretilebilir (en alttaki bölüm).
> Şekiller `docs/sekiller/` altındadır ve `scripts/sekiller.py` ile üretilir.

## 0. Tek paragrafta
6.345 Türkçe şikayet toplandı. Konu etiketi, şikayetin sitede listelendiği koleksiyondan otomatik türetildi ("zayıf etiket"). Kayıtların yaklaşık dörtte birinde bu etiket yanlış çıktı. Aynı zayıf etiketle eğitildiğinde basit model (TF-IDF + Lojistik Regresyon), BERTurk'ten iyi ya da ona eşit sonuç verdi. Bunun nedeni, güçlü modelin etiketteki sistematik hatayı daha çok öğrenmesi. Bu bulgu 200 kayıtlık altın sette ve tek tek etiketçilere göre de tekrarlandı. Daha büyük model (XLM-R large) ve gürültüye dayanıklı kayıp (GCE) sorunu çözmedi. Etiketlerin ayrı bir modelle ayıklanması ise BERTurk'e 2–3 puan (LLM ile ayıklamada 6–7 puan) kazandırdı; aynı sayıda kaydı rastgele çıkarmak hiçbir şey kazandırmadı, yani kazanç hangi kayıtların çıkarıldığından geliyor. Eğitim setinin tamamı YZ ile yeniden etiketlendiğinde TF-IDF'in altın setindeki skoru 10 sınıfta 0,820'den 0,839'a (anlamlı değil), 11 sınıfta 0,732'den 0,809'a (anlamlı) çıktı. Aynı etiketle BERTurk 0,863 / 0,846'ya çıktı ve sıralama tersine döndü: temiz etiketle BERTurk önde (TF-IDF'e farkı +0,024, anlamlı değil). Yani BERTurk'ün geride kalmasının nedeni model değil, etiket. Aciliyet tespitinde en iyi ve en kararlı model TF-IDF + LR oldu (AP 0,70). 8B boyutlu LLM'ler sıfır atışla iki görevde de eğitilmiş TF-IDF'in gerisinde kaldı.

## 1. Veri
| | Sayı | Kaynak |
|---|---|---|
| Toplanan şikayet | 6.345 (14 marka, 11 kaynak koleksiyon) | `sikayet.hazirla` |
| Bozuk kayıt (ayrıştırıcı hatası; dışarıda) | 55 | K-4 |
| Yakın tekrar grubu | 13 grup / 27 kayıt (aynı bölüme atanır) | `sikayet.hazirla` |
| Bölme (sabit, seed 42, gruba duyarlı, katmanlı) | train 4.441 · dev 951 · test 953 | `data/processed/bolum.json` (K-3) |
| Konu modeli eğitimi (zayıf etiket) | 4.342 (81 belirsiz zayıf etiket dışarıda) | |
| Kişisel veri ve marka maskeleme | Tek fonksiyon, testli (`sikayet/maske.py`) | K-1, K-8, K-10 |

**Maskeleme taraması** (6.345 kayıt, kaba desenler, `ek_deneyler/NOTLAR.md` §6): Açık e-posta, açık telefon, TC kimlik numarası, IBAN ve 16 haneli kart numarası sayısı 0. Bazı izler kaldı: sitenin yarı maskelediği telefonlar (374), kartın son 4 hanesi (114) ve bazı adres parçaları (154).

## 2. Etiketler ve etiket kalitesi
Projede dört etiket kaynağı var. Hangisinin nerede kullanıldığı aşağıda.

| Etiket | Nerede | Nasıl üretildi |
|---|---|---|
| **Zayıf etiket** | train (konu) | Şikayetin sitede listelendiği koleksiyondan otomatik |
| **YZ etiketi** | dev, test (konu + aciliyet) | İki bağımsız Claude Sonnet etiketleyici ve Opus hakem (test); tek Sonnet (dev). Aynı yazılı yönerge kullanıldı (K-6) |
| **YZ eğitim etiketi** | train (deney) | Aynı yönerge ve istemle Claude Sonnet, 4.402 kayıt (`ek_deneyler/YZ_EGITIM.md`) |
| **Altın etiket** | testten 200 kayıt | Üç ekip üyesinin (Emre, Mert, Ahmet) çoğunluk oyu. Excel'de yalnız sıra no ve maskeli metin vardı. Ahmet etiketlerken YZ önerilerinden yararlandı (`data/etiket/insan/kisi3_kaynak.json`; üretken YZ beyanında yazılır). 2 kayıt toplantıda uzlaştırıldı. |

**Zayıf etiketin hatası:** Zayıf etiket YZ test etiketiyle %76,4 örtüşüyor (n=945). Altın setiyle de benzer bir oranda örtüşüyor. "Müşteri hizmetleri" koleksiyonundaki 600 kaydın hiçbiri gerçekte o konuda değil; bu sınıfın eğitimde hiç örneği yok (K-2).

**Etiketleyiciler arası uyum** (200 kayıt; `ek_deneyler/kappa/sonuc_3kisi_Emre_Mert_Ahmet.txt`, şekil 4). 

| | Emre–Mert | Emre–Ahmet | Mert–Ahmet | Fleiss (3 kişi) |
|---|---|---|---|---|
| Konu (11 sınıf) | 0,900 | 0,889 | 0,934 | **0,908** |
| Aciliyet (3 seçenek) | 0,785 (ilk tur 0,655) | 0,455 | 0,531 | **0,597** |

- **Bağımsız tur birincil değerdir:** Emre–Mert aciliyet κ'sı ilk (bağımsız) turda **0,655**. Emre sonra 14 BELIRSIZ etiketini NORMAL'e çevirdi ve κ 0,785'e çıktı (`sonuc_Emre_Mert_ilk.txt`). Değişen 14 kaydın hepsi Mert'in NORMAL dediği kayıtlar; revizyon bağımsız olmayabilir. Raporda 0,655 birincil, 0,785 "gözden geçirme sonrası" diye verilmeli. Konuda değişiklik olmadı.
- **İnsan–YZ uyumu** (`outputs/insan_uyum/metrikler.json`): Konuda çoğunluk oyu ile YZ etiketi %93 örtüşüyor. Kişi başına κ: Emre 0,86, Mert 0,92, Ahmet 0,95. Aciliyette (belirsizler hariç) κ: Emre 0,54, Mert 0,59, Ahmet 0,75. Çoğunluk oyu ile YZ arasında κ 0,63 (`altin_metrikler.json`). İnsanların ACIL dediği 19 kayda YZ NORMAL demiş; tersi yalnızca 2 kez oldu. Yani YZ aciliyette insanlardan daha katı davranıyor.

## 3. Konu sınıflandırma
**Ana metrik:** Makro F1, 10 sınıf. `musteri_hizmetleri` eğitimde olmadığı için hariç tutuldu; 11 sınıflı sonuçlar da ayrıca verildi. Bütün model seçimleri (C, epoch, eşik) dev'deki YZ etiketiyle yapıldı. Test bir kez puanlandı.

### 3.1 Ana tablo (şekil 1)
| Model | Eğitim etiketi | YZ test (n=929) | Altın (n=193) | Altın, 11 sınıf (n=200) | Kaynak |
|---|---|---|---|---|---|
| TF-IDF + LR | zayıf | 0,827 | 0,820 | 0,732 | `ek_deneyler/sonuc/tfidf/temel`, NOTLAR §3 |
| BERTurk, 5 seed | zayıf | 0,788 ± 0,007 | 0,787 ± 0,015 | 0,704 | `docs/gpu_ozet.md`, `sonuc/guven.json` |
| BERTurk + GCE, 5 seed | zayıf | 0,794 ± 0,007 | 0,794 ± 0,015 | 0,710 | aynı |
| XLM-R large, 5 seed | zayıf | 0,794 ± 0,008 | 0,805 ± 0,015 | 0,720 | aynı |
| BERTurk, TF-IDF ile ayıklanmış, 5 seed | zayıf, %10,6'sı çıkarıldı | 0,811 ± 0,004 | 0,820 ± 0,010 | — | NOTLAR §3 |
| Qwen3-8B, sıfır atış | — | 0,790 | 0,746 | 0,708† | `sonuc/llm_puan.json` |
| Llama-3.1-8B, sıfır atış | — | 0,776 | 0,757 | 0,724† | aynı |
| BERTurk, LLM (Qwen) ile ayıklanmış, 5 seed | zayıf, 1.377 kayıt çıkarıldı | 0,849 ± 0,012 | 0,853 ± 0,014 | — | `sonuc/cuma/cuma_guven.txt`‡ |
| **TF-IDF + LR** | **YZ (train'in tamamı)** | 0,862* | **0,839** | **0,809** | `sonuc/tfidf_yz_egitim/metrikler.json` |
| **BERTurk, 5 seed** | **YZ (train'in tamamı)** | 0,866* ± 0,004 | **0,863 ± 0,004** | **0,846 ± 0,009** | `sonuc/cuma/cuma_guven*.txt` |

† LLM'lerde 11 sınıflı skor, istemde `musteri_hizmetleri` seçeneği de verilen ayrı koşudan (`test_tahmin11.jsonl`, Emre'nin 17 Aralık LLM paketi); 10 sınıflı istemle 0,665 / 0,679. LLM'ler eğitim etiketine bağlı olmadığı için bu sınıfı tahmin edebiliyor, ama yine de YZ etiketli TF-IDF'in (0,809) gerisinde. 11 sınıflı sütun `ek_deneyler/sonuc/altin_11_ve_ilk_k.json` (betik `altin_11_ve_ilk_k.py`). Zayıf etiketle eğitilen hiçbir model `musteri_hizmetleri`'ni tahmin etmiyor; 11 sınıfa geçince skorlar 8–9 puan düşüyor. Bu, veri toplama tercihinin (K-2) bir sınıfı öğrenilemez yaptığını gösteriyor; asıl görev 11 sınıflı olduğu için iki skor birlikte verilmeli.

‡ LLM ayıklamalı koşunun tahmin dosyaları Emre'nin makinesinde; sayı onun puanlamasından (aynı betik). Diğer cuma sayıları (rastgele kontrol, YZ etiketli BERTurk) bizde tahmin dosyalarından bağımsız olarak yeniden hesaplandı ve birebir tuttu.

\* Bu skor iyimser: eğitim ve test etiketleri aynı kaynaktan (Claude) geliyor. Bu satır için geçerli karşılaştırma altın set sütunu, özellikle de aşağıdaki tek-etiketçi kontrolü.

**Anlamlılık** (eşleşik bootstrap, 2.000 örnek, %95 GA):
- BERTurk − TF-IDF (tablodaki TF-IDF tabanına göre, `sonuc/guven.json`): altın sette −0,033 [−0,069, +0,004], anlamlı değil. YZ testte −0,039 [−0,056, −0,022], anlamlı. Eski TF-IDF tabanına (C=16) göre McNemar testinde 5 seed'in 5'inde de p<0,05 (YZ test, `docs/gpu_ozet.md`).
- GCE ve XLM-R'nin BERTurk'e üstünlüğü bu deneylerde anlamlı çıkmadı (XLM-R altında +0,018 [−0,006, +0,040]). Bu "etki yok" demek değil: GCE'nin q değeri ve öğrenme oranı aranmadı, epoch üst sınırı 4'tü.
- Ayıklanmış BERTurk'ün ana BERTurk'e kazancı: altın +0,032 [+0,010, +0,057], YZ +0,023 [+0,014, +0,034]. İkisi de anlamlı.
- YZ eğitim etiketi − zayıf etiket (TF-IDF, altın): 10 sınıfta +0,019 [−0,039, +0,078], anlamlı değil. 11 sınıfta +0,077 [+0,004, +0,144], anlamlı.
- **YZ etiketli BERTurk** (`sonuc/cuma/`): zayıf etiketli BERTurk'e göre altın +0,076 [+0,018, +0,137], 11 sınıfta +0,143 [+0,081, +0,204]; ikisi de anlamlı. YZ etiketli TF-IDF'e göre +0,024 [−0,019, +0,071] (11 sınıfta +0,037 [−0,014, +0,091]); anlamlı değil. Tek etiketçilere göre de tutuyor: yalnız Emre 0,869, yalnız Mert 0,866, Emre = Mert 0,900 (`cuma_etiketci.txt`).
- LLM − TF-IDF: YZ testte ikisi de anlamlı olarak düşük. Altın sette fark sınırda: Qwen [−0,155, +0,007], Llama [−0,137, +0,011].

### 3.1b Etiketçiye duyarlılık kontrolü
Sonuçların tek bir etiketçiye bağlı olmadığını görmek için skorlar yalnız Emre'nin, yalnız Mert'in ve ikisinin uyuştuğu kayıtların etiketleriyle de hesaplandı. Kullanılan referanslar: yalnız Emre, yalnız Mert ve Emre ile Mert'in aynı etiketi verdiği 182 kayıt. Makro F1, 10 sınıf. Betikler: `ek_deneyler/betikler/yalniz_insan_puanla.py`, `yalniz_insan_aciliyet.py`.

| Model | Altın (3 kişi) | Yalnız Emre | Yalnız Mert | Emre = Mert (n=182) |
|---|---|---|---|---|
| TF-IDF + LR (zayıf etiket) | 0,820 | 0,827 | 0,816 | 0,848 |
| BERTurk GPU, 5 seed ortalaması | 0,787 | 0,786 | 0,785 | 0,812 |
| TF-IDF + LR (YZ eğitim etiketi) | 0,839 | 0,838 | 0,843 | 0,867 |
| YZ etiketi − zayıf etiket, 11 sınıf | +0,077 | +0,087 | +0,088 | +0,092 |
| Aciliyet AP, TF-IDF + LR | 0,699 | 0,681 | 0,652 | 0,702 |

**Sonuç:** Ana bulgular değişmiyor; birbirine çok yakın modellerin sırası ise referansa göre değişebiliyor. Zayıf etiketle eğitilen TF-IDF her referansta BERTurk'ün önünde; YZ eğitim etiketinin 11 sınıflı kazancı her referansta var. Ana sonuçlar etiketçi seçimine duyarlı değil.

### 3.2 Ana bulgu: güçlü model gürültüyü daha çok öğreniyor (şekil 6)
Zayıf etiketin yanlış olduğu (YZ etiketinden farklı olduğu) 205 test kaydında modelin yanlış zayıf etiketi tekrar etme oranı şöyle (NOTLAR §1, §3):

| Model | Zayıfa giden | Etiketler aynıyken doğruluk |
|---|---|---|
| TF-IDF + LR | %43,4 | %95,1 |
| BERTurk (5 seed) | %57,5 ± 2,7 | %94,6 |
| BERTurk + GCE | %56,5 | %94,8 |
| XLM-R large | %56 | — |
| BERTurk, TF-IDF ile ayıklanmış | %52 | %95,3 |
| BERTurk, rastgele 462 kayıt çıkarılmış (15 koşu) | %55,9 ± 2,7 | %94,8 |
| BERTurk, LLM ile ayıklanmış | %37,1 ± 2,4 | %95,3 |
| BERTurk, YZ eğitim etiketiyle | %15,0 ± 1,0 | %90,7 |

İki etiket aynıyken zayıf etiketli modeller eşit başarıda (~%95); aralarındaki farkın tamamı gürültülü kayıtlardan geliyor. YZ eğitim etiketli BERTurk ise kolay kayıtlarda yaklaşık 4 puan kaybediyor (%90,7), zor kayıtlarda çok daha fazlasını kazanıyor (%57,5 → %15). BERTurk'ün dev skoru epoch boyunca düşmüyor. Bu yüzden "ezberleme" demek yerine "zayıf etiketin sistematik hatasını (koleksiyon → konu) öğreniyor" demek daha doğru.

### 3.3 Etiket ayıklama: hangi ayıklayıcı? (NOTLAR §4, §4b)
Her kaydın zayıf etiketi için katlar dışı (out-of-fold) olasılık hesaplandı. Olasılığı düşük çıkan kayıtlar eğitimden çıkarıldı. Eşikler (0,3 ve 0,5) teste bakılmadan seçildi.

| Model ← ayıklayıcı | YZ test | Altın |
|---|---|---|
| BERTurk ← yok | 0,788 | 0,787 |
| BERTurk ← TF-IDF, p<0,3 | **0,811** | **0,820** |
| BERTurk ← BERTurk, p<0,3 | 0,792 (anlamlı değil) | 0,788 (anlamlı değil) |
| BERTurk ← **rastgele**, TF-IDF ile aynı sınıf/sayı (462; 3 çekiliş × 5 seed) | 0,796 | 0,786 |
| BERTurk ← LLM (Qwen3-8B sıfır atış), p<0,3 (1.377 kayıt) | **0,849** | **0,853** |
| BERTurk ← **rastgele**, LLM ile aynı sınıf/sayı (1.377; 3 çekiliş × 5 seed) | 0,785 | 0,788 |
| TF-IDF ← TF-IDF ya da BERTurk | ≈0,827 (fark yok) | 0,814–0,828 (anlamlı değil) |

**Rastgele ayıklama kontrolü (18 Aralık, `sonuc/cuma/`):** Her sınıftan ayıklayıcının çıkardığı kadar kayıt rastgele çıkarılıp BERTurk aynı 5 seed ile eğitildi; şansı görmek için 3 ayrı çekiliş (toplam 15 koşu).
- Altın sette rastgele çıkarma hiçbir şey kazandırmıyor: 462 kayıtta 0,786 (ana 0,787), 1.377 kayıtta 0,788. Üç çekiliş de 0,783–0,792 arasında.
- TF-IDF ayıklaması rastgeleye göre altın +0,034 [+0,015, +0,053], LLM ayıklaması +0,065 [+0,035, +0,099]; ikisi de anlamlı.
- YZ testte rastgele 462 küçük ama anlamlı bir artış veriyor (+0,008 [+0,003, +0,014]). Bu yüzden YZ testteki +0,023'lük kazancın yaklaşık üçte biri veri miktarı / sınıf dengesiyle açıklanabilir; ayıklamanın kendi payı +0,015 [+0,008, +0,023].
- Sonuç: kazanç büyük ölçüde ayıklayıcının **hangi** kayıtları seçtiğinden geliyor. LLM ayıklaması daha çok kayıt çıkarıp daha çok kazandırıyor; çünkü LLM zayıf etikete hiç bakmadan karar veriyor (eğitimde o etiketi görmedi).

**Rapora girecek ifade:** "Ayrı bir modelle ayıklanmış etiketler BERTurk'e 2–3 puan (TF-IDF ile) ve 6–7 puan (LLM ile) kazandırıyor; aynı sayıda kaydı rastgele çıkarmak kazandırmıyor. BERTurk kendi ayıklamasından kazanmıyor." Bu kazanç, BERTurk'ün TF-IDF'in hatalarını kopyalamasından da gelmiyor: TF-IDF yanlışken BERTurk'ün aynı yanlışı yapma oranı yalnızca %67,7'den %69,1'e çıkıyor.

### 3.4 Eğitim setinin tamamını YZ ile etiketlemek (`ek_deneyler/YZ_EGITIM.md`, şekil 2)
Aynı TF-IDF protokolüyle, altın sette:

| Eğitim etiketi | n | C | Altın 10 sınıf | Altın 11 sınıf | Altın doğruluk (11) |
|---|---|---|---|---|---|
| Zayıf | 4.342 | 0,125 | 0,820 | 0,732 | 0,80 |
| YZ | 4.402 | 2 | **0,839** | **0,809** | **0,83** |

- En büyük kazanç `musteri_hizmetleri` sınıfında: F1 0'dan 0,57'ye çıktı. Bu sınıf ilk kez eğitimde yer aldı.
- Ardından fatura (0,62 → 0,76) ve ödeme (0,69 → 0,79) geliyor. Bunlar zayıf etiketin en çok karıştırdığı sınıflar.
- İade, kampanya, kargo ve ulaşımda 3–7 puan düşüş var. Sınıf başına 15–23 kayıt olduğu için bu düşüşler gürültü düzeyinde.
- **BERTurk, aynı YZ etiketiyle** (4090, 5 seed, 18 Aralık): altın 10 sınıf **0,863 ± 0,004**, 11 sınıf **0,846 ± 0,009**. Zayıf etiketli BERTurk'e göre +7,6 / +14,3 puan (anlamlı). YZ etiketli TF-IDF'i geçiyor ama fark anlamlı değil (+0,024 [−0,019, +0,071]). Zayıf etiketle TF-IDF > BERTurk idi; temiz etiketle sıralama tersine dönüyor. Bu, ana bulguyu ("BERTurk'ü geride tutan etiket gürültüsü") doğrudan destekliyor.

### 3.5 Görülmemiş marka (TF-IDF, ara rapordan, `outputs/deney_marka`)
Üç marka eğitimden tamamen çıkarıldı. Bu markaların 144 test kaydında YZ doğruluğu 0,854'ten 0,840'a düştü: kayıp yalnızca 1,4 puan. Zayıf etikete göre kayıp 9 puan görünüyor. Bunun büyük kısmı zayıf etiketin kendisinin markaya bağlı olmasından geliyor. Marka adları açık bırakılırsa model zayıf etikete göre daha iyi, gerçek konuya göre daha kötü sonuç veriyor. Bu, kısayol öğrenmenin bir örneği (K-1, K-8).

### 3.6 Karışan sınıflar (şekil 3)
Altın setteki TF-IDF hatalarının çoğu fatura ↔ ödeme, abonelik ↔ kampanya/iade ve hesap ↔ ödeme sınırlarında toplanıyor. Model `musteri_hizmetleri` sınıfını hiç tahmin etmiyor. İnsanlar arasındaki anlaşmazlıklar da aynı sınırlarda: fatura ↔ ödeme ve abonelik ↔ teknik (κ dosyası).

## 4. Aciliyet (şekil 5)
Görev ikili: ACIL ya da değil. Ana model TF-IDF + LR; dev'deki YZ aciliyet etiketiyle eğitildi (n=934, K-7). C ve eşik dev içinde 5 katlı çapraz doğrulamayla seçildi.

| Skor | YZ test AP (n=938) | Altın AP (n=198, 42 ACIL) [%95 GA] |
|---|---|---|
| Rastgele taban | 0,123 | 0,212 |
| Konuya dayalı kural | 0,202 | 0,316 [0,22–0,44] |
| Qwen3-8B, sıfır atış | 0,255 | 0,427 [0,33–0,54] |
| Llama-3.1-8B, sıfır atış | 0,356 | 0,480 [0,35–0,64] |
| BERTurk (5 seed, seed başına; en fazla 4 epoch) | 0,533 ± 0,067 | 0,569 [0,45–0,69] |
| BERTurk (en fazla 8 epoch) | 0,549 ± 0,025 | 0,557 [0,44–0,69] |
| **TF-IDF + LR** | **0,566** | **0,699** [0,58–0,81] |
| TF-IDF + LR, YZ train etiketiyle (n=4.371, BELIRSIZ hariç) | — | 0,698 |

![İlk k](sekiller/7_aciliyet_ilk_k.svg)

- **Pratik okuma: ilk k şikayet.** Model altın setteki 198 şikayeti en acilden en az acile sıraladığında, en üstteki ilk 10'un 10'u, ilk 15'in 15'i, ilk 20'nin 17'si, ilk 30'un 19'u gerçekten acil (42 ACIL var; `sonuc/altin_11_ve_ilk_k.json`). Yani temsilci listeyi yukarıdan okumaya başlarsa ilk 15 şikayetin hepsi acil. "AP 0,70"ın somut anlamı bu.
- **Eşikli kullanım** (eşik dev'den, altın sette): kesinlik 1,0, duyarlılık 0,36. 42 ACIL'den 15'ini yakalıyor, yanlış alarm yok. Kaçırılan 27 kaydın 15'inde YZ etiketi de NORMAL; bunlar eşik farkından kaynaklanıyor. Model YZ etiketinin katılığını öğrenmiş.
- **LLM'ler** kayıtların yaklaşık yarısına ACIL diyor; yani aşırı hassaslar. Kaçırılan 27 kaydın 21–23'ünü yakalıyorlar ama sıralama güçleri (AP) anlamlı olarak düşük.
- **Sonuç:** Sistem tek başına karar vermemeli; önceliklendirmede yardımcı olarak sunulmalı. İki insan etiketleyici arasında bile aciliyet uyumu sınırlı (bağımsız turda κ 0,655). Görevin kendisi öznel.

## 5. Hata analizi (taslak, ekip onayı bekliyor)
Kaynak: `ek_deneyler/hata_analizi/hata_analizi_taslak.md`. Altın sette en az bir modelin yanlış bildiği 51 konu hatası ve 27 aciliyet hatası türlerine ayrıldı.

| Tür | Sayı |
|---|---|
| Asıl olay / ikincil sorun karışıklığı | 14 |
| Komşu sınıf sınırı (fatura ↔ ödeme vb.) | 14 |
| Eğitimde olmayan sınıf (`musteri_hizmetleri`) | 7 |
| Çok konulu metin | 6 |
| Yönerge belirsizliği (kart aidatı, platform üyeliği) | 6 |
| Sektör sözcükleri baskın | 3 |
| Altın etiket şüpheli | 1 |

- 51 hatanın 34'ünü iki model birlikte yapıyor.
- Hataların %31'i, insanların yalnızca 2/3 çoğunlukla etiketlediği satırlarda. Bu satırlar altın setin yalnızca %12,5'i.
- Türleri Claude önerdi. Ekip `ekip_onayi` sütununu doldurmalı; bu durum üretken YZ beyanına yazılmalı.

## 6. Sınırlılıklar (rapora girecek)
1. **Eğitim etiketi zayıf.** Train'de yaklaşık %24 hatalı etiket var ve `musteri_hizmetleri` sınıfı eğitimde hiç yok.
2. **Dev/test etiketleri YZ kaynaklı** (K-6). İnsan doğrulaması 200 kayıtla sınırlı. Altın setteki güven aralıkları geniş (±4–6 puan). Birçok fark bu yüzden "anlamlı değil" çıkıyor.
3. **Aciliyet etiketi öznel.** İnsanlar arası κ 0,655 (bağımsız tur). Aciliyet modeli YZ etiketiyle eğitildi; öneride elle etiketleme planlanmıştı. Model YZ etiketinden öğrendiği için insanlardan daha katı.
4. **BERTurk'ün ilk CPU koşusu** (K-9) 256 token, tek seed ve K-10 öncesi metinle yapıldı. GPU koşuları (K-11) bu sınırları kaldırdı; ana tablo GPU koşularından alındı.
5. **Ulaşım tek markadan geliyor.** Maskeleme sözlük tabanlı; bazı kişisel veri izleri kaldı (§1).
6. **LLM deneyi** tek istem, sıfır atış, 8B boyut ve tek koşuyla yapıldı.
7. **YZ etiketli eğitimde** eğitim ve test etiketi aynı kaynaktan geliyor; bu yüzden yalnızca altın set  geçerli.

## Yeniden üretmek için
```bash
# Ana hat (Windows .venv; ham veri gerekir)
.venv/Scripts/python -m sikayet.hazirla                         # veri (dondurulmuş bölme kullanılır)
.venv/Scripts/python -m sikayet.model_tfidf --alan metin_markasiz
.venv/Scripts/python -m sikayet.etiket uyum|birlestir           # YZ etiket uyumu, nihai YZ etiketleri
.venv/Scripts/python -m sikayet.degerlendir outputs/tfidf_metin_markasiz
.venv/Scripts/python -m sikayet.aciliyet
.venv/Scripts/python -m sikayet.deney_marka --alan metin_markasiz
.venv/Scripts/python -m sikayet.insan uyum <dolu.xlsx> ...      # insan–YZ ve insan–insan κ
# GPU (4090): BERTurk / GCE / XLM-R, 5 seed
python -m sikayet.deney_gpu calistir <plan> && python -m sikayet.deney_gpu ozet
# Ek deneyler: her betiğin başında çalıştırma komutu var (ek_deneyler/betikler/)
python ek_deneyler/betikler/tfidf_yz_egitim.py <altin_200.xlsx> --cikti outputs/tfidf_yz_egitim
# Şekiller (metinsiz sonuç dosyalarından)
.venv/Scripts/python scripts/sekiller.py
```
