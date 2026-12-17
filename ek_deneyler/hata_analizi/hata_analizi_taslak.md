# Hata analizi: taslak (17 Aralık 2026)

Kaynak: `degerlendirme/hata_ornekleri.xlsx` (51 konu, 27 aciliyet hatası), `veri/altin_200.xlsx`.
Satır satır tür ataması: `hata_turleri_taslak.xlsx` (şikayet metni içermez). Türleri Claude önerdi;
**ekip kontrol etmeli** (`ekip_onayi` sütunu boş). Rapordaki üretken YZ beyanına "hata analizinde tür önerisi" eklenmeli.

## Konu hataları (51 kayıt, en az bir model yanlış)

| Tür | Sayı | İkisi de yanlış | Ne oluyor |
|---|---|---|---|
| Asıl olay / ikincil sorun karışıklığı | 14 | 11 | Model, istenen çözümü ("iade et", "iptal et") ya da göze batan bir sözcüğü ("kampanya", "iptal") etiketliyor. En sık: uygulama aboneliğinin iptal edilememesi → `iade_iptal` |
| Komşu sınıf sınırı | 14 | 6 | fatura↔ödeme (4), hesap↔ödeme (4), abonelik↔kampanya (3), abonelik↔fatura (2), fatura↔teknik (1) |
| Eğitimde olmayan sınıf | 7 | 7 | `musteri_hizmetleri` eğitimde yok; iki model de hiç tahmin edemez |
| Çok konulu metin | 6 | 3 | Etiketleyicilerin çoğu bu satırlara `COK_KONULU` bayrağı koymuş ya da bölünmüş |
| Yönerge belirsizliği | 6 | 5 | Kart aidatı (3 kayıt, insanlar da 2/3), platform üyeliği ücreti, fiyat farkı iadesi, makbuz verilmemesi |
| Sektör sözcükleri baskın | 3 | 1 | Kargo şubesindeki ücret → kargo; beyaz eşya teslimatı → ürün. Zayıf etiket (marka + koleksiyon) sektörü öğretiyor |
| Altın etiket şüpheli | 1 | 1 | #137: yönergeye göre `abonelik_taahhut` olabilir ("tutar sözleşmeden kaynaklanıyorsa"); üç kişi `fatura` demiş |

**Rapora girebilecek gözlemler**
- 51 hatanın 34'ünü iki model birlikte yapıyor. Hatalar modele özgü değil; zor metinlerde toplanıyor.
- Hataların 16'sı (%31) insanların yalnızca 2/3 çoğunlukla etiketlediği satırlarda. Bu tür satırlar altın setin yalnızca %12,5'ini oluşturuyor.
- `musteri_hizmetleri` dışarıda bırakılırsa kalan 44 hatanın 28'i (14 + 14) "asıl olay" ve "sınır" türünde.
- Yönergeyi altın set kesinleştikten sonra değiştirmeyin; model hatasına bakıp etiket düzeltmek ölçümü bozar. Kart aidatı ve platform üyeliği için kural önerisi "gelecek iş" olarak yazılabilir.

**Tür başına önerilen örnek (rapora kendi cümlenizle, kısaltarak yazın)**
- Asıl olay: #81 Uygulama aboneliği iptal edilemiyor, her ay ücret çekiliyor. Altın: abonelik. İki model: iade_iptal.
- Sınır: #26 Otomatik ödeme talimatı bir faturayı 5 kez çekmiş. Altın: fatura. TF-IDF: ödeme.
- Eğitimde yok: #154 Şube çalışanı telefonda laubali konuşmuş. Altın: müşteri hizmetleri. İki model: kargo.
- Çok konulu: #166 Zam ve tekrarlayan kesinti birlikte. Altın: abonelik. İki model: teknik arıza.
- Yönerge: #92, #104 ve #125 Kredi kartı yıllık aidatı. Altın: fatura (2/3). İki model: ödeme.
- Sektör: #9 Kargo şubesinde fahiş gönderim ücreti istenmiş. Altın: fatura. İki model: kargo. **Dikkat: #9'un metninde maskelenmemiş tam ad var; metni alıntılamayın ya da bu tür için başka örnek seçin.**

## Aciliyet hataları (27 kayıt, hepsi kaçırılan ACIL)

| Tür | Sayı | İnsan oyu | Model skoru (eşik 0,41) |
|---|---|---|---|
| A: Eşik farkı (YZ etiketi de NORMAL) | 15 | 15'i 2/3; NORMAL diyen 14 kez Ahmet, 1 kez Mert | 0,04–0,36 (medyan 0,21) |
| B: Model kaçırmış (YZ de ACIL) | 12 | 8'i oybirliği | 0,07–0,25 (medyan 0,18) |

**Rapora girebilecek gözlemler**
- Kaçırılan 27 ACIL'in 15'inde en katı insan etiketleyici de NORMAL demiş, YZ etiketi de. Burada model, eğitildiği YZ etiketinin eşiğini uyguluyor. Altın setteki ACIL eşiğini Emre ve Mert'in çoğunluğu belirliyor. Duyarlılık 0,36 kısmen bu farktan geliyor.
- Gerçek kaçırma 12 kayıt. Bunların çoğunda aciliyet sözcükte değil, durumda: işletme satış yapamıyor (#11, #49, #50), evden çalışan kişinin interneti günlerdir yok (#65, #122, #176), kimlik bilgisi kötüye kullanılmış (#142), evde bebek var (#78). Sözcük torbası modeli bunu yakalamakta zorlanıyor. ACIL oranı da düşük (dev setinde %11).
- Kaçırılanların hiçbiri eşiğe yakın değil (en yüksek skor 0,36). Eşiği test setine bakarak düşürmek hem yöntem olarak yanlış hem de pek işe yaramaz.

## Gizlilik uyarısı: maskeleme kaçakları
`altin_200.xlsx` üzerinde yapılan kaba bir taramada şunlar çıktı:
- **#9:** Açık ad soyad.
- **#65, #82, #124:** Sokak veya apartman adı içeren açık adres.
- **13 kayıt:** Kısmen maskelenmiş telefon numarası. **5 kayıt:** Kartın son 4 hanesi. **4 kayıt:** Yalnızca soyadı maskelenmiş ad.

Bu yüzden:
1. Rapora konacak örnek metinleri elle kontrol edin.
2. Rapordaki "kişisel veri maskeli" cümlesini "otomatik maskelendi, örneklemde kaçaklar görüldü" diye yumuşatın.
3. Eğitim verisinin de aynı sorunu taşıdığını varsayın; ham veri zaten GitHub'a konmuyor.
