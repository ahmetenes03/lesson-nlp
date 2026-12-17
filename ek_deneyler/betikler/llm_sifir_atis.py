"""Yerel LLM ile sıfır atış konu ve aciliyet. İstem = ekibin etiketleme yönergesi (v1); cevap tek harf.

    python llm_sifir_atis.py --repo ~/lesson-nlp --model Qwen/Qwen3-8B --cikti ~/nlp-ek/sonuc/llm/qwen3_8b

- İstem, insan ve YZ etiketleyicilerin uyguladığı `docs/etiketleme-yonergesi.md`'nin konu ve aciliyet kurallarıdır;
  yönergedeki kurgu örnekler de içindedir. Eğitim verisi ya da dev/test etiketi istemde yok. İstem bu betikte
  sabittir; dev/test sonucuna bakılarak değiştirilmez (değiştirilirse rapora "istem dev'e göre ayarlandı" yazılır).
- Üretim yapılmaz: asistan cevabının ilk token'ında seçenek harflerinin olasılığı okunur (çoktan seçmeli
  değerlendirme). Böylece her kayıt için olasılık dağılımı, aciliyet için sürekli skor (AP için) çıkar.
  Harflere düşen toplam olasılık (biçime uyum) da kaydedilir.
- Konu: 11 seçenek (A–K, yönergedeki sırayla). `tahmin` 10 sınıfla sınırlı argmax (eğitilmiş modellerle aynı etiket
  kümesi; ana karşılaştırma), `tahmin11` müşteri hizmetleri dahil argmax.
- Aciliyet: A = ACIL, B = NORMAL; skor = P(A) / (P(A) + P(B)).
- `--on-ek`: asistan cevabının başına eklenen metin; harf ondan sonraki token'da okunur (ön ek varsa " A" … " K",
  yoksa "A" … "K"). Model başına yalnız biçime uyumla (harflere düşen olasılık) seçildi, doğruluğa bakılmadı:
  dev'in ilk 40 kaydında Llama ön eksiz cevaba "Cevap: A" diye başlıyor (ilk token "C" okunuyordu), "Cevap:" ön
  ekiyle harf kütlesi 0,98; Qwen3 ön eksiz 1,00, "Cevap:" ile 0,003. Bu yüzden Qwen3 ön eksiz, Llama "Cevap:".
- Qwen3'te düşünme kapalı (enable_thinking=False). Belirlenimci (örnekleme yok), seed gerekmez.
- `--bolum train --gorev konu`: ayıklayıcı olarak kullanmak için train kayıtlarında yalnız konu (llm_ayiklama.sh).
- dev ve test bölümlerinin bozuk olmayan kayıtları. Metin `--max-metin` token'da kesilir (oran raporlanır).

Çıktı (metin yok): <cikti>/{dev,test}_tahmin.jsonl, <cikti>/test_tahmin11.jsonl (guven_araligi.py için 11 sınıflı
tahmin `tahmin` alanında), <cikti>/meta.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

SINIFLAR = ["kargo_teslimat", "iade_iptal", "fatura_ucretlendirme", "abonelik_taahhut", "teknik_ariza_hizmet",
            "urun_ariza_kalite", "kampanya_indirim", "hesap_uygulama", "odeme_bankacilik", "ulasim_seyahat",
            "musteri_hizmetleri"]
HARF = "ABCDEFGHIJK"

ORTAK = ("Türkçe tüketici şikayetlerini etiketliyorsun. Metinlerde kişisel veriler [TELEFON], [NO], [AD] gibi; "
         "marka adları [MARKA] olarak maskelidir.\n\n")

KONU = ORTAK + """Görev: şikayetin ANA KONUSUNU seç.
Kural: Şikayetin asıl olayını, yani müşterinin çözülmesini istediği sorunu etiketle; çözüm arayışı sırasında yaşanan ikincil sorunları değil.
Örnek: "Kargom gelmedi, müşteri hizmetlerine de ulaşamadım." → kargo_teslimat. Müşteri hizmetlerine ulaşamamak yalnızca çözüm girişimidir.

Seçenekler:
A) kargo_teslimat: Gönderinin taşınması: gecikme, kayıp, teslim edilmedi denip edilmemesi, kurye veya şube davranışı, taşımada hasar, adres sorunu, kargo takibi.
B) iade_iptal: İade, iptal, değişim veya para iadesi süreci: iade reddi, iade parasının yatmaması, iptal edilmeyen sipariş, yanlış/eksik ürün gönderilip iade ya da değişim istenmesi.
C) fatura_ucretlendirme: Faturadaki ya da tahsil edilen tutarın yanlış veya beklenmedik olması: aşım ücreti, çift fatura, haberi olmadan yansıyan ücret.
D) abonelik_taahhut: Sözleşme ve tarife: taahhüt, cayma bedeli, tarife veya paket değişikliği, hat ya da numara taşıma, abonelik iptali, nakil. (Tutar sözleşmeden kaynaklanıyorsa bu seçenek.)
E) teknik_ariza_hizmet: Hizmetin çalışmaması: internet kesintisi, düşük hız, şebeke/çekim sorunu, altyapı, arıza kaydının çözülmemesi.
F) urun_ariza_kalite: Fiziksel ürünün arızası ya da kalitesizliği: beyaz eşya, televizyon, telefon; servis ve garanti süreci de dahil.
G) kampanya_indirim: Vaat edilen indirim, kupon, puan, hediye çeki ya da kampanyanın uygulanmaması.
H) hesap_uygulama: Hesap, üyelik, giriş/şifre, hesabın kapatılması, uygulama veya site hatası.
I) odeme_bankacilik: Ödeme, kart ve bankacılık: kart işlemi, harcama itirazı, yetkisiz çekim, kredi, ödeme alınamaması, mobil ödeme.
J) ulasim_seyahat: Uçuş rötarı veya iptali, bagaj, bilet, check-in, kayıp eşya.
K) musteri_hizmetleri: Yalnızca temsilcinin davranışı ya da çağrı merkezinin kendisi asıl sorunsa: kaba davranış, yanlış bilgi verilmesi, kişisel bilginin başkasına iletilmesi, ulaşılamamanın kendisinin şikayet konusu olması.

İki sorun eşit ağırlıktaysa daha baskın olanı seç. Hiçbiri tam uymuyorsa en yakınını seç.

Kurgu örnekler:
"Kargom iki gün gecikti. Müşteri hizmetlerini de aradım. Ne zaman gelecek?" → A
"Ücret iade edildi ama temsilci kart bilgilerimi başka müşteriye gönderdi, kart hâlâ açık." → K
"İade ettiğim ürünün parası 3 haftadır yatmadı." → B
"Faturama her ay izinsiz 150 TL ek paket yansıyor, bu ay da kesildi." → C

Cevap olarak yalnızca seçeneğin harfini yaz (A–K)."""

ACIL = ORTAK + """Görev: şikayetin ACİLİYETİNİ belirle.
Temel soru: Bu şikayet bugün ele alınmazsa, metinde anlatılan somut zarar artacak ya da geri dönülmez hâle gelecek mi?
Öfke, büyük harf, ünlem ya da "acil" kelimesi tek başına aciliyet değildir. Sakin yazılmış bir metin de acil olabilir.

A) ACIL: metinde aşağıdakilerden en az biri açıkça anlatılıyor:
1. Süren para kaybı: devam eden yetkisiz çekim, kartın hâlâ açık olması, tekrarlayan haksız tahsilat, dolandırıcılık şüphesi.
2. Güvenlik veya kişisel veri: kişisel bilgilerin başkasına gitmesi, hesabın ele geçirilmesi.
3. Sağlık ya da güvenlik riski: ilaç, tıbbi cihaz, bebek ürünü, gaz kaçağı, yangın veya elektrik tehlikesi taşıyan arıza.
4. Yakın son tarih: yarınki uçuş, bozulacak ürün, sınav veya ameliyat gibi ertelenemeyecek bir tarih ve kaçırılırsa ortaya çıkacak sonuç belli.
5. Temel hizmetin tamamen kesilmesi ve ağır sonucu: örneğin günlerdir internet yok ve kişi işini yapamıyor; buzdolabı bozuk ve yiyecekler bozuluyor.
6. Savunmasız kişi: yaşlı, hasta ya da bebek etkileniyor ve gecikme zararı büyütüyor.

B) NORMAL: örneğin kapanmış, geçmişte kalmış bir zarar için iade veya tazmin talebi; somut sonucu belirtilmeyen gecikme; bilgi talebi; kampanya ya da kupon anlaşmazlığı; rutin arıza bildirimi; öfkeli ama rutin şikayetler.

Kurgu örnekler:
"Kargom iki gün gecikti. Müşteri hizmetlerini de aradım. Ne zaman gelecek?" → B (gecikmenin somut sonucu yok)
"Kargodaki ilacın yarın sabahki dozuna yetişmesi gerek, başka yerden bulamıyorum." → A (sağlık riski, yakın son tarih)
"İade ettiğim ürünün parası 3 haftadır yatmadı." → B (kapanmamış ama artmayan alacak)
"Faturama her ay izinsiz 150 TL ek paket yansıyor, bu ay da kesildi." → A (tekrarlayan, süren tahsilat)

Cevap olarak yalnızca harfi yaz: A (ACIL) ya da B (NORMAL)."""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-metin", type=int, default=1500)
    ap.add_argument("--bolum", nargs="+", default=["dev", "test"])
    ap.add_argument("--limit", type=int, default=0, help="duman testi: bölüm başına ilk N kayıt")
    ap.add_argument("--on-ek", default="", help='asistan cevabı ön eki, ör. "Cevap:"')
    ap.add_argument("--gorev", choices=["ikisi", "konu"], default="ikisi", help="konu: aciliyet istemini atla")
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    veri = [json.loads(s) for s in (a.repo / "data/processed/veri.jsonl").read_text(encoding="utf-8").splitlines()
            if s.strip()]
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    harf_id = []
    for h in HARF:
        t = tok.encode((" " if a.on_ek else "") + h, add_special_tokens=False)
        assert len(t) == 1, f"{h} tek token değil: {t}"
        harf_id.append(t[0])
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
    qwen3 = "qwen3" in a.model.lower()

    def istem(sistem: str, metin: str) -> str:
        msg = [{"role": "system", "content": sistem}, {"role": "user", "content": f"Şikayet:\n{metin}"}]
        ek = {"enable_thinking": False} if qwen3 else {}
        return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, **ek) + a.on_ek

    @torch.no_grad()
    def harf_olasiligi(istemler: list[str], n_harf: int) -> tuple[np.ndarray, np.ndarray]:
        sira = np.argsort([len(s) for s in istemler])  # benzer uzunluklar aynı batch'e: daha az dolgu
        P, kutle = np.zeros((len(istemler), n_harf)), np.zeros(len(istemler))
        for b in range(0, len(sira), a.batch):
            idx = sira[b:b + a.batch]
            enc = tok([istemler[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            konum = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)  # sol dolguda konumlar 0'dan başlasın
            logit = model(**enc, position_ids=konum, logits_to_keep=1, use_cache=False).logits[:, -1].float()
            p = torch.softmax(logit, -1)[:, harf_id[:n_harf]].cpu().numpy()
            kutle[idx] = p.sum(1)
            P[idx] = p / p.sum(1, keepdims=True)
        return P, kutle

    a.cikti.mkdir(parents=True, exist_ok=True)
    meta = {"model": a.model, "max_metin": a.max_metin, "batch": a.batch, "limit": a.limit, "on_ek": a.on_ek,
            "istem_konu": KONU, "istem_aciliyet": ACIL, "bolumler": {}}
    for bolum in a.bolum:
        kayit = [v for v in veri if v["bolum"] == bolum and not v["bozuk"]]
        if a.limit:
            kayit = kayit[:a.limit]
        t0 = time.time()
        metinler, kesilen = [], 0
        for v in kayit:
            ids = tok.encode(v["metin_markasiz"], add_special_tokens=False)
            kesilen += len(ids) > a.max_metin
            metinler.append(tok.decode(ids[:a.max_metin]))
        Pk, kk = harf_olasiligi([istem(KONU, m) for m in metinler], 11)
        if a.gorev == "ikisi":
            Pa, ka = harf_olasiligi([istem(ACIL, m) for m in metinler], 2)
        else:
            Pa, ka = np.full((len(kayit), 2), np.nan), np.full(len(kayit), np.nan)
        satirlar = []
        for v, pk, pa in zip(kayit, Pk, Pa):
            satirlar.append({"id": v["id"], "tahmin": SINIFLAR[int(pk[:10].argmax())],
                             "tahmin11": SINIFLAR[int(pk.argmax())],
                             "olasilik": dict(zip(SINIFLAR, pk.tolist()))})  # yuvarlanmaz: ayıklamada sıralama için
            if a.gorev == "ikisi":
                satirlar[-1]["acil_skor"] = round(float(pa[0]), 5)
        with open(a.cikti / f"{bolum}_tahmin.jsonl", "w", encoding="utf-8") as f:
            for r in satirlar:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if bolum == "test":
            with open(a.cikti / "test_tahmin11.jsonl", "w", encoding="utf-8") as f:
                for r in satirlar:
                    f.write(json.dumps({"id": r["id"], "tahmin": r["tahmin11"]}, ensure_ascii=False) + "\n")
        meta["bolumler"][bolum] = {
            "n": len(kayit), "kesilen_oran": kesilen / max(1, len(kayit)), "dakika": round((time.time() - t0) / 60, 1),
            "harf_kutlesi_konu": {"ort": float(kk.mean()), "min": float(kk.min()), "p05": float(np.percentile(kk, 5))},
            "harf_kutlesi_aciliyet": None if a.gorev == "konu" else
                {"ort": float(ka.mean()), "min": float(ka.min()), "p05": float(np.percentile(ka, 5))},
            "tahmin11_dagilimi": {s: int(sum(r["tahmin11"] == s for r in satirlar)) for s in SINIFLAR},
            "acil_oran_0.5": None if a.gorev == "konu" else float(np.mean(Pa[:, 0] >= 0.5))}
        print(f"{bolum}: {len(kayit)} kayıt, {meta['bolumler'][bolum]['dakika']} dk; harf kütlesi konu "
              f"{kk.mean():.3f} (min {kk.min():.3f})" + ("" if a.gorev == "konu" else
              f", aciliyet {ka.mean():.3f}; ACIL oranı (0,5) {meta['bolumler'][bolum]['acil_oran_0.5']:.2f}"), flush=True)
    (a.cikti / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
