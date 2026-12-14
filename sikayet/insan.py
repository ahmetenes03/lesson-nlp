"""İnsan doğrulaması: test kümesinden kör örneklem çıkarır, doldurulan Excel'leri YZ etiketiyle karşılaştırır.

    python -m sikayet.insan ornekle [--n 200] [--seed 42]
    python -m sikayet.insan uyum kisi1.xlsx kisi2.xlsx kisi3.xlsx   # 3+ dosyada Fleiss κ da hesaplanır

Kör: Excel'de YZ etiketi, kaynak, marka ve kimlik yok; yalnızca sıra no + maskeli metin.
Sıra no → kayıt kimliği eşlemesi ayrı dosyada (anahtar.json). Hepsi data/ altında (git'e girmez).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .degerlendir import SINIFLAR, jsonl
from .olcum import fleiss, uyum

KLASOR = Path("data/etiket/insan")
ACILIYET = ["ACIL", "NORMAL", "BELIRSIZ"]
BAYRAK = ["YOK", "COK_KONULU", "DIGER", "BELIRSIZ"]
SAYFA = "Etiketle"


def dagit(sayim: dict[str, int], n: int, en_az: int) -> dict[str, int]:
    """Sınıf başına örnek sayısı: orantılı, ama her sınıftan en az `en_az` (sınıfta o kadar varsa)."""
    n = min(n, sum(sayim.values()))
    toplam = sum(sayim.values())
    pay = {s: min(c, max(en_az, round(n * c / toplam))) for s, c in sayim.items()}
    while sum(pay.values()) > n:  # en büyük paylardan, alt sınırın üstündekilerden düş
        s = max((s for s in pay if pay[s] > min(en_az, sayim[s])), key=lambda s: pay[s])
        pay[s] -= 1
    while sum(pay.values()) < n:  # kapasitesi kalan en büyük sınıfa ekle
        s = max((s for s in pay if pay[s] < sayim[s]), key=lambda s: sayim[s] - pay[s])
        pay[s] += 1
    return pay


def ornekle(yz: dict[str, str], n: int = 200, seed: int = 42, en_az: int = 10) -> list[str]:
    """YZ konu etiketine göre katmanlı örneklem; sonuç karıştırılmış kimlik listesi (sınıf sırası belli olmasın)."""
    gruplar: dict[str, list[str]] = defaultdict(list)
    for i in sorted(yz):
        gruplar[yz[i]].append(i)
    rnd = random.Random(seed)
    pay = dagit({s: len(v) for s, v in gruplar.items()}, n, en_az)
    secilen = [i for s, v in sorted(gruplar.items()) for i in rnd.sample(v, pay[s])]
    rnd.shuffle(secilen)
    return secilen


def _excel_yaz(yol: Path, metinler: list[str]) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = SAYFA
    basliklar = ["Sıra", "Şikayet metni (maskeli)", "Kategori", "Aciliyet", "Bayrak (isteğe bağlı)", "Not (isteğe bağlı)"]
    ws.append(basliklar)
    for k, m in enumerate(metinler, 1):
        ws.append([k, m, None, None, None, None])
    for h in ws[1]:
        h.font = Font(bold=True)
        h.fill = PatternFill("solid", fgColor="DDEBF7")
    for col, gen in zip("ABCDEF", (6, 100, 24, 12, 16, 30)):
        ws.column_dimensions[col].width = gen
    for satir in ws.iter_rows(min_row=2):
        for h in satir:
            h.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "C2"
    son = len(metinler) + 1
    yardim = wb.create_sheet("Listeler")  # açılır liste kaynakları
    for c, liste in enumerate((SINIFLAR, ACILIYET, BAYRAK), 1):
        for r, v in enumerate(liste, 1):
            yardim.cell(row=r, column=c, value=v)
    for col, ref in (("C", f"Listeler!$A$1:$A${len(SINIFLAR)}"), ("D", f"Listeler!$B$1:$B${len(ACILIYET)}"),
                     ("E", f"Listeler!$C$1:$C${len(BAYRAK)}")):
        dv = DataValidation(type="list", formula1=ref, allow_blank=True, showErrorMessage=True,
                            errorTitle="Listeden seçin", error="Lütfen açılır listeden bir değer seçin.")
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{son}")
    yardim.sheet_state = "hidden"

    ns = wb.create_sheet("Nasıl doldurulur", 0)
    satirlar = [
        ("NASIL DOLDURULUR", ""),
        ("1", "'Etiketle' sayfasındaki her şikayeti okuyun. Kategori ve Aciliyet sütunlarını açılır listeden seçin."),
        ("2", "Başkasına danışmayın, başka bir yere bakmayın: kendi kararınız ölçülüyor. Emin değilseniz yine en yakın seçeneği seçip Not'a yazın."),
        ("3", "Marka adları [MARKA], kişisel bilgiler [AD]/[TELEFON]/[NO] gibi maskelidir; bu normaldir."),
        ("4", "Bu dosyayı kimseyle ve hiçbir siteyle paylaşmayın; yalnızca ekip içinde kalsın. Bitince dosyayı geri verin."),
        ("", ""),
        ("KATEGORİ", "Ana olayı etiketleyin: şikayetçi asıl neyin çözülmesini istiyor?"),
        ("kargo_teslimat", "Gönderinin taşınması: gecikme, kayıp, teslim edildi denip edilmemesi, kurye/şube davranışı, taşımada hasar, adres, takip."),
        ("iade_iptal", "İade, iptal, değişim, para iadesi; yanlış/eksik ürün gönderilip iade-değişim istenmesi."),
        ("fatura_ucretlendirme", "Faturadaki ya da tahsil edilen TUTARIN yanlış/beklenmedik olması: aşım, çift fatura, habersiz ücret."),
        ("abonelik_taahhut", "Sözleşme ve tarife: taahhüt, cayma bedeli, paket değişikliği, numara taşıma, abonelik iptali, nakil. (Tutar sözleşmeden kaynaklanıyorsa bu.)"),
        ("teknik_ariza_hizmet", "HİZMETİN çalışmaması: internet kesintisi, düşük hız, çekim, altyapı, çözülmeyen arıza kaydı."),
        ("urun_ariza_kalite", "FİZİKSEL ÜRÜNÜN arızası/kalitesizliği; servis ve garanti süreci dahil."),
        ("kampanya_indirim", "Vaat edilen indirim, kupon, puan, hediye çeki, kampanyanın uygulanmaması."),
        ("hesap_uygulama", "Hesap, üyelik, giriş/şifre, hesap kapatma, uygulama veya site hatası."),
        ("odeme_bankacilik", "Ödeme, kart, bankacılık: kart işlemi, harcama itirazı, yetkisiz çekim, kredi, mobil ödeme."),
        ("ulasim_seyahat", "Uçuş rötarı/iptali, bagaj, bilet, check-in, kayıp eşya."),
        ("musteri_hizmetleri", "YALNIZCA temsilcinin davranışı ya da çağrı merkezinin kendisi asıl sorunsa (kabalık, yanlış bilgi, ulaşılamamanın kendisi)."),
        ("", ""),
        ("ACİLİYET", "Temel soru: Bugün ele alınmazsa metinde anlatılan SOMUT zarar artacak ya da geri dönülmez olacak mı? Öfke, ünlem, 'acil' kelimesi tek başına yetmez."),
        ("ACIL", "En az biri açıkça var: (1) süren para kaybı / yetkisiz çekim / dolandırıcılık, (2) kişisel veri veya hesap güvenliği, (3) sağlık ya da güvenlik riski, "
                 "(4) yakın ve ertelenemez son tarih, (5) temel hizmetin tamamen kesilmesi ve ağır sonucu, (6) yaşlı/hasta/bebek etkileniyor."),
        ("NORMAL", "Kapanmış zarar için iade/tazmin, sonucu belirtilmeyen gecikme, bilgi talebi, kampanya anlaşmazlığı, rutin arıza, öfkeli ama rutin şikayet."),
        ("BELIRSIZ", "Zararın sürüp sürmediği metinden anlaşılmıyor. Tahminle 'normal' demeyin."),
        ("", ""),
        ("BAYRAK", "İsteğe bağlı. COK_KONULU: iki sorun eşit ağırlıkta (baskın olanı kategori yapın). DIGER: hiçbir kategori uymuyor. BELIRSIZ: metin konuyu anlamaya yetmiyor."),
        ("", ""),
        ("Ayrıntı", "Tam yönerge: docs/etiketleme-yonergesi.md"),
    ]
    for a, b in satirlar:
        ns.append([a, b])
    ns.column_dimensions["A"].width = 24
    ns.column_dimensions["B"].width = 120
    for satir in ns.iter_rows():
        satir[1].alignment = Alignment(wrap_text=True, vertical="top")
        if satir[0].value and satir[0].value.isupper():
            satir[0].font = Font(bold=True)
    wb.active = 1
    wb.save(yol)


def komut_ornekle(n: int, seed: int) -> int:
    veri = {v["id"]: v for v in jsonl("data/processed/veri.jsonl")}
    yz = {r["id"]: r["konu"] for r in jsonl("data/etiket/nihai.jsonl")
          if r["bolum"] == "test" and r["id"] in veri and not veri[r["id"]]["bozuk"]}
    secilen = ornekle(yz, n, seed)
    KLASOR.mkdir(parents=True, exist_ok=True)
    yol = KLASOR / f"ornek_{len(secilen)}.xlsx"
    if yol.exists():
        raise SystemExit(f"{yol} zaten var; üzerine yazılmıyor (doldurulmuş olabilir). Silmek ya da taşımak sizin kararınız.")
    _excel_yaz(yol, [veri[i]["metin_markasiz"] for i in secilen])
    (KLASOR / "anahtar.json").write_text(json.dumps({"seed": seed, "n": len(secilen), "idler": secilen}, indent=1),
                                         encoding="utf-8")
    print(f"{yol} yazıldı ({len(secilen)} kayıt). Sınıf dağılımı (YZ'ye göre): {dict(Counter(yz[i] for i in secilen))}")
    return 0


def oku(yol: Path) -> dict[int, dict]:
    from openpyxl import load_workbook
    ws = load_workbook(yol, read_only=True)[SAYFA]
    cikti = {}
    for sira, _, konu, acil, bayrak, notu in ws.iter_rows(min_row=2, max_col=6, values_only=True):
        if sira is not None and konu:
            cikti[int(sira)] = {"konu": str(konu).strip(), "aciliyet": str(acil or "").strip(),
                                "bayrak": str(bayrak or "YOK").strip(), "not": notu}
    return cikti


def insanlar_arasi(kisiler: dict[str, dict[int, dict]], yz_sirayla: list[dict]) -> dict:
    """Etiketleyiciler arası uyum: her çift için Cohen κ; 3+ kişide Fleiss κ ve çoğunluk etiketi–YZ uyumu.

    `kisiler`: ad → {sıra no → {"konu", "aciliyet", ...}}; `yz_sirayla[s-1]`: s. sıradaki kaydın YZ etiketi.
    Fleiss yalnızca herkesin doldurduğu satırlarda hesaplanır.
    """
    iki = ("ACIL", "NORMAL")
    adlar = list(kisiler)
    cikti: dict = {"ciftler": {}}
    for x in range(len(adlar)):
        for y in range(x + 1, len(adlar)):
            a, b = kisiler[adlar[x]], kisiler[adlar[y]]
            ortak = sorted(set(a) & set(b))
            k = uyum([a[s]["konu"] for s in ortak], [b[s]["konu"] for s in ortak])
            ac = [(a[s]["aciliyet"], b[s]["aciliyet"]) for s in ortak
                  if a[s]["aciliyet"] in iki and b[s]["aciliyet"] in iki]
            cikti["ciftler"][f"{adlar[x]}~{adlar[y]}"] = {
                "n": len(ortak), "konu": k, "aciliyet_belirsiz_haric": uyum(*zip(*ac)) if ac else None}
            print(f"insan–insan {adlar[x]} / {adlar[y]} (n={len(ortak)}): konu κ {k['kappa']:.3f}"
                  + (f", aciliyet κ {cikti['ciftler'][f'{adlar[x]}~{adlar[y]}']['aciliyet_belirsiz_haric']['kappa']:.3f}"
                     if ac else ""))
    if len(adlar) >= 3:
        herkes = sorted(set.intersection(*(set(kisiler[a]) for a in adlar)))
        konu = [[kisiler[a][s]["konu"] for a in adlar] for s in herkes]
        acil = [[kisiler[a][s]["aciliyet"] for a in adlar] for s in herkes]
        acil2 = [e for e in acil if all(v in iki for v in e)]
        cikti["fleiss"] = {"kisiler": adlar, "konu": fleiss(konu), "aciliyet_3_secenek": fleiss(acil),
                           "aciliyet_belirsiz_haric": fleiss(acil2) if acil2 else None}
        # Çoğunluk etiketi (en az 2 kişinin seçtiği) ile YZ etiketinin uyumu
        cogunluk = [(Counter(e).most_common(1)[0], yz_sirayla[s - 1]["konu"]) for e, s in zip(konu, herkes)]
        net = [(et, yzk) for (et, sayi), yzk in cogunluk if sayi >= 2]
        cikti["cogunluk_yz_konu"] = {"n": len(net), "n_cogunluksuz": len(cogunluk) - len(net),
                                     "uyum": sum(a == b for a, b in net) / len(net) if net else None}
        f = cikti["fleiss"]
        print(f"Fleiss κ ({len(adlar)} kişi, n={len(herkes)}): konu {f['konu']['kappa']:.3f}, "
              f"aciliyet {f['aciliyet_3_secenek']['kappa']:.3f}"
              + (f" (belirsiz hariç {f['aciliyet_belirsiz_haric']['kappa']:.3f})" if acil2 else ""))
        if net:
            print(f"çoğunluk etiketi–YZ konu uyumu: {cikti['cogunluk_yz_konu']['uyum']:.3f} (n={len(net)})")
    return cikti


def komut_uyum(dosyalar: list[Path]) -> int:
    anahtar = json.loads((KLASOR / "anahtar.json").read_text(encoding="utf-8"))["idler"]
    yz = {r["id"]: r for r in jsonl("data/etiket/nihai.jsonl")}
    kisiler = {p.stem: oku(p) for p in dosyalar}
    sonuc: dict = {"kisiler": {}}
    farklar = []
    for ad, et in kisiler.items():
        siralar = sorted(et)
        ids = [anahtar[s - 1] for s in siralar]
        konu = uyum([et[s]["konu"] for s in siralar], [yz[i]["konu"] for i in ids])
        ac = [(et[s]["aciliyet"], yz[i]["aciliyet"]) for s, i in zip(siralar, ids)
              if et[s]["aciliyet"] in ("ACIL", "NORMAL") and yz[i]["aciliyet"] in ("ACIL", "NORMAL")]
        acil = uyum([a for a, _ in ac], [b for _, b in ac]) if ac else None
        sonuc["kisiler"][ad] = {"n_dolu": len(siralar), "konu_insan_yz": konu, "aciliyet_insan_yz_belirsiz_haric": acil,
                                "n_aciliyet": len(ac)}
        print(f"{ad}: {len(siralar)} dolu | konu uyumu {konu['ham_uyum']:.3f}, κ {konu['kappa']:.3f}"
              + (f" | aciliyet uyumu {acil['ham_uyum']:.3f}, κ {acil['kappa']:.3f} (n={len(ac)})" if acil else ""))
        for s, i in zip(siralar, ids):
            if et[s]["konu"] != yz[i]["konu"] or et[s]["aciliyet"] != yz[i]["aciliyet"]:
                farklar.append({"kisi": ad, "sira": s, "id": i, "insan": et[s], "yz": {"konu": yz[i]["konu"],
                                "aciliyet": yz[i]["aciliyet"], "kaynak": yz[i]["kaynak"]}})
    sonuc.update(insanlar_arasi(kisiler, [yz[i] for i in anahtar]))
    Path("outputs/insan_uyum").mkdir(parents=True, exist_ok=True)
    Path("outputs/insan_uyum/metrikler.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(KLASOR / "farklar.jsonl", "w", encoding="utf-8") as f:
        for r in farklar:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print(f"{len(farklar)} fark → {KLASOR / 'farklar.jsonl'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sikayet.insan")
    alt = ap.add_subparsers(dest="komut", required=True)
    o = alt.add_parser("ornekle")
    o.add_argument("--n", type=int, default=200)
    o.add_argument("--seed", type=int, default=42)
    u = alt.add_parser("uyum")
    u.add_argument("dosyalar", nargs="+", type=Path)
    a = ap.parse_args(argv)
    try:  # Windows konsolu (cp1254) κ harfini yazdıramıyor
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    return komut_ornekle(a.n, a.seed) if a.komut == "ornekle" else komut_uyum(a.dosyalar)


if __name__ == "__main__":
    raise SystemExit(main())
