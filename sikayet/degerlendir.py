"""Konu tahminlerini iki ayrı referansa göre puanlar: koleksiyondan gelen zayıf etiket ve YZ hakemli etiket.

    python -m sikayet.degerlendir outputs/tfidf_metin_markasiz [outputs/berturk_...]

Aynı tahmin iki kez puanlanır; aradaki fark değerlendirme etiketinin etkisini gösterir.
Bozuk kayıtlar dışarıda. YZ etiketleri insan doğrulaması bekleyen taslaklardır.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .olcum import karisiklik, rapor

SINIFLAR = ["kargo_teslimat", "iade_iptal", "fatura_ucretlendirme", "abonelik_taahhut", "teknik_ariza_hizmet",
            "urun_ariza_kalite", "kampanya_indirim", "hesap_uygulama", "odeme_bankacilik", "ulasim_seyahat",
            "musteri_hizmetleri"]


def jsonl(yol) -> list[dict]:
    return [json.loads(s) for s in Path(yol).read_text(encoding="utf-8").splitlines() if s.strip()]


def degerlendir(klasor: Path) -> dict:
    veri = {v["id"]: v for v in jsonl("data/processed/veri.jsonl")}
    yz = {r["id"]: r for r in jsonl("data/etiket/nihai.jsonl") if r["bolum"] == "test"}
    tahmin = {r["id"]: r["tahmin"] for r in jsonl(klasor / "test_tahmin.jsonl")}
    ids = [i for i in tahmin if not veri[i]["bozuk"]]

    z = [i for i in ids if veri[i]["etiket_zayif"]]
    zayif = rapor([veri[i]["etiket_zayif"] for i in z], [tahmin[i] for i in z])
    y = [i for i in ids if i in yz]
    yz_tum = rapor([yz[i]["konu"] for i in y], [tahmin[i] for i in y], SINIFLAR)
    # Model musteri_hizmetleri'ni hiç görmedi (zayıf etiketi yok); adil karşılaştırma için o sınıf hariç:
    y10 = [i for i in y if yz[i]["konu"] != "musteri_hizmetleri"]
    yz_10 = rapor([yz[i]["konu"] for i in y10], [tahmin[i] for i in y10], SINIFLAR[:-1])
    # Aynı kayıtlarda zayıf ve YZ etiketi ne sıklıkla aynı? (zayıf etiketin doğruluğu)
    zy = [i for i in y if veri[i]["etiket_zayif"]]
    zayif_dogruluk = sum(veri[i]["etiket_zayif"] == yz[i]["konu"] for i in zy) / len(zy)
    return {
        "klasor": str(klasor),
        "zayif_etikete_gore": zayif,
        "yz_etiketine_gore_11_sinif": yz_tum,
        "yz_etiketine_gore_10_sinif": yz_10,
        "zayif_etiketin_yz_ile_uyumu": {"n": len(zy), "oran": zayif_dogruluk},
        "karisiklik_yz_11": {"siniflar": SINIFLAR,
                             "matris": karisiklik([yz[i]["konu"] for i in y], [tahmin[i] for i in y], SINIFLAR)},
    }


def main(argv=None) -> int:
    for k in (argv or sys.argv[1:]):
        s = degerlendir(Path(k))
        (Path(k) / "degerlendirme.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{k}: makroF1 zayıf={s['zayif_etikete_gore']['makro_f1']:.4f} | "
              f"YZ-11={s['yz_etiketine_gore_11_sinif']['makro_f1']:.4f} | "
              f"YZ-10={s['yz_etiketine_gore_10_sinif']['makro_f1']:.4f} | "
              f"zayıf etiket doğruluğu={s['zayif_etiketin_yz_ile_uyumu']['oran']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
