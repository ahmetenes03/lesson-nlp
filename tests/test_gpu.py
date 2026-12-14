"""GPU deney altyapısının saf parçaları: koşu adı, epoch seçim etiketleri, GCE kaybı, özet, veri paketi.

Model indirilmez, GPU gerekmez; yalnızca sentetik kayıtlar.
"""
import json
import zipfile

import pytest
import torch

from sikayet import deney_gpu, paketle
from sikayet.model_berturk import gce_kaybi, kosu_adi, secim_etiketleri


def test_kosu_adi_ilk_deneyin_adini_korur():
    assert kosu_adi("dbmdz/bert-base-turkish-cased", "metin_markasiz") == "berturk_metin_markasiz"


def test_kosu_adi_ayarlari_ayirt_eder():
    a = kosu_adi("dbmdz/bert-base-turkish-cased", "metin_markasiz", 512, 1, "yz", "ce")
    b = kosu_adi("dbmdz/bert-base-turkish-cased", "metin_markasiz", 512, 1, "yz", "gce")
    c = kosu_adi("FacebookAI/xlm-roberta-large", "metin_markasiz", 512, 1, "yz", "ce")
    d = kosu_adi("dbmdz/bert-base-turkish-cased", "metin_markasiz", 512, 2, "yz", "ce")
    assert len({a, b, c, d}) == 4
    assert a.endswith("_s1") and c.startswith("xlmrl_")


def test_secim_zayif_etiketsizleri_atlar():
    dev = [{"id": "a", "etiket_zayif": "x"}, {"id": "b", "etiket_zayif": None}, {"id": "c", "etiket_zayif": "y"}]
    assert secim_etiketleri(dev, {}, "zayif") == [(0, "x"), (2, "y")]


def test_secim_yz_musteri_hizmetlerini_ve_etiketsizi_atlar():
    dev = [{"id": "a", "etiket_zayif": "x"}, {"id": "b", "etiket_zayif": "x"}, {"id": "c", "etiket_zayif": None},
           {"id": "d", "etiket_zayif": "x"}]
    yz = {"a": "kargo_teslimat", "b": "musteri_hizmetleri", "c": "iade_iptal"}
    assert secim_etiketleri(dev, yz, "yz") == [(0, "kargo_teslimat"), (2, "iade_iptal")]


def test_secim_bilinmeyen_hata():
    with pytest.raises(ValueError):
        secim_etiketleri([], {}, "test")


def test_gce_dogru_ve_emin_tahminde_kucuk_yanlista_buyuk():
    y = torch.tensor([0])
    dogru = gce_kaybi(torch.tensor([[10.0, -10.0]]), y)
    yanlis = gce_kaybi(torch.tensor([[-10.0, 10.0]]), y)
    assert dogru.item() < 1e-3
    assert yanlis.item() == pytest.approx(1 / 0.7, rel=1e-3)  # üst sınır (1 - 0) / q


def test_gce_kucuk_q_capraz_entropiye_yaklasir():
    logit, y = torch.tensor([[1.0, 0.3, -0.5]]), torch.tensor([1])
    ce = torch.nn.functional.cross_entropy(logit, y)
    assert gce_kaybi(logit, y, q=1e-4).item() == pytest.approx(ce.item(), rel=1e-2)


def test_ortalama_ve_sapma():
    o = deney_gpu.ortalama([0.8, 0.82, 0.84])
    assert o["ort"] == pytest.approx(0.82) and o["ss"] == pytest.approx(0.02)
    assert deney_gpu.ortalama([0.5])["ss"] == 0.0


def test_komut_agirlik_ve_duman():
    plan = deney_gpu.PLANLAR["ana"]
    k = deney_gpu.komut(plan, 3, agirlik=False)
    assert "--agirlik-yok" in k and k[k.index("--seed") + 1] == "3" and k[k.index("--secim") + 1] == "yz"
    d = deney_gpu.komut(plan, 3, agirlik=True, limit=64)
    assert "--agirlik-yok" not in d and d[d.index("--limit") + 1] == "64"


def test_paket_yalnizca_izinli_alanlari_tasir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "data/etiket").mkdir(parents=True)
    (tmp_path / "outputs/tfidf_metin_markasiz").mkdir(parents=True)
    kayit = {"id": "1", "bolum": "test", "bozuk": False, "etiket_zayif": "x", "metin_markasiz": "[MARKA] geç geldi",
             "metin": "Aras Kargo geç geldi", "marka": "aras-kargo", "kaynak": "aras-kargo/teslim"}
    (tmp_path / "data/processed/veri.jsonl").write_text(json.dumps(kayit) + "\n", encoding="utf-8")
    etiket = {"id": "1", "bolum": "test", "konu": "kargo_teslimat", "aciliyet": "NORMAL", "gerekce": "geç geldi"}
    (tmp_path / "data/etiket/nihai.jsonl").write_text(json.dumps(etiket) + "\n", encoding="utf-8")
    for yol in paketle.TABAN:
        (tmp_path / yol).write_text("{}", encoding="utf-8")

    zip_yol = tmp_path / "paket.zip"
    paketle.yap(zip_yol)
    with zipfile.ZipFile(zip_yol) as z:
        tum = b"".join(z.read(n) for n in z.namelist()).decode("utf-8")
        veri = json.loads(z.read("data/processed/veri.jsonl"))
        etk = json.loads(z.read("data/etiket/nihai.jsonl"))
    assert set(veri) == set(paketle.ALANLAR) and set(etk) == set(paketle.ETIKET_ALANLARI)
    assert "Aras" not in tum and "aras-kargo" not in tum and "gerekce" not in tum

    hedef = tmp_path / "hedef"
    paketle.ac(zip_yol, kok=hedef)
    assert json.loads((hedef / "data/processed/veri.jsonl").read_text(encoding="utf-8")) == veri
    with pytest.raises(SystemExit):
        paketle.ac(zip_yol, kok=hedef)  # üzerine yazmaz
