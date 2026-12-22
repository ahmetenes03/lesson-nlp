"""Random-removal control: per-class counts, train-only, deterministic."""
import importlib.util
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "ek_deneyler" / "betikler" / "rastgele_ayiklama.py"
_spec = importlib.util.spec_from_file_location("rastgele_ayiklama", _P)
ra = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ra)


def _veri():
    rows = []
    for b, n in (("train", 20), ("dev", 5), ("test", 5)):
        for i in range(n):
            for c in ("a", "b"):
                rows.append({"id": f"{b}{c}{i}", "bolum": b, "bozuk": False, "etiket_zayif": c})
    rows.append({"id": "bozukA", "bolum": "train", "bozuk": True, "etiket_zayif": "a"})
    return rows


def test_removes_exact_per_class_counts_from_train_only():
    veri = _veri()
    cikan = ra.sec(veri, {"a": 3, "b": 5}, seed=1)
    by_id = {v["id"]: v for v in veri}
    assert len(cikan) == 8
    assert sum(by_id[i]["etiket_zayif"] == "a" for i in cikan) == 3
    assert all(by_id[i]["bolum"] == "train" and not by_id[i]["bozuk"] for i in cikan)


def test_deterministic_for_seed_and_varies_across_seeds():
    veri = _veri()
    assert ra.sec(veri, {"a": 5, "b": 5}, seed=7) == ra.sec(veri, {"a": 5, "b": 5}, seed=7)
    assert ra.sec(veri, {"a": 5, "b": 5}, seed=7) != ra.sec(veri, {"a": 5, "b": 5}, seed=8)


def test_refuses_when_class_too_small():
    with pytest.raises(SystemExit):
        ra.sec(_veri(), {"a": 99}, seed=1)
