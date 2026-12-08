import pandas as pd
import pytest

from decoyfs.bench import data as D


def test_register_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "REAL", dict(D.REAL))
    monkeypatch.setattr(D, "TARGET", {})
    monkeypatch.setattr(D, "MIN_CLASS", {})
    p = tmp_path / "reg.csv"
    pd.DataFrame([dict(short="toy-a", data_id=123, target="y", min_class=5),
                  dict(short="toy-b", data_id=456, target=None, min_class=None)]).to_csv(p, index=False)
    assert D.register_registry(p) == ["toy-a", "toy-b"]
    assert D.REAL["toy-a"] == 123 and D.TARGET == {"toy-a": "y"} and D.MIN_CLASS == {"toy-a": 5}


def test_register_registry_rejects_collision(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "REAL", dict(D.REAL))
    p = tmp_path / "reg.csv"
    pd.DataFrame([dict(short="wdbc", data_id=999)]).to_csv(p, index=False)
    with pytest.raises(ValueError):
        D.register_registry(p)


def test_min_class_override(monkeypatch):
    monkeypatch.setattr(D, "MIN_CLASS", {"syn01": 3})
    ds = D.load_dataset("syn01", seed=0)
    assert ds.meta["k"] == 2
