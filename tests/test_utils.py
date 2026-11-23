"""Tests for configuration handling and parquet helpers."""

import pandas as pd

from src.utils import append_parquet, deep_update, load_config


def test_deep_update_nested() -> None:
    base = {"a": {"b": 1, "c": 2}, "d": 3}
    out = deep_update(base, {"a": {"b": 10}})
    assert out == {"a": {"b": 10, "c": 2}, "d": 3}
    assert base["a"]["b"] == 1  # original untouched


def test_smoke_redirects_outputs() -> None:
    cfg = load_config(smoke=True)
    assert "smoke" in str(cfg["paths"]["forecasts"])
    main = load_config()
    assert "smoke" not in str(main["paths"]["forecasts"])


def test_append_parquet_resumes(tmp_path) -> None:
    p = tmp_path / "f.parquet"
    append_parquet(p, pd.DataFrame({"date": [1, 2], "q": [0.1, 0.2]}), ["date"])
    out = append_parquet(p, pd.DataFrame({"date": [2, 3], "q": [0.25, 0.3]}), ["date"])
    assert out["date"].tolist() == [1, 2, 3]
    assert out["q"].tolist() == [0.1, 0.25, 0.3]
