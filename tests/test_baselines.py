"""Contract tests of the extended benchmark baselines (fast ones only; the heavy ones are smoke-tested in paper_b)."""
import numpy as np
import pytest

from decoyfs.bench.baselines import BASELINES, run_extended

FAST = ["ANOVA_CVK", "FCBF", "CFS", "LASSO_CV", "STABSEL", "RFE_CV", "SHAP_CVK", "MRMR_CVK", "KNOCKOFF_LASSO"]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n, p = 400, 30
    Z = rng.normal(size=(n, p)).astype("float32")
    y = (Z[:, 0] + Z[:, 1] - Z[:, 2] + 0.3 * rng.normal(size=n) > 0).astype(int)
    return Z, y


@pytest.mark.parametrize("name", FAST)
def test_baseline_contract(data, name):
    Z, y = data
    out = run_extended(Z, y, 0, dict(baselines=[name]))
    assert name in out, out
    sel, t = out[name]
    assert sel.ndim == 1 and np.all((0 <= sel) & (sel < Z.shape[1])) and len(set(sel.tolist())) == len(sel)
    if len(sel):
        assert {0, 1, 2} & set(sel.tolist())


def test_unknown_name_is_ignored_and_errors_are_reported(data):
    Z, y = data
    assert run_extended(Z, y, 0, dict(baselines=["NOPE"])) == {}
    out = run_extended(np.zeros((10, 3), "float32"), np.zeros(10, int), 0, dict(baselines=["STABSEL"]))
    assert "STABSEL_ERR" in out or "STABSEL" in out


def test_registry_is_complete():
    assert len(BASELINES) == 17
