import numpy as np
import pandas as pd

from decoyfs.bench import stats as S


def _res(deltas, model="xgb", ref="REF", seed=0):
    """Synthetic results: one row per dataset, AUROC of ALL, REF and POL where POL - REF = deltas."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, d in enumerate(deltas):
        base = 0.8 + rng.uniform(-0.05, 0.05)
        for pol, v in (("ALL", base), (ref, base), ("POL", base + d)):
            rows.append(dict(dataset=f"d{i}", rep=0, fold=0, policy=pol, model=model, auroc=v))
    return pd.DataFrame(rows)


def test_bayes_signed_rank_regions():
    rng = np.random.default_rng(1)
    r = S.bayes_signed_rank(rng.normal(0.05, 0.005, 40), rope=0.01)
    assert r["p_right"] > 0.9 and r["win_right"] > 0.9
    r = S.bayes_signed_rank(rng.normal(0.0, 0.002, 40), rope=0.01)
    assert r["p_rope"] > 0.9
    r = S.bayes_signed_rank(rng.normal(-0.05, 0.005, 40), rope=0.01)
    assert r["p_left"] > 0.9
    assert abs(r["p_left"] + r["p_rope"] + r["p_right"] - 1) < 1e-9


def test_pairwise_vs_orientation_and_strata():
    deltas = np.r_[np.full(15, 0.03), np.full(15, -0.001)] + np.random.default_rng(2).normal(0, 1e-4, 30)
    res = _res(deltas)
    strata = pd.Series(["A"] * 15 + ["B"] * 15, index=[f"d{i}" for i in range(30)])
    t = S.pairwise_vs(res, "xgb", "REF", ["POL"], strata=strata)
    assert set(t.stratum) == {"all", "A", "B"}
    a = t[t.stratum == "A"].iloc[0]
    assert a.mean_diff > 0.02 and a.p_policy_better > 0.9
    assert t[t.stratum == "B"].iloc[0].p_rope > 0.9


def test_noninferiority_by_model():
    res = _res(np.random.default_rng(3).normal(0.0, 0.002, 30))
    t = S.noninferiority_by_model(res, "POL", "ALL", models=("xgb",), delta=0.01)
    assert len(t) == 1 and bool(t.noninferior.iloc[0])
    t = S.noninferiority_by_model(_res(np.full(30, -0.05) + np.random.default_rng(4).normal(0, 1e-3, 30)), "POL", "ALL",
                                  models=("xgb",), delta=0.01)
    assert not bool(t.noninferior.iloc[0])


def test_pareto_front_and_tolerance():
    tab = pd.DataFrame({"auroc": [0.90, 0.9005, 0.80, 0.90], "t": [10.0, 5.0, 1.0, 10.0]},
                       index=["a", "b", "c", "d"])
    exact = S.pareto_front(tab, ("auroc",), ("t",))
    assert exact.to_dict() == {"a": False, "b": True, "c": True, "d": False}
    assert S.pareto_front(tab.assign(auroc=[0.9, np.nan, 0.8, 0.9]), ("auroc",), ("t",)).to_dict()["b"] is False
    near = pd.DataFrame({"auroc": [0.9000, 0.8995], "t": [5.0, 5.0]}, index=["x", "y"])
    assert not S.pareto_front(near, ("auroc",), ("t",)).all()
    assert S.pareto_front(near, ("auroc",), ("t",), {"auroc": 0.002}).all()


def test_replicability_and_fdp_summary():
    rng = np.random.default_rng(5)
    cols = ["REF", "A", "B", "C", "D"]
    dev = pd.DataFrame(rng.normal(0.8, 0.05, (30, 5)), columns=cols)
    blind = dev + rng.normal(0, 0.002, dev.shape)
    t, summ = S.replicability(dev, blind, "REF")
    assert len(t) == 4 and summ["spearman_dev_blind"] > 0.5
    sets = pd.DataFrame({"dataset": ["s1", "s1", "s2", "s2"], "policy": ["P", "P", "P", "P"],
                         "fdp": [0.0, 0.1, 0.3, 0.3]})
    f = S.fdp_summary(sets)
    assert abs(f.loc["P", "fdp_mean"] - 0.175) < 1e-9 and f.loc["P", "share_fdp_le_0.1"] == 0.5
