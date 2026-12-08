"""Every module of the pipeline accepts a built-in method by name or a user-supplied one."""
import pickle

import numpy as np
import pytest
from conftest import make_data
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression

import decoyfs
from decoyfs import (DecoySelector, ExternalSelector, FixedKSelector, compare_selectors, list_modules, make_selector,
                     register_aggregator, register_comparator, register_confirmation, register_control,
                     register_metric, register_model, register_preprocessor, register_stability,
                     unregister_aggregator, unregister_comparator, unregister_confirmation, unregister_control,
                     unregister_metric, unregister_model, unregister_preprocessor, unregister_stability)

FAST = ("anova", "mi", "rf", "l1lr")


def test_list_modules_and_builtin_protection():
    mods = list_modules()
    assert {"random", "shadow", "block"} <= set(mods["2_controls"])
    assert "beat_decoys" in mods["4_confirmation"] and "borda" in mods["5_aggregation"]
    assert "decoyfs" in mods["7_comparators"] and "logreg" in mods["8_models"] and "auroc" in mods["9_metrics"]
    for unreg, name in [(unregister_confirmation, "beat_decoys"), (unregister_aggregator, "borda"),
                        (unregister_control, "random"), (unregister_model, "logreg"),
                        (unregister_comparator, "boruta"), (unregister_metric, "auroc"),
                        (unregister_preprocessor, "default"), (unregister_stability, "frequency")]:
        with pytest.raises(ValueError):
            unreg(name)


def test_builtin_variants_run(data):
    X, y = data
    for kw in (dict(confirmation="quantile"), dict(confirmation="max"), dict(confirmation="any_control"),
               dict(aggregation="zmean"), dict(preprocessor="standard"), dict(preprocessor="impute_only")):
        s = DecoySelector(rankers=FAST, **kw).fit(X, y)
        assert s.support_.any(), kw
    lenient = DecoySelector(rankers=FAST, confirmation="any_control").fit(X, y).support_.sum()
    strict = DecoySelector(rankers=FAST, confirmation="max").fit(X, y).support_.sum()
    assert lenient >= strict


def test_default_unchanged_by_explicit_defaults(data):
    X, y = data
    a = DecoySelector(rankers=FAST).fit(X, y)
    b = DecoySelector(rankers=FAST, preprocessor="default", confirmation="beat_decoys", aggregation="borda",
                      stability_rule="frequency").fit(X, y)
    assert np.array_equal(a.support_, b.support_)
    assert np.allclose(a.report_["votes"], b.report_["votes"])


def test_custom_confirmation_aggregator_stability(data):
    X, y = data

    def top_third(scores, idx, alpha, controls):
        return {m: s[idx["real"]] >= np.quantile(s[idx["real"]], 2 / 3) for m, s in scores.items()}

    def weighted(scores, idx, confirmed):
        votes = np.sum(list(confirmed.values()), axis=0)
        from decoyfs.stages import consensus_borda
        return votes, consensus_borda(scores)

    def at_least_half(freq, pi):
        return freq >= 0.5

    register_confirmation("top_third", top_third)
    register_aggregator("w", weighted)
    register_stability("half", at_least_half)
    try:
        s = DecoySelector(rankers=FAST, confirmation="top_third", aggregation="w", stability_rule="half",
                          stability_B=3).fit(X, y)
        assert s.support_.any()
        # inline callables work without registering
        s2 = DecoySelector(rankers=FAST, confirmation=top_third, aggregation=weighted).fit(X, y)
        assert s2.support_.any()
    finally:
        unregister_confirmation("top_third")
        unregister_aggregator("w")
        unregister_stability("half")


def test_contract_violations_have_clear_messages(data):
    X, y = data
    register_confirmation("bad_conf", lambda scores, idx, alpha, controls: {"anova": np.ones(3, bool)})
    register_aggregator("bad_agg", lambda scores, idx, confirmed: (np.zeros(1), np.zeros(2)))
    try:
        with pytest.raises(ValueError, match="one entry per ranker"):
            DecoySelector(rankers=FAST, confirmation="bad_conf").fit(X, y)
        with pytest.raises(ValueError, match="votes of shape|consensus"):
            DecoySelector(rankers=FAST, aggregation="bad_agg").fit(X, y)
    finally:
        unregister_confirmation("bad_conf")
        unregister_aggregator("bad_agg")
    with pytest.raises(ValueError, match="Available"):
        DecoySelector(rankers=FAST, confirmation="nope").fit(X, y)
    with pytest.raises(ValueError):
        DecoySelector(rankers=FAST, aggregation="nope").fit(X, y)
    with pytest.raises(ValueError):
        DecoySelector(rankers=FAST, preprocessor="nope").fit(X, y)


def test_custom_preprocessor(data):
    X, y = data

    class MedianPrep:
        def fit(self, X):
            X = np.asarray(X, dtype=float)
            self.med_ = np.nan_to_num(np.nanmedian(X, 0))
            self.keep_ = np.where(np.nanstd(X, 0) > 0)[0]
            return self

        def transform(self, X):
            X = np.where(np.isnan(X), self.med_, X)
            return X[:, self.keep_].astype(np.float32)

    register_preprocessor("median", MedianPrep)
    try:
        s = DecoySelector(rankers=FAST, preprocessor="median").fit(X, y)
        assert s.support_[:5].sum() >= 4
        assert DecoySelector(rankers=FAST, preprocessor=MedianPrep()).fit(X, y).support_.any()
        df = compare_selectors(X, y, {"all": None}, cv=3, preprocessor="median")
        assert len(df) == 3
    finally:
        unregister_preprocessor("median")

    class BadPrep(MedianPrep):
        def transform(self, X):
            return super().transform(X)[:, :2]
    with pytest.raises(ValueError):
        DecoySelector(rankers=FAST, preprocessor=BadPrep).fit(X, y)


def test_custom_control(data):
    X, y = data

    def gauss(Z, rng, **opts):
        return rng.standard_normal((Z.shape[0], 10)).astype(np.float32)

    register_control("gauss", gauss)
    try:
        s = DecoySelector(rankers=FAST, controls=("random", "shadow", "gauss")).fit(X, y)
        assert s.support_[:5].sum() >= 3
        assert "frac_beat_gauss" in s.report_.columns
        assert "gauss" in s.null_pass_rate_
        # inline (name, fn)
        s2 = DecoySelector(rankers=FAST, controls=("random", ("g2", gauss))).fit(X, y)
        assert s2.support_.any()
    finally:
        unregister_control("gauss")
        if "g2" in decoyfs.list_controls():
            unregister_control("g2")

    register_control("wrong", lambda Z, rng, **o: np.full((Z.shape[0], 2), np.nan))
    try:
        with pytest.raises(ValueError):
            DecoySelector(rankers=FAST, controls=("random", "wrong")).fit(X, y)
    finally:
        unregister_control("wrong")


def test_inline_ranker(data):
    X, y = data

    def corr(Xm, ym):
        return np.abs(np.corrcoef(Xm.T, ym)[-1, :-1])

    s = DecoySelector(rankers=("anova", corr)).fit(X, y)
    assert s.support_[:5].sum() >= 4
    if "corr" in decoyfs.list_rankers():
        decoyfs.unregister_ranker("corr")


def test_external_selector_function_and_sklearn(data):
    X, y = data
    e = ExternalSelector(lambda Z, y: np.argsort(-np.abs(np.corrcoef(Z.T, y)[-1, :-1]))[:5]).fit(X, y)
    assert e.support_.sum() == 5 and e.support_[:5].sum() >= 4
    k = ExternalSelector(SelectKBest(f_classif, k=6)).fit(X, y)
    assert k.support_.sum() == 6 and clone(k).get_params()["preprocessor"] == "default"
    m = ExternalSelector(lambda Z, y: np.ones(Z.shape[1], bool)).fit(X, y)
    assert m.support_.all()
    assert e.transform(X).shape[1] == 5
    with pytest.raises(ValueError):
        ExternalSelector(lambda Z, y: np.array([], int)).fit(X, y)
    with pytest.raises(ValueError):
        ExternalSelector(lambda Z, y: np.array([10 ** 6])).fit(X, y)


def test_comparators_registry_and_compare(data):
    X, y = data
    register_comparator("top5_anova", lambda Z, y: np.argsort(-f_classif(Z, y)[0])[:5])
    try:
        assert "top5_anova" in decoyfs.list_comparators()
        assert isinstance(make_selector("top5_anova"), ExternalSelector)
        assert isinstance(make_selector("fixed_k", k=3), FixedKSelector)
        df = compare_selectors(
            X, y,
            {"all": "all", "decoy": DecoySelector(rankers=FAST), "mine": "top5_anova",
             "skl": SelectKBest(f_classif, k=5), "fn": lambda Z, y: [0, 1, 2]},
            model="logreg", cv=3)
        assert set(df["selector"]) == {"all", "decoy", "mine", "skl", "fn"}
        assert df[df.selector == "fn"]["n_selected"].eq(3).all()
        assert df.groupby("selector")["auroc"].mean().min() > 0.7
    finally:
        unregister_comparator("top5_anova")
    with pytest.raises(ValueError, match="Available"):
        make_selector("nope")


def test_custom_model_and_metric(data):
    X, y = data
    register_model("lr_sk", LogisticRegression(max_iter=300))

    class Prior:
        def __init__(self, seed):
            pass

        def fit(self, X, y):
            self.p_ = np.bincount(y) / len(y)
            return self

        def predict_proba(self, X):
            return np.tile(self.p_, (len(X), 1))

    def accuracy(y_true, proba):
        return float((proba.argmax(1) == y_true).mean())

    register_metric("acc", accuracy)
    try:
        df = compare_selectors(X, y, {"decoy": DecoySelector(rankers=FAST)}, model="lr_sk", cv=3, metrics=["acc", "auroc"])
        assert {"acc", "auroc"} <= set(df.columns) and "prauc" not in df.columns
        d2 = compare_selectors(X, y, {"decoy": DecoySelector(rankers=FAST)}, model=Prior, cv=3,
                               metrics={"acc2": accuracy})
        assert "acc2" in d2.columns
        d3 = compare_selectors(X, y, {"all": None}, model=LogisticRegression(max_iter=300), cv=3)
        assert d3["auroc"].mean() > 0.7
    finally:
        unregister_model("lr_sk")
        unregister_metric("acc")


def test_modular_selector_clone_and_pickle(data):
    X, y = data
    s = DecoySelector(rankers=FAST, confirmation="quantile", aggregation="zmean", preprocessor="standard")
    assert clone(s).get_params() == s.get_params()
    f = s.fit(X, y)
    g = pickle.loads(pickle.dumps(f))
    assert np.array_equal(f.support_, g.support_) and np.array_equal(f.transform(X), g.transform(X))


def test_data_fixture_independent():
    X, y = make_data(n=200, seed=3)
    assert DecoySelector(rankers=("anova", "rf")).fit(X, y).support_.any()
