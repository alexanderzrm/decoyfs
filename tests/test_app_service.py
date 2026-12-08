import numpy as np
import pandas as pd

from decoyfs.app import AnalysisConfig, encode_features, profile_table, read_table, run_analysis, write_report


def _table(n=240, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    df = pd.DataFrame({
        "id": np.arange(n),
        "signal": y * 1.5 + rng.normal(size=n),
        "noise1": rng.normal(size=n), "noise2": rng.normal(size=n), "noise3": rng.normal(size=n),
        "sex": rng.choice(["F", "M"], n),
        "site": rng.choice(["A", "B", "C"], n),
        "free_text": [f"patient-{i}" for i in range(n)],
        "diagnosis": np.where(y == 1, "case", "control"),
    })
    df.loc[rng.choice(n, 10, replace=False), "noise1"] = np.nan
    return df


def test_encoding_and_profile():
    df = _table()
    X, enc, notes = encode_features(df, "diagnosis", exclude=("id",))
    assert {"site=A", "site=B", "site=C", "sex", "signal"} <= set(X.columns)
    assert "free_text" not in X.columns and any("free_text" in n for n in notes)
    assert enc.set_index("encoded").loc["site=B", "variable"] == "site"
    prof = profile_table(df, "diagnosis")
    assert any("row identifier" in w and "'id'" in w for w in prof["warnings"])
    assert prof["classes"] == {k: int(v) for k, v in df.diagnosis.value_counts().items()}


def test_leak_warning():
    df = _table()
    df["result"] = (df.diagnosis == "case").astype(float)
    assert any("information leak" in w and "result" in w for w in profile_table(df, "diagnosis")["warnings"])


def test_run_and_report(tmp_path):
    df = _table()
    cfg = AnalysisConfig(exclude=("id", "free_text"), comparators=("none",), cv=3)
    res = run_analysis(df, "diagnosis", cfg)
    assert "signal" in res.selected_variables
    assert set(res.summary.selector) == {"DecoyFS", "All features (no selection)"}
    assert list(res.reduced.columns)[0] == "diagnosis"
    path = write_report(res, str(tmp_path))
    assert (tmp_path / "reduced_dataset.csv").exists() and (tmp_path / "methods.txt").exists()
    assert "Selected variables" in open(path, encoding="utf-8").read()
    csv = tmp_path / "t.csv"
    df.to_csv(csv, index=False, sep=";")
    assert read_table(str(csv)).shape == df.shape


def _multi():
    df = _table()
    cfg = AnalysisConfig(exclude=("id", "free_text"), rankers=("anova", "mi", "rf"), comparators=("none", "fixed_k"),
                         models=("logreg", "knn"), cv=3)
    return df, run_analysis(df, "diagnosis", cfg)


def test_multi_model_results_datasets_and_exports():
    import zipfile

    from decoyfs.app import export as E
    from decoyfs.app import plots as P
    from decoyfs.app import service as S

    df, res = _multi()
    assert set(res.summary.model) == {"logreg", "knn"} and set(res.comparison.model) == {"logreg", "knn"}
    pr = res.predictions
    assert set(pr.model) == {"logreg", "knn"} and {"y_true", "p_0", "p_1"} <= set(pr.columns)
    assert np.allclose(pr[["p_0", "p_1"]].sum(axis=1), 1) and set(pr.y_true) <= {0, 1} and len(res.classes) == 2
    assert set(E.tables(res)["cv_predictions"]["true_class"]) <= set(res.classes)
    assert set(res.subsets) >= {"DecoyFS", "All features (no selection)"}

    ds = S.make_dataset(df, res, res.selected_encoded, "original", keep=("id",))
    assert list(ds.columns)[0] == "id" and "diagnosis" in ds.columns and "free_text" not in ds.columns and "signal" in ds.columns
    enc = S.make_dataset(df, res, res.selected_encoded, "encoded")
    assert list(enc.columns) == ["diagnosis"] + list(res.selected_encoded)
    assert set(S.vote_subset(res, 3)) <= set(S.vote_subset(res, 1))

    figs = P.build_figures(res, "light")
    assert {"votes", "roc_knn", "calibration_logreg", "model_x_strategy_auroc"} <= set(figs)
    assert P.metric_comparison(res.comparison, "auroc", "dark") is not None

    data, probs = E.build_bundle(res, df, "DecoyFS", res.selected_encoded, "original", (), ["cv_summary"], {}, (), True)
    names = zipfile.ZipFile(__import__("io").BytesIO(data)).namelist()
    assert {"final_dataset.csv", "tables/cv_summary.csv", "results.xlsx", "config.json", "methods.txt"} <= set(names)
