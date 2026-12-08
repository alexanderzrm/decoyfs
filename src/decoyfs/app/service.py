"""Interface-independent layer used by the graphical app (and reusable from scripts or R through reticulate).

It takes a table (CSV / TSV / Excel / Parquet), checks and encodes it, runs :class:`decoyfs.DecoySelector`, compares it with
other selectors using cross-validation (the selection is always repeated inside each training fold) and writes a report.
Nothing here imports Streamlit.
"""
from __future__ import annotations

import html
import io
import json
import os
import platform
import time
import warnings
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .. import __version__
from ..compare import compare_selectors
from ..decoy import DecoySelector
from ..selectors import make_selector

PRESETS = {
    "strict": dict(policy="all", description="a feature is kept only if every ranker confirms it (fewer false positives)"),
    "balanced": dict(policy="majority", description="a feature is kept if at least half of the rankers confirm it (reference setting)"),
    "exploratory": dict(policy="any", description="a feature is kept if any ranker confirms it (fewer false negatives)"),
}
COMPARATORS = {
    "none": ("All features (no selection)", None),
    "fixed_k": ("Top 25 % of features by consensus rank", dict(k=0.25)),
    "cv_k": ("Number of features chosen by cross-validation", {}),
    "boruta": ("Boruta-style selection", {}),
    "nabfs": ("NABFS (noise-augmented bootstrap selection)", {}),
}
MODELS = {"logreg": "Logistic regression", "knn": "k-nearest neighbours", "xgb": "Gradient boosting (XGBoost)",
          "mlp": "Neural network (MLP)"}
RANKER_LABELS = {"anova": "ANOVA F-test", "chi2q": "Chi-square (binned)", "l1lr": "L1 logistic regression",
                 "mi": "Mutual information", "relieff": "ReliefF", "rf": "Random forest importance",
                 "xgb_gain": "XGBoost gain"}
CONTROL_LABELS = {"random": "Random probes (pure noise columns)", "shadow": "Shadow copies (permuted real columns)",
                  "block": "Block-Shadow (permutes clusters of correlated features)"}
MAX_LEVELS = 12


@dataclass
class AnalysisConfig:
    preset: str = "balanced"
    rankers: tuple = ("anova", "chi2q", "l1lr", "mi", "relieff", "rf", "xgb_gain")
    controls: tuple = ("random", "shadow")
    alpha: float = 0.05
    stability: bool = False
    stability_B: int = 20
    comparators: tuple = ("none", "fixed_k", "cv_k")
    models: tuple = ("logreg",)
    cv: int = 5
    n_repeats: int = 1
    random_state: int = 0
    high_cardinality: str = "drop"   # "drop" or "ordinal"
    exclude: tuple = ()
    evaluate: bool = True
    tags: dict = field(default_factory=dict)


@dataclass
class AnalysisResult:
    config: AnalysisConfig
    profile: dict
    encoding: pd.DataFrame
    selected_encoded: list
    selected_variables: list
    report: pd.DataFrame
    variables: pd.DataFrame
    null_pass_rate: dict
    fdp_estimate: dict
    fallback: bool
    comparison: pd.DataFrame | None
    summary: pd.DataFrame | None
    notes: list
    seconds: float
    reduced: pd.DataFrame
    versions: dict
    target: str = ""
    encoded: pd.DataFrame | None = None            # numeric design matrix (rows with a known target)
    subsets: dict = field(default_factory=dict)    # strategy label -> encoded columns it keeps (fit on all data)
    predictions: pd.DataFrame | None = None        # out-of-fold class probabilities (model, selector, repeat, fold, y_true, p_*)
    classes: list = field(default_factory=list)
    thresholds: pd.DataFrame | None = None         # per-ranker Random / Shadow thresholds


# ------------------------------------------------------------------------------------------------ input
def read_table(source, name=None, sheet=0):
    """Read CSV / TSV / TXT / Excel / Parquet from a path or an uploaded file object."""
    name = name or (source if isinstance(source, str) else getattr(source, "name", ""))
    ext = os.path.splitext(str(name).lower())[1]
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(source, sheet_name=sheet)
    if ext == ".parquet":
        return pd.read_parquet(source)
    if hasattr(source, "read"):
        raw = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
        text = raw.decode("utf-8-sig", errors="replace") if isinstance(raw, bytes) else raw
        return pd.read_csv(io.StringIO(text), sep=None, engine="python")
    return pd.read_csv(source, sep=None, engine="python", encoding="utf-8-sig")


def _binary_auroc(x, y):
    from sklearn.metrics import roc_auc_score
    ok = ~np.isnan(x)
    if ok.sum() < 20 or len(np.unique(y[ok])) < 2 or np.nanstd(x[ok]) == 0:
        return 0.5
    a = roc_auc_score(y[ok], x[ok])
    return max(a, 1 - a)


def encode_features(df, target, exclude=(), high_cardinality="drop"):
    """Numeric design matrix from a mixed table.

    Booleans and two-level categoricals become 0/1, categoricals with 3..12 levels are one-hot encoded and columns with
    more levels are dropped (or ordinal-coded with ``high_cardinality="ordinal"``). Dates are dropped.
    Returns ``(X, encoding, notes)``: ``encoding`` maps every encoded column to its source variable.
    """
    cols, rows, notes = {}, [], []
    for c in df.columns:
        if c == target or c in exclude:
            continue
        s = df[c]
        if pd.api.types.is_bool_dtype(s):
            cols[str(c)] = s.astype(float)
            rows.append((str(c), str(c), "boolean"))
        elif pd.api.types.is_numeric_dtype(s):
            cols[str(c)] = s.astype(float)
            rows.append((str(c), str(c), "numeric"))
        elif pd.api.types.is_datetime64_any_dtype(s):
            notes.append(f"'{c}' is a date and was excluded (convert it to numbers if it matters).")
        else:
            st = s.astype(str).where(s.notna())
            lv = sorted(st.dropna().unique())
            if len(lv) <= 1:
                notes.append(f"'{c}' has a single level and was excluded.")
            elif len(lv) == 2:
                cols[str(c)] = st.map({lv[0]: 0.0, lv[1]: 1.0})
                rows.append((str(c), str(c), f"binary ({lv[0]}=0, {lv[1]}=1)"))
            elif len(lv) <= MAX_LEVELS:
                for v in lv:
                    name = f"{c}={v}"
                    cols[name] = (st == v).astype(float).where(st.notna())
                    rows.append((name, str(c), "one-hot"))
            elif high_cardinality == "ordinal":
                cols[str(c)] = st.astype("category").cat.codes.astype(float).where(st.notna())
                rows.append((str(c), str(c), "ordinal codes"))
                notes.append(f"'{c}' has {len(lv)} levels and was coded as ordinal numbers: the order is arbitrary.")
            else:
                notes.append(f"'{c}' has {len(lv)} categories (more than {MAX_LEVELS}) and was excluded.")
    if not cols:
        raise ValueError("No usable feature columns after encoding.")
    X = pd.DataFrame(cols).replace([np.inf, -np.inf], np.nan)
    enc = pd.DataFrame(rows, columns=["encoded", "variable", "encoding"])
    return X, enc, notes


def profile_table(df, target, exclude=()):
    """Descriptive checks and warnings shown before running anything."""
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")
    y = df[target]
    mask = y.notna()
    counts = y[mask].astype(str).value_counts()
    feats = [c for c in df.columns if c != target and c not in exclude]
    n, p = int(mask.sum()), len(feats)
    warns = []
    if y.isna().any():
        warns.append(f"{int((~mask).sum())} rows with a missing target will be removed.")
    if len(counts) < 2:
        warns.append("The target has a single class: nothing to classify.")
    elif len(counts) > max(50, n // 5):
        warns.append("The target has too many distinct values; it looks continuous. Only classification is supported.")
    if len(counts) >= 2 and counts.min() < 5:
        warns.append(f"Class '{counts.idxmin()}' has {int(counts.min())} samples (minimum 5). Merge or drop it.")
    elif len(counts) >= 2 and counts.min() < 20:
        warns.append(f"Smallest class has {int(counts.min())} samples: cross-validated results will be very uncertain.")
    if n < 100:
        warns.append(f"Only {n} samples: selection is unstable below about 100-300 samples. Treat results as exploratory.")
    if p > n:
        warns.append(f"More variables ({p}) than samples ({n}): expect unstable selection and optimistic apparent accuracy.")
    miss = df[feats].isna().mean()
    heavy = miss[miss > 0.5]
    if len(heavy):
        warns.append(f"{len(heavy)} variables have more than 50 % missing values (e.g. {', '.join(map(str, heavy.index[:3]))}).")
    for c in feats:
        s = df[c]
        if (pd.api.types.is_numeric_dtype(s) and s.notna().all() and s.is_unique and n > 20 and (s % 1 == 0).all()
                and (s.is_monotonic_increasing or s.is_monotonic_decreasing)):
            warns.append(f"'{c}' looks like a row identifier; exclude it.")
    if len(counts) == 2 and n >= 20:
        yb = (y[mask].astype(str) == counts.index[-1]).to_numpy(float)
        sus = [str(c) for c in feats if pd.api.types.is_numeric_dtype(df[c])
               and _binary_auroc(df.loc[mask, c].to_numpy(float), yb) > 0.98]
        if sus:
            warns.append("Possible information leak: " + ", ".join(sus[:5]) + " separate the classes almost perfectly. "
                         "Check that they are not a result, a diagnosis or a post-outcome measurement.")
    return dict(n=n, p=p, classes={str(k): int(v) for k, v in counts.items()},
                missing_share=float(df[feats].isna().to_numpy().mean()), warnings=warns)


# ------------------------------------------------------------------------------------------------ run
def _selector_from_config(cfg):
    return DecoySelector(rankers=list(cfg.rankers), controls=tuple(cfg.controls), policy=PRESETS[cfg.preset]["policy"],
                         alpha=cfg.alpha, stability_B=cfg.stability_B if cfg.stability else 0, random_state=cfg.random_state)


def run_analysis(df, target, config=None, progress=None):
    """Select features and compare with other selectors. ``progress(message, fraction)`` is optional."""
    cfg = config or AnalysisConfig()
    say = progress or (lambda m, f: None)
    t0 = time.perf_counter()
    if cfg.preset not in PRESETS:
        raise ValueError(f"preset must be one of {list(PRESETS)}")
    prof = profile_table(df, target, cfg.exclude)
    d = df[df[target].notna()].reset_index(drop=True)
    say("Encoding variables", 0.02)
    X, enc, notes = encode_features(d, target, cfg.exclude, cfg.high_cardinality)
    y = d[target].astype(str).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        say("Selecting features on the full data", 0.05)
        sel = _selector_from_config(cfg).fit(X, y)
    names = np.asarray(X.columns, dtype=object)
    selected = [str(n) for n in names[sel.support_]]
    var_of = dict(zip(enc.encoded, enc.variable))
    rep = sel.report_.copy()
    rep["feature"] = [str(n) for n in names]
    rep.insert(1, "variable", rep["feature"].map(var_of))
    variables = (rep.groupby("variable", sort=False).agg(n_columns=("feature", "size"), selected=("selected", "any"),
                                                         best_votes=("votes", "max")).reset_index()
                 .sort_values(["selected", "best_votes"], ascending=False))
    if sel.fallback_:
        notes.append("No feature passed the decoy test; the 3 highest-ranked features are shown as a fallback. "
                     "The data may contain no detectable signal.")
    comp = summ = preds = None
    subsets = {}
    if cfg.evaluate:
        sels = {"DecoyFS": _selector_from_config(cfg)}
        for key in cfg.comparators:
            label, kw = COMPARATORS[key]
            sels[label] = None if key == "none" else make_selector(key, **kw)
        models = tuple(cfg.models) or ("logreg",)
        comps, pred_parts = [], []
        for i, m in enumerate(models):
            say(f"Cross-validated comparison with {MODELS.get(m, m)} ({i + 1}/{len(models)}; {cfg.cv} folds x {cfg.n_repeats}; "
                "selection repeated inside every fold)", 0.15 + 0.7 * i / len(models))
            c_m, p_m = _cv_with_predictions(X, y, sels, m, cfg)
            c_m.insert(0, "model", m)
            p_m.insert(0, "model", m)
            comps.append(c_m)
            pred_parts.append(p_m)
        comp = pd.concat(comps, ignore_index=True)
        preds = pd.concat(pred_parts, ignore_index=True)
        summ = (comp.groupby(["model", "selector"], sort=False)
                .agg(features=("n_selected", "mean"), auroc=("auroc", "mean"), auroc_sd=("auroc", "std"),
                     prauc=("prauc", "mean"), balanced_accuracy=("bacc", "mean"), balanced_accuracy_sd=("bacc", "std"),
                     f1_macro=("f1m", "mean"), f1_macro_sd=("f1m", "std"), logloss=("logloss", "mean"),
                     seconds=("select_time_s", "mean")).round(4).reset_index())
        say("Recording the subset every strategy keeps when fitted on all the data", 0.88)
        subsets = _final_subsets(X, y, sels, selected, notes)
    else:
        subsets = {"DecoyFS": selected, "All features": [str(c) for c in X.columns]}
    say("Done", 1.0)
    versions = dict(decoyfs=__version__, python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__)
    reduced = pd.concat([d[[target]], X[selected]], axis=1)
    return AnalysisResult(cfg, prof, enc, selected, sorted({var_of[s] for s in selected}), rep, variables,
                          dict(sel.null_pass_rate_), dict(sel.fdp_estimate_), bool(sel.fallback_), comp, summ, notes,
                          time.perf_counter() - t0, reduced, versions, target=target, encoded=X, subsets=subsets,
                          predictions=preds, classes=[str(c) for c in np.unique(y)],
                          thresholds=getattr(sel, "decoy_thresholds_", None))


def _cv_with_predictions(X, y, sels, model, cfg):
    """compare_selectors plus the out-of-fold class probabilities (captured through an extra metric callback)."""
    store = []

    def _capture(y_true, proba):
        store.append((np.asarray(y_true).copy(), np.asarray(proba, dtype=np.float32).copy()))
        return 0.0

    metrics = ["auroc", "prauc", "bacc", "f1m", "logloss", _capture]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        comp = compare_selectors(X, y, sels, model=model, cv=cfg.cv, n_repeats=cfg.n_repeats,
                                 random_state=cfg.random_state, metrics=metrics).drop(columns="_capture")
    if len(store) != len(comp):  # pragma: no cover - defensive; rows and callbacks are 1:1
        raise RuntimeError("Prediction capture is out of sync with the comparison rows.")
    k = store[0][1].shape[1]
    blocks = []
    for (yt, pr), (_, row) in zip(store, comp.iterrows()):
        b = pd.DataFrame(pr, columns=[f"p_{j}" for j in range(k)])
        b.insert(0, "y_true", yt)
        b.insert(0, "fold", int(row["fold"]))
        b.insert(0, "repeat", int(row["repeat"]))
        b.insert(0, "selector", row["selector"])
        blocks.append(b)
    return comp, pd.concat(blocks, ignore_index=True)


def _final_subsets(X, y, sels, decoy_selected, notes):
    """Columns each strategy keeps when fitted once on all the data (DecoyFS reuses the main fit)."""
    from sklearn.base import clone
    out = {}
    Xa = X.to_numpy(dtype=float)
    codes = np.unique(y, return_inverse=True)[1]
    for label, sel in sels.items():
        if label == "DecoyFS":
            out[label] = list(decoy_selected)
        elif sel is None:
            out[label] = [str(c) for c in X.columns]
        else:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    s = clone(sel).fit(Xa, codes)
                out[label] = [str(c) for c in np.asarray(X.columns, dtype=object)[np.asarray(s.support_, bool)]]
            except Exception as e:  # noqa: BLE001
                notes.append(f"'{label}' could not be fitted on all the data ({e}); its subset is not available for download.")
    return out


def vote_subset(res, min_votes):
    """Encoded columns confirmed by at least ``min_votes`` rankers (ignores the stability filter)."""
    rep = res.report
    return [str(f) for f in rep.loc[rep["votes"] >= min_votes, "feature"]]


# ------------------------------------------------------------------------------------------------ datasets
def make_dataset(df, res, columns, mode="original", keep=()):
    """Table with the outcome and the chosen features, one row per sample with a known outcome.

    ``mode="original"``: the original (un-encoded) columns of every variable that contributes a chosen encoded column, in
    their original order; ``mode="encoded"``: the numeric matrix used by the analysis. ``keep``: extra original columns
    (identifiers, dates...) placed first.
    """
    d = df[df[res.target].notna()].reset_index(drop=True)
    keep = [c for c in keep if c in d.columns and c != res.target]
    if mode == "encoded":
        cols = [c for c in columns if c in res.encoded.columns]
        return pd.concat([d[keep], d[[res.target]], res.encoded[cols]], axis=1)
    var_of = dict(zip(res.encoding.encoded, res.encoding.variable))
    vs = {var_of[c] for c in columns if c in var_of}
    return d[[c for c in d.columns if c in keep or c == res.target or str(c) in vs]]


def table_to_columns(df):
    """Plain {column: list} view of a DataFrame (NaN -> None) so that other languages can rebuild it without surprises."""
    out = {}
    for c in df.columns:
        col = df[c].astype(object).where(df[c].notna(), None)
        out[str(c)] = [v.item() if hasattr(v, "item") else v for v in col.tolist()]
    return out


# ------------------------------------------------------------------------------------------------ report
def methods_text(res):
    """Methods paragraph generated from the configuration (to paste into a manuscript)."""
    c = res.config
    s = (f"Feature selection used DecoyFS v{res.versions['decoyfs']}. Variables were median-imputed, power-transformed and scaled; "
         f"decoy columns ({', '.join(c.controls)}) were appended and each of {len(c.rankers)} rankers ({', '.join(c.rankers)}) scored real "
         f"and decoy columns. A ranker confirmed a feature when its score exceeded the best Random probe and the {1 - c.alpha:.0%} quantile "
         f"of the Shadow scores; the '{PRESETS[c.preset]['policy']}' policy ({PRESETS[c.preset]['description']}) produced the final subset")
    s += (f", followed by a stability filter ({c.stability_B} subsamples)" if c.stability else "") + ". "
    if res.summary is not None:
        s += (f"Selection was repeated inside the training folds of a {c.cv}-fold stratified cross-validation"
              f"{f' repeated {c.n_repeats} times' if c.n_repeats > 1 else ''} and the held-out folds were scored with "
              f"{', '.join(MODELS.get(m, m) for m in c.models)}. ")
    s += (f"The final subset, selected on all {res.profile['n']} samples, contains {len(res.selected_encoded)} of "
          f"{len(res.report)} encoded columns. The proportion of decoys inside the selected set is an empirical "
          "estimate without a formal false-discovery guarantee. Selection and accuracy estimated on the same data are optimistic; "
          "only the cross-validated figures are out-of-sample.")
    return s


def _html_table(df):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return df.to_html(index=False, border=0, classes="t", float_format=lambda v: f"{v:.3f}", na_rep="", escape=True)


def write_report(res, outdir):
    """Write CSV tables, the reduced dataset, config.json, methods.txt and a self-contained HTML report. Returns the HTML path."""
    os.makedirs(outdir, exist_ok=True)
    res.report.to_csv(os.path.join(outdir, "feature_report.csv"), index=False)
    res.variables.to_csv(os.path.join(outdir, "variables.csv"), index=False)
    res.reduced.to_csv(os.path.join(outdir, "reduced_dataset.csv"), index=False)
    res.encoding.to_csv(os.path.join(outdir, "encoding.csv"), index=False)
    if res.comparison is not None:
        res.comparison.to_csv(os.path.join(outdir, "cv_folds.csv"), index=False)
        res.summary.to_csv(os.path.join(outdir, "cv_summary.csv"), index=False)
        if res.predictions is not None:
            res.predictions.to_csv(os.path.join(outdir, "cv_predictions.csv"), index=False)
    with open(os.path.join(outdir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(config=asdict(res.config), versions=res.versions, profile=res.profile), fh, indent=2, default=str)
    with open(os.path.join(outdir, "methods.txt"), "w", encoding="utf-8") as fh:
        fh.write(methods_text(res))
    top = res.report.sort_values("votes", ascending=False).head(30)[["variable", "feature", "votes", "selected"]]
    e = html.escape
    parts = [
        "<html><head><meta charset='utf-8'><title>DecoyFS report</title><style>body{font-family:Segoe UI,Arial;max-width:960px;margin:2em auto}"
        ".t{border-collapse:collapse}.t td,.t th{padding:3px 10px;border-bottom:1px solid #ddd;text-align:right}.t th{background:#f3f3f3}"
        ".w{background:#fff4ce;padding:6px 10px;margin:4px 0}</style></head><body>",
        "<h1>DecoyFS feature-selection report</h1>",
        f"<p>{res.profile['n']} samples, {res.profile['p']} variables, classes {e(str(res.profile['classes']))}. "
        f"Run time {res.seconds:.0f} s.</p>",
        f"<h2>Selected variables ({len(res.selected_variables)})</h2><p>{e(', '.join(map(str, res.selected_variables)) or 'none')}</p>",
    ]
    parts += [f"<div class='w'>{e(w)}</div>" for w in res.profile["warnings"] + res.notes]
    if res.summary is not None:
        parts += ["<h2>Cross-validated comparison (selection inside every fold)</h2>", _html_table(res.summary)]
    parts += ["<h2>Top features by votes</h2>", _html_table(top),
              f"<p>Share of decoys that would be selected: {e(str(res.null_pass_rate))}. Estimated false-discovery proportion: "
              f"{e(str(res.fdp_estimate))} (empirical, no formal guarantee).</p>",
              "<h2>Methods text</h2><p>" + e(methods_text(res)) + "</p>",
              "<h2>Reading the results</h2><ul><li>Only the cross-validated figures estimate performance on new patients; "
              "the final subset is chosen on all the data.</li><li>A small sample or a minority class under 20 makes both the "
              "selection and the accuracy uncertain.</li><li>Selected variables are statistical associations, not causes.</li></ul>",
              "</body></html>"]
    path = os.path.join(outdir, "report.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))
    return path
