"""Extended baselines for the DecoyFS benchmark (Paper B, phase 2).

Every baseline has the same signature ``fn(Z, y, seed, cfg) -> np.ndarray`` of selected column indices, where ``Z``
is the fold's ALREADY preprocessed training matrix (no test data). Third-party packages are optional: a missing
package makes the baseline fail with a clear message and the runner logs it without aborting.

Size rule (pre-registered in ``paper_b/protocol_freeze.md``): methods that only *rank* features choose k with the same
inner 3-fold CV and one-standard-error rule used by the ``CVK_1SE`` policy (``policies.cv_k``). Methods that select on
their own (Lasso, FCBF, CFS, Boruta, ...) keep their native stopping rule.

Documented caps (to keep the cost bounded; they apply identically to every dataset):
rows <= ``ROW_CAP`` for the expensive learners, candidates <= ``CAND_CAP`` for pairwise-redundancy methods.
"""
from __future__ import annotations

import time
import warnings

import numpy as np

from ..device import device, xgb_device
from ..metrics import balanced_weights
from ..policies import cv_k

CAND_CAP = 500
ROW_CAP = 5000
KO_PMAX = 2000


def _compat():
    """BorutaPy / BorutaShap still use aliases removed in numpy 2 and scipy 1.12."""
    for a, b in (("int", int), ("float", float), ("bool", bool)):
        if not hasattr(np, a):
            setattr(np, a, b)
    if not hasattr(np, "NaN"):
        np.NaN = np.nan
    import collections
    import collections.abc
    for a in collections.abc.__all__:
        if not hasattr(collections, a):
            setattr(collections, a, getattr(collections.abc, a))
    import scipy.stats as ss
    if not hasattr(ss, "binom_test"):
        ss.binom_test = lambda x, n, p=0.5, alternative="two-sided": ss.binomtest(
            int(x), int(n), p, alternative=alternative).pvalue


def _rows(n, y, seed, cap=ROW_CAP):
    if n <= cap:
        return np.arange(n)
    from sklearn.model_selection import train_test_split
    idx, _ = train_test_split(np.arange(n), train_size=cap, stratify=y, random_state=seed)
    return np.sort(idx)


def _std(Z):
    Z = Z.astype("float32")
    return (Z - Z.mean(0)) / (Z.std(0) + 1e-8)


def _by_order(Z, y, order, seed):
    return np.sort(cv_k(Z, y, np.asarray(order, int), seed))


# ---------------------------------------------------------------- discretization and symmetrical uncertainty
def _disc(Z, bins=10, chunk=2000):
    from scipy.stats import rankdata
    out = np.empty(Z.shape, dtype=np.int16)
    for s in range(0, Z.shape[1], chunk):
        r = rankdata(Z[:, s:s + chunk], axis=0, method="min")
        out[:, s:s + chunk] = np.minimum(((r - 1) * bins / Z.shape[0]).astype(np.int16), bins - 1)
    return out


def _H(a):
    c = np.bincount(a)
    c = c[c > 0] / len(a)
    return float(-(c * np.log2(c)).sum())


def _su(a, b, Ha, Hb):
    if Ha + Hb == 0:
        return 0.0
    joint = a.astype(np.int64) * (int(b.max()) + 1) + b
    return float(2.0 * (Ha + Hb - _H(joint)) / (Ha + Hb))


def _relevance(D, y):
    Hy = _H(y)
    Hx = np.array([_H(D[:, j]) for j in range(D.shape[1])])
    su = np.array([_su(D[:, j], y, Hx[j], Hy) for j in range(D.shape[1])])
    return su, Hx


# ---------------------------------------------------------------- filters
def mrmr(Z, y, seed, cfg):
    """mRMR (F-test relevance / mean absolute correlation redundancy, 'FCQ' form), k by CV-1SE."""
    from sklearn.feature_selection import f_classif
    p = Z.shape[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = np.nan_to_num(f_classif(Z, y)[0])
    Zs = _std(Z)
    kmax = min(p, 300)
    chosen = [int(np.argmax(F))]
    red = np.zeros(p)
    avail = np.ones(p, bool)
    avail[chosen[0]] = False
    n = len(y)
    while len(chosen) < kmax:
        red += np.abs(Zs.T @ Zs[:, chosen[-1]]) / n
        score = np.where(avail, F / (red / len(chosen) + 1e-6), -np.inf)
        j = int(np.argmax(score))
        chosen.append(j)
        avail[j] = False
    return _by_order(Z, y, chosen, seed)


def multisurf(Z, y, seed, cfg):
    """MultiSURF (skrebate) on a stratified row subsample; k by CV-1SE."""
    _compat()
    from skrebate import MultiSURF
    rows = _rows(len(y), y, seed, 1500)
    p = Z.shape[1]
    cols = np.arange(p)
    if p > 3000:                                           # MultiSURF is O(n^2 p): pre-reduce with the F statistic
        from sklearn.feature_selection import f_classif
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cols = np.argsort(-np.nan_to_num(f_classif(Z[rows], y[rows])[0]))[:3000]
    m = MultiSURF(n_features_to_select=min(10, len(cols)), n_jobs=-1).fit(Z[np.ix_(rows, cols)].astype("float64"), y[rows])
    order = cols[np.argsort(-m.feature_importances_, kind="stable")]
    return _by_order(Z, y, order, seed)


def anova_cvk(Z, y, seed, cfg):
    from sklearn.feature_selection import f_classif
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = np.nan_to_num(f_classif(Z, y)[0])
    return _by_order(Z, y, np.argsort(-F, kind="stable"), seed)


def mi_cvk(Z, y, seed, cfg):
    from sklearn.feature_selection import mutual_info_classif
    rows = _rows(len(y), y, seed, 5000)
    mi = mutual_info_classif(Z[rows], y[rows], random_state=seed, n_jobs=-1)
    return _by_order(Z, y, np.argsort(-mi, kind="stable"), seed)


def fcbf(Z, y, seed, cfg):
    """FCBF (Yu & Liu 2003): SU > 0, at most n/log(n) relevant features, redundancy removal; <= CAND_CAP candidates."""
    D = _disc(Z)
    su, Hx = _relevance(D, y)
    cap = int(min(CAND_CAP, max(1, len(y) / np.log(len(y)))))
    cand = [j for j in np.argsort(-su, kind="stable")[:cap] if su[j] > 0]
    kept = []
    alive = list(cand)
    while alive:
        f = alive.pop(0)
        kept.append(f)
        alive = [g for g in alive if _su(D[:, f], D[:, g], Hx[f], Hx[g]) < su[g]]
    return np.sort(np.array(kept, int))


def cfs(Z, y, seed, cfg):
    """CFS (Hall 1999): forward selection maximizing the SU-based merit, stop after 5 non-improving steps."""
    D = _disc(Z)
    su, Hx = _relevance(D, y)
    cand = list(np.argsort(-su, kind="stable")[:CAND_CAP])
    cache = {}

    def ff(a, b):
        key = (min(a, b), max(a, b))
        if key not in cache:
            cache[key] = _su(D[:, a], D[:, b], Hx[a], Hx[b])
        return cache[key]

    sel, best, best_sel, stall = [], -1.0, [], 0
    rcf, rff = 0.0, 0.0
    while cand and stall < 5:
        scores = []
        for g in cand:
            k = len(sel) + 1
            num = rcf + su[g]
            pairs = rff + sum(ff(g, s) for s in sel)
            den = np.sqrt(k + k * (k - 1) * (pairs / (k * (k - 1) / 2) if k > 1 else 0))
            scores.append(num / den)
        i = int(np.argmax(scores))
        g = cand.pop(i)
        rff += sum(ff(g, s) for s in sel)
        rcf += su[g]
        sel.append(g)
        if scores[i] > best + 1e-9:
            best, best_sel, stall = scores[i], list(sel), 0
        else:
            stall += 1
    return np.sort(np.array(best_sel, int))


# ---------------------------------------------------------------- regularized and stability
def _lasso(Z, y, seed, penalty="l1"):
    from sklearn.linear_model import LogisticRegressionCV
    Zs = _std(Z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if penalty == "l1":
            m = LogisticRegressionCV(Cs=np.logspace(-3, 0, 7), cv=3, penalty="l1", solver="liblinear", scoring="roc_auc_ovr",
                                     class_weight="balanced", max_iter=300, tol=1e-3, random_state=seed, n_jobs=1)
        else:
            m = LogisticRegressionCV(Cs=np.logspace(-3, 0, 5), cv=3, penalty="elasticnet", solver="saga", l1_ratios=[0.5],
                                     scoring="roc_auc_ovr", class_weight="balanced", max_iter=200, tol=1e-3,
                                     random_state=seed, n_jobs=1)
        m.fit(Zs, y)
    C = float(np.mean(m.C_))
    return np.where(np.abs(m.coef_).max(0) > 0)[0], C, Zs


def lasso_cv(Z, y, seed, cfg):
    return _lasso(Z, y, seed, "l1")[0]


def enet_cv(Z, y, seed, cfg):
    return _lasso(Z, y, seed, "elasticnet")[0]


def stability_selection(Z, y, seed, cfg, B=50, pi=0.6):
    """Meinshausen & Buhlmann: L1 logistic on B half-subsamples at the CV-chosen C; keep frequency >= pi."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedShuffleSplit
    _, C, Zs = _lasso(Z, y, seed, "l1")
    cnt = np.zeros(Z.shape[1])
    sss = StratifiedShuffleSplit(B, train_size=0.5, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr, _ in sss.split(Zs, y):
            m = LogisticRegression(penalty="l1", solver="liblinear", C=C, class_weight="balanced", max_iter=300, tol=1e-3)
            m.fit(Zs[tr], y[tr])
            cnt += np.abs(m.coef_).max(0) > 0
    return np.where(cnt / B >= pi)[0]


# ---------------------------------------------------------------- wrappers and importances
def rfe(Z, y, seed, cfg):
    """RFECV with an L2 logistic regression, 10 % of the features removed per step, 3-fold AUROC."""
    from sklearn.feature_selection import RFECV
    from sklearn.linear_model import LogisticRegression
    Zs = _std(Z)
    est = LogisticRegression(C=0.1, class_weight="balanced", max_iter=300)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = RFECV(est, step=0.1, cv=3, scoring="roc_auc_ovr", min_features_to_select=1, n_jobs=1).fit(Zs, y)
    return np.where(sel.support_)[0]


def _xgb(seed, n_estimators=150):
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=n_estimators, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.5,
                             tree_method="hist", device=xgb_device(), random_state=seed, n_jobs=4, verbosity=0)


def perm_importance(Z, y, seed, cfg, repeats=10):
    """Permutation importance on a 30 % hold-out (candidates: top CAND_CAP by XGB gain); keep mean - 2 SE > 0."""
    from sklearn.model_selection import train_test_split
    rows = _rows(len(y), y, seed)
    tr, va = train_test_split(rows, test_size=0.3, stratify=y[rows], random_state=seed)
    m = _xgb(seed).fit(Z[tr], y[tr], sample_weight=balanced_weights(y[tr]))
    gain = m.feature_importances_
    cand = np.argsort(-gain, kind="stable")[:CAND_CAP]
    Zv = Z[va].copy()
    mu = np.zeros(Z.shape[1])
    se = np.full(Z.shape[1], np.inf)
    rng = np.random.RandomState(seed)
    from sklearn.metrics import balanced_accuracy_score
    base = balanced_accuracy_score(y[va], m.predict(Zv))
    for j in cand:
        d = np.empty(repeats)
        keepcol = Zv[:, j].copy()
        for r in range(repeats):
            Zv[:, j] = keepcol[rng.permutation(len(va))]
            d[r] = base - balanced_accuracy_score(y[va], m.predict(Zv))
        Zv[:, j] = keepcol
        mu[j], se[j] = d.mean(), d.std(ddof=1) / np.sqrt(repeats)
    return np.where(mu - 2 * se > 0)[0]


def shap_cvk(Z, y, seed, cfg):
    """Mean |TreeSHAP| (XGBoost native contributions) on <= 2000 rows; k by CV-1SE."""
    import xgboost as xgb
    rows = _rows(len(y), y, seed)
    m = _xgb(seed).fit(Z[rows], y[rows], sample_weight=balanced_weights(y[rows]))
    ev = rows[:2000] if len(rows) > 2000 else rows
    contrib = m.get_booster().predict(xgb.DMatrix(Z[ev]), pred_contribs=True)
    contrib = np.abs(contrib)[..., :-1]
    imp = contrib.reshape(-1, Z.shape[1]).mean(0) if contrib.ndim == 3 else contrib.mean(0)
    return _by_order(Z, y, np.argsort(-imp, kind="stable"), seed)


def boruta_py(Z, y, seed, cfg):
    """Official BorutaPy (RandomForest-Gini importance), confirmed features only, <= ROW_CAP rows, 50 iterations."""
    _compat()
    from boruta import BorutaPy
    from sklearn.ensemble import RandomForestClassifier
    rows = _rows(len(y), y, seed)
    rf = RandomForestClassifier(n_jobs=-1, class_weight="balanced", max_depth=5, random_state=seed)
    b = BorutaPy(rf, n_estimators="auto", perc=100, alpha=0.05, max_iter=50, random_state=seed, verbose=0)
    b.fit(Z[rows], y[rows])
    return np.where(b.support_)[0]


def boruta_shap(Z, y, seed, cfg):
    """Boruta-SHAP (official BorutaShap package, XGBoost + SHAP importance), 30 trials, <= 3000 rows."""
    _compat()
    import pandas as pd
    import shap
    from BorutaShap import BorutaShap as _BS

    class BorutaShap(_BS):
        # shap >= 0.45 returns (n, p, n_classes) for multiclass; the package assumes (n_classes, n, p)
        def explain(self):
            ex = shap.TreeExplainer(self.model, feature_perturbation="tree_path_dependent", approximate=True)
            sv = np.abs(np.asarray(ex.shap_values(self.find_sample() if self.sample else self.X_boruta)))
            self.shap_values = sv.mean(axis=tuple(i for i in range(sv.ndim) if i != 1)) if sv.ndim == 3 else sv.mean(0)

    rows = _rows(len(y), y, seed, 3000)
    X = pd.DataFrame(Z[rows], columns=[f"f{j}" for j in range(Z.shape[1])])
    fs = BorutaShap(model=_xgb(seed, 60), importance_measure="shap", classification=True)
    fs.fit(X=X, y=pd.Series(y[rows]), n_trials=cfg.get("bshap_trials", 30), sample=False, train_or_test="test",
           normalize=True, verbose=False, random_state=seed)
    return np.sort(np.array([int(c[1:]) for c in fs.accepted], int))


# ---------------------------------------------------------------- knockoffs and neural selectors
def knockoff_lasso(Z, y, seed, cfg):
    """Model-X (Gaussian) knockoffs with the L1-logistic coefficient-difference statistic and knockoff+ at q = 0.10."""
    from sklearn.linear_model import LogisticRegressionCV
    from ..dependence import gaussian_knockoffs, knockoff_threshold
    p = Z.shape[1]
    if p > KO_PMAX:
        raise RuntimeError(f"knockoffs not applicable: p={p} > {KO_PMAX}")
    Xk, _ = gaussian_knockoffs(Z, np.random.default_rng(seed))
    A = _std(np.concatenate([Z, Xk], axis=1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = LogisticRegressionCV(Cs=np.logspace(-3, 0, 7), cv=3, penalty="l1", solver="liblinear", scoring="roc_auc_ovr",
                                 class_weight="balanced", max_iter=300, tol=1e-3, random_state=seed).fit(A, y)
    b = np.abs(m.coef_).max(0)
    return knockoff_threshold(b[:p] - b[p:], q=cfg.get("ko_q", 0.10), plus=True)


def lassonet(Z, y, seed, cfg):
    """LassoNet (official package): one path on an 80/20 split of <= 3000 rows over the top-300 features by F statistic
    (the proximal step is too slow for more); smallest subset whose validation loss is within 2 % of the best."""
    from lassonet import LassoNetClassifier
    from sklearn.feature_selection import f_classif
    rows = _rows(len(y), y, seed, 3000)
    cols = np.arange(Z.shape[1])
    if Z.shape[1] > 300:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cols = np.sort(np.argsort(-np.nan_to_num(f_classif(Z[rows], y[rows])[0]), kind="stable")[:300])
    m = LassoNetClassifier(hidden_dims=(64,), path_multiplier=1.5, M=10, n_iters=(100, 10), patience=(10, 5),
                           batch_size=256, val_size=0.2, device="cpu", verbose=0, random_state=seed, torch_seed=seed)
    path = m.path(_std(Z[np.ix_(rows, cols)]), y[rows])
    loss = np.array([h.val_loss for h in path])
    ok = [h for h, l in zip(path, loss) if l <= loss.min() * 1.02 and h.selected.sum() > 0]
    best = min(ok, key=lambda h: int(h.selected.sum())) if ok else path[int(np.argmin(loss))]
    sel = best.selected
    return cols[np.where(sel.cpu().numpy() if hasattr(sel, "cpu") else np.asarray(sel))[0]]


def stg_select(Z, y, seed, cfg, grid=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0)):
    """Stochastic Gates (official STG package). lambda: largest value whose hold-out AUROC is within 0.01 of the best."""
    import torch
    _compat()
    from sklearn.model_selection import train_test_split
    from stg import STG
    from ..metrics import evaluate
    rows = _rows(len(y), y, seed)
    tr, va = train_test_split(rows, test_size=0.25, stratify=y[rows], random_state=seed)
    Zs = _std(Z).astype("float32")
    k = int(y.max()) + 1
    dev = device()
    res = {}
    for lam in grid:
        torch.manual_seed(seed)
        mdl = STG(device=dev, input_dim=Z.shape[1], output_dim=k, hidden_dims=[64, 32], activation="tanh", sigma=0.5,
                  lam=lam, learning_rate=0.01, batch_size=min(256, len(tr)), weight_decay=1e-3, random_state=seed,
                  task_type="classification")
        mdl.fit(Zs[tr], y[tr].astype("int64"), nr_epochs=cfg.get("stg_epochs", 60), verbose=False, print_interval=1000)
        gates = np.asarray(mdl.get_gates(mode="prob"))
        sel = np.where(gates > 0.5)[0]
        if len(sel) == 0:
            res[lam] = (-np.inf, sel)
            continue
        from sklearn.linear_model import LogisticRegression
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = LogisticRegression(max_iter=300, class_weight="balanced").fit(Zs[tr][:, sel], y[tr])
        res[lam] = (evaluate(y[va], clf.predict_proba(Zs[va][:, sel]))["auroc"], sel)
    best = max(v[0] for v in res.values())
    for lam in sorted(res, reverse=True):
        if res[lam][0] >= best - 0.01 and len(res[lam][1]):
            return res[lam][1]
    return np.array([], int)


BASELINES = {
    "MRMR_CVK": (mrmr, "filter"), "MULTISURF_CVK": (multisurf, "filter"), "ANOVA_CVK": (anova_cvk, "filter"),
    "MI_CVK": (mi_cvk, "filter"), "FCBF": (fcbf, "filter"), "CFS": (cfs, "filter"),
    "LASSO_CV": (lasso_cv, "regularized"), "ENET_CV": (enet_cv, "regularized"),
    "STABSEL": (stability_selection, "regularized"),
    "RFE_CV": (rfe, "wrapper"), "PERMIMP": (perm_importance, "importance"), "SHAP_CVK": (shap_cvk, "importance"),
    "BORUTAPY": (boruta_py, "boruta"), "BORUTASHAP": (boruta_shap, "boruta"),
    "KNOCKOFF_LASSO": (knockoff_lasso, "knockoff"), "LASSONET": (lassonet, "neural"), "STG": (stg_select, "neural"),
}
EXT_NAMES = tuple(BASELINES)


def run_extended(Z, y, seed, cfg):
    """Return ``{policy: (indices, seconds)}`` for the names of ``cfg['baselines']`` found in ``BASELINES``.

    Failures are returned as ``{name + '_ERR': (empty, message)}`` so the benchmark logs them and moves on."""
    out = {}
    for name in cfg.get("baselines", []):
        if name not in BASELINES:
            continue
        t0 = time.perf_counter()
        try:
            sel = BASELINES[name][0](Z, y, seed, cfg)
            out[name] = (np.asarray(sel, int), time.perf_counter() - t0)
        except Exception as e:  # noqa: BLE001
            out[name + "_ERR"] = (np.array([], int), repr(e)[:150])
    return out
