"""Head-to-head comparison of selectors under the same folds and the same downstream model."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from .validation import check_X_y


def _as_selector(spec):
    """Turn a comparator spec into a selector, or None for the no-selection reference."""
    from .selectors import make_selector
    if spec is None or (isinstance(spec, str) and spec == "all"):
        return None
    return make_selector(spec)


def compare_selectors(X, y, selectors, model="logreg", cv=5, random_state=0, n_repeats=1, metrics=None,
                      preprocessor="default"):
    """Evaluate several selectors with stratified cross-validation; selection happens inside each training fold.

    Parameters
    ----------
    selectors : dict ``name -> spec`` (or a list of specs). A spec is any of

        * a selector object (:class:`DecoySelector`, :class:`FixedKSelector`, ...);
        * a registered comparator name (``"decoyfs"``, ``"boruta"``, ... see :func:`list_comparators`);
        * a function ``fn(Z, y) -> indices or boolean mask`` or a scikit-learn style selector
          (``SelectKBest(...)``); wrapped in :class:`ExternalSelector`;
        * ``None`` or ``"all"``: the no-selection reference.
    model : a registered name (see :func:`list_models`), a class/factory ``M(seed)`` with ``fit(X, y)`` and
        ``predict_proba(X)``, or a scikit-learn classifier instance.
    cv, n_repeats : folds and repetitions (different fold splits).
    metrics : None (the five standard metrics) or a list of names / functions ``fn(y_true, proba) -> float`` or a
        ``{name: fn}`` dict (see :func:`register_metric`).
    preprocessor : preprocessor of the no-selection reference (a name, class or instance; see
        :func:`register_preprocessor`).

    Returns
    -------
    DataFrame with one row per (selector, repeat, fold): ``n_selected``, ``frac_selected``, ``select_time_s`` and the
    metrics of the downstream model (default ``auroc``, ``prauc``, ``bacc``, ``f1m``, ``logloss``).
    Use ``df.groupby("selector").mean(numeric_only=True)`` for a summary.
    """
    from .bench.models import resolve_model
    from .metrics import evaluate, resolve_metrics
    from .preprocessing import check_preprocessed, resolve_preprocessor
    Xa, yc, _, _ = check_X_y(X, y)
    make = resolve_model(model)
    scorers = resolve_metrics(metrics)
    if not selectors:
        raise ValueError("selectors must be a non-empty dict (or list).")
    if not isinstance(selectors, dict):
        selectors = {(s if isinstance(s, str) else getattr(s, "__name__", type(s).__name__)): s for s in selectors}
    sels = {name: _as_selector(spec) for name, spec in selectors.items()}
    rows = []
    for rep in range(n_repeats):
        skf = StratifiedKFold(cv, shuffle=True, random_state=random_state + rep)
        for fold, (tr, te) in enumerate(skf.split(Xa, yc)):
            for name, sel in sels.items():
                if sel is None:
                    pre = resolve_preprocessor(preprocessor).fit(Xa[tr])
                    Ztr = np.ascontiguousarray(pre.transform(Xa[tr]), dtype=np.float32)
                    Zte = np.ascontiguousarray(pre.transform(Xa[te]), dtype=np.float32)
                    check_preprocessed(pre, Xa[tr], Ztr)
                    n_sel, p, dt = len(pre.keep_), Xa.shape[1], 0.0
                else:
                    s = clone(sel)
                    if "random_state" in s.get_params():
                        s.set_params(random_state=random_state + rep * 1000 + fold)
                    t0 = time.perf_counter()
                    s.fit(Xa[tr], yc[tr])
                    dt = time.perf_counter() - t0
                    pre = s.preprocessor_
                    local = np.where(s.support_[pre.keep_])[0]
                    Ztr, Zte = pre.transform(Xa[tr])[:, local], pre.transform(Xa[te])[:, local]
                    n_sel, p = int(s.support_.sum()), Xa.shape[1]
                m = make(random_state + fold).fit(Ztr, yc[tr])
                proba = m.predict_proba(Zte)
                res = evaluate(yc[te], proba) if scorers is None else {k: float(f(yc[te], proba)) for k, f in scorers.items()}
                rows.append(dict(selector=name, repeat=rep, fold=fold, n_selected=n_sel, frac_selected=n_sel / p,
                                 select_time_s=dt, **res))
    return pd.DataFrame(rows)
