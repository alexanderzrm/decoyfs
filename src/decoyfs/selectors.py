"""scikit-learn compatible wrappers of the comparators (Fixed-k, CV-k, Boruta-style, NABFS).

They share the interface and the preprocessing of :class:`decoyfs.DecoySelector`, so every method can be swapped in
:func:`decoyfs.compare_selectors` or in a scikit-learn ``Pipeline``.

Note: ``BorutaSelector`` is a Boruta-style re-implementation (XGBoost gain importance, shadow features, binomial test
with Bonferroni correction) as used in the DecoyFS benchmark. It is NOT the ``BorutaPy`` package.
"""
from __future__ import annotations

import copy
from functools import partial

import numpy as np
from sklearn.base import BaseEstimator, clone

from . import comparators
from ._base import BaseSelector
from .decoy import DecoySelector
from .policies import consensus, cv_k
from .rankers import DEFAULT_RANKERS, RANKERS, run_rankers
from .registry import Registry, call_filtered


def _order(Z, y, k, seed, rankers):
    scores, _, errors = run_rankers(Z, y, k, seed, tuple(rankers))
    if not scores:
        raise RuntimeError(f"All rankers failed: {errors}")
    return np.argsort(-consensus(scores), kind="stable")


class _RankedSelector(BaseSelector):
    def _check_rankers(self):
        unknown = [r for r in self.rankers if r not in RANKERS]
        if unknown:
            raise ValueError(f"Unknown rankers {unknown}. Available: {sorted(RANKERS)}")


class FixedKSelector(_RankedSelector):
    """Top-k by the Borda consensus of the rankers. ``k`` is an int, or a float in (0, 1] meaning a fraction of p."""

    def __init__(self, k=0.25, rankers=DEFAULT_RANKERS, random_state=0, preprocessor="default"):
        self.k = k
        self.rankers = rankers
        self.random_state = random_state
        self.preprocessor = preprocessor

    def _select(self, Z, y, n_classes):
        self._check_rankers()
        p = Z.shape[1]
        if isinstance(self.k, float):
            if not 0 < self.k <= 1:
                raise ValueError("A float k must be in (0, 1].")
            kk = int(np.ceil(self.k * p))
        else:
            kk = int(self.k)
            if kk < 1:
                raise ValueError("k must be >= 1.")
        order = _order(Z, y, n_classes, self.random_state, self.rankers)
        return order[:min(kk, p)]


class CVKSelector(_RankedSelector):
    """Number of features chosen by inner cross-validation with the one-standard-error rule, on the consensus order."""

    def __init__(self, rankers=DEFAULT_RANKERS, folds=3, random_state=0, preprocessor="default"):
        self.rankers = rankers
        self.folds = folds
        self.random_state = random_state
        self.preprocessor = preprocessor

    def _select(self, Z, y, n_classes):
        self._check_rankers()
        order = _order(Z, y, n_classes, self.random_state, self.rankers)
        return np.asarray(cv_k(Z, y, order, self.random_state, folds=self.folds))


class BorutaSelector(BaseSelector):
    """Boruta-style all-relevant selection (see module note)."""

    def __init__(self, n_iter=25, alpha=0.05, max_rows=20000, budget_s=420.0, random_state=0, preprocessor="default"):
        self.n_iter = n_iter
        self.alpha = alpha
        self.max_rows = max_rows
        self.budget_s = budget_s
        self.random_state = random_state
        self.preprocessor = preprocessor

    def _select(self, Z, y, n_classes):
        return comparators.boruta(Z, y, self.random_state, self.n_iter, self.alpha, self.max_rows, self.budget_s)


class NABFSSelector(BaseSelector):
    """Noise-augmented bootstrap feature selection with Holm correction."""

    def __init__(self, n_noise=7, n_boot=20, alpha=0.05, random_state=0, preprocessor="default"):
        self.n_noise = n_noise
        self.n_boot = n_boot
        self.alpha = alpha
        self.random_state = random_state
        self.preprocessor = preprocessor

    def _select(self, Z, y, n_classes):
        return comparators.nabfs(Z, y, self.random_state, self.n_noise, self.n_boot, self.alpha)


class ExternalSelector(BaseSelector):
    """Plug ANY external feature-selection method into the DecoyFS pipeline and into :func:`compare_selectors`.

    ``method`` is one of

    * a function ``fn(Z, y) -> indices or boolean mask`` over the columns of ``Z`` (the preprocessed training matrix,
      float32, no NaN; ``y`` are integer class codes). It may also declare ``n_classes`` and/or ``seed``;
    * a scikit-learn style selector (``SelectKBest``, ``RFECV``, ``SelectFromModel``, ...): anything with
      ``fit(Z, y)`` and ``get_support()`` (or a ``support_`` attribute). It is cloned for every fit.

    The wrapper adds validation, preprocessing, ``support_``/``transform`` and the ``preprocessor_`` needed by
    :func:`decoyfs.compare_selectors`.
    """

    def __init__(self, method=None, random_state=0, preprocessor="default"):
        self.method = method
        self.random_state = random_state
        self.preprocessor = preprocessor

    def _select(self, Z, y, n_classes):
        m, p = self.method, Z.shape[1]
        if m is None:
            raise ValueError("ExternalSelector needs a `method` (a function or a scikit-learn style selector).")
        if isinstance(m, type):
            m = m()
        if hasattr(m, "fit"):
            est = clone(m) if isinstance(m, BaseEstimator) else copy.deepcopy(m)
            est.fit(Z, y)
            out = est.get_support() if hasattr(est, "get_support") else getattr(est, "support_", None)
            if out is None:
                raise TypeError("The external selector must expose get_support() or support_ after fit(Z, y).")
        elif callable(m):
            out = call_filtered(m, Z, y, n_classes=n_classes, seed=self.random_state)
        else:
            raise TypeError("method must be a function fn(Z, y) or an object with fit and get_support.")
        out = np.asarray(out)
        if out.dtype == bool:
            if out.shape != (p,):
                raise ValueError(f"A boolean mask must have one entry per column ({p}); got {out.shape}.")
            out = np.where(out)[0]
        out = np.unique(out.astype(int))
        if len(out) == 0:
            raise ValueError("The external selector selected no feature.")
        if out.min() < 0 or out.max() >= p:
            raise ValueError(f"The external selector returned indices outside [0, {p}).")
        return out


SELECTORS = Registry("comparator")
SELECTORS.add_builtin("decoyfs", DecoySelector)
SELECTORS.add_builtin("fixed_k", FixedKSelector)
SELECTORS.add_builtin("cv_k", CVKSelector)
SELECTORS.add_builtin("boruta", BorutaSelector)
SELECTORS.add_builtin("nabfs", NABFSSelector)


def register_comparator(name, method, overwrite=False):
    """Add a comparator selector usable by name in :func:`compare_selectors` and :func:`make_selector`.

    ``method`` is a :class:`~decoyfs._base.BaseSelector` subclass (implement ``_select(Z, y, n_classes)``), a function
    ``fn(Z, y) -> indices or mask`` or a scikit-learn style selector (both wrapped by :class:`ExternalSelector`).
    """
    if isinstance(method, type) and issubclass(method, BaseSelector):
        factory = method
    elif callable(method) or hasattr(method, "fit"):
        factory = partial(ExternalSelector, method)
    else:
        raise TypeError("method must be a BaseSelector subclass, a function fn(Z, y) or a selector with fit/get_support.")
    SELECTORS.register(name, factory, overwrite)


def unregister_comparator(name):
    SELECTORS.unregister(name)


def list_comparators():
    return SELECTORS.names()


def make_selector(spec, **params):
    """Instantiate a selector from a registered name (with parameters), a function or a scikit-learn style selector."""
    if isinstance(spec, str):
        return SELECTORS.get(spec)(**params)
    if isinstance(spec, type) and issubclass(spec, BaseSelector):
        return spec(**params)
    if isinstance(spec, BaseSelector):
        return spec.set_params(**params) if params else spec
    if callable(spec) or hasattr(spec, "fit"):
        return ExternalSelector(spec, **params)
    raise TypeError("A selector must be a registered name, a BaseSelector, a function fn(Z, y) or a fit/get_support object.")
