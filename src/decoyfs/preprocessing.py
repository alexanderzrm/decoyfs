"""Per-fold preprocessing, fitted on the training data only."""
from __future__ import annotations

import copy

import numpy as np
from scipy.stats import skew

from .registry import Registry


class FoldPrep:
    """Median imputation, constant-column removal, Yeo-Johnson on strongly skewed columns, robust scaling, clip."""

    def __init__(self, skew_thr=1.0, clip=10.0):
        self.skew_thr, self.clip = skew_thr, clip

    def fit(self, X):
        X = np.asarray(X, dtype="float64")
        self.med_ = np.nanmedian(X, axis=0)
        self.med_ = np.where(np.isnan(self.med_), 0.0, self.med_)
        Xi = np.where(np.isnan(X), self.med_, X)
        self.keep_ = np.where(Xi.std(0) > 0)[0]
        Xi = Xi[:, self.keep_]
        sk = np.abs(np.nan_to_num(skew(Xi, axis=0)))
        nun = np.array([len(np.unique(Xi[:, j])) for j in range(Xi.shape[1])])
        self.yj_cols_ = np.where((sk > self.skew_thr) & (nun > 10))[0]
        self.pt_ = None
        if len(self.yj_cols_):
            from sklearn.preprocessing import PowerTransformer
            self.pt_ = PowerTransformer(method="yeo-johnson", standardize=False).fit(Xi[:, self.yj_cols_])
            Xi[:, self.yj_cols_] = self.pt_.transform(Xi[:, self.yj_cols_])
        q1, q3 = np.percentile(Xi, [25, 75], axis=0)
        self.center_ = np.median(Xi, axis=0)
        iqr = q3 - q1
        std = Xi.std(0)
        self.scale_ = np.where(iqr > 0, iqr, np.where(std > 0, std, 1.0))
        return self

    def transform(self, X):
        X = np.asarray(X, dtype="float64")
        Xi = np.where(np.isnan(X), self.med_, X)[:, self.keep_]
        if self.pt_ is not None:
            Xi[:, self.yj_cols_] = self.pt_.transform(Xi[:, self.yj_cols_])
        Xi = (Xi - self.center_) / self.scale_
        return np.clip(Xi, -self.clip, self.clip).astype("float32")


class StandardPrep:
    """Median imputation, constant-column removal and z-scoring (no skew correction, no clipping)."""

    def fit(self, X):
        X = np.asarray(X, dtype="float64")
        med = np.nanmedian(X, axis=0)
        self.med_ = np.where(np.isnan(med), 0.0, med)
        Xi = np.where(np.isnan(X), self.med_, X)
        self.keep_ = np.where(Xi.std(0) > 0)[0]
        self.mean_ = Xi[:, self.keep_].mean(0)
        self.std_ = Xi[:, self.keep_].std(0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype="float64")
        Xi = np.where(np.isnan(X), self.med_, X)[:, self.keep_]
        return ((Xi - self.mean_) / self.std_).astype("float32")


class ImputeOnlyPrep:
    """Median imputation and constant-column removal only (values keep their original scale)."""

    def fit(self, X):
        X = np.asarray(X, dtype="float64")
        med = np.nanmedian(X, axis=0)
        self.med_ = np.where(np.isnan(med), 0.0, med)
        self.keep_ = np.where(np.where(np.isnan(X), self.med_, X).std(0) > 0)[0]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype="float64")
        return np.where(np.isnan(X), self.med_, X)[:, self.keep_].astype("float32")


PREPROCESSORS = Registry("preprocessor")
PREPROCESSORS.add_builtin("default", FoldPrep)
PREPROCESSORS.add_builtin("standard", StandardPrep)
PREPROCESSORS.add_builtin("impute_only", ImputeOnlyPrep)


def register_preprocessor(name, factory, overwrite=False):
    """Add a preprocessor.

    ``factory`` is a class or zero-argument function returning an object with

    * ``fit(X) -> self``: ``X`` is the raw numeric matrix ``(n, p)`` (may contain NaN);
    * ``transform(X) -> ndarray (n, len(keep_))``: finite float values;
    * ``keep_``: integer array with the indices of the INPUT columns that remain (drop constant columns here).

    It is fitted on the training data only.
    """
    if not callable(factory):
        raise TypeError("factory must be a class or a function returning a preprocessor object.")
    PREPROCESSORS.register(name, factory, overwrite)


def unregister_preprocessor(name):
    PREPROCESSORS.unregister(name)


def list_preprocessors():
    return PREPROCESSORS.names()


def resolve_preprocessor(spec="default"):
    """Return a fresh, unfitted preprocessor from a name, a class/factory or an instance (copied, never mutated)."""
    if isinstance(spec, str):
        spec = PREPROCESSORS.get(spec)
    elif hasattr(spec, "fit") and hasattr(spec, "transform") and not isinstance(spec, type):
        spec = copy.deepcopy(spec)
        return spec
    if not callable(spec):
        raise TypeError("preprocessor must be a registered name, a class/factory or an object with fit/transform.")
    obj = spec()
    if not (hasattr(obj, "fit") and hasattr(obj, "transform")):
        raise TypeError("The preprocessor factory must return an object with fit(X) and transform(X).")
    return obj


def check_preprocessed(prep, Xa, Z):
    """Validate the contract of a fitted preprocessor on the training matrix (actionable errors)."""
    from .validation import DecoyInputError
    keep = getattr(prep, "keep_", None)
    if keep is None:
        raise DecoyInputError("The preprocessor must expose `keep_`: indices of the input columns that remain.")
    keep = np.asarray(keep)
    if keep.ndim != 1 or (len(keep) and (keep.min() < 0 or keep.max() >= Xa.shape[1])):
        raise DecoyInputError("`keep_` must be a 1-D array of valid input column indices.")
    if Z.ndim != 2 or Z.shape != (Xa.shape[0], len(keep)):
        raise DecoyInputError(f"transform(X) must return shape {(Xa.shape[0], len(keep))} (n, len(keep_)); "
                              f"got {Z.shape}.")
    if not np.all(np.isfinite(Z)):
        raise DecoyInputError("The preprocessor returned NaN or infinite values; impute them in transform().")
    return keep.astype(int)
