"""Decoy (control) features: Random probes and Shadow copies.

* **Random probes** are pure-noise columns drawn from seven distribution families.
* **Shadow features** are copies of every real column whose rows are permuted independently: they keep the marginal
  distribution (scale, discreteness, cardinality) and destroy any relation with ``y`` and with the other features.
"""
from __future__ import annotations

import numpy as np

from .registry import Registry, call_filtered, normalize_inline

def robust_like(R, clip=10.0):
    """Apply to the decoys the same robust scaling and clipping as to the real features."""
    med = np.median(R, axis=0)
    q1, q3 = np.percentile(R, [25, 75], axis=0)
    iqr = q3 - q1
    sc = np.where(iqr > 0, iqr, np.where(R.std(0) > 0, R.std(0), 1.0))
    return np.clip((R - med) / sc, -clip, clip).astype("float32")


def random_probes(n, n_probes, rng):
    """Seven families: uniform, normal, lognormal, exponential, sparse beta, Bernoulli, Poisson."""
    makers = [
        lambda: rng.random(n),
        lambda: rng.normal(size=n),
        lambda: rng.lognormal(0, 1, n),
        lambda: rng.exponential(1, n),
        lambda: rng.beta(0.3, 3.0, n) * (rng.random(n) > 0.4),
        lambda: (rng.random(n) < rng.uniform(0.05, 0.5)).astype(float),
        lambda: rng.poisson(rng.uniform(0.3, 4.0), n).astype(float),
    ]
    cols = [makers[j % len(makers)]() for j in range(n_probes)]
    return robust_like(np.column_stack(cols))


def shadow_features(Z, reps, rng):
    """``reps`` copies of every column with rows permuted independently per column."""
    n, p = Z.shape
    out = []
    for _ in range(reps):
        order = np.argsort(rng.random((n, p)), axis=0)
        out.append(np.take_along_axis(Z, order, axis=0))
    return np.concatenate(out, axis=1)


def default_shadow_reps(p):
    return int(min(10, max(1, np.ceil(40 / p))))


def augment(Z, rng, n_random=None, shadow_reps=None):
    """Return ``[real | random | shadow]`` and the column indices of each block."""
    n, p = Z.shape
    n_random = n_random or max(14, int(np.ceil(0.05 * p)))
    n_random = int(np.ceil(n_random / 7) * 7)
    shadow_reps = shadow_reps or default_shadow_reps(p)
    R = random_probes(n, n_random, rng)
    S = shadow_features(Z, shadow_reps, rng)
    Xa = np.concatenate([Z, R, S], axis=1)
    idx = dict(real=np.arange(p), rand=np.arange(p, p + n_random),
               shad=np.arange(p + n_random, p + n_random + S.shape[1]))
    return np.ascontiguousarray(Xa), idx


VALID_CONTROLS = ("random", "shadow", "block")


class ControlSpec:
    """A decoy generator: ``fn(Z, rng, **opts) -> (n, m)`` block, its ``idx`` key and its confirmation ``rule``."""

    def __init__(self, name, fn, key, rule):
        self.name, self.fn, self.key, self.rule = name, fn, key, rule


CONTROLS = Registry("control")


def _random_control(Z, rng, n_random=None):
    n, p = Z.shape
    n_random = n_random or max(14, int(np.ceil(0.05 * p)))
    return random_probes(n, int(np.ceil(n_random / 7) * 7), rng)


def _shadow_control(Z, rng, shadow_reps=None):
    return shadow_features(Z, shadow_reps or default_shadow_reps(Z.shape[1]), rng)


def _block_control(Z, rng, shadow_reps=None, block_thr=0.5, seed=0):
    from .dependence import block_shadow, leader_clusters
    return block_shadow(Z, leader_clusters(Z, block_thr, seed=seed), shadow_reps or default_shadow_reps(Z.shape[1]), rng)


CONTROLS.add_builtin("random", ControlSpec("random", _random_control, "rand", "max"))
CONTROLS.add_builtin("shadow", ControlSpec("shadow", _shadow_control, "shad", "quantile"))
CONTROLS.add_builtin("block", ControlSpec("block", _block_control, "shad", "quantile"))


def _gknock_control(Z, rng):
    from .dependence import gaussian_knockoffs
    return gaussian_knockoffs(Z, rng)[0]


# Second-order Gaussian knockoffs (one copy of every feature, equicorrelated s, empirical marginals). Costs O(p^3).
CONTROLS.add_builtin("gknock", ControlSpec("gknock", _gknock_control, "shad", "quantile"))


def register_control(name, fn, key=None, rule="quantile", overwrite=False):
    """Add a decoy generator.

    ``fn(Z, rng) -> block``: ``Z`` is the preprocessed real matrix ``(n, p)`` (float32), ``rng`` a seeded
    :class:`numpy.random.Generator` (use it for reproducibility) and ``block`` a finite ``(n, m)`` array of ``m >= 1``
    decoy columns whose relation with ``y`` is null. Optionally declare any of ``n_random``, ``shadow_reps``,
    ``block_thr`` and ``seed`` in the signature (or ``**opts``) to receive them. Scale decoys like the real columns.

    ``key`` is the name of the block in ``idx`` (defaults to ``name``; two controls cannot share a key). ``rule`` says
    how a real feature must beat the decoys' ranker scores: ``"max"`` (best decoy) or ``"quantile"`` (the ``1 - alpha``
    quantile). Use the control with ``DecoySelector(controls=("random", "shadow", "<name>"))``.
    """
    if not callable(fn):
        raise TypeError("fn must be callable.")
    key = key or name
    if key == "real":
        raise ValueError("'real' is reserved for the real features.")
    if rule not in ("max", "quantile"):
        raise ValueError("rule must be 'max' or 'quantile'.")
    CONTROLS.register(name, ControlSpec(name, fn, key, rule), overwrite)


def unregister_control(name):
    CONTROLS.unregister(name)


def list_controls():
    return CONTROLS.names()


def control_spec(name):
    return CONTROLS.get(name)


def normalize_controls(controls):
    """Resolve names / ``(name, fn)`` pairs / named functions into registered control names (validated)."""
    controls = normalize_inline(controls, lambda n, f: register_control(n, f, overwrite=True),
                                CONTROLS.is_builtin, "control")
    return validate_controls(controls)


def validate_controls(controls):
    controls = tuple(controls)
    if not controls:
        raise ValueError(f"controls must be a non-empty subset of {list_controls()}.")
    bad = [c for c in controls if c not in CONTROLS]
    if bad:
        raise ValueError(f"Unknown controls {bad}. Available: {list_controls()}")
    if len(set(controls)) != len(controls):
        raise ValueError("Duplicate controls.")
    keys = [CONTROLS.get(c).key for c in controls]
    if len(set(keys)) != len(keys):
        raise ValueError("'shadow', 'block' and 'gknock' are mutually exclusive (controls sharing the same block cannot be combined).")
    return controls


def _canonical(controls):
    rank = {c: i for i, c in enumerate(VALID_CONTROLS)}
    return sorted(controls, key=lambda c: rank.get(c, len(rank)))  # stable: built-ins first, then custom in order


def build_controls(Z, rng, controls=("random", "shadow"), n_random=None, shadow_reps=None, block_thr=0.5, seed=0):
    """Augment ``Z`` with the requested decoy blocks. Returns ``(matrix, idx)``.

    ``controls`` are registered control names (see :func:`list_controls`); ``shadow`` and ``block`` are mutually
    exclusive (Block-Shadow replaces the independent Shadow). Keys of ``idx``: ``real`` plus one key per requested
    block (``rand``, ``shad`` for the Shadow or Block-Shadow columns, or the key of a custom control). The default
    reproduces :func:`augment` exactly.
    """
    controls = validate_controls(controls)
    if set(controls) == {"random", "shadow"}:
        return augment(Z, rng, n_random, shadow_reps)
    n, p = Z.shape
    parts, idx, off = [Z], dict(real=np.arange(p)), p
    for name in _canonical(controls):
        spec = CONTROLS.get(name)
        B = call_filtered(spec.fn, Z, rng, n_random=n_random, shadow_reps=shadow_reps, block_thr=block_thr, seed=seed)
        B = np.asarray(B)
        if B.ndim != 2 or B.shape[0] != n or B.shape[1] < 1:
            raise ValueError(f"Control {name!r} must return an array of shape ({n}, m>=1); got {B.shape}.")
        if not np.all(np.isfinite(B)):
            raise ValueError(f"Control {name!r} returned NaN or infinite values.")
        parts.append(B.astype("float32", copy=False))
        idx[spec.key] = np.arange(off, off + B.shape[1])
        off += B.shape[1]
    return np.ascontiguousarray(np.concatenate(parts, axis=1)), idx
