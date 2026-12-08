"""Target-FDP selection with Shadow copies (experimental, empirical calibration only; no formal guarantee).

* :func:`select_pooled` (recommended): pooled multi-decoy target-decoy estimate over several decoy draws, with optional
  matched averaging of the decoy scores (``matched=True``) and a Storey pi0 correction (``pi0="storey"``).
* :func:`select_knockoff` and :func:`select_ebh`: knockoff+ / e-BH on the paired statistic ``W_j = score(real j) -
  score(Shadow copy of j)``. Permutation copies are not knockoffs, so ``W`` is not flip-sign for features correlated with
  the signal, and knockoff+ cannot select fewer than ``1/q`` features. In the Paper B pilot both returned empty or
  near-empty sets on synthetic data and nearly all features on real data; they are kept as a documented negative result.
"""
from __future__ import annotations

import numpy as np

from .dependence import knockoff_threshold


def paired_statistic(c, idx, copy=0):
    """``W_j = c[real j] - c[Shadow copy `copy` of j]`` for a consensus (or any score) vector over the augmented matrix."""
    real, shad = np.asarray(idx["real"]), np.asarray(idx["shad"])
    p = len(real)
    if len(shad) < (copy + 1) * p:
        raise ValueError("The Shadow block has fewer than copy+1 complete copies of the real features.")
    return np.asarray(c)[real] - np.asarray(c)[shad[copy * p:(copy + 1) * p]]


def select_knockoff(W, q=0.10, plus=True):
    """Indices with ``W >= T`` for the knockoff(+) threshold ``T`` at level ``q`` (empty if no threshold qualifies)."""
    return knockoff_threshold(W, q, plus)


def knockoff_evalues(W, q_kn):
    """Per-feature e-values from one draw: ``p * 1{W_j >= T} / (1 + #{W_i <= -T})`` with the knockoff+ threshold ``T`` at
    level ``q_kn``. All zeros if no threshold qualifies."""
    W = np.asarray(W, float)
    p = len(W)
    sel = select_knockoff(W, q_kn, plus=True)
    e = np.zeros(p)
    if len(sel):
        T = W[sel].min()
        e[sel] = p / (1.0 + np.sum(W <= -T))
    return e


def ebh(E, q):
    """e-BH: keep the ``k`` largest e-values where ``k`` is the largest index with ``e_(k) >= p / (k q)``."""
    E = np.asarray(E, float)
    p = len(E)
    order = np.argsort(-E, kind="stable")
    ok = np.where(E[order] >= p / (np.arange(1, p + 1) * q))[0]
    return np.sort(order[:ok.max() + 1]) if len(ok) else np.array([], dtype=int)


def select_ebh(W_list, q=0.10, q_kn=None):
    """Derandomised selection from several draws ``W_list`` (iterable of ``W`` vectors over the same features)."""
    q_kn = q / 2 if q_kn is None else q_kn
    E = np.mean([knockoff_evalues(W, q_kn) for W in W_list], axis=0)
    return ebh(E, q)


def select_mean_w(W_list, q=0.10):
    """Naive aggregation (ablation): knockoff+ on the average of the ``W`` vectors. The average is not flip-sign."""
    return select_knockoff(np.mean(np.asarray(W_list, float), axis=0), q)


def pi0_storey(R, S, lam=0.5):
    """Storey estimate of the fraction of null real features, with empirical p-values against the Shadow scores ``S``.

    ``p_j = (1 + #{S >= R_j}) / (len(S) + 1)`` and ``pi0 = min(1, (1 + #{p_j > lam}) / (p (1 - lam)))``. It is
    conservative (the ``+1``) and an empirical heuristic: it assumes the null scores of real features are distributed as
    the Shadow scores (see ``matched`` in :func:`select_pooled`).
    """
    R = np.asarray(R, float)
    S = np.sort(np.asarray(S, float).ravel())
    pv = (1.0 + len(S) - np.searchsorted(S, R, side="left")) / (len(S) + 1.0)
    return float(min(1.0, (1.0 + np.sum(pv > lam)) / (len(R) * (1.0 - lam))))


def select_pooled(real_list, shadow_list, q=0.10, pi0=None, matched=False, lam=0.5):
    """Pooled multi-decoy target-decoy selection (empirical calibration, no guarantee).

    ``real_list``: per draw, the scores of the ``p`` real features. ``shadow_list``: per draw, the scores of all decoy
    columns (copy-major: ``M`` copies of the ``p`` features). Features are ranked by their mean score over draws. For a
    cut ``t`` the FDP is estimated as ``pi0 * (1 + D(t)) / (M * R(t))``: ``D(t)`` counts decoy columns with score >= t,
    ``M`` is the number of decoy copies and ``R(t)`` the number of features with mean score >= t. Returns the largest
    set that satisfies ``<= q``.

    * ``matched=False`` (default): the decoy scores of all draws are pooled (``M`` = copies per draw times draws).
      Every decoy column is a null, including copies of signal features, so the estimate is conservative in ``pi0``;
      averaging over draws makes the real null scores less variable than the pooled decoy scores, which is conservative
      as well.
    * ``matched=True``: copy ``c`` of feature ``j`` is averaged over draws (it needs the same number of columns in every
      draw), so the decoy null has the same averaging as the real mean score and ``M`` is the copies per draw.
    * ``pi0``: ``None`` or ``1`` (no correction), a float in (0, 1], or ``"storey"`` (:func:`pi0_storey`).
    """
    Rm = np.mean(np.asarray(real_list, float), axis=0)
    p = len(Rm)
    if matched:
        sh = np.asarray([np.asarray(s, float).ravel() for s in shadow_list])
        S = np.sort(sh.mean(0))
    else:
        S = np.sort(np.concatenate([np.asarray(s, float).ravel() for s in shadow_list]))
    M = len(S) / p
    if pi0 is None:
        pi = 1.0
    elif isinstance(pi0, str):
        if pi0 != "storey":
            raise ValueError("pi0 must be None, a float in (0, 1] or 'storey'.")
        pi = pi0_storey(Rm, S, lam)
    else:
        pi = float(pi0)
        if not 0.0 < pi <= 1.0:
            raise ValueError("pi0 must be in (0, 1].")
    order = np.argsort(-Rm, kind="stable")
    Rs = Rm[order]
    best = 0
    for r in range(1, p + 1):
        t = Rs[r - 1]
        D = len(S) - np.searchsorted(S, t, side="left")
        if pi * (1.0 + D) / M / r <= q:
            best = r
    return np.sort(order[:best])

