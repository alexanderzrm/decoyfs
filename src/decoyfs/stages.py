"""Pluggable decision stages: confirmation, aggregation and stability.

Per-fit data flow (``S`` = number of columns of the augmented matrix, ``p`` = real features)::

    scores     {ranker: float array (S,)}        output of the rankers on [real | decoys]
    idx        {"real": int (p,), <key>: int}     column positions of each block ("rand", "shad", custom keys)
    confirmed  {ranker: bool array (p,)}          CONFIRMATION: which real features each ranker confirms
    votes      int array (p,)  and  consensus     AGGREGATION: how the rankers are combined
               float array (S,)
    selection  int indices into the p features    POLICY (decoyfs.policies) -> [STABILITY filter]
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from .controls import control_spec
from .registry import Registry

# --------------------------------------------------------------------------------------------- confirmation


def decoy_threshold(s, idx, key, rule, alpha):
    """Bar that a real feature must exceed for one decoy block: best decoy (``"max"``) or ``1 - alpha`` quantile."""
    return s[idx[key]].max() if rule == "max" else np.quantile(s[idx[key]], 1 - alpha)


def _confirm(scores, idx, alpha, controls, rule=None, mode="all"):
    out = {}
    for m, s in scores.items():
        sr = s[idx["real"]]
        beats = []
        for c in controls:
            spec = control_spec(c)
            beats.append(sr > decoy_threshold(s, idx, spec.key, rule or spec.rule, alpha))
        out[m] = np.logical_and.reduce(beats) if mode == "all" else np.logical_or.reduce(beats)
    return out


def confirm_beat_decoys(scores, idx, alpha, controls):
    """Default: a feature is confirmed by a ranker if it beats EVERY decoy block (best Random probe and the
    ``1 - alpha`` Shadow quantile; the rule of each custom control is the one given at registration)."""
    return _confirm(scores, idx, alpha, controls)


def confirm_quantile(scores, idx, alpha, controls):
    """Beat the ``1 - alpha`` quantile of every decoy block (also of the Random probes)."""
    return _confirm(scores, idx, alpha, controls, rule="quantile")


def confirm_max(scores, idx, alpha, controls):
    """Beat the best decoy of every block (the strictest rule; ``alpha`` is ignored)."""
    return _confirm(scores, idx, alpha, controls, rule="max")


def confirm_any_control(scores, idx, alpha, controls):
    """Beat at least ONE decoy block (lenient)."""
    return _confirm(scores, idx, alpha, controls, mode="any")


CONFIRMATIONS = Registry("confirmation rule")
CONFIRMATIONS.add_builtin("beat_decoys", confirm_beat_decoys)
CONFIRMATIONS.add_builtin("quantile", confirm_quantile)
CONFIRMATIONS.add_builtin("max", confirm_max)
CONFIRMATIONS.add_builtin("any_control", confirm_any_control)


def register_confirmation(name, fn, overwrite=False):
    """Add a confirmation rule ``fn(scores, idx, alpha, controls) -> {ranker: bool array (p,)}``.

    ``scores[ranker]`` holds one score per column of the augmented matrix; ``idx["real"]`` selects the real features
    and ``idx[key]`` each decoy block; ``controls`` are the requested control names. Return, for every ranker in
    ``scores``, a boolean array saying which real features that ranker confirms (they become the *votes*).
    """
    if not callable(fn):
        raise TypeError("fn must be callable.")
    CONFIRMATIONS.register(name, fn, overwrite)


def unregister_confirmation(name):
    CONFIRMATIONS.unregister(name)


def list_confirmations():
    return CONFIRMATIONS.names()


def resolve_confirmation(spec):
    if callable(spec):
        return spec
    if isinstance(spec, str):
        return CONFIRMATIONS.get(spec)
    raise TypeError("confirmation must be a registered name or a callable.")


def run_confirmation(fn, scores, idx, alpha, controls, p):
    conf = fn(scores, idx, alpha, controls)
    if not isinstance(conf, dict) or set(conf) != set(scores):
        raise ValueError(f"The confirmation rule must return a dict with one entry per ranker {list(scores)}.")
    out = {}
    for m, v in conf.items():
        v = np.asarray(v)
        if v.shape != (p,):
            raise ValueError(f"Confirmation for ranker {m!r} must have shape ({p},); got {v.shape}.")
        out[m] = v.astype(bool)
    return out


def beat_fractions(scores, idx, alpha, controls):
    """Diagnostic: per control, the share of rankers whose score beats that decoy block (per real feature)."""
    out = {}
    for c in controls:
        spec = control_spec(c)
        out[c] = np.mean([s[idx["real"]] > decoy_threshold(s, idx, spec.key, spec.rule, alpha)
                          for s in scores.values()], axis=0)
    return out


# ---------------------------------------------------------------------------------------------- aggregation


def consensus_borda(scores):
    """Normalised mean rank (Borda) over the augmented matrix."""
    return np.mean([rankdata(s) / len(s) for s in scores.values()], axis=0)


def consensus_zmean(scores):
    """Mean of the z-scored ranker scores over the augmented matrix (uses magnitudes, not only ranks)."""
    z = []
    for s in scores.values():
        sd = s.std()
        z.append((s - s.mean()) / (sd if sd > 0 else 1.0))
    return np.mean(z, axis=0)


def agg_borda(scores, idx, confirmed):
    """Default: votes = number of confirming rankers; consensus = Borda (mean normalised rank)."""
    return np.sum(list(confirmed.values()), axis=0), consensus_borda(scores)


def agg_zmean(scores, idx, confirmed):
    """Votes = number of confirming rankers; consensus = mean z-score of the ranker scores."""
    return np.sum(list(confirmed.values()), axis=0), consensus_zmean(scores)


AGGREGATORS = Registry("aggregator")
AGGREGATORS.add_builtin("borda", agg_borda)
AGGREGATORS.add_builtin("zmean", agg_zmean)


def register_aggregator(name, fn, overwrite=False):
    """Add an aggregator ``fn(scores, idx, confirmed) -> (votes, consensus)``.

    ``votes``: int array ``(p,)``, how many rankers (or how much weight) support each real feature; ``consensus``:
    float array over ALL columns of the augmented matrix ``(S,)``, a combined relevance score (higher = more relevant)
    that is also computed for the decoys (it feeds ``null_pass_rate_``, the ranking used by the fallback and the policy).
    Helpers: :func:`decoyfs.stages.consensus_borda`, :func:`decoyfs.stages.consensus_zmean`.
    """
    if not callable(fn):
        raise TypeError("fn must be callable.")
    AGGREGATORS.register(name, fn, overwrite)


def unregister_aggregator(name):
    AGGREGATORS.unregister(name)


def list_aggregators():
    return AGGREGATORS.names()


def resolve_aggregator(spec):
    if callable(spec):
        return spec
    if isinstance(spec, str):
        return AGGREGATORS.get(spec)
    raise TypeError("aggregation must be a registered name or a callable.")


def run_aggregation(fn, scores, idx, confirmed, n_cols, p):
    out = fn(scores, idx, confirmed)
    try:
        votes, c = out
    except (TypeError, ValueError):
        raise ValueError("The aggregator must return a (votes, consensus) pair.") from None
    votes, c = np.asarray(votes), np.asarray(c, dtype="float64")
    if votes.shape != (p,):
        raise ValueError(f"The aggregator must return votes of shape ({p},); got {votes.shape}.")
    if c.shape != (n_cols,):
        raise ValueError(f"The aggregator must return a consensus over ALL {n_cols} augmented columns "
                         f"(real and decoys); got shape {c.shape}.")
    if not np.all(np.isfinite(c)):
        raise ValueError("The aggregator returned a non-finite consensus.")
    return votes, c


# ------------------------------------------------------------------------------------------------ stability


def stability_frequency(freq, pi):
    """Default: keep the features selected in at least ``pi`` of the subsamples."""
    return np.where(freq >= pi)[0]


STABILITY = Registry("stability rule")
STABILITY.add_builtin("frequency", stability_frequency)


def register_stability(name, fn, overwrite=False):
    """Add a stability rule ``fn(freq, pi) -> indices or bool mask``.

    ``freq[j]`` is the fraction of the ``stability_B`` subsamples in which feature ``j`` was selected; ``pi`` is
    ``stability_pi``. Only used when ``stability_B > 0``.
    """
    if not callable(fn):
        raise TypeError("fn must be callable.")
    STABILITY.register(name, fn, overwrite)


def unregister_stability(name):
    STABILITY.unregister(name)


def list_stabilities():
    return STABILITY.names()


def resolve_stability(spec):
    if callable(spec):
        return spec
    if isinstance(spec, str):
        return STABILITY.get(spec)
    raise TypeError("stability_rule must be a registered name or a callable.")
