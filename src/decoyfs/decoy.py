"""DecoySelector: decoy-referenced feature selection (Random + Shadow controls, heterogeneous rankers, vote policy)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import policies as P
from . import stages as S
from ._base import BaseSelector
from .controls import VALID_CONTROLS, build_controls, control_spec, normalize_controls
from .preprocessing import resolve_preprocessor
from .rankers import _BUILTIN as _BUILTIN_RANKERS
from .rankers import DEFAULT_RANKERS, RANKERS, register_ranker, run_rankers
from .registry import normalize_inline


class DecoySelector(BaseSelector):
    """Keep the features that beat the decoys according to several heterogeneous rankers.

    Protocol (per ``fit``): (1) preprocess the training data (median imputation, constant-column removal, Yeo-Johnson on
    skewed columns, robust scaling); (2) append decoys: Random probes (pure noise) and Shadow copies (independently
    permuted real columns); (3) score real features and decoys with every ranker; (4) a ranker *votes* for a feature
    when its score exceeds the best Random probe and the ``1 - alpha`` quantile of the Shadow scores; (5) the
    ``policy`` turns the votes into the final subset; (6) optionally, a stability filter keeps the features selected in
    at least ``stability_pi`` of ``stability_B`` subsamples.

    Every stage is a swappable module (a registered name, or your own function; see ``docs/extending.md``):
    ``preprocessor``, ``controls``, ``rankers``, ``confirmation``, ``aggregation``, ``policy`` and ``stability_rule``.

    Parameters
    ----------
    rankers : sequence of str, (name, fn) pairs or named functions, or a dict ``{name: fn}``
        Names registered in :data:`decoyfs.rankers.RANKERS` (default: the 7 built-in rankers; see
        :func:`decoyfs.list_rankers`). A function ``fn(X, y) -> one score per column`` is registered on the fly.
    controls : sequence of str, (name, fn) pairs or named functions
        Decoy blocks, registered in :func:`decoyfs.list_controls`. Default ``("random", "shadow")``. ``"block"``
        replaces ``"shadow"`` with Block-Shadow (one permutation per cluster of correlated features), a diagnostic for
        strongly dependent features. A function ``fn(Z, rng) -> (n, m) decoy columns`` adds your own decoys.
    policy : {"all", "majority", "any"} or int or callable
        Votes needed: all rankers (precision-oriented), at least half (balanced, the reference policy), at least one
        (recall-oriented), an integer count, or a function ``(votes, n_rankers, consensus) -> indices``.
    alpha : float
        Tail level of the Shadow quantile (smaller = stricter).
    n_random, shadow_reps : int or None
        Number of Random probes (rounded up to a multiple of 7) and of Shadow copies per feature; ``None`` uses the
        protocol defaults (max(14, 5% of p) probes; min(10, ceil(40/p)) copies).
    stability_B, stability_pi, stability_frac : int, float, float
        Stability filter: ``B`` subsamples of fraction ``frac``; ``B = 0`` disables it.
    random_state : int
        Seed (controls, rankers and subsamples).
    preprocessor : str, class or object
        Module 1. ``"default"`` (median imputation, Yeo-Johnson, robust scaling), ``"standard"``, ``"impute_only"``,
        or any object with ``fit(X)``, ``transform(X)`` and ``keep_`` (see :func:`decoyfs.register_preprocessor`).
    confirmation : str or callable
        Module 4. ``"beat_decoys"`` (default), ``"quantile"``, ``"max"``, ``"any_control"`` or a function
        ``(scores, idx, alpha, controls) -> {ranker: bool array}`` (see :func:`decoyfs.register_confirmation`).
    aggregation : str or callable
        Module 5. ``"borda"`` (default), ``"zmean"`` or a function ``(scores, idx, confirmed) -> (votes, consensus)``
        (see :func:`decoyfs.register_aggregator`).
    stability_rule : str or callable
        Rule applied to the subsample frequencies when ``stability_B > 0``: ``"frequency"`` (default, ``freq >= pi``)
        or a function ``(freq, pi) -> indices`` (see :func:`decoyfs.register_stability`).

    Attributes
    ----------
    support_ : ndarray of bool, shape (n_features_in_,)
    report_ : DataFrame
        One row per input feature: consensus rank score, votes, share of rankers beating each control, per-ranker
        scores and the final decision. This is the audit trail of the selection.
    decoy_thresholds_ : DataFrame
        Per ranker, the Random maximum and the Shadow quantile that a feature has to exceed.
    null_pass_rate_ : dict
        Fraction of Random / Shadow decoys that would be inside the selected set (empirical proxy of the false-selection
        rate; NOT a formal FDR guarantee).
    fdp_estimate_ : dict
        Target-decoy estimates of the false-discovery proportion of the selected set, ``{"shadow": ..., "vote": ...}``,
        computed as ``min(1, FPR * (p - |S|) / |S|)``. ``"vote"`` uses the fraction of Shadow copies that the vote
        policy would keep (only for ``"all"``, ``"majority"``, ``"any"`` or an integer policy) and was the most accurate
        in our simulation study (Spearman 0.58, mean absolute error 0.19 against the true FDP, 1,200 scenarios);
        ``"shadow"`` uses the Shadow null-pass rate and tends to overestimate. Both are NaN with the stability filter,
        with Block-Shadow or a single control type, after a fallback, and for callable or custom policies. They are
        empirical estimates: they carry no coverage guarantee and are least reliable for ``n`` below about 300 and for
        non-monotone (XOR-like) signals.
    fallback_ : bool
        True if the policy returned an empty set and the 3 top-consensus features were returned instead.
    ranker_errors_ : dict
        Rankers that failed (they are skipped and the vote is taken over the remaining ones).
    """

    def __init__(self, rankers=DEFAULT_RANKERS, controls=("random", "shadow"), policy="majority", alpha=0.05,
                 n_random=None, shadow_reps=None, stability_B=0, stability_pi=0.6, stability_frac=0.8,
                 random_state=0, preprocessor="default", confirmation="beat_decoys", aggregation="borda",
                 stability_rule="frequency"):
        self.rankers = rankers
        self.controls = controls
        self.policy = policy
        self.alpha = alpha
        self.n_random = n_random
        self.shadow_reps = shadow_reps
        self.stability_B = stability_B
        self.stability_pi = stability_pi
        self.stability_frac = stability_frac
        self.random_state = random_state
        self.preprocessor = preprocessor
        self.confirmation = confirmation
        self.aggregation = aggregation
        self.stability_rule = stability_rule

    # -------------------------------------------------------------- parameter checks
    def _check_params(self):
        rk = normalize_inline(self.rankers, lambda n, f: register_ranker(n, f, overwrite=True),
                              lambda n: n in _BUILTIN_RANKERS, "ranker")
        if not rk:
            raise ValueError("At least one ranker is required.")
        unknown = [r for r in rk if r not in RANKERS]
        if unknown:
            raise ValueError(f"Unknown rankers {unknown}. Available: {sorted(RANKERS)}")
        if len(set(rk)) != len(rk):
            raise ValueError("Duplicate rankers.")
        ctr = normalize_controls(self.controls)
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1).")
        if self.stability_B < 0 or int(self.stability_B) != self.stability_B:
            raise ValueError("stability_B must be a non-negative integer.")
        if not 0 < self.stability_pi <= 1 or not 0 < self.stability_frac < 1:
            raise ValueError("stability_pi must be in (0, 1] and stability_frac in (0, 1).")
        self._stages()
        return rk, ctr

    def _stages(self):
        """Resolve the pluggable decision stages: (policy, confirmation, aggregation, stability) callables."""
        resolve_preprocessor(self.preprocessor)
        return (P.resolve_policy(self.policy), S.resolve_confirmation(self.confirmation),
                S.resolve_aggregator(self.aggregation), S.resolve_stability(self.stability_rule))

    # -------------------------------------------------------------- one pass
    def _pass(self, Z, y, k, seed, rk, ctr, st=None):
        pol_fn, conf_fn, agg_fn, _ = st or self._stages()
        rng = np.random.default_rng(seed)
        Xa, idx = build_controls(Z, rng, ctr, self.n_random, self.shadow_reps, seed=seed)
        scores, _, errors = run_rankers(Xa, y, k, seed, rk)
        if not scores:
            raise RuntimeError(f"All rankers failed: {errors}")
        p = Z.shape[1]
        confirmed = S.run_confirmation(conf_fn, scores, idx, self.alpha, ctr, p)
        votes, c = S.run_aggregation(agg_fn, scores, idx, confirmed, Xa.shape[1], p)
        sel = np.asarray(pol_fn(votes, len(scores), c[idx["real"]]))
        if sel.dtype == bool:
            sel = np.where(sel)[0]
        sel = np.asarray(sel, dtype=int)
        if len(sel) and (sel.min() < 0 or sel.max() >= p):
            raise ValueError(f"The policy returned indices outside [0, {p}).")
        return sel, dict(scores=scores, idx=idx, confirmed=confirmed, votes=votes, c=c, errors=errors)

    # -------------------------------------------------------------- fit
    def _select(self, Z, y, k):
        rk, ctr = self._check_params()
        st = self._stages()
        seed = 0 if self.random_state is None else int(self.random_state)
        p = Z.shape[1]
        sel, info = self._pass(Z, y, k, seed, rk, ctr, st)
        scores, idx, votes, c = info["scores"], info["idx"], info["votes"], info["c"]
        M = len(scores)
        self.ranker_errors_ = info["errors"]
        self.rankers_used_ = list(scores)
        if info["errors"]:
            warnings.warn(f"Rankers skipped because they failed: {list(info['errors'])}", stacklevel=3)

        freq = None
        if self.stability_B > 0:
            cnt, valid = np.zeros(p), 0
            n = len(y)
            for b in range(int(self.stability_B)):
                sb = seed + 31 * (b + 1)
                sub = np.random.default_rng(sb).choice(n, size=int(self.stability_frac * n), replace=False)
                try:
                    s_b, _ = self._pass(Z[sub], y[sub], k, sb, rk, ctr, st)
                except Exception as e:  # noqa: BLE001
                    warnings.warn(f"Stability subsample {b} skipped: {e!r}", stacklevel=3)
                    continue
                cnt[s_b] += 1
                valid += 1
            if valid == 0:
                raise RuntimeError("All stability subsamples failed.")
            freq = cnt / valid
            sel = np.asarray(st[3](freq, self.stability_pi))
            if sel.dtype == bool:
                sel = np.where(sel)[0]
            sel = np.asarray(sel, dtype=int)

        order = np.argsort(-c[idx["real"]], kind="stable")
        self.fallback_ = len(sel) == 0
        if self.fallback_:
            warnings.warn("The policy selected no feature; returning the 3 features with the highest consensus. "
                          "Consider policy='any' or a larger alpha.", stacklevel=3)
            sel = order[:min(3, p)]
        sel = np.sort(sel)

        keep = self.preprocessor_.keep_
        n_in = self.n_features_in_
        cr = c[idx["real"]]
        rep = pd.DataFrame(index=np.arange(n_in))
        names = getattr(self, "feature_names_in_", None)
        rep["feature"] = names if names is not None else np.arange(n_in)
        rep["used"] = False
        rep.loc[keep, "used"] = True
        frac = S.beat_fractions(scores, idx, self.alpha, ctr)
        fr_rand = frac.get("random", np.full(p, np.nan))
        fr_shad = next((frac[c_] for c_ in ("shadow", "block") if c_ in frac), np.full(p, np.nan))
        cols = [("consensus", cr), ("votes", votes), ("frac_beat_random", fr_rand), ("frac_beat_shadow", fr_shad)]
        cols += [(f"frac_beat_{c_}", v) for c_, v in frac.items() if c_ not in ("random", "shadow", "block")]
        for col, vals in cols:
            s = np.full(n_in, np.nan)
            s[keep] = vals
            rep[col] = s
        for m, s_m in scores.items():
            col = np.full(n_in, np.nan)
            col[keep] = s_m[idx["real"]]
            rep[f"score_{m}"] = col
        if freq is not None:
            s = np.full(n_in, np.nan)
            s[keep] = freq
            rep["stability_freq"] = s
        sel_full = np.zeros(n_in, bool)
        sel_full[keep[sel]] = True
        rep["selected"] = sel_full
        rep["n_rankers"] = M
        self.report_ = rep

        thr = {}
        for m, s_m in scores.items():
            row = dict(
                random_max=float(s_m[idx["rand"]].max()) if "rand" in idx else np.nan,
                shadow_quantile=float(np.quantile(s_m[idx["shad"]], 1 - self.alpha)) if "shad" in idx else np.nan)
            for c_ in ctr:
                if c_ not in VALID_CONTROLS:
                    spec = control_spec(c_)
                    row[f"{c_}_threshold"] = float(S.decoy_threshold(s_m, idx, spec.key, spec.rule, self.alpha))
            thr[m] = row
        self.decoy_thresholds_ = pd.DataFrame(thr).T
        nr = P.null_rate(sel, c, idx, "rand")
        ns = P.null_rate(sel, c, idx, "shad")
        self.null_pass_rate_ = dict(random=nr, shadow=ns)
        for c_ in ctr:
            if c_ not in VALID_CONTROLS:
                self.null_pass_rate_[c_] = P.null_rate(sel, c, idx, control_spec(c_).key)
        self.fdp_estimate_ = self._fdp_estimate(sel, ns, scores, idx, ctr, p)
        return sel

    def _fdp_estimate(self, sel, shadow_rate, scores, idx, ctr, p):
        """Target-decoy FDP estimates; NaN where they were not validated (see ``fdp_estimate_``)."""
        out = dict(shadow=np.nan, vote=np.nan)
        pol = self.policy
        vote_defined = (isinstance(pol, str) and pol in ("all", "majority", "any")) or \
            (isinstance(pol, (int, np.integer)) and not isinstance(pol, bool))
        default_stages = (isinstance(self.confirmation, str) and self.confirmation == "beat_decoys"
                          and isinstance(self.aggregation, str) and self.aggregation in ("borda", "zmean"))
        if self.fallback_ or self.stability_B > 0 or set(ctr) != {"random", "shadow"} or not default_stages:
            return out
        out["shadow"] = P.estimate_fdp(shadow_rate, len(sel), p)
        if vote_defined:
            thr = P.vote_threshold(pol, len(scores))
            out["vote"] = P.estimate_fdp(P.vote_null_pass(scores, idx, self.alpha, ctr, thr), len(sel), p)
        return out
