"""Análisis estadístico: inferencia entre datasets (Demšar 2006), no-inferioridad, estabilidad, calibración de FPR, costo."""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

from ..metrics import nogueira_stability


def load(out_dir):
    def cat(prefix):
        fs = sorted(glob.glob(os.path.join(out_dir, f"{prefix}_*.csv")))
        return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    return cat("res"), cat("sets"), cat("feat")


def dataset_table(res, metric="auroc"):
    """Media por dataset (sobre folds/repeticiones) x modelo x política."""
    return res.groupby(["dataset", "model", "policy"])[metric].mean().reset_index()


DIAGNOSTIC_POLICIES = ("REJECTED",)  # conjuntos de diagnóstico (rechazados por los controles), no políticas de selección


def pivot(res, model, metric="auroc", policies=None, min_cov=1.0):
    """Datasets x políticas. Las políticas con cobertura < min_cov (p. ej. KO_*, inviables en algún dataset) se descartan
    antes de eliminar datasets, de modo que una política parcial no reduzca la muestra de datasets (n = todos los
    datasets con resultados). Con min_cov < 1 se conservan políticas parciales y se restringe a los datasets comunes.
    Los conjuntos de diagnóstico (REJECTED) solo entran si se piden explícitamente en `policies`."""
    t = dataset_table(res[res.model == model] if model != "ALL_MODELS" else res, metric)
    pv = t.pivot_table(index="dataset", columns="policy", values=metric, aggfunc="mean")
    if policies:
        pv = pv[[c for c in policies if c in pv.columns]]
    else:
        pv = pv.drop(columns=[c for c in DIAGNOSTIC_POLICIES if c in pv.columns])
    pv = pv.loc[:, pv.notna().mean() >= min_cov - 1e-9]
    return pv.dropna()


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def friedman_ranks(pv, higher_better=True):
    ranks = pv.rank(axis=1, ascending=not higher_better)
    stat, p = stats.friedmanchisquare(*[pv[c].values for c in pv.columns]) if pv.shape[1] > 2 else (np.nan, np.nan)
    return ranks.mean().sort_values(), stat, p


def nemenyi_cd(k, n, alpha=0.05):
    from scipy.stats import studentized_range
    q = studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return q * np.sqrt(k * (k + 1) / (6 * n))


def vs_reference(pv, ref, delta=0.01):
    """Wilcoxon + Holm vs referencia y prueba de NO-INFERIORIDAD (H0: política peor que ref por más de delta)."""
    rows = []
    for c in pv.columns:
        if c == ref:
            continue
        d = (pv[c] - pv[ref]).values
        try:
            p2 = stats.wilcoxon(d, zero_method="zsplit").pvalue if np.any(d != 0) else 1.0
            pni = stats.wilcoxon(d + delta, alternative="greater", zero_method="zsplit").pvalue
        except ValueError:
            p2 = pni = np.nan
        rows.append(dict(policy=c, mean_diff=d.mean(), median_diff=np.median(d), wins=int((d > 0).sum()),
                         ties=int((d == 0).sum()), losses=int((d < 0).sum()), p_wilcoxon=p2, p_noninf=pni))
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = holm(df.p_wilcoxon.fillna(1).values)
        df["p_noninf_holm"] = holm(df.p_noninf.fillna(1).values)
        df["noninferior"] = df.p_noninf_holm < 0.05
    return df.sort_values("mean_diff", ascending=False)


def nadeau_bengio(res, dataset, model, a, b, metric="auroc", n_splits=5):
    """t corregida (Nadeau & Bengio 2003) dentro de un dataset entre dos políticas."""
    r = res[(res.dataset == dataset) & (res.model == model)]
    x = r[r.policy == a].set_index(["rep", "fold"])[metric]
    y = r[r.policy == b].set_index(["rep", "fold"])[metric]
    d = (x - y).dropna().values
    J = len(d)
    if J < 3 or d.std(ddof=1) == 0:
        return np.nan, np.nan
    corr = 1 / J + 1 / (n_splits - 1)
    t = d.mean() / np.sqrt(corr * d.var(ddof=1))
    return t, 2 * stats.t.sf(abs(t), J - 1)


def stability_table(sets):
    rows = []
    for (ds, pol), g in sets.groupby(["dataset", "policy"]):
        p = int(g.p.iloc[0])
        allf = set()
        sel = [set(map(int, s.split(","))) if isinstance(s, str) and s else set() for s in g.selected]
        for s in sel:
            allf |= s
        universe = sorted(allf)
        if not universe or len(sel) < 2:
            continue
        Z = np.array([[f in s for f in universe] for s in sel], float)
        # estabilidad respecto al universo completo p (atributos nunca elegidos cuentan como 0)
        Z = np.concatenate([Z, np.zeros((Z.shape[0], max(0, p - Z.shape[1])))], axis=1)
        rows.append(dict(dataset=ds, policy=pol, stability=nogueira_stability(Z), k_mean=g.k.mean(), p=p))
    return pd.DataFrame(rows)


def summary(res, sets, model, ref="ALL", metric="auroc", delta=0.01, policies=None, min_cov=1.0):
    """Tabla maestra: ranking medio, Δ vs ALL, % atributos retenidos, no-inferioridad, costo, estabilidad, FPR."""
    pv = pivot(res, model, metric, policies, min_cov)
    ranks, stat, p = friedman_ranks(pv)
    vs = vs_reference(pv, ref, delta).set_index("policy")
    frac = (sets.assign(frac=sets.k / sets.p).groupby("policy").frac.median())
    cost = sets.groupby("policy").t_select.mean()
    fcols = [c for c in ("fpr_rand", "fpr_shad", "fpr_block", "fpr_ko") if c in sets]
    fpr = sets.groupby("policy")[fcols].mean()
    stab = stability_table(sets).groupby("policy").stability.mean()
    out = pd.DataFrame({"rank_mean": ranks, f"{metric}_mean": pv.mean(), "frac_feat_median": frac,
                        "t_select_s": cost, "stability": stab}).join(fpr).join(
        vs[["mean_diff", "wins", "losses", "p_holm", "noninferior"]])
    out = out[out[f"{metric}_mean"].notna()]
    out.attrs.update(friedman_stat=stat, friedman_p=p, n_datasets=len(pv), cd=nemenyi_cd(pv.shape[1], len(pv)))
    return out.sort_values("rank_mean")


def truth_table(sets):
    s = sets.dropna(subset=["prec_signal"]) if "prec_signal" in sets else pd.DataFrame()
    if s.empty:
        return s
    cols = [c for c in ("k", "fdp", "prec_signal", "rec_inf", "rec_signal", "fpr_rand", "fpr_shad", "fpr_block", "fpr_ko")
            if c in s]
    return s.groupby("policy")[cols].mean()


# ---------------------------------------------------------------- extensiones (limitaciones 1-6)
def bootstrap_ci(d, B=10000, stat=np.mean, alpha=0.05, seed=0):
    """IC percentil por bootstrap sobre datasets (la unidad de inferencia) de un estadístico de las diferencias d."""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) < 3:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    bs = np.array([stat(d[rng.integers(0, len(d), len(d))]) for _ in range(B)])
    return float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def diff_table(pv, ref, B=5000):
    """Δ vs ref por política con IC95% bootstrap de la media y de la mediana."""
    rows = []
    for c in pv.columns:
        if c == ref:
            continue
        d = (pv[c] - pv[ref]).values
        lo, hi = bootstrap_ci(d, B)
        mlo, mhi = bootstrap_ci(d, B, np.median)
        rows.append(dict(policy=c, n=len(d), mean_diff=d.mean(), ci_lo=lo, ci_hi=hi,
                         median_diff=np.median(d), med_lo=mlo, med_hi=mhi))
    return pd.DataFrame(rows).set_index("policy").sort_values("mean_diff", ascending=False)


def delta_sensitivity(pv, ref="ALL", deltas=(0.0, 0.005, 0.01, 0.02)):
    """Qué políticas son no-inferiores a ref para distintos márgenes δ (Wilcoxon unilateral + Holm por δ)."""
    out = {}
    for dl in deltas:
        v = vs_reference(pv, ref, dl).set_index("policy")
        out[f"noninf_d{dl}"] = v["noninferior"]
        out[f"p_d{dl}"] = v["p_noninf_holm"]
    return pd.DataFrame(out).sort_index()


def dataset_meta(out_dir):
    fs = glob.glob(os.path.join(out_dir, "meta_*.json"))
    return pd.DataFrame([pd.read_json(f, typ="series") for f in fs]).set_index("dataset") if fs else pd.DataFrame()


def meta_regression(res, sets, out_dir, model="xgb", policy="CTRL_VOTE_MAJ", ref="ALL", metric="auroc"):
    """EXPLORATORIO. ΔAUROC(policy - ref) ~ log n + log p + p/n + minoría + fracción de ruido estimada, con
    intercepto aleatorio por dataset sobre las observaciones por (rep, fold). Devuelve (tabla de coeficientes, n)."""
    import statsmodels.formula.api as smf
    meta = dataset_meta(out_dir)
    if meta.empty:
        return pd.DataFrame(), 0
    r = res[res.model == model]
    a = r[r.policy == policy].set_index(["dataset", "rep", "fold"])[metric]
    b = r[r.policy == ref].set_index(["dataset", "rep", "fold"])[metric]
    d = (a - b).dropna().rename("delta").reset_index()
    rej = sets[sets.policy == "REJECTED"].assign(noise_frac=lambda s: s.k / s.p).groupby("dataset").noise_frac.mean()
    d = d.join(meta, on="dataset").join(rej, on="dataset").dropna()
    if d.dataset.nunique() < 8:
        return pd.DataFrame(), d.dataset.nunique()
    d["log_n"], d["log_p"] = np.log(d.n), np.log(d.p)
    d["p_over_n"], d["minor"] = d.p / d.n, d.minority
    covs = [c for c in ("log_n", "log_p", "p_over_n", "minor", "noise_frac") if d[c].std() > 1e-9]
    for c in covs:
        d[c] = (d[c] - d[c].mean()) / d[c].std()
    try:
        m = smf.mixedlm("delta ~ " + " + ".join(covs), d, groups=d["dataset"]).fit(reml=True)
    except Exception:  # noqa: BLE001  (matriz singular / no convergencia)
        return pd.DataFrame(), d.dataset.nunique()
    ci = m.conf_int()
    t = pd.DataFrame({"coef": m.params, "se": m.bse, "ci_lo": ci[0], "ci_hi": ci[1], "p": m.pvalues})
    return t.drop(index="Group Var", errors="ignore"), d.dataset.nunique()


def fpr_vs_fdp(sets):
    """Calibración de los proxies de FPR (rand/shad/block/ko) frente al FDP real en sintéticos con verdad conocida.
    Spearman (sobre políticas x datasets) y error medio |proxy - FDP|."""
    s = sets.dropna(subset=["fdp"]) if "fdp" in sets else pd.DataFrame()
    s = s[~s.policy.isin(["ALL", "REJECTED"])] if len(s) else s
    rows = []
    for c in ("fpr_rand", "fpr_shad", "fpr_block", "fpr_ko"):
        if c not in s:
            continue
        g = s.groupby(["dataset", "policy"])[[c, "fdp"]].mean().dropna()
        if len(g) > 5:
            rho = stats.spearmanr(g[c], g["fdp"])
            rows.append(dict(proxy=c, n=len(g), spearman=rho.statistic, p=rho.pvalue,
                             mae=float((g[c] - g["fdp"]).abs().mean()), bias=float((g[c] - g["fdp"]).mean())))
    return pd.DataFrame(rows).set_index("proxy") if rows else pd.DataFrame()


def ablation_table(res, sets, model="xgb", ref="CTRL_VOTE_MAJ", metric="auroc"):
    """Δ de cada ablación del protocolo frente a la política completa `ref`, con IC bootstrap, k y FPR."""
    pol = [ref] + sorted(c for c in res.policy.unique() if c.startswith("ABL_"))
    pv = pivot(res, model, metric, pol)
    if ref not in pv.columns or pv.shape[1] < 2:
        return pd.DataFrame()
    t = diff_table(pv, ref)
    g = sets[sets.policy.isin(pol)].groupby("policy").agg(k=("k", "mean"), fpr_shad=("fpr_shad", "mean"))
    return t.join(g)


def default_vs_tuned(res, base_models=("logreg", "knn", "xgb", "mlp"), ref="ALL", metric="auroc", policies=None):
    """Para cada política, Δ vs ref con el modelo por defecto y con su versión afinada (solo datasets/folds comunes)."""
    rows = []
    for m in base_models:
        mt = m + "_t"
        if mt not in set(res.model):
            continue
        tuned = pivot(res, mt, metric, policies, min_cov=0.0)
        if ref not in tuned.columns:
            continue
        default = pivot(res, m, metric, list(tuned.columns), min_cov=0.0)
        common = tuned.index.intersection(default.index)
        for c in tuned.columns:
            if c == ref:
                continue
            dd = (default.loc[common, c] - default.loc[common, ref]).values
            dt = (tuned.loc[common, c] - tuned.loc[common, ref]).values
            rows.append(dict(model=m, policy=c, n=len(common), d_default=dd.mean(), d_tuned=dt.mean(),
                             gap=dt.mean() - dd.mean(), p_wilcoxon_diff=(
                                 stats.wilcoxon(dt - dd).pvalue if np.any(dt != dd) and len(common) > 5 else np.nan)))
    return pd.DataFrame(rows)


def maxn_sensitivity(res_sub, res_full, model="xgb", ref="ALL", metric="auroc", policies=None):
    """Compara Δ(política - ref) con submuestreo a max_n pequeño (res_sub) vs max_n completo (res_full), mismos datasets."""
    a = pivot(res_sub, model, metric, policies, min_cov=0.0)
    b = pivot(res_full, model, metric, policies, min_cov=0.0)
    common = a.index.intersection(b.index)
    rows = []
    for c in a.columns.intersection(b.columns):
        if c == ref or ref not in a or ref not in b:
            continue
        da = (a.loc[common, c] - a.loc[common, ref]).values
        db = (b.loc[common, c] - b.loc[common, ref]).values
        rows.append(dict(policy=c, n_datasets=len(common), d_sub=da.mean(), d_full=db.mean(), gap=da.mean() - db.mean(),
                         spearman_ds=stats.spearmanr(da, db).statistic if len(common) > 3 else np.nan))
    return pd.DataFrame(rows).set_index("policy") if rows else pd.DataFrame()


# ---------------------------------------------------------------- Paper B: confirmatory analysis (B1-B5)
def bayes_signed_rank(d, rope=0.01, n_samples=5000, s=0.5, seed=0):
    """Bayesian signed-rank test (Benavoli et al. 2014/2017) on per-dataset differences ``d = a - b``.

    Dirichlet-process posterior with a prior pseudo-observation at 0 of weight ``s``. Returns the posterior mean of the
    probabilities that the (Walsh-average) difference is < -rope (``p_left``: b better), inside the ROPE (``p_rope``) or
    > rope (``p_right``: a better), and the fraction of posterior samples in which each region is the most probable."""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) < 2:
        return dict(p_left=np.nan, p_rope=np.nan, p_right=np.nan, win_left=np.nan, win_rope=np.nan, win_right=np.nan)
    z = np.concatenate([[0.0], d])
    avg = (z[:, None] + z[None, :]) / 2
    masks = [avg < -rope, np.abs(avg) <= rope, avg > rope]
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.concatenate([[s], np.ones(len(d))]), size=n_samples)
    theta = np.stack([np.einsum("mi,ij,mj->m", w, m.astype(float), w) for m in masks], axis=1)
    wins = np.bincount(theta.argmax(1), minlength=3) / n_samples
    return dict(p_left=theta[:, 0].mean(), p_rope=theta[:, 1].mean(), p_right=theta[:, 2].mean(),
                win_left=wins[0], win_rope=wins[1], win_right=wins[2])


def _rename_bayes(b):
    """Name the Bayesian regions for ``d = policy - reference``: left = reference better, right = policy better."""
    return {k.replace("left", "ref_better").replace("right", "policy_better"): v for k, v in b.items()}


def pairwise_vs(res, model, ref, policies, metric="auroc", rope=0.01, strata=None, B=2000):
    """B2: each policy against ``ref`` on the datasets where both have results (a failed baseline does not shrink the
    others' sample). ``strata`` is an optional Series dataset -> label that adds per-stratum rows. Wilcoxon two-sided,
    Holm over the policies of each stratum, bootstrap CI of the mean difference and Bayesian signed-rank test.
    ``d = policy - ref`` (positive: the policy is better than the reference)."""
    t = res[res.model == model].groupby(["dataset", "policy"])[metric].mean().unstack()
    groups = {"all": t.index}
    if strata is not None:
        for lab in sorted(set(strata.dropna())):
            groups[str(lab)] = t.index.intersection(strata[strata == lab].index)
    rows = []
    for gname, idx in groups.items():
        for c in policies:
            if c == ref or c not in t or ref not in t:
                continue
            d = (t.loc[idx, c] - t.loc[idx, ref]).dropna()
            if len(d) < 5:
                continue
            p = stats.wilcoxon(d, zero_method="zsplit").pvalue if np.any(d != 0) else 1.0
            lo, hi = bootstrap_ci(d.values, B)
            rows.append(dict(stratum=gname, policy=c, n=len(d), mean_diff=d.mean(), ci_lo=lo, ci_hi=hi,
                             median_diff=d.median(), wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                             losses=int((d < 0).sum()), p_wilcoxon=p, **_rename_bayes(bayes_signed_rank(d.values, rope))))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = out.groupby("stratum").p_wilcoxon.transform(lambda s: holm(s.values))
    return out


def noninferiority_by_model(res, policy, ref="ALL", models=("logreg", "knn", "xgb", "mlp"), metric="auroc", delta=0.01,
                            B=5000):
    """B1: H0 'policy is worse than ref by more than delta', one-sided Wilcoxon on per-dataset differences, Holm over
    models. ``noninferior`` is True when the adjusted p < 0.05; ``ci_lo`` is the bootstrap 95% lower bound of the mean."""
    rows = []
    for m in models:
        pv = pivot(res, m, metric, [policy, ref], min_cov=0.0)
        if policy not in pv or ref not in pv or len(pv) < 5:
            continue
        d = (pv[policy] - pv[ref]).values
        p = stats.wilcoxon(d + delta, alternative="greater", zero_method="zsplit").pvalue
        lo, hi = bootstrap_ci(d, B)
        rows.append(dict(model=m, n=len(d), mean_diff=d.mean(), median_diff=float(np.median(d)), ci_lo=lo, ci_hi=hi,
                         p_noninf=p, wins=int((d > 0).sum()), losses=int((d < 0).sum())))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_noninf_holm"] = holm(out.p_noninf.values)
        out["noninferior"] = out.p_noninf_holm < 0.05
    return out


def time_ratio(sets, policies, ref):
    """B3: geometric mean over datasets of t_select(policy) / t_select(ref), with the bootstrap CI of the log-ratio."""
    t = sets.groupby(["dataset", "policy"]).t_select.mean().unstack()
    rows = []
    for c in policies:
        if c == ref or c not in t or ref not in t:
            continue
        r = (t[c] / t[ref]).replace([np.inf, -np.inf], np.nan).dropna()
        r = r[r > 0]
        if len(r) < 5:
            continue
        lo, hi = bootstrap_ci(np.log(r.values), 2000)
        rows.append(dict(policy=c, n=len(r), time_ratio_gmean=float(np.exp(np.log(r).mean())),
                         ci_lo=float(np.exp(lo)), ci_hi=float(np.exp(hi)), t_select_median_s=float(t[c].median())))
    return pd.DataFrame(rows).set_index("policy") if rows else pd.DataFrame()


def pareto_front(tab, maximize=(), minimize=(), tol=None):
    """Non-dominated rows of ``tab`` (index = policy): no other row is at least as good in every objective and strictly
    better in one. ``tol`` (dict objective -> margin) turns this into epsilon-dominance: a row dominates another only if
    it is not worse by more than the margin in any objective and better by more than the margin in at least one, so
    differences below the margin (noise) do not decide the front. Rows with a missing objective are never on the front."""
    cols = list(maximize) + list(minimize)
    sign = np.array([1.0] * len(maximize) + [-1.0] * len(minimize))
    eps = np.array([(tol or {}).get(c, 0.0) for c in cols], float)
    v = tab[cols].to_numpy(float) * sign
    ok = ~np.isnan(v).any(1)
    front = np.zeros(len(tab), bool)
    for i in np.where(ok)[0]:
        dom = ok & np.all(v >= v[i] - eps, axis=1) & np.any(v > v[i] + eps, axis=1)
        dom[i] = False
        front[i] = not dom.any()
    return pd.Series(front, index=tab.index, name="pareto")


def replicability(pv_dev, pv_blind, ref, policies=None, B=5000):
    """B4: per policy, mean difference vs ``ref`` in development and in the blind collection, whether the blind mean
    falls inside the development bootstrap CI, and the shrinkage (blind / dev). Returns ``(table, summary)`` where
    ``summary`` has the Spearman correlation between the two sets of differences and the winner's-curse gap (mean
    development advantage minus mean blind advantage of the 3 best policies in development)."""
    cols = [c for c in (policies or pv_dev.columns) if c in pv_dev and c in pv_blind and c != ref]
    rows = []
    for c in cols:
        dd = (pv_dev[c] - pv_dev[ref]).dropna().values
        db = (pv_blind[c] - pv_blind[ref]).dropna().values
        if len(dd) < 5 or len(db) < 5:
            continue
        lo, hi = bootstrap_ci(dd, B)
        blo, bhi = bootstrap_ci(db, B)
        rows.append(dict(policy=c, n_dev=len(dd), n_blind=len(db), d_dev=dd.mean(), dev_lo=lo, dev_hi=hi,
                         d_blind=db.mean(), blind_lo=blo, blind_hi=bhi, blind_in_dev_ci=bool(lo <= db.mean() <= hi),
                         shrinkage=db.mean() / dd.mean() if abs(dd.mean()) > 1e-4 else np.nan))
    t = pd.DataFrame(rows).set_index("policy") if rows else pd.DataFrame()
    summ = {}
    if len(t) >= 4:
        summ["spearman_dev_blind"] = float(stats.spearmanr(t.d_dev, t.d_blind).statistic)
        top = t.sort_values("d_dev", ascending=False).head(3)
        summ["winners_curse_gap_top3"] = float(top.d_dev.mean() - top.d_blind.mean())
        summ["top3"] = ",".join(top.index)
    return t, summ


def fdp_summary(sets, policies=None, targets=(0.05, 0.10, 0.20), B=2000):
    """B5: FDP on synthetic scenarios with known truth: mean per dataset, bootstrap CI over datasets and the share of
    datasets with FDP <= each target."""
    s = sets.dropna(subset=["fdp"]) if "fdp" in sets else pd.DataFrame()
    if s.empty:
        return pd.DataFrame()
    g = s.groupby(["policy", "dataset"]).fdp.mean().reset_index()
    rows = []
    for pol, h in g.groupby("policy"):
        if policies and pol not in policies:
            continue
        lo, hi = bootstrap_ci(h.fdp.values, B)
        rows.append(dict(policy=pol, n_datasets=len(h), fdp_mean=h.fdp.mean(), ci_lo=lo, ci_hi=hi,
                         **{f"share_fdp_le_{t}": float((h.fdp <= t).mean()) for t in targets}))
    return pd.DataFrame(rows).set_index("policy").sort_values("fdp_mean")

