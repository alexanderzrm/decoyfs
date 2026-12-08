"""Configuración por nivel (compartida por el notebook y run_benchmark.py)."""
from __future__ import annotations

POL_TUNED = ["ALL", "CTRL_VOTE_MAJ", "FIXK_25", "CVK_1SE", "BORDA_MATCH", "BORUTA", "NABFS"]
POL_EXT = ["ALL", "CTRL_VOTE_MAJ", "CTRL_BLOCK_VOTE_MAJ", "KO_BORDA_q10", "CVK_1SE", "FIXK_25", "BORUTA", "NABFS"]

# Extensiones que abordan las limitaciones 1-5 (ablaciones, baselines, controles con dependencia, modelos
# afinados y de fundación). La limitación 6 (max_n) se evalúa con una corrida aparte sobre MAXN_SENS.
EXT = dict(
    ablations=True, baselines=["BORUTA", "NABFS"], boruta_iter=25, boruta_budget=240.0, nabfs_boot=20, pass2=True,
    model_plan=[dict(models=["logreg_t", "knn_t", "xgb_t", "mlp_t"], policies=POL_TUNED, reps=[0], max_p=1000),
                dict(models=["realmlp"], policies=POL_EXT, reps=[0], max_p=500)],
)

TIER_CFG = {
    "smoke": dict(n_splits=3, n_repeats=1, max_n=5000),
    "laptop": dict(n_splits=5, n_repeats=2, max_n=15000),
    "full": dict(n_splits=5, n_repeats=2, max_n=15000, stab_B=5, **EXT),
}

# Paper B: benchmark with the extended baselines (bench/baselines.py). The heavy ones run only in repetition 0.
BL_LIGHT = ["MRMR_CVK", "ANOVA_CVK", "MI_CVK", "FCBF", "CFS", "LASSO_CV", "ENET_CV", "STABSEL", "RFE_CV", "SHAP_CVK",
            "KNOCKOFF_LASSO"]
BL_HEAVY = ["MULTISURF_CVK", "PERMIMP", "BORUTAPY", "BORUTASHAP", "LASSONET", "STG"]
TIER_CFG["paper_b"] = dict(
    n_splits=5, n_repeats=2, max_n=15000, stab_B=5, pass2=True,
    baselines=["BORUTA", "NABFS"] + BL_LIGHT + BL_HEAVY, baselines_heavy=BL_HEAVY,
    boruta_iter=25, boruta_budget=240.0, nabfs_boot=20,
)
SENS_MAXN = (3000, 10000)
# Phase 5 pilot (development data only): target-FDP policies vs CTRL_VOTE_MAJ / CTRL_STAB.
TIER_CFG["fdp_pilot"] = dict(
    n_splits=5, n_repeats=2, max_n=15000, stab_B=5, fdp_q=[0.05, 0.10, 0.20], fdp_B=8,
    eval_policies=["ALL", "CTRL_VOTE_MAJ", "CTRL_STAB"] + [f"CTRL_{m}_q{q}" for m in ("TD8", "TD4") for q in ("05", "10", "20")])
SENS_CFG = dict(n_splits=5, n_repeats=2)
TIER_CFG["fdp_pilot_real"] = {**TIER_CFG["fdp_pilot"], "n_repeats": 1}

# Phase 6 (development data only): pi0 correction, matched averaging and decoy families for the target-FDP mode.
# Policies are named CTRL_TD4{variant}{family}_q{q}: variant "" | M | PI | MPI, family "" (Shadow) | _BLK | _GKO.
FDP_Q = ("05", "10", "20")
TD_ABL_VARIANTS = ["", "M", "PI", "MPI"]
TD_ABL_FAMILIES = {"shadow": "", "block": "_BLK", "gknock": "_GKO"}


def td_policies(variants, tags, draws=(4,)):
    return [f"CTRL_TD{n}{v}{t}_q{q}" for n in draws for v in variants for t in tags for q in FDP_Q]


TIER_CFG["td_ablation"] = dict(
    n_splits=5, n_repeats=2, max_n=15000, stab_B=5, fdp_q=[0.05, 0.10, 0.20], fdp_draws=[4],
    fdp_decoys=list(TD_ABL_FAMILIES), fdp_variants=TD_ABL_VARIANTS, fdp_ko=False,
    eval_policies=["ALL", "CTRL_VOTE_MAJ", "CTRL_STAB"] + td_policies(TD_ABL_VARIANTS, TD_ABL_FAMILIES.values()))
TIER_CFG["td_ablation_real"] = {**TIER_CFG["td_ablation"], "n_repeats": 1}
# B6: new-seed synthetic scenarios (names synNN_sK), Shadow decoys, variants decided in Lock 2.
TIER_CFG["b6_newseed"] = dict(
    n_splits=5, n_repeats=2, max_n=15000, stab_B=5, fdp_q=[0.05, 0.10, 0.20], fdp_draws=[4],
    fdp_decoys=["shadow"], fdp_variants=["", "PI"], fdp_ko=False,
    eval_policies=["ALL", "CTRL_VOTE_MAJ", "CTRL_STAB"] + td_policies(["", "PI"], [""]))
