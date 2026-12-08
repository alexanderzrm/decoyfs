# Target-FDP selection (`decoyfs.fdp`, experimental)

`decoyfs.fdp` selects the largest feature set whose estimated false-discovery proportion (FDP) is at most a target `q`.
The estimate is a target-decoy count over Shadow copies. It is an **empirical calibration**, not a formal FDR guarantee.

## Recommended: `select_pooled`

```python
from decoyfs import fdp

# real_list[b]   : scores of the p real features in decoy draw b
# shadow_list[b] : scores of the Shadow columns in draw b (M copies of the p features, concatenated)
selected = fdp.select_pooled(real_list, shadow_list, q=0.10)   # integer indices into the real features
```

Features are ranked by their mean score over draws. For a threshold `t` the FDP estimate is
`(1 + D(t)) / (M * R(t))`, where `D(t)` is the number of pooled Shadow columns with score `>= t`, `M` the number of
Shadow copies pooled across draws and `R(t)` the number of real features with mean score `>= t`. The function returns
the largest set whose estimate is `<= q`. The estimate is conservative: it assumes every feature is null (pi0 = 1) and
averages scores across draws.

In the benchmark harness the policy names are `CTRL_TD8_q05/10/20` (eight draws) and `CTRL_TD4_q05/10/20` (first four draws);
enable them with the `fdp_q`, `fdp_draws` and `eval_policies` configuration keys (see the `fdp_pilot` preset).

## pi0, matched averaging and decoy families

- `pi0="storey"` (or a float) multiplies the estimate by an estimate of the share of null features: empirical p-values
  of the real mean scores against the pooled decoy scores, `pi0 = min(1, (1 + #{p_j > lam}) / (p (1 - lam)))`, with
  `lam = 0.5`; policy suffix `PI`. It lets the set grow when many features are signal.
- `matched=True` averages the copies of each feature over draws, so the decoy null has the same averaging as the real
  mean score; policy suffix `M`. It can be anticonservative with few draws; the ablation decides whether to use it.
- Decoy family: Shadow (default), `block` (Block-Shadow, `_BLK`) or `gknock` (Gaussian knockoffs, `_GKO`, p <= 2000; the
  most conservative family). Policy names: `CTRL_TD4{PI|M|MPI}{_BLK|_GKO}_q10`.
- All variants are empirical calibrations without a formal FDR guarantee.

## Development-data pilot

On 16 synthetic scenarios with known truth, `CTRL_TD4_q10` had a mean FDP of 0.05 and met FDP <= q in 88 % of
scenarios. On 19 real datasets its AUROC was within a +-0.01 ROPE of `CTRL_VOTE_MAJ` for four downstream models with
probability 0.70-0.99. It keeps more features than `CTRL_VOTE_MAJ`, is not more stable than `CTRL_STAB`, and costs about
4x (`TD4`) to 9x (`TD`) the selection time of `CTRL_VOTE_MAJ`. Use it when you need an
explicit, calibrated false-discovery dial; use `CTRL_VOTE_MAJ` or `CTRL_STAB` when you need the best trade-off between
size and accuracy.

## Negative result: knockoff+ and e-BH with permutation copies

`select_knockoff`, `knockoff_evalues`, `ebh`, `select_ebh` and `select_mean_w` apply knockoff+ and e-BH to the paired
statistic `W_j = score(real j) - score(Shadow copy of j)`. Permutation copies are not knockoffs, so `W` is not
flip-sign for features correlated with the signal, and knockoff+ cannot select fewer than `1/q` features. In the pilot
they fell back to the minimum set size in 86-100 % of folds on synthetic data and selected nearly everything or
nothing on real data. They are kept for reproducibility and as a documented negative result.
