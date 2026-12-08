# Changelog

## 0.2.0 - 2026-12-07

- **Logo.** DecoyFS logo (light and dark variants) in `docs/logo`; shown in the GUI header (variant follows the theme, including when the theme is switched from the menu without reloading) and used as the page/sidebar icon. `decoyfs.ico` ships in `decoyfs/app/assets` and the Windows installer uses it for the desktop shortcut.

- **GUI upgrade.** Light/dark teal theme; per-method help panel with a short explanation and an example illustration for every method of every module; two or more classifiers per run; Plotly charts with axes fitted to the data (performance with error bars, ROC/PR, calibration, confusion matrices, fold-by-fold boxplots, votes, decoy thresholds, stability, strategy overlap and more) and a per-chart download (HTML/PNG/SVG); download center for the final dataset (original or encoded columns, any strategy or vote threshold, optional extra columns; CSV/Excel) and a configurable ZIP package. New `decoyfs.app.export` and `decoyfs.app.plots`; `AnalysisConfig.models` replaces `model`; `make_dataset`, `vote_subset`. The `gui` extra now includes `plotly` and `kaleido`. R: `decoy_select(models = ...)`, `decoy_dataset()`, `res$predictions`.

- **Graphical interface and R wrapper.** New `decoyfs.app` subpackage: `service.py` (data reading, automatic encoding of categorical variables, pre-run warnings, analysis, report writer; no UI dependency), `gui.py` (Streamlit) and the `decoyfs-gui` command; new `gui` extra. New R package `R/decoyfsr` (reticulate wrapper: `decoyfs_install`, `decoy_profile`, `decoy_select`, `decoy_report`, `decoy_gui`, `decoyfs_modules`) and a one-click Windows installer in `installers/windows`. See `docs/gui.md`.

- **Fully modular pipeline.** Each of the nine modules (preprocessing, decoy controls, rankers, confirmation, aggregation, policy, comparators, downstream models, metrics) has a registry of methods and accepts a built-in by name or a user-supplied function/class, with documented and validated input/output contracts. Defaults and results are unchanged.
- New `DecoySelector` parameters (appended; defaults reproduce 0.1.x): `preprocessor`, `confirmation`, `aggregation`, `stability_rule`. `controls` and `rankers` also accept inline custom methods.
- New registries and functions: `register_preprocessor`, `register_control`, `register_confirmation`, `register_aggregator`, `register_stability`, `register_comparator`, `register_model`, `register_metric` (each with `unregister_*` and `list_*`), `make_selector`, `list_modules`.
- New `ExternalSelector`: wrap any function `fn(Z, y) -> indices/mask` or scikit-learn selector as a comparator.
- `compare_selectors` accepts names, functions and scikit-learn selectors, classifier instances as `model`, custom `metrics` and a `preprocessor` for the no-selection reference.
- `FixedKSelector`, `CVKSelector`, `BorutaSelector` and `NABFSSelector` gain a `preprocessor` parameter.
- New modules `decoyfs.registry` and `decoyfs.stages`; new example `examples/custom_modules.py`; `docs/extending.md` rewritten.

- **Target-FDP selection (`decoyfs.fdp`, experimental).** `select_pooled` chooses the largest feature set whose target-decoy estimate of the false-discovery proportion, computed from pooled Shadow copies over several decoy draws, is at most `q`. It is an empirical calibration without a formal FDR guarantee. `select_knockoff`, `knockoff_evalues`, `ebh`, `select_ebh` and `select_mean_w` are included as documented negative results: with permutation copies (not knockoffs) they fall back to the minimum set size in most folds. See `docs/target_fdp.md`.
- Benchmark harness: new `fdp_q`, `fdp_B` and `eval_policies` configuration keys; policies `CTRL_TD_q*`, `CTRL_TD4_q*`, `CTRL_KO_q*`, `CTRL_EBH_q*`; presets `fdp_pilot` and `fdp_pilot_real`; extended baselines and the `paper_b` preset; `--registry` option in `benchmarks/run_benchmark.py` to run a CSV list of OpenML datasets; new `bench.stats` helpers (`bayes_signed_rank` with ROPE, `pairwise_vs`, `noninferiority_by_model`, `time_ratio`, `pareto_front`, `replicability`, `fdp_summary`).
- New optional dependency group `paper-b` for the extended baselines (BorutaPy, BorutaShap, MultiSURF, LassoNet, STG, SHAP).
- Defaults and results of `DecoySelector` are unchanged.

- **Target-FDP extensions (Phase 6).** `fdp.pi0_storey` and the `pi0` (`None`, a float or `"storey"`), `matched` and `lam` arguments of `select_pooled`; new `gknock` control (Gaussian knockoffs as decoys, p <= 2000) in the control registry. Benchmark policies are now named `CTRL_TD{n}{variant}{family}_q{05|10|20}` with variant `""`/`M`/`PI`/`MPI` and family `""` (Shadow)/`_BLK`/`_GKO`; new configuration keys `fdp_draws`, `fdp_decoys`, `fdp_variants`, `fdp_ko`; new presets `td_ablation`, `td_ablation_real` and `b6_newseed`. The pilot policy `CTRL_TD_q*` is now `CTRL_TD8_q*`.
- Seeded synthetic names `synNN_sK` (same generator, seed `42 + 1_000_000 K`) and the `uci-<id>` dataset prefix (UCI repository through `ucimlrepo`, optional `paper-b` extra) in `bench.data`; `--lock` option of `benchmarks/run_benchmark.py` applies the `cfg_overrides` of a frozen protocol file.

- New `DecoySelector.fdp_estimate_`: target-decoy estimates of the false-discovery proportion of the selected set (`min(1, FPR * (p - |S|) / |S|)`), from the Shadow null-pass rate (`"shadow"`) and from the fraction of Shadow copies that the vote policy would keep (`"vote"`). They are empirical estimates without a coverage guarantee; in a simulation study of 1,200 scenarios the vote-based one reached Spearman 0.58 and a mean absolute error of 0.19 against the true FDP.
- New functions `decoyfs.policies.estimate_fdp` and `decoyfs.policies.vote_null_pass`.
- New `benchmarks/calibration_study.py`: the scenario generator and runner of that study.

## 0.1.0

- First public release: `DecoySelector` (Random + Shadow decoys, 7 built-in rankers, `all` / `majority` / `any` / integer / callable vote policies, optional stability filter and Block-Shadow decoys).
- Comparator selectors: `FixedKSelector`, `CVKSelector`, `BorutaSelector` (Boruta-style re-implementation, not `BorutaPy`), `NABFSSelector`; `compare_selectors` helper.
- Registries to add or remove rankers and policies (`register_ranker`, `register_policy`, ...).
- Input validation with actionable errors (`DecoyInputError`).
- `decoyfs.bench`: the benchmark harness behind the paper (74 datasets, 5x2 CV, 4 downstream models, paired statistics).
