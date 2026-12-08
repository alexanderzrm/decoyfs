# Extending DecoyFS: a modular pipeline

Every stage of DecoyFS is a **module** with a registry of methods. You choose the method of each module by *name*
(built-in or registered) or pass your own function/class **inline**. Defaults reproduce the paper exactly.

```python
import decoyfs
decoyfs.list_modules()     # {module: [available methods]}
```

| # | Module | Parameter / entry point | Built-ins | Register with |
|---|--------|------------------------|-----------|---------------|
| 1 | Preprocessing | `DecoySelector(preprocessor=)` | `default`, `standard`, `impute_only` | `register_preprocessor` |
| 2 | Decoy controls | `controls=` | `random`, `shadow`, `block` | `register_control` |
| 3 | Rankers | `rankers=` | `anova`, `mi`, `rf`, `l1lr`, ... | `register_ranker` |
| 4 | Confirmation | `confirmation=` | `beat_decoys`, `quantile`, `max`, `any_control` | `register_confirmation` |
| 5 | Aggregation (+ stability rule) | `aggregation=`, `stability_rule=` | `borda`, `zmean`; `frequency` | `register_aggregator`, `register_stability` |
| 6 | Policy | `policy=` | `majority`, `all`, `any` | `register_policy` |
| 7 | Comparators | `compare_selectors(selectors=)` | `decoyfs`, `fixed_k`, `cv_k`, `boruta`, `nabfs` | `register_comparator`, `ExternalSelector` |
| 8 | Downstream models | `compare_selectors(model=)` | `logreg`, `knn`, `xgb`, `mlp`, ... | `register_model` |
| 9 | Metrics | `compare_selectors(metrics=)` | `auroc`, `prauc`, `bacc`, `f1m`, `logloss` | `register_metric` |

Common rules: a custom method is registered under a **new** name (`overwrite=True` replaces a custom one); built-ins
cannot be replaced or unregistered; `unregister_*` removes custom entries; an unknown name raises an error listing the
available ones; outputs are validated and a violation raises an error that says what shape/type was expected.
Anything passed inline as a function (not a lambda) is registered under its `__name__`; give lambdas as `("name", fn)`.

Data flow per fit (`p` real features, `S` columns of the augmented matrix `[real | decoys]`):

```
raw X (n,p) -> [1 preprocessor] -> Z (n,p') -> [2 controls] -> [Z|decoys] (n,S)
 -> [3 rankers] scores {ranker: (S,)} -> [4 confirmation] {ranker: bool (p',)}
 -> [5 aggregation] votes (p',), consensus (S,) -> [6 policy] indices -> [5 stability rule] -> support_
```

## 1. Preprocessor

A class (or zero-argument factory) with `fit(X) -> self` (raw numeric `X`, may contain NaN), `transform(X) -> (n, len(keep_))`
finite floats, and `keep_` = indices of the input columns that remain. Fitted on training data only.

```python
class MedianPrep:
    def fit(self, X):
        self.med_ = np.nan_to_num(np.nanmedian(X, 0)); self.keep_ = np.where(np.nanstd(X, 0) > 0)[0]; return self
    def transform(self, X):
        return np.where(np.isnan(X), self.med_, X)[:, self.keep_].astype(np.float32)

decoyfs.register_preprocessor("median", MedianPrep)
DecoySelector(preprocessor="median")        # or preprocessor=MedianPrep (class) / MedianPrep() (instance)
```

## 2. Decoy control

`fn(Z, rng) -> block`: `Z` is the preprocessed matrix `(n, p')` float32, `rng` a seeded `numpy.random.Generator`; return
a finite `(n, m)` array, `m >= 1`, **independent of `y`** and scaled like the real columns. Optionally declare
`n_random`, `shadow_reps`, `block_thr` or `seed` to receive them. `rule` is how real features must beat it:
`"max"` (best decoy) or `"quantile"` (`1 - alpha` quantile).

```python
register_control("gauss", lambda Z, rng: rng.standard_normal((Z.shape[0], 10)), rule="quantile")
DecoySelector(controls=("random", "shadow", "gauss"))     # report_ gets frac_beat_gauss
DecoySelector(controls=("random", ("noise", fn)))         # inline
```

## 3. Ranker

`fn(X, y) -> scores`: one finite score per column of `X` (higher = more relevant). `X` is the augmented matrix
(including decoys); `y` are integer class codes. Rankers that raise are skipped with a warning (`ranker_errors_`).
`register_ranker(name, fn, takes_ctx=True)` passes a context (`ctx.X, ctx.y, ctx.k, ctx.seed, ctx.dev`).

```python
register_ranker("mean_gap", lambda X, y: np.abs(X[y == 1].mean(0) - X[y == 0].mean(0)))
DecoySelector(rankers=("anova", "rf", "mean_gap"))        # or pass the function inline
```

## 4. Confirmation rule

`fn(scores, idx, alpha, controls) -> {ranker: bool array (p',)}`. `scores[r]` has one value per augmented column;
`idx["real"]` selects the real features and `idx["rand"]`, `idx["shad"]` (or a custom control's key) its decoy block.
Return, for **every** ranker, which real features it confirms; these become the votes.

```python
def beats_median_decoy(scores, idx, alpha, controls):
    return {r: s[idx["real"]] > np.median(s[idx["shad"]]) for r, s in scores.items()}

register_confirmation("median_decoy", beats_median_decoy)
DecoySelector(confirmation="median_decoy")                # or confirmation=beats_median_decoy
```

## 5. Aggregation and stability rule

Aggregator: `fn(scores, idx, confirmed) -> (votes, consensus)`; `votes` int `(p',)`, `consensus` float over **all** `S`
augmented columns (decoys included: it feeds `null_pass_rate_` and the fallback). Helpers: `decoyfs.stages.consensus_borda`,
`consensus_zmean`. Stability rule (only if `stability_B > 0`): `fn(freq, pi) -> indices or mask`, `freq[j]` being the fraction
of subsamples that selected feature `j`.

```python
from decoyfs.stages import consensus_borda
def weighted(scores, idx, confirmed):
    w = {"rf": 2.0}
    votes = sum(w.get(r, 1.0) * c for r, c in confirmed.items())
    return np.round(votes).astype(int), consensus_borda(scores)

register_aggregator("weighted", weighted)
DecoySelector(aggregation="weighted", stability_B=20, stability_rule=lambda freq, pi: freq >= 0.8)
```

The FDP estimate (`fdp_estimate_`) is only defined for the default confirmation and the `borda`/`zmean` aggregators;
otherwise it is `NaN`.

## 6. Policy

`fn(votes, n_rankers, consensus) -> indices or boolean mask` over the real features (`consensus` restricted to real
features). Also accepted: an integer `policy=3` (at least 3 votes) or a callable.

```python
register_policy("strict_or_top5", lambda votes, M, c: (votes == M).nonzero()[0] if (votes == M).any() else c.argsort()[::-1][:5])
```

## 7. Comparators (selection methods) and external methods

Any outside selector can run inside the same folds as DecoyFS. Accepted forms for `compare_selectors(selectors=...)`:

* a registered name: `"decoyfs"`, `"fixed_k"`, `"boruta"`, ...; `"all"`/`None` = no selection;
* a function `fn(Z, y) -> indices or boolean mask` over the columns of `Z` (preprocessed, float32, no NaN; may also declare
  `n_classes` and `seed`);
* a scikit-learn style selector (`SelectKBest`, `RFECV`, `SelectFromModel`...: `fit(Z, y)` + `get_support()`);
* a `BaseSelector` subclass implementing `_select(Z, y, n_classes)` (you get validation, preprocessing and `transform`).

```python
from sklearn.feature_selection import SelectKBest, f_classif
register_comparator("my_top5", lambda Z, y: np.argsort(-f_classif(Z, y)[0])[:5])
df = decoyfs.compare_selectors(X, y, {"all": "all", "decoyfs": "decoyfs", "mine": "my_top5",
                                      "kbest": SelectKBest(f_classif, k=8)})
sel = decoyfs.ExternalSelector(my_function).fit(X, y)     # use it standalone, with .transform / .support_
```

The functions return at least one feature; indices must be unique and in range, a boolean mask must have one entry per column.

## 8. Downstream model

`factory(seed) -> object` with `fit(X, y)` (`X` float32 `(n, d)`, `y` integer codes `0..K-1`) and `predict_proba(X) -> (n, K)`
(columns in code order). A scikit-learn classifier *instance* is also accepted (cloned; `random_state` set per fold).

```python
register_model("svm", SVC(probability=True))
compare_selectors(X, y, selectors, model="svm")           # or model=SVC(probability=True), model=MyClass
```

## 9. Metric

`fn(y_true, proba) -> float` with `y_true` integer codes `(n,)` and `proba` `(n, K)`. Each metric becomes a column.

```python
register_metric("acc", lambda y, P: float((P.argmax(1) == y).mean()))
compare_selectors(X, y, selectors, metrics=["auroc", "acc"])   # or {"name": fn}, or functions
```
