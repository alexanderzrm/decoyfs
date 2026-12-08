"""Choose the method of every module, and plug in your own. See docs/extending.md for each contract."""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

import decoyfs
from decoyfs import DecoySelector, compare_selectors

X, y = make_classification(n_samples=500, n_features=30, n_informative=5, n_redundant=0, random_state=0)

print(decoyfs.list_modules())

# 1) Custom pieces, registered once and then used by name -------------------------------------------------------
decoyfs.register_control("gauss", lambda Z, rng: rng.standard_normal((Z.shape[0], 10)))
decoyfs.register_ranker("mean_gap", lambda Z, y: np.abs(Z[y == 1].mean(0) - Z[y == 0].mean(0)))
decoyfs.register_confirmation(
    "median_decoy", lambda scores, idx, alpha, controls: {r: s[idx["real"]] > np.median(s[idx["shad"]])
                                                          for r, s in scores.items()})

sel = DecoySelector(
    preprocessor="standard",                     # 1 preprocessing
    controls=("random", "shadow", "gauss"),      # 2 controls
    rankers=("anova", "rf", "mean_gap"),         # 3 rankers
    confirmation="beat_decoys",                  # 4 confirmation   (try "median_decoy")
    aggregation="zmean",                         # 5 aggregation
    policy="majority",                           # 6 policy
).fit(X, y)
print("selected:", np.where(sel.support_)[0])

# 2) Compare against anything: names, functions, scikit-learn selectors, any classifier, any metric -----------------
df = compare_selectors(
    X, y,
    selectors={"all": "all", "decoyfs": sel, "fixed_k": "fixed_k", "kbest": SelectKBest(f_classif, k=5),
               "mine": lambda Z, y: np.argsort(-f_classif(Z, y)[0])[:5]},
    model=SVC(probability=True),
    metrics={"auroc": lambda yt, P: roc_auc_score(yt, P[:, 1]),
             "acc": lambda yt, P: float((P.argmax(1) == yt).mean())},
    cv=3,
)
print(df.groupby("selector")[["n_selected", "auroc", "acc"]].mean().round(3))
