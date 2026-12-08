"""Short explanations and small example figures for every method offered in the graphical app.

The figures are generated on the fly from synthetic data (nothing here uses the user's table) so they follow the light / dark mode.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .plots import pal, style

HELP = {
    "preset": {
        "strict": ("Strict", "Keeps a variable only when every ranking method confirms it.",
                   "Fewest false positives. Choose it when a wrong variable is costly, for example when each variable means an extra lab test."),
        "balanced": ("Balanced", "Keeps a variable when at least half of the ranking methods confirm it.",
                     "The reference setting: a good compromise between missing real signals and keeping noise."),
        "exploratory": ("Exploratory", "Keeps a variable when any single ranking method confirms it.",
                        "Fewest missed signals but more noise gets in. Useful for a first look at a new dataset."),
    },
    "ranker": {
        "anova": ("ANOVA F-test", "Compares the average of a measurement between outcome groups, relative to how spread out it is.",
                  "Fast and easy to read. Finds measurements whose group averages differ; it misses curved or interaction effects."),
        "chi2q": ("Chi-square (binned)", "Cuts each measurement into ranges and checks whether the outcome mix changes between ranges.",
                  "Catches non-linear patterns such as 'risk rises only at high values'. Coarser than the other methods."),
        "l1lr": ("L1 logistic regression", "Fits a prediction model that is pushed to switch useless measurements off (coefficient = 0).",
                 "Considers all measurements together, so it drops redundant ones. Assumes roughly linear effects."),
        "mi": ("Mutual information", "Measures how much knowing a measurement reduces the uncertainty about the outcome.",
               "Detects any kind of relationship, including curved ones that correlation would miss. Needs enough samples."),
        "relieff": ("ReliefF", "For each sample, looks at its nearest neighbours of the same and of the other class and rewards measurements that tell them apart.",
                    "Sees interactions between measurements and local patterns. Slower on large tables."),
        "rf": ("Random forest importance", "Builds many decision trees and counts how much each measurement helps them separate the classes.",
               "Handles non-linear effects and interactions without assumptions. Can favour measurements with many distinct values."),
        "xgb_gain": ("XGBoost gain", "Boosted trees: each new tree fixes the errors of the previous ones; the gain adds up how much each measurement improves the fit.",
                     "Strong at complex patterns. Credit is shared among correlated measurements."),
    },
    "control": {
        "random": ("Random probes", "Columns of pure noise added to your table. They show how high a score can get by chance alone.",
                   "A real variable is only trusted if it beats the best noise column. Simple and always applied."),
        "shadow": ("Shadow copies", "Copies of your own columns with the values shuffled between samples: same distribution, no link to the outcome.",
                   "A fairer yardstick than random noise, because it has the same shape (skewed, discrete...) as the real column."),
        "block": ("Block-Shadow", "Like Shadow, but groups of correlated columns are shuffled together so their internal correlation is kept.",
                  "Use when many variables are strongly correlated (for example repeated measurements); it avoids being too lenient."),
    },
    "comparator": {
        "none": ("All features", "No selection: the model gets every variable.",
                 "The baseline. If a selector cannot match it with fewer variables, the selection did not help."),
        "fixed_k": ("Top 25 % by consensus", "Ranks the variables with the same rankers and simply keeps the best quarter.",
                    "Shows what you get from a fixed budget, without any decoy test."),
        "cv_k": ("Size chosen by cross-validation", "Tries several subset sizes and keeps the one with the best validation score.",
                 "A common practical approach. The best size is noisy when there are few samples."),
        "boruta": ("Boruta-style", "Compares each variable with shuffled copies over many random forests; keeps those that win most of the time.",
                   "A well-known all-relevant selector. Slower, forest-based."),
        "nabfs": ("NABFS", "Adds noise columns, repeats the selection on bootstrap samples and keeps the variables chosen most often.",
                  "Emphasises stability across resamples."),
    },
    "model": {
        "logreg": ("Logistic regression", "A weighted sum of the measurements turned into a probability.",
                   "Simple, fast and interpretable. Good default; limited to roughly linear effects."),
        "knn": ("k-nearest neighbours", "Classifies a sample by the majority class of the most similar samples.",
                "No training step; sensitive to irrelevant variables, so it shows the benefit of selection clearly."),
        "xgb": ("Gradient boosting (XGBoost)", "Many small decision trees added one after another, each correcting the previous.",
                "Captures non-linear effects and interactions. Needs more samples to shine."),
        "mlp": ("Neural network (MLP)", "Layers of connected units that learn combinations of the measurements.",
                "Flexible but data-hungry; results vary more between runs."),
    },
    "option": {
        "stability": ("Stability filter", "Repeats the selection on random subsamples and keeps only variables chosen in most of them.",
                      "Removes variables that were picked by luck of the sample. Slower (about 20 extra runs)."),
        "alpha": ("Shadow quantile", "A variable must beat this share of the Shadow scores (1 - alpha). Smaller alpha = stricter.",
                  "0.05 means it must beat the top 5 % of the shuffled copies."),
    },
}


def _fig(theme, height=230, title=None, legend=False):
    fig = style(go.Figure(), theme, title, height=height, legend=legend)
    fig.update_layout(margin=dict(l=40, r=10, t=34 if title else 10, b=55 if legend else 35),
                      title=dict(font=dict(size=13), x=0.02, xanchor="left"),
                      legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="center", x=0.5, bgcolor="rgba(0,0,0,0)"))
    return fig


def _clean(fig, x=None, y=None):
    fig.update_xaxes(showgrid=False, showticklabels=False, title=x)
    fig.update_yaxes(showgrid=False, showticklabels=False, title=y)
    return fig


def _bars(theme, names, vals, mask, title=None, line=None, line_name=None, ylab="score"):
    p = pal(theme)
    fig = _fig(theme, title=title)
    fig.add_trace(go.Bar(x=names, y=vals, marker_color=[p["good"] if m else p["neutral"] for m in mask], hoverinfo="skip"))
    if line is not None:
        fig.add_hline(y=line, line=dict(color=p["bad"], dash="dash"), annotation_text=line_name, annotation_font_color=p["bad"],
                      annotation_position="top right")
    fig.update_yaxes(title=ylab, showticklabels=False, showgrid=False)
    return fig


def _votes(theme, thr):
    v = np.array([7, 7, 6, 5, 4, 3, 2, 1, 1, 0])
    fig = _bars(theme, [f"f{i + 1}" for i in range(10)], v, v >= thr, "Votes from 7 rankers (teal = kept)", ylab="votes")
    fig.add_hline(y=thr - 0.5, line=dict(color=pal(theme)["bad"], dash="dash"), annotation_text=f"needs {thr}",
                  annotation_font_color=pal(theme)["bad"])
    return fig


def _two_classes(rng, n=60, sep=2.0):
    a = rng.normal([0, 0], 0.9, (n, 2))
    b = rng.normal([sep, sep * 0.6], 0.9, (n, 2))
    return a, b


def _anova(theme):
    p, x = pal(theme), np.linspace(-4, 7, 200)
    g = lambda m: np.exp(-((x - m) ** 2) / 2) / np.sqrt(2 * np.pi)  # noqa: E731
    fig = _fig(theme, title="Groups far apart -> large F", legend=True)
    fig.add_trace(go.Scatter(x=x, y=g(0), fill="tozeroy", name="class A", line=dict(color=p["colors"][0])))
    fig.add_trace(go.Scatter(x=x, y=g(3), fill="tozeroy", name="class B", line=dict(color=p["colors"][1])))
    return _clean(fig, "measurement")


def _chi2(theme):
    p = pal(theme)
    z = np.array([[40, 25, 15, 10, 5], [5, 10, 15, 25, 40]])
    fig = _fig(theme, title="Outcome mix shifts by range")
    fig.add_trace(go.Heatmap(z=z, x=["low", "", "mid", "", "high"], y=["class A", "class B"], colorscale=p["scale"], text=z,
                             texttemplate="%{text}", showscale=False))
    return fig.update_xaxes(showticklabels=True, title="measurement range").update_layout(margin=dict(l=65, r=10, t=30, b=45))


def _l1(theme):
    p, lam = pal(theme), np.linspace(0, 1, 60)
    fig = _fig(theme, title="Weak weights shrink to 0 first")
    for i, (c0, kill) in enumerate([(2.0, 0.95), (1.4, 0.75), (0.9, 0.5), (0.5, 0.3), (0.3, 0.15)]):
        fig.add_trace(go.Scatter(x=lam, y=np.clip(c0 * (1 - lam / kill), 0, None), mode="lines", line=dict(color=p["colors"][i % 8], width=2.5), hoverinfo="skip"))
    return _clean(fig, "penalty strength ->", "coefficient")


def _mi(theme):
    p, rng = pal(theme), np.random.default_rng(1)
    x = rng.uniform(-2, 2, 150)
    fig = _fig(theme, title="Curved link: corr ~ 0, MI high")
    fig.add_trace(go.Scatter(x=x, y=x ** 2 + rng.normal(0, 0.3, 150), mode="markers", marker=dict(color=p["good"], size=6), hoverinfo="skip"))
    return _clean(fig, "measurement", "outcome score")


def _relieff(theme):
    p, rng = pal(theme), np.random.default_rng(3)
    a, b = _two_classes(rng, 25, 2.2)
    q = a[0]
    hit = a[1:][np.argmin(((a[1:] - q) ** 2).sum(1))]
    miss = b[np.argmin(((b - q) ** 2).sum(1))]
    fig = _fig(theme, title="Near hit (dashed), near miss")
    fig.add_trace(go.Scatter(x=a[:, 0], y=a[:, 1], mode="markers", marker=dict(color=p["colors"][0], size=7), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=b[:, 0], y=b[:, 1], mode="markers", marker=dict(color=p["colors"][1], size=7), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[q[0], hit[0]], y=[q[1], hit[1]], mode="lines", line=dict(color=p["font"], dash="dash"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[q[0], miss[0]], y=[q[1], miss[1]], mode="lines", line=dict(color=p["font"]), hoverinfo="skip"))
    return _clean(fig, "feature 1", "feature 2")


def _rf(theme):
    p, rng = pal(theme), np.random.default_rng(4)
    a, b = _two_classes(rng, 50, 2.4)
    fig = _fig(theme, title="Splits where classes separate")
    fig.add_trace(go.Scatter(x=a[:, 0], y=a[:, 1], mode="markers", marker=dict(color=p["colors"][0], size=6), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=b[:, 0], y=b[:, 1], mode="markers", marker=dict(color=p["colors"][1], size=6), hoverinfo="skip"))
    fig.add_vline(x=1.2, line=dict(color=p["font"], dash="dash"))
    fig.add_hline(y=0.7, line=dict(color=p["muted"], dash="dot"))
    return _clean(fig, "feature 1", "feature 2")


def _xgb_gain(theme):
    p = pal(theme)
    fig = _fig(theme, title="Gain adds up over trees", legend=True)
    for i, (t, v) in enumerate([("tree 1", [5, 1, 0.2]), ("tree 2", [2, 1.2, 0.2]), ("tree 3", [1, 0.8, 0.1])]):
        fig.add_trace(go.Bar(x=["f1", "f2", "f3"], y=v, name=t, marker_color=p["colors"][i], hoverinfo="skip"))
    fig.update_layout(barmode="stack")
    return fig.update_yaxes(title="gain", showticklabels=False, showgrid=False)


def _random(theme):
    p = pal(theme)
    real = [9, 7, 5.5, 3, 1.5, 1]
    noise = [2.2, 1.8, 1.2, 0.8]
    names = [f"real {i + 1}" for i in range(6)] + [f"noise {i + 1}" for i in range(4)]
    fig = _fig(theme, title="Beat the best noise column")
    fig.add_trace(go.Bar(x=names, y=real + noise, marker_color=[p["good"] if v > 2.2 else p["neutral"] for v in real] + [p["bad"]] * 4, hoverinfo="skip"))
    fig.add_hline(y=2.2, line=dict(color=p["bad"], dash="dash"))
    return fig.update_yaxes(title="score", showticklabels=False, showgrid=False).update_xaxes(showticklabels=False)


def _shadow(theme):
    p, rng = pal(theme), np.random.default_rng(5)
    y = np.repeat([0, 1], 80)
    x = rng.normal(0, 1, 160) + 1.6 * y
    sh = rng.permutation(x)
    fig = make_subplots(rows=1, cols=2, subplot_titles=["real column", "shadow copy"])
    for c, v in enumerate([x, sh]):
        for k in (0, 1):
            fig.add_trace(go.Box(y=v[y == k], marker_color=p["colors"][k], showlegend=False, hoverinfo="skip"), row=1, col=c + 1)
    style(fig, theme, None, height=230, legend=False)
    fig.update_layout(margin=dict(l=40, r=10, t=30, b=20))
    return fig.update_xaxes(showticklabels=False).update_yaxes(showticklabels=False, showgrid=False)


def _block(theme):
    p, rng = pal(theme), np.random.default_rng(6)
    C = np.full((8, 8), 0.45)
    C[:4, :4] = C[4:, 4:] = 0.85
    np.fill_diagonal(C, 1)
    D = np.where(np.kron(np.eye(2), np.ones((4, 4))) > 0, C, 0.0)
    np.fill_diagonal(D, 1)
    fig = make_subplots(rows=1, cols=2, subplot_titles=["original", "block shadow"])
    for c, z in enumerate([C, D]):
        fig.add_trace(go.Heatmap(z=z, colorscale=p["scale"], zmin=0, zmax=1, showscale=False, hoverinfo="skip"), row=1, col=c + 1)
    style(fig, theme, None, height=230, legend=False)
    fig.update_layout(margin=dict(l=20, r=10, t=30, b=10))
    return _clean(fig)


def _none(theme):
    p = pal(theme)
    fig = _fig(theme, title="All variables go to the model")
    fig.add_trace(go.Heatmap(z=np.ones((5, 8)), colorscale=[[0, p["good"]], [1, p["good"]]], xgap=3, ygap=3, showscale=False, hoverinfo="skip"))
    return _clean(fig)


def _fixed_k(theme):
    v = np.array([9, 8, 7, 5, 4.5, 3, 2.5, 2, 1.5, 1.2, 1, 0.5])
    return _bars(theme, [f"f{i + 1}" for i in range(12)], v, np.arange(12) < 3, "Keep the best 25 %")


def _cv_k(theme):
    p, k = pal(theme), np.arange(1, 31)
    s = 0.95 - 0.22 * np.exp(-k / 4) - 0.0016 * k
    fig = _fig(theme, title="Best size by CV score")
    fig.add_trace(go.Scatter(x=k, y=s, mode="lines", line=dict(color=p["good"], width=3), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[k[s.argmax()]], y=[s.max()], mode="markers", marker=dict(size=13, color=p["bad"]), hoverinfo="skip"))
    return _clean(fig, "number of variables kept ->", "CV score")


def _boruta(theme):
    p = pal(theme)
    hits = np.array([20, 19, 17, 12, 9, 8, 4, 2, 1, 0])
    col = [p["good"] if h >= 15 else (p["colors"][3] if h >= 6 else p["neutral"]) for h in hits]
    fig = _fig(theme, title="Beats shadows in 20 rounds")
    fig.add_trace(go.Bar(x=[f"f{i + 1}" for i in range(10)], y=hits, marker_color=col, hoverinfo="skip"))
    return fig.update_yaxes(title="rounds won", showgrid=False, showticklabels=False)


def _nabfs(theme):
    p = pal(theme)
    f = np.array([0.98, 0.95, 0.9, 0.82, 0.4, 0.3, 0.12, 0.08])
    fig = _fig(theme, title="Chosen in most bootstraps")
    fig.add_trace(go.Bar(x=[f"f{i + 1}" for i in range(6)] + ["n1", "n2"], y=f,
                         marker_color=[p["good"] if v > 0.7 else p["neutral"] for v in f[:6]] + [p["bad"]] * 2, hoverinfo="skip"))
    fig.add_hline(y=0.7, line=dict(color=p["font"], dash="dash"))
    return fig.update_yaxes(title="selection frequency", showgrid=False, showticklabels=False)


def _logreg(theme):
    p, rng = pal(theme), np.random.default_rng(7)
    x = np.linspace(-6, 6, 200)
    xs = rng.normal(0, 3, 40)
    ys = (rng.random(40) < 1 / (1 + np.exp(-xs))).astype(float)
    fig = _fig(theme, title="S-curve of a weighted sum")
    fig.add_trace(go.Scatter(x=x, y=1 / (1 + np.exp(-x)), mode="lines", line=dict(color=p["good"], width=3), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", marker=dict(color=p["bad"], size=6), hoverinfo="skip"))
    return _clean(fig, "weighted sum", "P(class B)")


def _knn(theme):
    p, rng = pal(theme), np.random.default_rng(8)
    a, b = _two_classes(rng, 30, 1.8)
    q = np.array([1.0, 0.6])
    allp = np.vstack([a, b])
    lab = np.r_[np.zeros(30), np.ones(30)]
    nn = np.argsort(((allp - q) ** 2).sum(1))[:5]
    fig = _fig(theme, title="Vote of the 5 nearest points")
    fig.add_trace(go.Scatter(x=a[:, 0], y=a[:, 1], mode="markers", marker=dict(color=p["colors"][0], size=6), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=b[:, 0], y=b[:, 1], mode="markers", marker=dict(color=p["colors"][1], size=6), hoverinfo="skip"))
    for i in nn:
        fig.add_trace(go.Scatter(x=[q[0], allp[i, 0]], y=[q[1], allp[i, 1]], mode="lines", line=dict(color=p["muted"], width=1), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[q[0]], y=[q[1]], mode="markers", marker=dict(symbol="star", size=16, color=p["colors"][3], line=dict(width=1, color=p["font"])), hoverinfo="skip"))
    del lab
    return _clean(fig, "feature 1", "feature 2")


def _xgb(theme):
    from sklearn.ensemble import GradientBoostingRegressor
    p, rng = pal(theme), np.random.default_rng(9)
    x = np.sort(rng.uniform(0, 6, 120))
    y = np.sin(x) + rng.normal(0, 0.25, 120)
    fig = _fig(theme, title="Each tree corrects the last", legend=True)
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", marker=dict(size=5, color=p["muted"]), name="data", hoverinfo="skip"))
    for i, n in enumerate([1, 5, 60]):
        m = GradientBoostingRegressor(n_estimators=n, max_depth=2, learning_rate=0.4, random_state=0).fit(x[:, None], y)
        fig.add_trace(go.Scatter(x=x, y=m.predict(x[:, None]), mode="lines", name=f"{n} tree{'s' if n > 1 else ''}",
                                 line=dict(color=p["colors"][i], width=2.5), hoverinfo="skip"))
    return _clean(fig)


def _mlp(theme):
    p = pal(theme)
    layers = [4, 5, 3, 1]
    fig = _fig(theme, title="Layers of connected units")
    pos = [[(i, (n - 1) / 2 - j) for j in range(n)] for i, n in enumerate(layers)]
    for a, b in zip(pos[:-1], pos[1:]):
        for (x0, y0) in a:
            for (x1, y1) in b:
                fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", line=dict(color=p["grid"], width=1), hoverinfo="skip"))
    for i, layer in enumerate(pos):
        fig.add_trace(go.Scatter(x=[q[0] for q in layer], y=[q[1] for q in layer], mode="markers",
                                 marker=dict(size=16, color=[p["colors"][0], p["colors"][2], p["colors"][2], p["colors"][1]][i]), hoverinfo="skip"))
    return _clean(fig)


def _stability(theme):
    f = np.array([0.95, 0.9, 0.85, 0.6, 0.35, 0.2, 0.1])
    fig = _bars(theme, [f"f{i + 1}" for i in range(7)], f, f >= 0.6, "Selected in how many subsamples", ylab="frequency")
    fig.add_hline(y=0.6, line=dict(color=pal(theme)["bad"], dash="dash"))
    return fig


def _alpha(theme):
    p, rng = pal(theme), np.random.default_rng(10)
    s = rng.gamma(2.0, 1.0, 1000)
    q = np.quantile(s, 0.95)
    fig = _fig(theme, title="Top 5 % of shadow scores")
    fig.add_trace(go.Histogram(x=s, marker_color=p["neutral"], nbinsx=40, hoverinfo="skip"))
    fig.add_vline(x=q, line=dict(color=p["bad"], dash="dash"))
    return _clean(fig, "shadow score")


ILLUSTRATIONS = {
    ("preset", "strict"): lambda t: _votes(t, 7), ("preset", "balanced"): lambda t: _votes(t, 4), ("preset", "exploratory"): lambda t: _votes(t, 1),
    ("ranker", "anova"): _anova, ("ranker", "chi2q"): _chi2, ("ranker", "l1lr"): _l1, ("ranker", "mi"): _mi, ("ranker", "relieff"): _relieff,
    ("ranker", "rf"): _rf, ("ranker", "xgb_gain"): _xgb_gain,
    ("control", "random"): _random, ("control", "shadow"): _shadow, ("control", "block"): _block,
    ("comparator", "none"): _none, ("comparator", "fixed_k"): _fixed_k, ("comparator", "cv_k"): _cv_k, ("comparator", "boruta"): _boruta,
    ("comparator", "nabfs"): _nabfs,
    ("model", "logreg"): _logreg, ("model", "knn"): _knn, ("model", "xgb"): _xgb, ("model", "mlp"): _mlp,
    ("option", "stability"): _stability, ("option", "alpha"): _alpha,
}


def illustration(module, key, theme="dark"):
    fn = ILLUSTRATIONS.get((module, key))
    return fn(theme) if fn else None
