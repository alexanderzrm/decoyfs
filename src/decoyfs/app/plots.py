"""Interactive Plotly figures for the graphical app. Every function returns a ``plotly.graph_objects.Figure`` (or ``None`` when the
data it needs is not available) whose axes are fitted to the data, so small differences stay visible."""
from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

METRICS = {"auroc": ("AUROC", True), "prauc": ("PR-AUC", True), "bacc": ("Balanced accuracy", True),
           "f1m": ("F1 (macro)", True), "logloss": ("Log-loss", False)}
REFERENCE = "All features (no selection)"

PALETTES = {
    "dark": dict(font="#E6EDF7", grid="rgba(148,163,184,0.20)", line="rgba(148,163,184,0.45)", muted="#94A3B8",
                 colors=["#2DD4BF", "#F472B6", "#60A5FA", "#FBBF24", "#A78BFA", "#4ADE80", "#FB923C", "#F87171"],
                 good="#2DD4BF", bad="#F472B6", neutral="#64748B", scale=[[0, "#0F2A3D"], [0.5, "#0E7C86"], [1, "#2DD4BF"]],
                 diverging=[[0, "#F472B6"], [0.5, "#1E293B"], [1, "#2DD4BF"]]),
    "light": dict(font="#0F172A", grid="rgba(15,23,42,0.10)", line="rgba(15,23,42,0.35)", muted="#64748B",
                  colors=["#0D9488", "#DB2777", "#2563EB", "#D97706", "#7C3AED", "#16A34A", "#EA580C", "#DC2626"],
                  good="#0D9488", bad="#DB2777", neutral="#94A3B8", scale=[[0, "#E6F6F4"], [0.5, "#5EC4BA"], [1, "#0F766E"]],
                  diverging=[[0, "#DB2777"], [0.5, "#F1F5F9"], [1, "#0D9488"]]),
}


def pal(theme):
    return PALETTES.get(theme, PALETTES["dark"])


def wrap(s, n=30):
    return "<br>".join(textwrap.wrap(str(s), n)) or str(s)


def fit_range(values, pad=0.12, lo=None, hi=None, min_span=1e-3):
    """Axis range around the data (with a margin), optionally clipped to natural bounds."""
    v = np.asarray([x for x in np.ravel(values) if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return None
    a, b = float(v.min()), float(v.max())
    span = max(b - a, min_span)
    a, b = a - pad * span, b + pad * span
    if lo is not None:
        a = max(a, lo)
    if hi is not None:
        b = min(b, hi)
    return [a, b]


def style(fig, theme, title=None, height=420, legend=True):
    p = pal(theme)
    fig.update_layout(
        template="none", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
        font=dict(color=p["font"], family="Segoe UI, Arial, sans-serif", size=13),
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=16)) if title else None,
        margin=dict(l=60, r=20, t=60 if title else 20, b=50), colorway=p["colors"], showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(font_size=12))
    fig.update_xaxes(gridcolor=p["grid"], linecolor=p["line"], zeroline=False)
    fig.update_yaxes(gridcolor=p["grid"], linecolor=p["line"], zeroline=False)
    return fig


def _mname(metric):
    return METRICS.get(metric, (metric, True))[0]


def _model_label(m):
    return {"logreg": "Logistic regression", "knn": "k-NN", "xgb": "XGBoost", "mlp": "MLP"}.get(m, m)


def _stats(comp, metric):
    g = comp.groupby(["model", "selector"], sort=False)[metric]
    out = pd.DataFrame({"mean": g.mean(), "sd": g.std().fillna(0.0), "n": g.size()}).reset_index()
    return out


# ------------------------------------------------------------------------------------------ performance
def metric_comparison(comp, metric="auroc", theme="dark", kind="dots"):
    """Mean +/- SD across folds per strategy (one trace per classifier). The axis is fitted to the data."""
    if comp is None or metric not in comp:
        return None
    p = pal(theme)
    st = _stats(comp, metric)
    sels = list(dict.fromkeys(st["selector"]))
    fig = go.Figure()
    for i, (m, g) in enumerate(st.groupby("model", sort=False)):
        g = g.set_index("selector").reindex(sels).dropna(subset=["mean"])
        kw = dict(x=g["mean"], y=[wrap(s) for s in g.index], orientation="h", name=_model_label(m),
                  error_x=dict(type="data", array=g["sd"], thickness=1.6, width=4, color=p["muted"]),
                  hovertemplate="%{y}<br>" + _mname(metric) + " = %{x:.4f}<extra>" + _model_label(m) + "</extra>")
        col = p["colors"][i % len(p["colors"])]
        if kind == "bars":
            fig.add_trace(go.Bar(marker=dict(color=col, line=dict(width=0)), **kw))
        else:
            fig.add_trace(go.Scatter(mode="markers", marker=dict(size=13, color=col, line=dict(width=1.5, color=p["font"])), **kw))
    lo_b, hi_b = (None, 1.0) if METRICS.get(metric, ("", True))[1] else (0.0, None)
    rng = fit_range((st["mean"] - st["sd"]).tolist() + (st["mean"] + st["sd"]).tolist(), lo=lo_b, hi=hi_b)
    style(fig, theme, f"{_mname(metric)} by strategy (mean \u00b1 SD across folds; axis fitted to the data)",
          height=max(300, 90 + 70 * len(sels) * (1 if kind == "dots" else 1.2)))
    fig.update_xaxes(range=rng, title=_mname(metric) + ("  (higher is better)" if METRICS.get(metric, ("", True))[1] else "  (lower is better)"))
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_layout(barmode="group", margin=dict(l=10))
    return fig


def fold_distribution(comp, metric="auroc", theme="dark"):
    """Every fold's score as a point inside a box plot, per strategy and classifier."""
    if comp is None or metric not in comp:
        return None
    p = pal(theme)
    fig = go.Figure()
    for i, (m, g) in enumerate(comp.groupby("model", sort=False)):
        fig.add_trace(go.Box(x=g[metric], y=[wrap(s) for s in g["selector"]], orientation="h", name=_model_label(m),
                             boxpoints="all", jitter=0.4, pointpos=0, marker=dict(size=5, opacity=0.8),
                             line=dict(color=p["colors"][i % len(p["colors"])]),
                             hovertemplate="%{y}<br>%{x:.4f}<extra>" + _model_label(m) + "</extra>"))
    sels = list(dict.fromkeys(comp["selector"]))
    style(fig, theme, f"Fold-by-fold {_mname(metric)}", height=max(320, 100 + 80 * len(sels)))
    fig.update_layout(boxmode="group")
    fig.update_xaxes(range=fit_range(comp[metric], hi=None if metric == "logloss" else 1.0), title=_mname(metric))
    fig.update_yaxes(autorange="reversed", automargin=True)
    return fig


def metric_heatmap(summary, metric="auroc", theme="dark"):
    """Strategy x classifier matrix of the mean score (useful when several classifiers were chosen)."""
    col = {"bacc": "balanced_accuracy", "f1m": "f1_macro"}.get(metric, metric)
    if summary is None or col not in summary:
        return None
    p = pal(theme)
    pv = summary.pivot(index="selector", columns="model", values=col).reindex(list(dict.fromkeys(summary["selector"])))
    z = pv.to_numpy(float)
    rng = fit_range(z, pad=0.0)
    higher = METRICS.get(metric, ("", True))[1]
    fig = go.Figure(go.Heatmap(z=z, x=[_model_label(c) for c in pv.columns], y=[wrap(s, 34) for s in pv.index],
                               zmin=rng[0], zmax=rng[1] if rng[1] > rng[0] else rng[0] + 1e-3,
                               colorscale=p["scale"] if higher else p["scale"][::-1],
                               text=np.round(z, 4), texttemplate="%{text}", colorbar=dict(title=_mname(metric))))
    style(fig, theme, f"Mean {_mname(metric)}: strategy x classifier", height=max(300, 120 + 60 * len(pv)), legend=False)
    fig.update_yaxes(autorange="reversed", automargin=True)
    return fig


def performance_vs_features(comp, metric="auroc", theme="dark"):
    """Parsimony view: score against the number of features the strategy keeps."""
    if comp is None or metric not in comp:
        return None
    p = pal(theme)
    g = comp.groupby(["model", "selector"], sort=False).agg(x=("n_selected", "mean"), y=(metric, "mean"),
                                                            sd=(metric, "std")).reset_index().fillna(0)
    sels = list(dict.fromkeys(g["selector"]))
    symbols = ["circle", "diamond", "square", "triangle-up"]
    fig = go.Figure()
    for i, s in enumerate(sels):
        for j, (m, r) in enumerate(g[g["selector"] == s].groupby("model", sort=False)):
            fig.add_trace(go.Scatter(x=r["x"], y=r["y"], mode="markers", name=f"{wrap(s, 28)}" if j == 0 else s,
                                     legendgroup=s, showlegend=(j == 0),
                                     marker=dict(size=14, color=p["colors"][i % len(p["colors"])], symbol=symbols[list(g["model"].unique()).index(m) % 4],
                                                 line=dict(width=1, color=p["font"])),
                                     error_y=dict(type="data", array=r["sd"], thickness=1.2, color=p["muted"]),
                                     hovertemplate=f"{s}<br>{_model_label(m)}<br>features = %{{x:.1f}}<br>{_mname(metric)} = %{{y:.4f}}<extra></extra>"))
    style(fig, theme, f"{_mname(metric)} vs number of features kept (fewer features to the left)", height=440)
    logx = g["x"].max() / max(g["x"].min(), 1) > 20
    fig.update_xaxes(title="Mean number of encoded features kept" + (" (log scale)" if logx else ""), type="log" if logx else "linear",
                     range=None if logx else fit_range(g["x"], lo=0))
    fig.update_yaxes(title=_mname(metric), range=fit_range(np.r_[(g["y"] - g["sd"]).to_numpy(), (g["y"] + g["sd"]).to_numpy()]))
    return fig


def paired_delta(comp, metric="auroc", theme="dark", ref=REFERENCE):
    """Fold-level difference of each strategy minus the reference (same folds, so the comparison is paired)."""
    if comp is None or metric not in comp or ref not in set(comp["selector"]):
        return None
    p = pal(theme)
    key = ["model", "repeat", "fold"]
    base = comp[comp["selector"] == ref].set_index(key)[metric]
    d = comp[comp["selector"] != ref].copy()
    d["delta"] = d[metric].to_numpy() - base.reindex(pd.MultiIndex.from_frame(d[key])).to_numpy()
    fig = go.Figure()
    for i, (m, g) in enumerate(d.groupby("model", sort=False)):
        fig.add_trace(go.Box(x=g["delta"], y=[wrap(s) for s in g["selector"]], orientation="h", name=_model_label(m),
                             boxpoints="all", jitter=0.4, pointpos=0, marker=dict(size=5, opacity=0.8),
                             line=dict(color=p["colors"][i % len(p["colors"])]),
                             hovertemplate="%{y}<br>\u0394 = %{x:+.4f}<extra>" + _model_label(m) + "</extra>"))
    fig.add_vline(x=0, line=dict(color=p["bad"], dash="dash", width=1.5))
    higher = METRICS.get(metric, ("", True))[1]
    style(fig, theme, f"\u0394 {_mname(metric)} vs '{ref}' on the same folds ({'above' if higher else 'below'} 0 = better than using everything)",
          height=max(320, 100 + 80 * d["selector"].nunique()))
    fig.update_layout(boxmode="group")
    fig.update_xaxes(range=fit_range(np.r_[d["delta"].to_numpy(), 0.0]), title=f"\u0394 {_mname(metric)}")
    fig.update_yaxes(autorange="reversed", automargin=True)
    return fig


def selection_time(comp, theme="dark"):
    if comp is None:
        return None
    p = pal(theme)
    g = comp.groupby("selector", sort=False)["select_time_s"].agg(["mean", "std"]).fillna(0).reset_index()
    fig = go.Figure(go.Bar(x=g["mean"], y=[wrap(s) for s in g["selector"]], orientation="h",
                           error_x=dict(type="data", array=g["std"], color=p["muted"]), marker_color=p["colors"][0],
                           hovertemplate="%{y}<br>%{x:.2f} s<extra></extra>"))
    style(fig, theme, "Selection time per fold (seconds)", height=max(280, 90 + 55 * len(g)), legend=False)
    fig.update_xaxes(title="seconds", type="log" if g["mean"].max() / max(g["mean"][g["mean"] > 0].min(), 1e-9) > 50 else "linear")
    fig.update_yaxes(autorange="reversed", automargin=True)
    return fig


# ------------------------------------------------------------------------------------------ predictions
def _pred_slice(preds, classes, model, selector):
    g = preds[(preds["model"] == model) & (preds["selector"] == selector)]
    pc = [c for c in g.columns if c.startswith("p_")]
    return g["y_true"].to_numpy(int), g[pc].to_numpy(float)


def _ovr(y, P):
    """Binary labels and scores: the positive class for 2 classes, micro-averaged one-vs-rest otherwise."""
    if P.shape[1] == 2:
        return y == 1, P[:, 1]
    return np.eye(P.shape[1])[y].ravel() > 0, P.ravel()


def roc_curves(preds, classes, model, theme="dark", zoom=False):
    """Pooled out-of-fold ROC curve per strategy (binary: positive = second class; otherwise micro-average one-vs-rest)."""
    from sklearn.metrics import auc, roc_curve
    if preds is None:
        return None
    p = pal(theme)
    fig = go.Figure()
    sels = list(dict.fromkeys(preds.loc[preds["model"] == model, "selector"]))
    tprs = []
    for i, s in enumerate(sels):
        y, P = _pred_slice(preds, classes, model, s)
        yb, sc = _ovr(y, P)
        fpr, tpr, _ = roc_curve(yb, sc)
        tprs.append(np.interp(0.3, fpr, tpr))
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{wrap(s, 30)} (AUC {auc(fpr, tpr):.3f})",
                                 line=dict(color=p["colors"][i % len(p["colors"])], width=2.5),
                                 hovertemplate="FPR %{x:.3f}<br>TPR %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=p["neutral"], dash="dot"), name="Chance", hoverinfo="skip"))
    pos = classes[1] if len(classes) == 2 else "micro-average one-vs-rest"
    style(fig, theme, f"ROC curves, pooled out-of-fold predictions ({_model_label(model)}; positive: {pos})", height=480)
    fig.update_layout(legend=dict(orientation="v", yanchor="bottom", y=0.02, xanchor="right", x=0.99, bgcolor="rgba(0,0,0,0)"))
    if zoom and tprs:
        fig.update_xaxes(range=[0, 0.3], title="False-positive rate")
        fig.update_yaxes(range=[max(0.0, min(tprs) - 0.05), 1.005], title="True-positive rate")
    else:
        fig.update_xaxes(range=[0, 1], title="False-positive rate")
        fig.update_yaxes(range=[0, 1.01], title="True-positive rate")
    return fig


def pr_curves(preds, classes, model, theme="dark", zoom=False):
    from sklearn.metrics import average_precision_score, precision_recall_curve
    if preds is None:
        return None
    p = pal(theme)
    fig = go.Figure()
    lows = []
    for i, s in enumerate(dict.fromkeys(preds.loc[preds["model"] == model, "selector"])):
        y, P = _pred_slice(preds, classes, model, s)
        yb, sc = _ovr(y, P)
        pr, rc, _ = precision_recall_curve(yb, sc)
        lows.append(np.interp(0.5, rc[::-1], pr[::-1]))
        fig.add_trace(go.Scatter(x=rc, y=pr, mode="lines", name=f"{wrap(s, 30)} (AP {average_precision_score(yb, sc):.3f})",
                                 line=dict(color=p["colors"][i % len(p["colors"])], width=2.5),
                                 hovertemplate="Recall %{x:.3f}<br>Precision %{y:.3f}<extra></extra>"))
    style(fig, theme, f"Precision-recall curves, pooled out-of-fold predictions ({_model_label(model)})", height=480)
    fig.update_layout(legend=dict(orientation="v", yanchor="bottom", y=0.02, xanchor="left", x=0.01, bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(range=[0, 1.01], title="Recall")
    fig.update_yaxes(range=[max(0.0, min(lows) - 0.1), 1.01] if zoom and lows else [0, 1.01], title="Precision")
    return fig


def confusion_matrix(preds, classes, model, selector, theme="dark", normalize=True):
    from sklearn.metrics import confusion_matrix as cm
    if preds is None:
        return None
    p = pal(theme)
    y, P = _pred_slice(preds, classes, model, selector)
    k = len(classes)
    M = cm(y, P.argmax(1), labels=list(range(k)))
    Z = M / np.maximum(M.sum(1, keepdims=True), 1) if normalize else M
    txt = [[f"{Z[i, j]:.1%}<br>({M[i, j]})" if normalize else str(M[i, j]) for j in range(k)] for i in range(k)]
    fig = go.Figure(go.Heatmap(z=Z, x=[f"pred. {c}" for c in classes], y=[f"true {c}" for c in classes], text=txt,
                               texttemplate="%{text}", colorscale=p["scale"], showscale=False, zmin=0, zmax=Z.max() or 1))
    style(fig, theme, f"Confusion matrix, {wrap(selector, 40).replace('<br>', ' ')} ({_model_label(model)}; "
                      f"{'row-normalised' if normalize else 'counts'}, pooled out-of-fold)", height=420, legend=False)
    fig.update_yaxes(autorange="reversed")
    return fig


def calibration(preds, classes, model, theme="dark", bins=10):
    """Reliability curve of the probability of the positive class (binary problems only)."""
    if preds is None or len(classes) != 2:
        return None
    p = pal(theme)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=p["neutral"], dash="dot"), name="Perfect", hoverinfo="skip"))
    for i, s in enumerate(dict.fromkeys(preds.loc[preds["model"] == model, "selector"])):
        y, P = _pred_slice(preds, classes, model, s)
        q = pd.qcut(P[:, 1], bins, duplicates="drop")
        g = pd.DataFrame({"p": P[:, 1], "y": y, "q": q}).groupby("q", observed=True).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        fig.add_trace(go.Scatter(x=g["p"], y=g["y"], mode="lines+markers", name=wrap(s, 30),
                                 line=dict(color=p["colors"][i % len(p["colors"])]), marker=dict(color=p["colors"][i % len(p["colors"])]),
                                 customdata=g["n"], hovertemplate="predicted %{x:.2f}<br>observed %{y:.2f}<br>n=%{customdata}<extra></extra>"))
    style(fig, theme, f"Calibration of P({classes[1]}) ({_model_label(model)}; equal-count bins)", height=440)
    fig.update_xaxes(range=[0, 1], title="Mean predicted probability")
    fig.update_yaxes(range=[0, 1], title="Observed fraction")
    return fig


# ------------------------------------------------------------------------------------------ features
def votes_bar(report, selected, top=30, theme="dark"):
    """Rankers that confirmed each feature (score above the Random and Shadow thresholds)."""
    p = pal(theme)
    r = report.sort_values(["votes", "consensus"], ascending=False).head(top)
    nr = int(report["n_rankers"].iloc[0])
    sel = r["feature"].isin(selected)
    fig = go.Figure(go.Bar(x=r["votes"], y=r["feature"], orientation="h", marker_color=[p["good"] if s else p["neutral"] for s in sel],
                           customdata=np.c_[r["consensus"], r["frac_beat_random"], r["frac_beat_shadow"]],
                           hovertemplate="%{y}<br>votes %{x} of " + str(nr) + "<br>consensus %{customdata[0]:.3f}"
                                         "<br>beats Random %{customdata[1]:.0%}<br>beats Shadow %{customdata[2]:.0%}<extra></extra>"))
    style(fig, theme, f"Rankers that confirm each feature (top {len(r)}; teal = selected)", height=max(320, 40 + 22 * len(r)), legend=False)
    fig.update_xaxes(range=[0, nr + 0.2], dtick=1, title=f"Votes (out of {nr} rankers)")
    fig.update_yaxes(autorange="reversed", automargin=True)
    return fig


def beat_scatter(report, selected, theme="dark"):
    """Fraction of Random / Shadow decoys each feature beats (1 = beats all of them)."""
    p = pal(theme)
    r = report.dropna(subset=["frac_beat_random"]).copy()
    r["sel"] = r["feature"].isin(selected)
    ycol = "frac_beat_shadow" if r["frac_beat_shadow"].notna().any() else "frac_beat_random"
    fig = go.Figure()
    for flag, name, col in [(False, "Not selected", p["neutral"]), (True, "Selected", p["good"])]:
        g = r[r["sel"] == flag]
        rng = np.random.default_rng(0)
        fig.add_trace(go.Scatter(x=g["frac_beat_random"] + rng.normal(0, 0.004, len(g)), y=g[ycol] + rng.normal(0, 0.004, len(g)),
                                 mode="markers", name=name, text=g["feature"], marker=dict(size=9 + 2 * g["votes"], color=col, opacity=0.8,
                                                                                         line=dict(width=0.5, color=p["font"])),
                                 hovertemplate="%{text}<br>beats Random %{x:.0%}<br>beats Shadow %{y:.0%}<extra></extra>"))
    style(fig, theme, "Share of decoys beaten by each feature (marker size = votes; small jitter added)", height=460)
    fig.update_xaxes(title="Fraction of Random probes beaten", range=[-0.05, 1.05], tickformat=".0%")
    fig.update_yaxes(title="Fraction of Shadow copies beaten" if ycol == "frac_beat_shadow" else "Fraction of Random probes beaten",
                     range=[-0.05, 1.05], tickformat=".0%")
    return fig


def score_vs_threshold(report, thresholds, selected, theme="dark", top=40):
    """For every ranker: the scores of the real features against the best Random probe and the Shadow quantile."""
    p = pal(theme)
    rankers = [c[6:] for c in report.columns if c.startswith("score_")]
    if not rankers or thresholds is None:
        return None
    nc = 2 if len(rankers) > 1 else 1
    nr = int(np.ceil(len(rankers) / nc))
    fig = make_subplots(rows=nr, cols=nc, subplot_titles=rankers, horizontal_spacing=0.08, vertical_spacing=0.12 if nr > 1 else 0.1)
    for i, m in enumerate(rankers):
        r, c = divmod(i, nc)
        d = report[["feature", f"score_{m}"]].dropna().sort_values(f"score_{m}", ascending=False).head(top)
        isel = d["feature"].isin(selected)
        fig.add_trace(go.Scatter(x=np.arange(1, len(d) + 1), y=d[f"score_{m}"], mode="markers", text=d["feature"], showlegend=False,
                                 marker=dict(size=8, color=[p["good"] if s else p["neutral"] for s in isel]),
                                 hovertemplate="%{text}<br>rank %{x}<br>score %{y:.4f}<extra></extra>"), row=r + 1, col=c + 1)
        t = thresholds.loc[m] if m in thresholds.index else None
        if t is not None:
            for key, col, nm in [("random_max", p["bad"], "best Random probe"), ("shadow_quantile", p["colors"][3], "Shadow quantile")]:
                if key in t and np.isfinite(t[key]):
                    fig.add_hline(y=float(t[key]), line=dict(color=col, dash="dash", width=1.5), row=r + 1, col=c + 1,
                                  annotation_text=nm if i == 0 else None, annotation_position="top right",
                                  annotation_font=dict(size=10, color=col))
    style(fig, theme, "Real-feature scores against the decoy thresholds (teal = selected; dashed lines = thresholds)",
          height=max(380, 300 * nr), legend=False)
    fig.update_xaxes(title_text="feature rank")
    return fig


def ranker_heatmap(report, selected, top=30, theme="dark"):
    """Percentile of each feature's score inside each ranker (1 = best according to that ranker)."""
    p = pal(theme)
    rankers = [c for c in report.columns if c.startswith("score_")]
    if not rankers:
        return None
    r = report.sort_values(["votes", "consensus"], ascending=False).head(top)
    pct = report[rankers].rank(pct=True).loc[r.index]
    fig = go.Figure(go.Heatmap(z=pct.to_numpy(), x=[c[6:] for c in rankers], y=r["feature"], zmin=0, zmax=1, colorscale=p["scale"],
                               hovertemplate="%{y}<br>%{x}: percentile %{z:.2f}<extra></extra>", colorbar=dict(title="percentile")))
    style(fig, theme, f"Agreement between rankers (top {len(r)} features; brighter = ranked higher)", height=max(340, 60 + 20 * len(r)), legend=False)
    fig.update_yaxes(autorange="reversed", automargin=True)
    return fig


def correlation_heatmap(encoded, columns, theme="dark", top=40):
    """Spearman correlation between the selected features (redundancy check)."""
    cols = list(columns)[:top]
    if len(cols) < 2:
        return None
    p = pal(theme)
    C = encoded[cols].corr(method="spearman")
    fig = go.Figure(go.Heatmap(z=C.to_numpy(), x=cols, y=cols, zmin=-1, zmax=1, colorscale=p["diverging"],
                               hovertemplate="%{y} vs %{x}<br>\u03c1 = %{z:.2f}<extra></extra>", colorbar=dict(title="\u03c1")))
    style(fig, theme, f"Spearman correlation among selected features{' (first %d)' % top if len(columns) > top else ''}",
          height=max(380, 140 + 18 * len(cols)), legend=False)
    fig.update_yaxes(autorange="reversed")
    return fig


def decoy_rates(null_pass, fdp, theme="dark"):
    p = pal(theme)
    names = [k for k in null_pass]
    fig = go.Figure(go.Bar(x=[str(k).capitalize() for k in names], y=[null_pass[k] for k in names], marker_color=p["colors"][1],
                           text=[f"{null_pass[k]:.1%}" for k in names], textposition="outside"))
    style(fig, theme, "Decoys that pass the test (should be small)", height=340, legend=False)
    fig.update_yaxes(range=[0, max(0.1, max(null_pass.values(), default=0) * 1.4)], tickformat=".0%")
    return fig


def feature_distributions(encoded, y, features, theme="dark", top=8):
    """Distribution of the selected features by class (box plots; each panel has its own scale)."""
    feats = [f for f in features if f in encoded.columns][:top]
    if not feats:
        return None
    p = pal(theme)
    classes = list(dict.fromkeys(sorted(set(y))))
    nc = min(4, len(feats))
    nr = int(np.ceil(len(feats) / nc))
    fig = make_subplots(rows=nr, cols=nc, subplot_titles=[wrap(f, 22) for f in feats], vertical_spacing=0.16)
    yy = np.asarray(y)
    for i, f in enumerate(feats):
        r, c = divmod(i, nc)
        for j, k in enumerate(classes):
            fig.add_trace(go.Box(y=encoded[f][yy == k], name=str(k), legendgroup=str(k), showlegend=(i == 0), boxpoints="outliers",
                                 marker_color=p["colors"][j % len(p["colors"])]), row=r + 1, col=c + 1)
    style(fig, theme, f"Top {len(feats)} selected features by class", height=max(360, 300 * nr))
    return fig


def projection(encoded, y, columns, theme="dark", max_rows=3000):
    """2-D PCA of all features (left) and of the selected ones (right), coloured by class."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    cols = [c for c in columns if c in encoded.columns]
    if len(cols) < 2:
        return None
    p = pal(theme)
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(encoded), min(max_rows, len(encoded)), replace=False))
    yy = np.asarray(y)[idx]
    fig = make_subplots(rows=1, cols=2, subplot_titles=[f"All {encoded.shape[1]} features", f"Selected ({len(cols)})"])
    for col_i, cs in enumerate([list(encoded.columns), cols]):
        Z = encoded[cs].iloc[idx]
        Z = Z.fillna(Z.median()).fillna(0.0)
        Z = StandardScaler().fit_transform(Z)
        pc = PCA(2, random_state=0).fit_transform(Z)
        for j, k in enumerate(sorted(set(yy))):
            m = yy == k
            fig.add_trace(go.Scattergl(x=pc[m, 0], y=pc[m, 1], mode="markers", name=str(k), legendgroup=str(k), showlegend=(col_i == 0),
                                       marker=dict(size=6, opacity=0.75, color=p["colors"][j % len(p["colors"])])), row=1, col=col_i + 1)
    style(fig, theme, "PCA projection (unsupervised): do the selected features keep the class structure?", height=440)
    fig.update_xaxes(title_text="PC1")
    fig.update_yaxes(title_text="PC2")
    return fig


# ------------------------------------------------------------------------------------------ profile
def class_balance(classes, theme="dark"):
    p = pal(theme)
    fig = go.Figure(go.Bar(x=list(classes), y=list(classes.values()), marker_color=p["colors"][: len(classes)] if len(classes) <= 8 else p["colors"][0],
                           text=list(classes.values()), textposition="outside"))
    style(fig, theme, "Class sizes", height=300, legend=False)
    fig.update_yaxes(range=[0, max(classes.values()) * 1.2])
    return fig


def missingness(df, columns, theme="dark", top=20):
    miss = df[list(columns)].isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0].head(top)
    if miss.empty:
        return None
    p = pal(theme)
    fig = go.Figure(go.Bar(x=miss.values, y=miss.index.astype(str), orientation="h", marker_color=p["colors"][3],
                           hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    style(fig, theme, f"Variables with missing values (top {len(miss)})", height=max(260, 70 + 22 * len(miss)), legend=False)
    fig.update_xaxes(tickformat=".0%", range=[0, min(1.0, miss.max() * 1.15)])
    fig.update_yaxes(autorange="reversed", automargin=True)
    return fig


# ------------------------------------------------------------------------------------------ collection
def build_figures(res, theme="dark", metric="auroc"):
    """All figures of a finished analysis as ``{name: (group, figure)}`` (used by the download centre)."""
    out = {}

    def add(group, name, fig):
        if fig is not None:
            out[name] = (group, fig)

    comp, summ = res.comparison, res.summary
    ylab = res.reduced[res.target].astype(str).to_numpy() if res.target in res.reduced else None
    for m in ([metric] + [k for k in METRICS if k != metric]) if comp is not None else []:
        if m not in comp:
            continue
        add("Performance", f"performance_{m}", metric_comparison(comp, m, theme))
        add("Performance", f"folds_{m}", fold_distribution(comp, m, theme))
        add("Performance", f"vs_features_{m}", performance_vs_features(comp, m, theme))
        add("Performance", f"delta_vs_all_{m}", paired_delta(comp, m, theme))
        if summ is not None and summ["model"].nunique() > 1:
            add("Performance", f"model_x_strategy_{m}", metric_heatmap(summ, m, theme))
    add("Performance", "selection_time", selection_time(comp, theme))
    if res.predictions is not None:
        for mo in dict.fromkeys(res.predictions["model"]):
            if len(res.classes) == 2:
                add("Curves", f"roc_{mo}", roc_curves(res.predictions, res.classes, mo, theme))
                add("Curves", f"pr_{mo}", pr_curves(res.predictions, res.classes, mo, theme))
                add("Curves", f"calibration_{mo}", calibration(res.predictions, res.classes, mo, theme))
            else:
                add("Curves", f"roc_{mo}", roc_curves(res.predictions, res.classes, mo, theme))
            for s in dict.fromkeys(res.predictions.loc[res.predictions["model"] == mo, "selector"]):
                tag = "".join(ch if ch.isalnum() else "_" for ch in s)[:30]
                add("Curves", f"confusion_{mo}_{tag}", confusion_matrix(res.predictions, res.classes, mo, s, theme))
    add("Features", "votes", votes_bar(res.report, res.selected_encoded, 30, theme))
    add("Features", "decoys_beaten", beat_scatter(res.report, res.selected_encoded, theme))
    add("Features", "score_vs_threshold", score_vs_threshold(res.report, res.thresholds, res.selected_encoded, theme))
    add("Features", "ranker_agreement", ranker_heatmap(res.report, res.selected_encoded, 30, theme))
    add("Features", "selected_correlation", correlation_heatmap(res.encoded, res.selected_encoded, theme))
    if ylab is not None:
        add("Features", "selected_by_class", feature_distributions(res.encoded, ylab, res.selected_encoded, theme))
        add("Features", "pca_all_vs_selected", projection(res.encoded, ylab, res.selected_encoded, theme))
    add("Features", "decoy_pass_rates", decoy_rates(res.null_pass_rate, res.fdp_estimate, theme))
    return out
