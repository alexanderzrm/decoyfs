"""Figuras estándar del protocolo."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def cd_diagram(ranks, cd, ax=None, title="Rangos medios (menor = mejor)"):
    """Diagrama de diferencia crítica simplificado: barra de rangos y grupos no distinguibles (Nemenyi)."""
    r = ranks.sort_values()
    fig, ax = (plt.subplots(figsize=(9, 0.35 * len(r) + 1.5)) if ax is None else (ax.figure, ax))
    y = np.arange(len(r))[::-1]
    ax.hlines(y, 0, r.values, color="#9ecae1")
    ax.plot(r.values, y, "o", color="#08519c")
    best = r.iloc[0]
    for yi, (n, v) in zip(y, r.items()):
        ax.text(v + 0.1, yi, f"{n} ({v:.2f})", va="center", fontsize=8,
                color="#08519c" if v - best <= cd else "#444")
    ax.axvline(best + cd, ls="--", c="r", lw=0.8)
    ax.text(best + cd, y.max() + 0.6, f"mejor + CD={cd:.2f}", color="r", fontsize=8, ha="center")
    ax.set_yticks([]); ax.set_xlabel("rango medio"); ax.set_title(title)
    return fig


def cd_classic(ranks, cd, title=None, ax=None):
    """Critical-difference diagram in the style of Demsar (2006): axis of mean ranks (best on the left) with the
    policies hanging below it, and thick bars joining groups whose rank gap is below ``cd``."""
    r = ranks.sort_values()
    k = len(r)
    vals = r.values
    runs = []
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] <= cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in runs):
            runs.append((i, j))
    half = (k + 1) // 2
    step, bar = 0.5, 0.22
    y0 = 0.5 + bar * len(runs)
    depth = y0 + step * half + 0.3
    fig, ax = (plt.subplots(figsize=(9, 0.55 * (depth + 2.5))) if ax is None else (ax.figure, ax))
    lo, hi = np.floor(vals.min()), np.ceil(vals.max())
    ax.set_xlim(lo - 3.2, hi + 3.2)
    ax.set_ylim(-depth, 2.2)
    ax.axis("off")
    ax.hlines(0, lo, hi, color="black", lw=1)
    for t in np.arange(lo, hi + 0.01, 1.0):
        ax.vlines(t, 0, 0.12, color="black", lw=1)
        ax.text(t, 0.2, f"{t:g}", ha="center", va="bottom", fontsize=8)
    items = list(r.items())
    for i, (n, v) in enumerate(items[:half]):
        y = -(y0 + i * step)
        ax.plot([v, v, lo - 0.1], [0, y, y], color="#444", lw=0.7)
        ax.text(lo - 0.2, y, f"{n} ({v:.2f})", ha="right", va="center", fontsize=8)
    for i, (n, v) in enumerate(items[half:][::-1]):
        y = -(y0 + i * step)
        ax.plot([v, v, hi + 0.1], [0, y, y], color="#444", lw=0.7)
        ax.text(hi + 0.2, y, f"({v:.2f}) {n}", ha="left", va="center", fontsize=8)
    for n, (a, b) in enumerate(runs):
        ax.hlines(-0.35 - bar * n, vals[a] - 0.04, vals[b] + 0.04, color="black", lw=3)
    ax.hlines(1.3, lo, lo + cd, color="red", lw=2)
    ax.vlines([lo, lo + cd], 1.2, 1.4, color="red", lw=1)
    ax.text(lo + cd / 2, 1.5, f"CD = {cd:.2f}", ha="center", fontsize=8, color="red")
    if title:
        ax.set_title(title, fontsize=10)
    return fig


def pareto_pair(tab, x, y, front=None, xlabel=None, ylabel=None, ax=None, logx=False, annotate=True):
    """Scatter of two objectives with the non-dominated policies highlighted (``front``: boolean Series)."""
    fig, ax = (plt.subplots(figsize=(7, 5)) if ax is None else (ax.figure, ax))
    front = front if front is not None else pd.Series(False, index=tab.index)
    for n, r in tab.iterrows():
        on = bool(front.get(n, False))
        ax.scatter(r[x], r[y], c="#d62728" if on else "#1f77b4", s=50 if on else 28, zorder=3 if on else 2)
        if annotate:
            ax.annotate(n, (r[x], r[y]), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.grid(alpha=0.25)
    return fig


def pareto(tab, metric="auroc_mean", ax=None, ref="ALL"):
    """Rendimiento vs fracción de atributos retenida."""
    fig, ax = (plt.subplots(figsize=(7, 5)) if ax is None else (ax.figure, ax))
    for n, r in tab.iterrows():
        ctrl = n.startswith("CTRL")
        ax.scatter(r.frac_feat_median, r[metric], c="#d62728" if ctrl else "#1f77b4", s=45 if ctrl else 30)
        ax.annotate(n, (r.frac_feat_median, r[metric]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("fracción mediana de atributos retenida"); ax.set_ylabel(metric)
    ax.set_title("Frontera rendimiento vs parsimonia (rojo = referenciadas a controles)")
    return fig


def fpr_bars(sets, ax=None):
    g = sets.groupby("policy")[["fpr_rand", "fpr_shad"]].mean().sort_values("fpr_shad")
    fig, ax = (plt.subplots(figsize=(9, 4)) if ax is None else (ax.figure, ax))
    g.plot.bar(ax=ax, width=0.8)
    ax.set_ylabel("tasa de controles que 'pasan' (FPR estimada)")
    ax.set_title("Calibración de falsos positivos con Random / Shadow")
    ax.tick_params(axis="x", labelsize=7)
    return fig
