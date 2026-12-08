"""Builders for everything a user can download from the graphical app (datasets, tables, figures, bundles)."""
from __future__ import annotations

import io
import json
import os
import re
import tempfile
import zipfile
from dataclasses import asdict

import pandas as pd

from . import service as S

FIG_FORMATS = ("png", "svg", "html")


def safe_name(s, n=60):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s)).strip("_")[:n] or "item"


def tables(res):
    """Every result table as ``{name: DataFrame}``."""
    t = {"selected_variables": res.variables, "feature_report": res.report, "encoding": res.encoding}
    if res.summary is not None:
        t["cv_summary"] = res.summary
        t["cv_folds"] = res.comparison
    if res.predictions is not None:
        pr = res.predictions.copy()
        pr.insert(pr.columns.get_loc("y_true") + 1, "true_class", [res.classes[int(i)] for i in pr["y_true"]])
        pr = pr.rename(columns={f"p_{j}": f"prob_{c}" for j, c in enumerate(res.classes)})
        t["cv_predictions"] = pr
    if res.thresholds is not None:
        t["decoy_thresholds"] = res.thresholds.reset_index(names="ranker")
    if res.subsets:
        width = max(len(v) for v in res.subsets.values())
        t["strategy_subsets"] = pd.DataFrame({k: pd.Series(v, dtype=object).reindex(range(width)) for k, v in res.subsets.items()})
    t["warnings_and_notes"] = pd.DataFrame({"message": res.profile["warnings"] + res.notes})
    return t


def excel_bytes(tbl, dataset=None):
    """One workbook with a sheet per table (Excel caps a sheet at 1,048,576 rows: larger tables are left to the CSV files)."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in tbl.items():
            if df is not None and len(df) < 1_000_000:
                df.to_excel(xw, sheet_name=name[:31], index=False)
        if dataset is not None and len(dataset) < 1_000_000:
            dataset.to_excel(xw, sheet_name="final_dataset", index=False)
    return buf.getvalue()


def figure_bytes(fig, fmt, width=1100, height=None):
    """One figure as PNG / SVG (needs the optional kaleido + a Chrome browser) or a self-contained HTML page."""
    if fmt == "html":
        return fig.to_html(include_plotlyjs=True, full_html=True).encode("utf-8")
    return fig.to_image(format=fmt, width=width, height=height or fig.layout.height or 450, scale=2 if fmt == "png" else 1)


def figures_to_files(figs, fmts, light_bg=True):
    """``{filename: bytes}`` for the chosen figures. PNG/SVG are rendered in one batch; failures are reported, not raised."""
    files, problems = {}, []
    if not figs:
        return files, problems
    bg = "#FFFFFF" if light_bg else None
    items = {}
    for name, fig in figs.items():
        f = fig.__class__(fig)
        if bg:
            f.update_layout(paper_bgcolor=bg, plot_bgcolor=bg)
        items[name] = f
    raster = [f for f in fmts if f in ("png", "svg")]
    if raster:
        try:
            import plotly.io as pio
            with tempfile.TemporaryDirectory() as tmp:
                for fmt in raster:
                    paths = [os.path.join(tmp, f"{safe_name(n)}.{fmt}") for n in items]
                    pio.write_images(fig=list(items.values()), file=paths, width=1100, scale=2 if fmt == "png" else 1)
                    for n, pth in zip(items, paths):
                        with open(pth, "rb") as fh:
                            files[f"figures/{fmt}/{safe_name(n)}.{fmt}"] = fh.read()
        except Exception as e:  # noqa: BLE001
            problems.append(f"PNG/SVG export is not available on this computer ({type(e).__name__}: {str(e)[:120]}). "
                            "Install Chrome or run 'plotly_get_chrome'; the interactive HTML export still works.")
    if "html" in fmts:
        parts = ["<html><head><meta charset='utf-8'><title>DecoyFS figures</title></head><body style='font-family:Segoe UI,Arial;max-width:1100px;margin:auto'>"]
        for i, (n, f) in enumerate(items.items()):
            parts.append(f"<h3>{n}</h3>" + f.to_html(include_plotlyjs=True if i == 0 else False, full_html=False))
        parts.append("</body></html>")
        files["figures/interactive_figures.html"] = "\n".join(parts).encode("utf-8")
    return files, problems


def readme_text(res, subset_name, subset_cols, mode, extras):
    lines = [
        "DecoyFS export", "==============", "",
        f"Strategy used for the final dataset: {subset_name} ({len(subset_cols)} encoded columns)",
        f"Dataset format: {'original columns' if mode == 'original' else 'encoded numeric matrix'}",
        f"Extra columns kept: {', '.join(extras) if extras else 'none'}", "",
        "Contents", "--------",
        "final_dataset.csv        outcome + selected features, one row per sample with a known outcome",
        "tables/*.csv             every table shown in the app (feature report, CV results, predictions, thresholds...)",
        "results.xlsx             the same tables in one Excel workbook (if requested)",
        "figures/                 the figures you picked (PNG/SVG images and/or one interactive HTML file)",
        "config.json, methods.txt  settings, versions and a methods paragraph", "",
        "Reminder: only the cross-validated figures are out-of-sample. The final subset was chosen on all the data, so its",
        "accuracy on the same data would be optimistic. Selected variables are associations, not causes.",
    ]
    return "\n".join(lines)


def build_bundle(res, df, subset_name, subset_cols, mode="original", extras=(), table_names=(), figs=None, fig_formats=("png",),
                 excel=True):
    """ZIP with the final dataset, chosen tables, figures, Excel workbook, settings and methods text. Returns ``(bytes, problems)``."""
    problems = []
    buf = io.BytesIO()
    tbl = tables(res)
    ds = S.make_dataset(df, res, subset_cols, mode, extras)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("final_dataset.csv", ds.to_csv(index=False))
        z.writestr("README.txt", readme_text(res, subset_name, subset_cols, mode, list(extras)))
        z.writestr("config.json", json.dumps(dict(config=asdict(res.config), versions=res.versions, profile=res.profile,
                                                  final_dataset=dict(strategy=subset_name, columns=list(subset_cols), format=mode)),
                                              indent=2, default=str))
        z.writestr("methods.txt", S.methods_text(res))
        chosen = {n: tbl[n] for n in table_names if n in tbl}
        for n, t in chosen.items():
            z.writestr(f"tables/{n}.csv", t.to_csv(index=False))
        if excel and chosen:
            z.writestr("results.xlsx", excel_bytes(chosen, ds))
        if figs:
            files, pr = figures_to_files(figs, fig_formats)
            problems += pr
            for name, data in files.items():
                z.writestr(name, data)
    return buf.getvalue(), problems
