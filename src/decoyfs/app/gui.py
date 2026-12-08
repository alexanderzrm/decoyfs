"""Streamlit interface for DecoyFS. Start it with ``decoyfs-gui``."""
from __future__ import annotations

import base64
import io
import os
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

from decoyfs.app import export as E
from decoyfs.app import plots as P
from decoyfs.app import service as S
from decoyfs.app.help_content import HELP, illustration

ASSETS = Path(S.__file__).parent / "assets"

st.set_page_config(page_title="DecoyFS", page_icon=str(ASSETS / "icon.png"), layout="wide", initial_sidebar_state="expanded")
st.logo(str(ASSETS / "icon.png"), size="large")

CSS = """
<style>
.block-container{padding-top:2.2rem;max-width:1400px}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:16px}
div[data-testid="stMetric"]{background:rgba(128,128,128,.10);border-radius:14px;padding:12px 16px}
button[kind="primary"]{border-radius:999px;font-weight:600}
.dfs-hero{background:linear-gradient(135deg,rgba(20,184,166,.22),rgba(244,114,182,.16));border-radius:20px;padding:18px 28px;margin-bottom:18px;display:flex;align-items:center;gap:28px}
.dfs-hero img{height:120px;width:auto;flex:none}
.dfs-logo-light{display:none}
html[data-dfs-theme="light"] .dfs-logo-dark{display:none}
html[data-dfs-theme="light"] .dfs-logo-light{display:block}
html[data-dfs-theme="dark"] .dfs-logo-light{display:none}
html[data-dfs-theme="dark"] .dfs-logo-dark{display:block}
.dfs-hero h1{margin:0 0 4px 0;font-size:2rem;padding:0}
.dfs-hero p{margin:0;opacity:.85}
.dfs-step{display:inline-block;background:#14b8a6;color:#fff;border-radius:999px;padding:1px 12px;font-weight:700;margin-right:8px;font-size:.85rem}
.dfs-help h4{margin:.2rem 0 .4rem 0}
.dfs-tag{display:inline-block;border:1px solid rgba(128,128,128,.5);border-radius:999px;padding:0 10px;margin:2px 4px 2px 0;font-size:.85rem}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

INTRO = """
**What this tool does.** You give it a table (one row per patient/sample, one column per measurement) and tell it which column
is the outcome to predict. It finds the measurements that carry information about the outcome, using fake columns (pure noise and
shuffled copies of your own columns) as a yardstick: a measurement is kept only if it clearly beats the fakes. It then checks, with
cross-validation, how well one or more classifiers do with the selected measurements compared with using everything, and lets you
download the analysis, the figures and the reduced dataset.
"""
METRIC_LABELS = {k: v[0] for k, v in P.METRICS.items()}


def theme_name():
    try:
        return "light" if st.context.theme.type == "light" else "dark"
    except Exception:  # noqa: BLE001
        return "dark"


THEME = theme_name()


@st.cache_resource(show_spinner=False)
def _logo_uri(name):
    return "data:image/png;base64," + base64.b64encode((ASSETS / name).read_bytes()).decode()


# Streamlit does not rerun the script when the user switches Light/Dark, so the browser keeps a
# data-dfs-theme attribute up to date (CSS swaps the logo at once) and asks for one rerun so the
# charts are redrawn with the new palette.
THEME_WATCHER = """
<script>
(function () {
  const w = window.parent && window.parent.document ? window.parent : window;
  if (w.__dfsThemeWatcher) return;
  w.__dfsThemeWatcher = true;
  const doc = w.document;
  let last = null;
  const read = () => {
    const app = doc.querySelector('[data-testid="stApp"]');
    return app && w.getComputedStyle(app).colorScheme === 'light' ? 'light' : 'dark';
  };
  const rerun = () => {
    const find = () => [...doc.querySelectorAll('[role="menuitem"]')].find(x => /Rerun/.test(x.textContent));
    let item = find();
    if (item) { item.click(); return; }
    const menu = doc.querySelector('[data-testid="stMainMenu"] button');
    if (!menu) return;
    menu.click();
    setTimeout(() => { item = find(); if (item) item.click(); else menu.click(); }, 150);
  };
  const tick = () => {
    const cur = read();
    doc.documentElement.setAttribute('data-dfs-theme', cur);
    if (last !== null && cur !== last) setTimeout(rerun, 300);
    last = cur;
  };
  tick();
  setInterval(tick, 400);
})();
</script>
"""

@st.cache_data(show_spinner=False)
def _load(raw, name, sheet):
    return S.read_table(io.BytesIO(raw), name=name, sheet=sheet)


@st.cache_resource(show_spinner=False)
def _kaleido_available():
    try:
        import kaleido  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def step(n, title, sub=None):
    st.markdown(f"### <span class='dfs-step'>{n}</span>{title}", unsafe_allow_html=True)
    if sub:
        st.caption(sub)


def show(fig, key, height=None):
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, theme=None, key=key, width="stretch",
                    config=dict(displaylogo=False, toImageButtonOptions=dict(format="png", scale=2, filename=key)))


def chart(name, make, height=None):
    """Draw a figure in the current theme with a small menu to download it (white background, ready for a document)."""
    fig = make(THEME)
    if fig is None:
        st.info("This chart is not available for the current data or options.")
        return
    show(fig, f"fig_{name}", height)
    with st.popover("Download this chart", icon=":material/download:"):
        st.caption("Exported with the light theme, ready for slides and papers.")
        cols = st.columns(3)
        cols[0].download_button("Interactive HTML", lambda: E.figure_bytes(make("light"), "html"), f"{name}.html", "text/html",
                                key=f"dl_html_{name}", on_click="ignore")
        if _kaleido_available():
            cols[1].download_button("PNG", lambda: E.figure_bytes(make("light"), "png"), f"{name}.png", "image/png",
                                    key=f"dl_png_{name}", on_click="ignore")
            cols[2].download_button("SVG", lambda: E.figure_bytes(make("light"), "svg"), f"{name}.svg", "image/svg+xml",
                                    key=f"dl_svg_{name}", on_click="ignore")
        else:
            st.caption("PNG/SVG need the optional 'kaleido' package; the camera icon in the chart toolbar saves a PNG.")


def help_panel(module, keys, selected, title="Learn about each method"):
    """Right-hand card: pick a method (the one just ticked is shown automatically) and read what it is, with an example."""
    ss = st.session_state
    prev = ss.get(f"_prev_{module}", set())
    fresh = [k for k in selected if k not in prev]
    if fresh:
        ss[f"help_{module}"] = fresh[-1]
    ss[f"_prev_{module}"] = set(selected)
    if ss.get(f"help_{module}") not in keys:
        ss[f"help_{module}"] = keys[0]
    with st.container(border=True):
        st.caption(title.upper())
        cur = st.pills("method", keys, selection_mode="single", key=f"help_{module}", label_visibility="collapsed",
                       format_func=lambda k: ("\u2713 " if k in selected else "") + HELP[module][k][0]) or keys[0]
        name, what, when = HELP[module][cur]
        st.markdown(f"<div class='dfs-help'><h4>{name}</h4></div>", unsafe_allow_html=True)
        st.markdown(f"**What it is.** {what}")
        st.markdown(f"**Good to know.** {when}")
        fig = illustration(module, cur, THEME)
        if fig is not None:
            st.plotly_chart(fig, theme=None, key=f"ill_{module}_{cur}_{THEME}", width="stretch", config=dict(displayModeBar=False))


def checklist(module, keys, defaults):
    out = []
    for k in keys:
        if st.checkbox(HELP[module][k][0], value=k in defaults, key=f"ck_{module}_{k}", help=HELP[module][k][1]):
            out.append(k)
    return out


# ------------------------------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## DecoyFS")
    st.caption("Feature selection referenced to decoy controls.")
    st.markdown("**Steps**\n1. Data\n2. Outcome and variables\n3. Methods\n4. Run\n5. Results\n6. Download")
    st.divider()
    st.markdown("**Appearance**")
    st.caption("Light / Dark: menu at the top right (\u22ee) \u2192 Settings \u2192 Theme.")
    st.markdown("**Privacy**")
    st.caption("Everything runs on this computer. Your file is not uploaded anywhere.")

st.markdown(
    f"<div class='dfs-hero'><img class='dfs-logo-dark' alt='DecoyFS' src='{_logo_uri('logo-dark-bg.png')}'>"
    f"<img class='dfs-logo-light' alt='DecoyFS' src='{_logo_uri('logo-light-bg.png')}'><div><h1>Feature selection with decoy controls</h1>"
    "<p>Select the variables that carry signal, and check them against decoys.</p></div></div>",
    unsafe_allow_html=True)
st.html(THEME_WATCHER, unsafe_allow_javascript=True)
with st.expander("What does this do?"):
    st.markdown(INTRO)

# 1. data -----------------------------------------------------------------------------------------
with st.container(border=True):
    step(1, "Data")
    up = st.file_uploader("Table with samples in rows (CSV, TSV, Excel or Parquet)", type=["csv", "tsv", "txt", "xlsx", "xls", "parquet"])
    if up is None:
        st.info("Upload a file to start. Cells with 'NA', empty cells and decimal points are handled automatically. "
                "Demo files are in the 'examples/gui_demo' folder of the project.")
        st.stop()
    raw = up.getvalue()
    sheet = 0
    if up.name.lower().endswith((".xlsx", ".xls")):
        names = pd.ExcelFile(io.BytesIO(raw)).sheet_names
        sheet = st.selectbox("Sheet", names) if len(names) > 1 else names[0]
    try:
        df = _load(raw, up.name, sheet)
    except Exception as e:
        st.error(f"The file could not be read: {e}")
        st.stop()
    st.write(f"**{up.name}**: {len(df)} rows x {df.shape[1]} columns")
    st.dataframe(df.head(20), width="stretch")

# 2. variables ------------------------------------------------------------------------------------
with st.container(border=True):
    step(2, "Outcome and variables")
    cols = list(df.columns)
    a, b = st.columns(2)
    target = a.selectbox("Outcome to predict (the class / diagnosis column)", cols, index=len(cols) - 1)
    exclude = b.multiselect("Columns to leave out (identifiers, dates, free text, anything measured after the outcome)",
                            [c for c in cols if c != target])
    try:
        prof = S.profile_table(df, target, tuple(exclude))
    except Exception as e:
        st.error(str(e))
        st.stop()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Samples", prof["n"])
    c2.metric("Variables", prof["p"])
    c3.metric("Classes", len(prof["classes"]))
    c4.metric("Missing values", f"{prof['missing_share']:.1%}")
    for w in prof["warnings"]:
        st.warning(w)
    with st.expander("Data overview (class balance and missing values)"):
        g1, g2 = st.columns(2)
        with g1:
            show(P.class_balance(prof["classes"], THEME), "profile_classes")
        with g2:
            mf = P.missingness(df, [c for c in cols if c != target and c not in exclude], THEME)
            if mf is None:
                st.info("No missing values.")
            else:
                show(mf, "profile_missing")
    blocking = len(prof["classes"]) < 2 or any("continuous" in w or "minimum 5" in w for w in prof["warnings"])

# 3. methods --------------------------------------------------------------------------------------
st.markdown("### <span class='dfs-step'>3</span>Methods", unsafe_allow_html=True)
st.caption("Tick the options on the left. The card on the right explains each one with a small example.")

with st.container(border=True):
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("**How strict should the selection be?**")
        preset = st.radio("strictness", list(S.PRESETS), index=1, label_visibility="collapsed", key="preset",
                          format_func=lambda k: f"{HELP['preset'][k][0]}: {S.PRESETS[k]['description']}")
    with right:
        help_panel("preset", list(S.PRESETS), [preset])

with st.container(border=True):
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("**Ranking methods** (each one scores every variable; more methods give a more robust consensus)")
        rankers = checklist("ranker", list(S.RANKER_LABELS), set(S.AnalysisConfig.rankers))
    with right:
        help_panel("ranker", list(S.RANKER_LABELS), rankers)

with st.container(border=True):
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("**Decoy types** (the yardstick a variable has to beat)")
        controls = checklist("control", list(S.CONTROL_LABELS), {"random", "shadow"})
        stability = st.checkbox("Stability filter", value=False, key="ck_option_stability", help=HELP["option"]["stability"][1])
        alpha = st.slider("Shadow quantile (1 - alpha)", 0.01, 0.20, 0.05, 0.01, help=HELP["option"]["alpha"][1])
        with st.expander("Other options"):
            hc = st.radio("Categorical variables with more than 12 levels", ["drop", "ordinal"], horizontal=True,
                          help="'ordinal' codes the levels as 0,1,2...; only sensible when the levels have a natural order.")
            seed = st.number_input("Random seed", 0, 10**6, 0)
    with right:
        help_panel("control", list(S.CONTROL_LABELS), controls, "Learn about each decoy type")
        with st.expander("About the stability filter and alpha"):
            for k in ("stability", "alpha"):
                nm, what, when = HELP["option"][k]
                st.markdown(f"**{nm}.** {what} {when}")
                fig = illustration("option", k, THEME)
                if fig is not None:
                    st.plotly_chart(fig, theme=None, key=f"ill_option_{k}_{THEME}", width="stretch", config=dict(displayModeBar=False))

with st.container(border=True):
    evaluate = st.checkbox("Compare with other strategies and classifiers using cross-validation", True, key="evaluate")
    left, right = st.columns([3, 2], gap="large")
    with left:
        if evaluate:
            st.markdown("**Strategies to compare DecoyFS with**")
            comparators = checklist("comparator", list(S.COMPARATORS), {"none", "fixed_k", "cv_k"})
            st.markdown("**Classifiers** (choose one or more; each is evaluated on the same folds)")
            models = checklist("model", list(S.MODELS), {"logreg"})
            d1, d2 = st.columns(2)
            folds = d1.number_input("Folds", 3, 10, 5)
            reps = d2.number_input("Repetitions", 1, 10, 1)
            if len(models) > 1:
                st.caption(f"{len(models)} classifiers: the run takes about {len(models)} times longer.")
        else:
            comparators, models, folds, reps = ["none"], ["logreg"], 5, 1
    with right:
        if evaluate:
            help_panel("comparator", list(S.COMPARATORS), comparators, "Learn about each strategy")
            help_panel("model", list(S.MODELS), models, "Learn about each classifier")
        else:
            st.info("Without the comparison you only get the selected variables and the decoy report.")

# 4. run ------------------------------------------------------------------------------------------
with st.container(border=True):
    step(4, "Run")
    problems = []
    if blocking:
        problems.append("Fix the problems in step 2 before running.")
    if not rankers or not controls:
        problems.append("Choose at least one ranking method and one decoy type.")
    if evaluate and (not models or not comparators):
        problems.append("Choose at least one classifier and one strategy to compare.")
    for m in problems:
        st.error(m)
    go = st.button("Run analysis", type="primary", disabled=bool(problems))
    if go:
        cfg = S.AnalysisConfig(preset=preset, rankers=tuple(rankers), controls=tuple(controls), alpha=alpha, stability=stability,
                               comparators=tuple(comparators), models=tuple(models), cv=int(folds), n_repeats=int(reps),
                               random_state=int(seed), high_cardinality=hc, exclude=tuple(exclude), evaluate=evaluate)
        bar = st.progress(0.0, text="Starting")
        try:
            res = S.run_analysis(df, target, cfg, progress=lambda m, f: bar.progress(min(f, 1.0), text=m))
        except Exception as e:
            bar.empty()
            st.error(f"The analysis failed: {e}")
            st.stop()
        bar.empty()
        st.session_state["res"] = res
        st.session_state["res_df"] = df
        st.session_state.pop("figs_light", None)
        st.session_state.pop("bundle", None)

# 5. results --------------------------------------------------------------------------------------
res = st.session_state.get("res")
if res is None:
    st.stop()
rdf = st.session_state["res_df"]
comp, summ = res.comparison, res.summary
n_rankers = int(res.report["n_rankers"].iloc[0])
ylab = res.reduced[res.target].astype(str).to_numpy()

with st.container(border=True):
    step(5, "Results")
    st.success(f"{len(res.selected_variables)} of {res.profile['p']} variables selected in {res.seconds:.0f} s "
               f"(outcome '{res.target}'). Charts are interactive: hover, zoom, and use the toolbar.")
    for n in res.notes:
        st.warning(n)
    section = st.segmented_control("section", ["Overview", "Performance", "Curves and errors", "Features", "Tables", "Methods text"],
                                   default="Overview", label_visibility="collapsed", key="section") or "Overview"

    if section == "Overview":
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Variables selected", f"{len(res.selected_variables)} / {res.profile['p']}")
        k2.metric("Encoded columns kept", f"{len(res.selected_encoded)} / {len(res.report)}")
        if summ is not None:
            best = summ.sort_values("auroc", ascending=False).iloc[0]
            k3.metric("Best AUROC", f"{best['auroc']:.3f}", help=f"{best['selector']} with {S.MODELS.get(best['model'], best['model'])}")
            dec = summ[summ["selector"] == "DecoyFS"]["auroc"].mean()
            ref = summ[summ["selector"] == P.REFERENCE]["auroc"].mean()
            k4.metric("DecoyFS AUROC (mean of classifiers)", f"{dec:.3f}", None if pd.isna(ref) else f"{dec - ref:+.4f} vs all features")
        st.markdown("**Selected variables**")
        st.markdown("".join(f"<span class='dfs-tag'>{v}</span>" for v in res.selected_variables) or "none", unsafe_allow_html=True)
        c1, c2 = st.columns([3, 2])
        with c1:
            top = st.slider("Features shown", 10, 60, 30, key="top_votes")
            chart("votes", lambda t: P.votes_bar(res.report, res.selected_encoded, top, t))
        with c2:
            chart("decoy_pass_rates", lambda t: P.decoy_rates(res.null_pass_rate, res.fdp_estimate, t))
            st.caption("Estimated false-discovery proportion (empirical, no formal guarantee): "
                       + ", ".join(f"{k} {v:.1%}" for k, v in res.fdp_estimate.items()))
        st.dataframe(res.variables, width="stretch", hide_index=True)

    elif section == "Performance":
        if summ is None:
            st.info("The comparison was not requested.")
        else:
            st.caption("Selection was repeated inside every training fold, so these figures are out-of-sample. "
                       "The axes are fitted to the data: check the scale before judging the size of a difference.")
            f1, f2, f3 = st.columns(3)
            metric = f1.selectbox("Metric", list(METRIC_LABELS), format_func=METRIC_LABELS.get, key="perf_metric")
            kind = f2.radio("Style", ["dots", "bars"], horizontal=True, key="perf_kind",
                            format_func=lambda k: "Dots with error bars" if k == "dots" else "Bars (axis zoomed)")
            all_models = list(dict.fromkeys(comp["model"]))
            shown = f3.multiselect("Classifiers", all_models, default=all_models, format_func=lambda m: S.MODELS.get(m, m), key="perf_models")
            cf = comp[comp["model"].isin(shown)]
            sf = summ[summ["model"].isin(shown)]
            if cf.empty:
                st.info("Select at least one classifier.")
            else:
                chart("performance", lambda t: P.metric_comparison(cf, metric, t, kind))
                st.dataframe(sf, width="stretch", hide_index=True)
                if sf["model"].nunique() > 1:
                    chart("model_x_strategy", lambda t: P.metric_heatmap(sf, metric, t))
                chart("folds", lambda t: P.fold_distribution(cf, metric, t))
                g1, g2 = st.columns(2)
                with g1:
                    chart("vs_features", lambda t: P.performance_vs_features(cf, metric, t))
                with g2:
                    chart("delta_vs_all", lambda t: P.paired_delta(cf, metric, t))
                chart("selection_time", lambda t: P.selection_time(cf, t))

    elif section == "Curves and errors":
        if res.predictions is None:
            st.info("The comparison was not requested.")
        else:
            st.caption("Pooled out-of-fold predictions: every sample is predicted by a model that never saw it.")
            h1, h2, h3 = st.columns(3)
            mo = h1.selectbox("Classifier", list(dict.fromkeys(res.predictions["model"])), format_func=lambda m: S.MODELS.get(m, m),
                              key="cv_model")
            sel_s = h2.selectbox("Strategy (confusion matrix)",
                                 list(dict.fromkeys(res.predictions.loc[res.predictions["model"] == mo, "selector"])), key="cv_sel")
            zoom = h3.checkbox("Zoom the curves to where they differ", value=True, key="cv_zoom")
            c1, c2 = st.columns(2)
            with c1:
                chart("roc", lambda t: P.roc_curves(res.predictions, res.classes, mo, t, zoom))
            with c2:
                chart("pr", lambda t: P.pr_curves(res.predictions, res.classes, mo, t, zoom))
            c3, c4 = st.columns(2)
            with c3:
                norm = st.checkbox("Row-normalised confusion matrix", value=True, key="cv_norm")
                chart("confusion", lambda t: P.confusion_matrix(res.predictions, res.classes, mo, sel_s, t, norm))
            with c4:
                if len(res.classes) == 2:
                    chart("calibration", lambda t: P.calibration(res.predictions, res.classes, mo, t))
                else:
                    st.info("Calibration is shown for two-class problems.")

    elif section == "Features":
        top = st.slider("Features shown in rankings", 10, 60, 30, key="top_feat")
        chart("votes_features", lambda t: P.votes_bar(res.report, res.selected_encoded, top, t))
        c1, c2 = st.columns(2)
        with c1:
            chart("decoys_beaten", lambda t: P.beat_scatter(res.report, res.selected_encoded, t))
        with c2:
            chart("ranker_agreement", lambda t: P.ranker_heatmap(res.report, res.selected_encoded, top, t))
        chart("score_vs_threshold", lambda t: P.score_vs_threshold(res.report, res.thresholds, res.selected_encoded, t))
        chart("selected_correlation", lambda t: P.correlation_heatmap(res.encoded, res.selected_encoded, t))
        chart("selected_by_class", lambda t: P.feature_distributions(res.encoded, ylab, res.selected_encoded, t))
        chart("pca_all_vs_selected", lambda t: P.projection(res.encoded, ylab, res.selected_encoded, t))

    elif section == "Tables":
        tbl = E.tables(res)
        name = st.selectbox("Table", list(tbl), key="tbl_name")
        st.dataframe(tbl[name], width="stretch", hide_index=True)
        st.download_button("Download this table (CSV)", tbl[name].to_csv(index=False).encode("utf-8"), f"{name}.csv", "text/csv",
                           key="tbl_dl")

    else:
        st.text_area("Paste into the methods section", S.methods_text(res), height=240)
        st.caption("Only the cross-validated figures are out-of-sample. Selected variables are associations, not causes.")

# 6. downloads ------------------------------------------------------------------------------------
with st.container(border=True):
    step(6, "Download", "Choose the strategy and format of the final dataset, then pick whatever else you want in the package.")
    st.markdown("**Final dataset**")
    custom = "DecoyFS: custom vote threshold"
    options = {f"DecoyFS ({res.config.preset})": res.subsets.get("DecoyFS", res.selected_encoded), custom: None}
    options.update({k: v for k, v in res.subsets.items() if k != "DecoyFS"})
    d1, d2 = st.columns(2)
    choice = d1.selectbox("Features to keep, according to", list(options), key="dl_subset")
    if choice == custom:
        votes_needed = d1.slider(f"Rankers that must confirm a feature (out of {n_rankers})", 1, n_rankers,
                                 max(1, (n_rankers + 1) // 2), key="dl_votes")
        cols_sel = S.vote_subset(res, votes_needed)
        if res.config.stability:
            d1.caption("This threshold ignores the stability filter.")
    else:
        cols_sel = options[choice]
    mode = d2.radio("Columns in the file", ["original", "encoded"], key="dl_mode",
                    format_func=lambda m: "Original columns, as in my file" if m == "original"
                    else "Numeric matrix used by the analysis (categories one-hot encoded)")
    extras = d2.multiselect("Also keep these columns (for example an identifier)", [c for c in rdf.columns if c != res.target],
                            key="dl_extras")
    ds = S.make_dataset(rdf, res, cols_sel, mode, extras)
    st.caption(f"{len(cols_sel)} encoded columns kept; the file has {ds.shape[1]} columns and {len(ds)} rows (outcome included).")
    st.dataframe(ds.head(8), width="stretch", hide_index=True)
    b1, b2 = st.columns(2)
    b1.download_button("Download final dataset (CSV)", lambda: ds.to_csv(index=False).encode("utf-8"), "final_dataset.csv", "text/csv",
                       type="primary", on_click="ignore", key="dl_ds_csv")
    b2.download_button("Download final dataset (Excel)", lambda: E.excel_bytes({}, ds), "final_dataset.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", on_click="ignore", key="dl_ds_xlsx")

    st.divider()
    st.markdown("**Full package (ZIP)**: dataset + the tables and figures you choose")
    tbl_all = E.tables(res)
    tsel = st.multiselect("Tables", list(tbl_all), default=[t for t in tbl_all if t != "cv_predictions"], key="dl_tables")
    if "figs_light" not in st.session_state:
        with st.spinner("Preparing the figure list"):
            st.session_state["figs_light"] = P.build_figures(res, "light")
    figs = st.session_state["figs_light"]
    groups = list(dict.fromkeys(g for g, _ in figs.values()))
    gsel = st.multiselect("Figure groups", groups, default=groups, key="dl_groups")
    names = [n for n, (g, _) in figs.items() if g in gsel]
    fsel = st.multiselect("Figures (remove the ones you do not want)", names, default=names, key=f"dl_figs_{'_'.join(gsel)}")
    fmts = st.multiselect("Figure formats", list(E.FIG_FORMATS), default=["png", "html"] if _kaleido_available() else ["html"],
                          key="dl_fmts", help="PNG and SVG are images for documents; HTML keeps the charts interactive.")
    xl = st.checkbox("Include an Excel workbook with the chosen tables", True, key="dl_excel")
    if st.button("Prepare package", key="dl_build"):
        with st.spinner("Building the package (images can take a minute)"):
            data, probs = E.build_bundle(res, rdf, choice, cols_sel, mode, extras, tsel, {n: figs[n][1] for n in fsel},
                                         tuple(fmts), xl)
        st.session_state["bundle"] = (data, probs)
    if "bundle" in st.session_state:
        data, probs = st.session_state["bundle"]
        for pmsg in probs:
            st.warning(pmsg)
        st.download_button(f"Download package ({len(data) / 1e6:.1f} MB)", data, "decoyfs_package.zip", "application/zip",
                           type="primary", key="dl_bundle")

    def _quick():
        with tempfile.TemporaryDirectory() as tmp:
            S.write_report(res, tmp)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                for f in sorted(os.listdir(tmp)):
                    z.write(os.path.join(tmp, f), f)
        return buf.getvalue()

    st.download_button("Quick report (HTML + CSV tables + settings)", _quick, "decoyfs_report.zip", "application/zip",
                       on_click="ignore", key="dl_quick")
