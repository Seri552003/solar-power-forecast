"""
app/dashboard.py
================
Interactive Streamlit dashboard for the solar power forecasting pipeline.

Reads the artefacts written by `python -m src.pipeline` (reports/predictions.csv,
reports/metrics.json, reports/shap_importance.csv) — so it runs without the raw
Kaggle data or any model training, e.g. on Streamlit Community Cloud.

Run:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation import (  # noqa: E402
    REGIME_ORDER,
    empirical_coverage,
    mae,
    mean_interval_width,
    skill_score,
)

REPORTS = REPO_ROOT / "reports"

# Reference categorical palette (validated for CVD separation), fixed per model.
COLORS = {
    "actual": "#555555",
    "lgbm": "#257de0",
    "persistence": "#f47230",
    "linear": "#00b894",
    "smart_persistence": "#f2a600",
    "band": "rgba(37, 125, 224, 0.20)",
    "band_line": "rgba(37, 125, 224, 0.0)",
}
MODEL_NAMES = {
    "lgbm": "LightGBM (tuned)",
    "linear": "Linear regression",
    "smart_persistence": "Smart persistence",
    "persistence": "Persistence",
}
INTERVALS = {"90%": ("q05", "q95"), "80%": ("q10", "q90"), "50%": ("q25", "q75")}
NOMINAL = {"90%": 0.90, "80%": 0.80, "50%": 0.50}

st.set_page_config(page_title="Solar Power Forecast", page_icon="☀️", layout="wide")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
@st.cache_data
def load_artifacts():
    preds_path = REPORTS / "predictions.csv"
    if not preds_path.exists():
        return None, None, None
    preds = pd.read_csv(preds_path, parse_dates=["ORIGIN_TIME", "TARGET_TIME"])
    metrics = json.loads((REPORTS / "metrics.json").read_text())
    shap_path = REPORTS / "shap_importance.csv"
    shap_imp = pd.read_csv(shap_path) if shap_path.exists() else None
    return preds, metrics, shap_imp


preds, metrics, shap_imp = load_artifacts()
if preds is None:
    st.error(
        "No predictions found in `reports/`. Run the pipeline first:\n\n"
        "```bash\npython -m src.pipeline\n```"
    )
    st.stop()


def interval_cols(level: str, method: str) -> tuple[str, str]:
    lo, hi = INTERVALS[level]
    prefix = {"Quantile regression": "raw_", "Conformal (CQR)": "cqr_"}[method]
    return prefix + lo, prefix + hi


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def base_layout(fig: go.Figure, height: int = 380, y_title: str = "", y_pct: bool = True):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        yaxis_title=y_title,
    )
    if y_pct:
        fig.update_yaxes(ticksuffix="%")
    return fig


# ----------------------------------------------------------------------------
# Sidebar filters
# ----------------------------------------------------------------------------
st.sidebar.header("Filters")
plants = sorted(preds["PLANT"].unique())
plant = st.sidebar.radio(
    "Plant", plants, format_func=lambda p: p.replace("_", " ").title(), horizontal=True
)
dates = sorted(preds["TARGET_TIME"].dt.date.unique())
date_range = st.sidebar.slider(
    "Test-period dates", min_value=dates[0], max_value=dates[-1], value=(dates[0], dates[-1]),
    format="MMM D",
)
level = st.sidebar.radio("Prediction interval", list(INTERVALS), horizontal=True)
method = st.sidebar.radio("Interval method", ["Quantile regression", "Conformal (CQR)"])
show_models = st.sidebar.multiselect(
    "Compare against", ["persistence", "linear", "smart_persistence"],
    default=["persistence"], format_func=MODEL_NAMES.get,
)
st.sidebar.caption(
    "Metrics use daylight steps only (night-time output is trivially zero) and are "
    "expressed as % of plant capacity."
)

lo_col, hi_col = interval_cols(level, method)
sel = preds[
    (preds["PLANT"] == plant)
    & (preds["TARGET_TIME"].dt.date >= date_range[0])
    & (preds["TARGET_TIME"].dt.date <= date_range[1])
].sort_values("TARGET_TIME")
day = sel[sel["IS_DAYLIGHT"]]

# ----------------------------------------------------------------------------
# Header & KPIs
# ----------------------------------------------------------------------------
st.title("☀️ Solar Power Forecast — 1 hour ahead")
st.caption(
    "LightGBM point forecast + quantile-regression prediction intervals on 15-min generation "
    "and weather-sensor data from two solar plants. Everything shown is the held-out test week "
    f"({dates[0]:%d %b} – {dates[-1]:%d %b %Y}); no test data was used for training or tuning."
)

if day.empty:
    st.warning("No daylight data in the selected range.")
    st.stop()

y = day["TARGET"]
lgbm_mae = mae(y, day["lgbm"])
persist_mae = mae(y, day["persistence"])
cov = empirical_coverage(y, day[lo_col], day[hi_col])
width = mean_interval_width(day[lo_col], day[hi_col])

k1, k2, k3, k4 = st.columns(4)
k1.metric("LightGBM MAE", pct(lgbm_mae), help="Mean absolute error, % of plant capacity")
k2.metric("Better than persistence", pct(skill_score(lgbm_mae, persist_mae)),
          help=f"Persistence MAE here: {pct(persist_mae)}")
k3.metric(f"{level} interval coverage", pct(cov),
          delta=f"{100 * (cov - NOMINAL[level]):+.1f} pts vs nominal", delta_color="off")
k4.metric(f"Mean {level} interval width", pct(width), help="% of plant capacity")

tab_fc, tab_unc, tab_reg, tab_trend, tab_model = st.tabs(
    ["📈 Forecast", "🎯 Uncertainty", "🌥️ Weather regimes", "📅 Trends", "🔍 Model & features"]
)

# ----------------------------------------------------------------------------
# Forecast tab
# ----------------------------------------------------------------------------
with tab_fc:
    fig = go.Figure()
    t = sel["TARGET_TIME"]
    fig.add_trace(go.Scatter(x=t, y=100 * sel[hi_col], line=dict(color=COLORS["band_line"]),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t, y=100 * sel[lo_col], fill="tonexty", fillcolor=COLORS["band"],
                             line=dict(color=COLORS["band_line"]), name=f"{level} interval",
                             customdata=100 * sel[hi_col],
                             hovertemplate=f"{level} interval: %{{y:.1f}}–%{{customdata:.1f}}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=t, y=100 * sel["TARGET"], name="Actual",
                             line=dict(color=COLORS["actual"], width=2),
                             hovertemplate="Actual: %{y:.1f}%<extra></extra>"))
    for m in show_models:
        fig.add_trace(go.Scatter(x=t, y=100 * sel[m], name=MODEL_NAMES[m],
                                 line=dict(color=COLORS[m], width=1.5, dash="dot"),
                                 hovertemplate=f"{MODEL_NAMES[m]}: %{{y:.1f}}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=t, y=100 * sel["lgbm"], name="LightGBM forecast",
                             line=dict(color=COLORS["lgbm"], width=2),
                             hovertemplate="LightGBM: %{y:.1f}%<extra></extra>"))
    base_layout(fig, height=430, y_title="AC power (% of capacity)")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Per-day summary** — was the truth inside the interval, and how good was the forecast?")
    daily = (
        day.assign(DATE=day["TARGET_TIME"].dt.date)
        .groupby("DATE")
        .apply(lambda g: pd.Series({
            "Regime (most common)": g["REGIME"].mode().iat[0] if g["REGIME"].notna().any() else "—",
            "LightGBM MAE": 100 * mae(g["TARGET"], g["lgbm"]),
            "Persistence MAE": 100 * mae(g["TARGET"], g["persistence"]),
            f"{level} coverage": 100 * empirical_coverage(g["TARGET"], g[lo_col], g[hi_col]),
        }), include_groups=False)
    )
    st.dataframe(
        daily.style.format({c: "{:.1f}%" for c in daily.columns if c != "Regime (most common)"}),
        use_container_width=True,
    )

# ----------------------------------------------------------------------------
# Uncertainty tab
# ----------------------------------------------------------------------------
with tab_unc:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Calibration (reliability) — nominal vs. empirical coverage**")
        rows = []
        for lvl in INTERVALS:
            for meth in ["Quantile regression", "Conformal (CQR)"]:
                lo, hi = interval_cols(lvl, meth)
                rows.append({"nominal": 100 * NOMINAL[lvl], "method": meth,
                             "coverage": 100 * empirical_coverage(y, day[lo], day[hi])})
        rel = pd.DataFrame(rows)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[40, 100], y=[40, 100], mode="lines", name="Perfect calibration",
                                 line=dict(color="#9c9c9c", dash="dash", width=1), hoverinfo="skip"))
        for meth, color, symbol in [("Quantile regression", COLORS["lgbm"], "circle"),
                                    ("Conformal (CQR)", COLORS["persistence"], "square")]:
            r = rel[rel["method"] == meth]
            fig.add_trace(go.Scatter(x=r["nominal"], y=r["coverage"], name=meth, mode="lines+markers",
                                     marker=dict(size=10, symbol=symbol), line=dict(color=color, width=2),
                                     hovertemplate="Nominal %{x:.0f}% → empirical %{y:.1f}%<extra>" + meth + "</extra>"))
        base_layout(fig, height=380, y_title="Empirical coverage")
        fig.update_layout(hovermode="closest")
        fig.update_xaxes(title="Nominal coverage", ticksuffix="%", range=[40, 100])
        fig.update_yaxes(range=[40, 100])
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown(f"**{level} interval by hour of day** — coverage and width")
        by_hour = (
            day.assign(HOUR=day["TARGET_TIME"].dt.hour)
            .groupby("HOUR")
            .apply(lambda g: pd.Series({
                "coverage": 100 * empirical_coverage(g["TARGET"], g[lo_col], g[hi_col]),
                "width": 100 * mean_interval_width(g[lo_col], g[hi_col]),
                "n": len(g),
            }), include_groups=False)
            .reset_index()
        )
        fig = go.Figure()
        fig.add_trace(go.Bar(x=by_hour["HOUR"], y=by_hour["coverage"], name="Empirical coverage",
                             marker=dict(color=COLORS["lgbm"], cornerradius=4),
                             customdata=by_hour["n"],
                             hovertemplate="%{x}:00 — coverage %{y:.1f}% (n=%{customdata})<extra></extra>"))
        fig.add_hline(y=100 * NOMINAL[level], line=dict(color="#9c9c9c", dash="dash", width=1),
                      annotation_text=f"nominal {level}", annotation_position="bottom right")
        base_layout(fig, height=380, y_title="Coverage")
        fig.update_layout(hovermode="closest", bargap=0.25)
        fig.update_xaxes(title="Hour of day (target time)", dtick=1)
        st.plotly_chart(fig, use_container_width=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(x=by_hour["HOUR"], y=by_hour["width"], name="Mean interval width",
                         marker=dict(color=COLORS["lgbm"], cornerradius=4),
                         hovertemplate="%{x}:00 — width %{y:.1f}% of capacity<extra></extra>"))
    base_layout(fig, height=260, y_title="Mean width")
    fig.update_layout(hovermode="closest", bargap=0.25, showlegend=False,
                      title=dict(text="Uncertainty is widest around midday, when clouds swing output most",
                                 font=dict(size=13)))
    fig.update_xaxes(title="Hour of day (target time)", dtick=1)
    st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------
# Weather regime tab
# ----------------------------------------------------------------------------
with tab_reg:
    st.markdown(
        "Each daylight step is labelled by its **clear-sky index** (observed irradiation ÷ clear-sky "
        "irradiation at that time of day, smoothed over 1 h): **clear** ≥ 0.8, **overcast** < 0.4, "
        "otherwise **partly cloudy**. The label uses observed weather and is for evaluation only — it "
        "is never a model input."
    )
    reg_rows = []
    for regime in REGIME_ORDER:
        g = day[day["REGIME"] == regime]
        if g.empty:
            continue
        row = {"Regime": regime, "Steps": len(g)}
        for m in ["persistence", "smart_persistence", "linear", "lgbm"]:
            row[MODEL_NAMES[m]] = 100 * mae(g["TARGET"], g[m])
        row[f"{level} coverage"] = 100 * empirical_coverage(g["TARGET"], g[lo_col], g[hi_col])
        row[f"{level} width"] = 100 * mean_interval_width(g[lo_col], g[hi_col])
        reg_rows.append(row)
    reg = pd.DataFrame(reg_rows)

    if reg.empty:
        st.info("No regime-labelled steps in this selection.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**MAE by weather regime**")
            fig = go.Figure()
            for m in ["persistence", "lgbm"] + [x for x in show_models if x not in ("persistence",)]:
                fig.add_trace(go.Bar(x=reg["Regime"], y=reg[MODEL_NAMES[m]], name=MODEL_NAMES[m],
                                     marker=dict(color=COLORS[m], cornerradius=4),
                                     hovertemplate="%{x}: %{y:.1f}%<extra>" + MODEL_NAMES[m] + "</extra>"))
            base_layout(fig, height=360, y_title="MAE (% of capacity)")
            fig.update_layout(barmode="group", hovermode="closest", bargap=0.3, bargroupgap=0.08)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.markdown(f"**{level} interval coverage & width by regime**")
            fig = go.Figure()
            fig.add_trace(go.Bar(x=reg["Regime"], y=reg[f"{level} coverage"], name="Coverage",
                                 marker=dict(color=COLORS["lgbm"], cornerradius=4),
                                 customdata=reg[f"{level} width"],
                                 hovertemplate="%{x}: coverage %{y:.1f}%, width %{customdata:.1f}%<extra></extra>"))
            fig.add_hline(y=100 * NOMINAL[level], line=dict(color="#9c9c9c", dash="dash", width=1),
                          annotation_text=f"nominal {level}", annotation_position="bottom right")
            base_layout(fig, height=360, y_title="Empirical coverage")
            fig.update_layout(hovermode="closest", bargap=0.45, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        fmt = {c: "{:.1f}%" for c in reg.columns if c not in ("Regime", "Steps")}
        st.dataframe(reg.set_index("Regime").style.format(fmt), use_container_width=True)
        if {"clear", "overcast"} <= set(reg["Regime"]):
            ratio = (reg.set_index("Regime").loc["overcast", MODEL_NAMES["lgbm"]]
                     / reg.set_index("Regime").loc["clear", MODEL_NAMES["lgbm"]])
            st.caption(f"LightGBM error is **{ratio:.1f}×** higher under overcast skies than clear skies "
                       "in this selection.")

# ----------------------------------------------------------------------------
# Trends tab
# ----------------------------------------------------------------------------
with tab_trend:
    d = day.assign(DATE=day["TARGET_TIME"].dt.date)
    models_for_trend = ["lgbm"] + show_models
    daily_mae = d.groupby("DATE").apply(
        lambda g: pd.Series({m: 100 * mae(g["TARGET"], g[m]) for m in models_for_trend}),
        include_groups=False,
    ).reset_index()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Daily MAE trend**")
        fig = go.Figure()
        for m in models_for_trend:
            fig.add_trace(go.Scatter(x=daily_mae["DATE"], y=daily_mae[m], name=MODEL_NAMES[m],
                                     mode="lines+markers", marker=dict(size=8),
                                     line=dict(color=COLORS[m], width=2),
                                     hovertemplate=MODEL_NAMES[m] + ": %{y:.1f}%<extra></extra>"))
        base_layout(fig, height=340, y_title="MAE (% of capacity)")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.markdown("**Daily energy — actual vs. forecast**")
        # 15-min power as fraction of capacity -> energy in capacity-hours (x 0.25 h)
        cap = float(sel["CAPACITY_KW"].iat[0])
        energy = (sel.assign(DATE=sel["TARGET_TIME"].dt.date)
                  .groupby("DATE")[["TARGET", "lgbm", lo_col, hi_col]].sum() * 0.25 * cap / 1000).reset_index()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=energy["DATE"], y=energy["TARGET"], name="Actual",
                             marker=dict(color=COLORS["actual"], cornerradius=4),
                             hovertemplate="Actual: %{y:.1f} MWh<extra></extra>"))
        fig.add_trace(go.Bar(x=energy["DATE"], y=energy["lgbm"], name="LightGBM forecast",
                             marker=dict(color=COLORS["lgbm"], cornerradius=4),
                             hovertemplate="Forecast: %{y:.1f} MWh<extra></extra>"))
        base_layout(fig, height=340, y_title="Energy (MWh)", y_pct=False)
        fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(f"**Rolling {level} interval coverage** (trailing 24 daylight steps ≈ half a day)")
    inside = ((day["TARGET"] >= day[lo_col]) & (day["TARGET"] <= day[hi_col])).astype(float)
    # Re-insert night steps as gaps so the line doesn't run across the night.
    rolling_cov = (100 * inside.rolling(24, min_periods=8).mean()).reindex(sel.index)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sel["TARGET_TIME"], y=rolling_cov, name="Rolling coverage",
                             mode="lines", connectgaps=False, line=dict(color=COLORS["lgbm"], width=2),
                             hovertemplate="Rolling coverage: %{y:.0f}%<extra></extra>"))
    fig.add_hline(y=100 * NOMINAL[level], line=dict(color="#9c9c9c", dash="dash", width=1),
                  annotation_text=f"nominal {level}", annotation_position="bottom right")
    base_layout(fig, height=280, y_title="Coverage")
    fig.update_layout(showlegend=False)
    fig.update_yaxes(range=[0, 105])
    st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------
# Model & features tab
# ----------------------------------------------------------------------------
with tab_model:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**SHAP feature importance** (mean |SHAP|, test set)")
        if shap_imp is not None:
            top = shap_imp.head(15).iloc[::-1]
            fig = go.Figure(go.Bar(x=top["mean_abs_shap_pct"], y=top["feature"], orientation="h",
                                   marker=dict(color=COLORS["lgbm"], cornerradius=4),
                                   hovertemplate="%{y}: %{x:.2f} pts of capacity<extra></extra>"))
            base_layout(fig, height=480, y_title="", y_pct=False)
            fig.update_layout(hovermode="closest", bargap=0.3)
            fig.update_xaxes(title="Mean |SHAP| (percentage points of capacity)")
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                "The model leans on the clear-sky profile at the target time, smart persistence "
                "(current cloudiness projected forward) and current output/irradiation — physically "
                "sensible drivers, with no reliance on spurious features."
            )
    with c2:
        st.markdown("**Overall test-set results (both plants, daylight)**")
        p = metrics["point"]
        overall = pd.DataFrame({
            "Model": [MODEL_NAMES[m] for m in ["persistence", "smart_persistence", "linear", "lgbm"]],
            "MAE": [p[m]["mae_pct"] for m in ["persistence", "smart_persistence", "linear", "lgbm"]],
            "RMSE": [p[m]["rmse_pct"] for m in ["persistence", "smart_persistence", "linear", "lgbm"]],
            "R²": [p[m]["r2"] for m in ["persistence", "smart_persistence", "linear", "lgbm"]],
            "vs persistence": [100 * p[m]["skill_vs_persistence"]
                                     for m in ["persistence", "smart_persistence", "linear", "lgbm"]],
        }).set_index("Model")
        st.dataframe(overall.style.format({"MAE": "{:.1f}%", "RMSE": "{:.1f}%", "R²": "{:.3f}",
                                           "vs persistence": "{:+.1f}%"}),
                     use_container_width=True)
        tuning = metrics.get("tuning")
        if tuning:
            st.markdown("**RandomizedSearchCV** (TimeSeriesSplit, MAE)")
            st.write(
                f"{tuning['search_iterations']} candidates × {tuning['cv_splits']} time-ordered folds. "
                f"CV MAE **{tuning['cv_mae_pct_tuned']:.2f}%** tuned vs "
                f"{tuning['cv_mae_pct_default']:.2f}% with LightGBM defaults."
            )
            st.json({k: (round(v, 4) if isinstance(v, float) else v)
                     for k, v in tuning["best_params"].items()}, expanded=False)

with st.expander("Raw predictions for this selection"):
    show_cols = ["TARGET_TIME", "PLANT", "REGIME", "TARGET", "lgbm", lo_col, hi_col] + show_models
    st.dataframe(sel[show_cols], use_container_width=True, hide_index=True)
    st.download_button("Download CSV", sel[show_cols].to_csv(index=False),
                       file_name=f"forecast_{plant}.csv", mime="text/csv")
