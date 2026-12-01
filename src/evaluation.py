"""
evaluation.py
=============
Metric helpers used by every training script, plus the final evaluation step
that turns saved test-set predictions into:

  * point-forecast metrics (MAE / RMSE / R², all as % of plant capacity) for
    persistence, smart persistence, linear regression and LightGBM,
  * skill vs. persistence,
  * calibration of the prediction intervals (empirical coverage vs. nominal,
    mean width, pinball loss),
  * an error breakdown by weather regime (clear / partly cloudy / overcast),
  * figures in reports/figures/ and a machine-readable reports/metrics.json.

Usage:
    python -m src.evaluation
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import get_path, load_config, load_json, save_json, setup_logging

logger = setup_logging(__name__)

REGIME_ORDER = ["clear", "partly cloudy", "overcast"]
MODEL_LABELS = {
    "persistence": "Persistence",
    "smart_persistence": "Smart persistence",
    "linear": "Linear regression",
    "lgbm": "LightGBM (tuned)",
}


# ----------------------------------------------------------------------------
# Point-forecast metrics (inputs are normalised by capacity -> x100 = %)
# ----------------------------------------------------------------------------
def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def r2(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def skill_score(model_error: float, reference_error: float) -> float:
    """Fractional improvement over a reference (e.g. persistence). 0.35 = 35% better."""
    return float(1 - model_error / reference_error)


def point_metrics(y_true, y_pred) -> dict:
    """MAE / RMSE as % of capacity, plus R²."""
    return {
        "mae_pct": 100 * mae(y_true, y_pred),
        "rmse_pct": 100 * rmse(y_true, y_pred),
        "r2": r2(y_true, y_pred),
        "n": int(len(y_true)),
    }


# ----------------------------------------------------------------------------
# Interval / quantile metrics
# ----------------------------------------------------------------------------
def empirical_coverage(y_true, lower, upper) -> float:
    y_true, lower, upper = map(np.asarray, (y_true, lower, upper))
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def mean_interval_width(lower, upper) -> float:
    return float(np.mean(np.asarray(upper) - np.asarray(lower)))


def pinball_loss(y_true, y_pred, q: float) -> float:
    diff = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def interval_pairs(quantiles: list[float]) -> list[tuple[float, float, float]]:
    """Symmetric (lower_q, upper_q, nominal_coverage) pairs from a quantile list,
    e.g. [0.05, 0.5, 0.95] -> [(0.05, 0.95, 0.90)]."""
    qs = sorted(quantiles)
    pairs = []
    for lo in qs:
        hi = round(1 - lo, 6)
        if lo < 0.5 and any(np.isclose(hi, q) for q in qs):
            pairs.append((lo, hi, round(hi - lo, 6)))
    return pairs


def quantile_col(q: float) -> str:
    return f"q{int(round(q * 100)):02d}"


def conformal_adjustment(y_true, lower, upper, nominal: float) -> float:
    """Conformalized quantile regression (Romano et al., 2019).

    Conformity score E_i = max(lower_i - y_i, y_i - upper_i): how far outside the
    raw interval the truth fell (negative = inside). The finite-sample-corrected
    `nominal` quantile of E on a held-out calibration set is the amount by which
    to widen (positive) or shrink (negative) every interval.
    """
    y_true, lower, upper = map(np.asarray, (y_true, lower, upper))
    scores = np.maximum(lower - y_true, y_true - upper)
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * nominal) / n)
    return float(np.quantile(scores, level, method="higher"))


# ----------------------------------------------------------------------------
# Weather regimes
# ----------------------------------------------------------------------------
def assign_weather_regime(df: pd.DataFrame, config: dict) -> pd.Series:
    """Label each daylight target step as clear / partly cloudy / overcast from
    the irradiation clear-sky index at the target time (smoothed over 1 hour
    per plant). Uses observed target-time weather — evaluation only, never a
    model input. Returns NaN for steps that aren't labelled (night, twilight)."""
    rc = config["evaluation"]["regimes"]
    out = pd.Series(np.nan, index=df.index, dtype=object)

    ordered = df.sort_values("TARGET_TIME")
    smoothed_irr = ordered.groupby("PLANT")["TARGET_IRRADIATION"].transform(
        lambda s: s.rolling(5, center=True, min_periods=1).mean()
    )
    cs = ordered["TARGET_CS_IRRADIATION"]
    kt = smoothed_irr / cs.where(cs > 0)
    labelled = cs >= rc["min_clear_sky_irradiation"]

    regime = np.where(
        kt >= rc["clear_min_kt"], "clear",
        np.where(kt < rc["overcast_max_kt"], "overcast", "partly cloudy"),
    )
    regime = pd.Series(regime, index=ordered.index).where(labelled & kt.notna())
    out.loc[regime.index] = regime
    return out


# ----------------------------------------------------------------------------
# Final evaluation
# ----------------------------------------------------------------------------
def evaluate_predictions(preds: pd.DataFrame, config: dict) -> dict:
    """Compute all headline metrics from the predictions table (daylight rows)."""
    qcfg = config["model"]["quantile_regression"]
    day = preds[preds["IS_DAYLIGHT"]].copy()
    y = day["TARGET"]

    results: dict = {"n_test_daylight": int(len(day)), "n_test_all": int(len(preds))}

    # --- point forecasts ---
    point = {}
    for col in MODEL_LABELS:
        point[col] = point_metrics(y, day[col])
        point[col]["mae_pct_all_hours"] = 100 * mae(preds["TARGET"], preds[col])
    for col in MODEL_LABELS:
        point[col]["skill_vs_persistence"] = skill_score(
            point[col]["mae_pct"], point["persistence"]["mae_pct"]
        )
    results["point"] = point

    # --- per plant ---
    results["per_plant"] = {}
    for plant, g in day.groupby("PLANT"):
        results["per_plant"][plant] = {
            "lgbm_mae_pct": 100 * mae(g["TARGET"], g["lgbm"]),
            "persistence_mae_pct": 100 * mae(g["TARGET"], g["persistence"]),
            "skill_vs_persistence": skill_score(
                mae(g["TARGET"], g["lgbm"]), mae(g["TARGET"], g["persistence"])
            ),
            "coverage_90": empirical_coverage(g["TARGET"], g["q05"], g["q95"]),
        }

    # --- intervals ---
    intervals = []
    for lo, hi, nominal in interval_pairs(qcfg["quantiles"]):
        lo_c, hi_c = quantile_col(lo), quantile_col(hi)
        entry = {
            "nominal": nominal,
            "lower_q": lo,
            "upper_q": hi,
            "coverage": empirical_coverage(y, day[lo_c], day[hi_c]),
            "mean_width_pct": 100 * mean_interval_width(day[lo_c], day[hi_c]),
        }
        for prefix, name in (("raw_", "quantile"), ("cqr_", "conformal")):
            if prefix + lo_c in day:
                lo_v, hi_v = day[prefix + lo_c], day[prefix + hi_c]
                entry[f"coverage_{name}"] = empirical_coverage(y, lo_v, hi_v)
                entry[f"mean_width_pct_{name}"] = 100 * mean_interval_width(lo_v, hi_v)
        intervals.append(entry)
    results["intervals"] = intervals
    results["pinball_loss_pct"] = {
        quantile_col(q): 100 * pinball_loss(y, day[quantile_col(q)], q) for q in qcfg["quantiles"]
    }

    # --- weather regimes ---
    regimes = {}
    for regime in REGIME_ORDER:
        g = day[day["REGIME"] == regime]
        if g.empty:
            continue
        regimes[regime] = {
            "n": int(len(g)),
            "share": float(len(g) / day["REGIME"].notna().sum()),
            **{f"{col}_mae_pct": 100 * mae(g["TARGET"], g[col]) for col in MODEL_LABELS},
            "lgbm_skill_vs_persistence": skill_score(
                mae(g["TARGET"], g["lgbm"]), mae(g["TARGET"], g["persistence"])
            ),
            "coverage_90": empirical_coverage(g["TARGET"], g["q05"], g["q95"]),
            "mean_width_90_pct": 100 * mean_interval_width(g["q05"], g["q95"]),
        }
    if "clear" in regimes and "overcast" in regimes:
        results["overcast_to_clear_error_ratio"] = (
            regimes["overcast"]["lgbm_mae_pct"] / regimes["clear"]["lgbm_mae_pct"]
        )
    results["regimes"] = regimes
    return results


def make_figures(preds: pd.DataFrame, results: dict, figures_dir) -> None:
    """Static figures for the README (the dashboard draws its own interactive ones)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})

    # 1. Forecast vs actual with 90% band, one panel per plant
    plants = sorted(preds["PLANT"].unique())
    fig, axes = plt.subplots(len(plants), 1, figsize=(12, 3.2 * len(plants)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, plant in zip(axes, plants):
        g = preds[preds["PLANT"] == plant].sort_values("TARGET_TIME")
        t = g["TARGET_TIME"]
        ax.fill_between(t, 100 * g["q05"], 100 * g["q95"], color="#9ecae1", alpha=0.6, lw=0,
                        label="90% prediction interval")
        ax.plot(t, 100 * g["TARGET"], color="#222222", lw=1.1, label="Actual")
        ax.plot(t, 100 * g["lgbm"], color="#257de0", lw=1.1, label="LightGBM forecast")
        ax.set_ylabel("AC power\n(% of capacity)")
        ax.set_title(plant.replace("_", " ").title(), loc="left", fontsize=10)
    axes[0].legend(loc="upper right", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("1-hour-ahead forecast on the held-out test week", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(figures_dir / "forecast_vs_actual.png")
    plt.close(fig)

    # 2. Reliability diagram (nominal vs empirical coverage)
    iv = pd.DataFrame(results["intervals"])
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="Perfect calibration")
    ax.plot(iv["nominal"], iv["coverage_quantile"], "o-", color="#257de0",
            label="LightGBM quantile regression")
    ax.plot(iv["nominal"], iv["coverage_conformal"], "s--", color="#f47230",
            label="+ conformal (CQR) adjustment")
    ax.set_xlabel("Nominal interval coverage")
    ax.set_ylabel("Empirical coverage (test, daylight)")
    ax.set_xlim(0.4, 1)
    ax.set_ylim(0.4, 1)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(figures_dir / "reliability_diagram.png")
    plt.close(fig)

    # 3. Error by weather regime
    reg = results["regimes"]
    names = [r for r in REGIME_ORDER if r in reg]
    x = np.arange(len(names))
    width = 0.38
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(x - width / 2, [reg[r]["persistence_mae_pct"] for r in names], width,
           color="#f47230", label="Persistence")
    ax.bar(x + width / 2, [reg[r]["lgbm_mae_pct"] for r in names], width,
           color="#257de0", label="LightGBM")
    ax.set_xticks(x, [f"{r}\n(n={reg[r]['n']})" for r in names])
    ax.set_ylabel("MAE (% of capacity)")
    ax.set_title("Forecast error by weather regime", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "error_by_regime.png")
    plt.close(fig)


def write_results_markdown(results: dict, path) -> None:
    """Human-readable results table (copied into the README)."""
    p = results["point"]
    lines = [
        "| Model | MAE | RMSE | R² | Skill vs persistence |",
        "|---|---|---|---|---|",
    ]
    for col, label in MODEL_LABELS.items():
        m = p[col]
        name = f"**{label}**" if col == "lgbm" else label
        lines.append(
            f"| {name} | {m['mae_pct']:.1f}% | {m['rmse_pct']:.1f}% | {m['r2']:.3f} | "
            f"{100 * m['skill_vs_persistence']:+.1f}% |"
        )
    lines += [
        "",
        "| Nominal | Quantile regression coverage | Mean width | Conformal (CQR) coverage | Mean width |",
        "|---|---|---|---|---|",
    ]
    for iv in results["intervals"]:
        lines.append(
            f"| {100 * iv['nominal']:.0f}% | {100 * iv['coverage_quantile']:.1f}% | "
            f"{iv['mean_width_pct_quantile']:.1f}% | {100 * iv['coverage_conformal']:.1f}% | "
            f"{iv['mean_width_pct_conformal']:.1f}% |"
        )
    lines += ["", "| Regime | Share | Persistence MAE | LightGBM MAE | 90% coverage |", "|---|---|---|---|---|"]
    for r in REGIME_ORDER:
        if r in results["regimes"]:
            g = results["regimes"][r]
            lines.append(
                f"| {r} | {100 * g['share']:.0f}% | {g['persistence_mae_pct']:.1f}% | "
                f"{g['lgbm_mae_pct']:.1f}% | {100 * g['coverage_90']:.1f}% |"
            )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    config = load_config()
    reports_dir = get_path(config["paths"]["reports_dir"])
    figures_dir = get_path(config["paths"]["figures_dir"])

    preds_path = reports_dir / "predictions.csv"
    if not preds_path.exists():
        raise FileNotFoundError(
            f"{preds_path} not found — run src.train_point_model and src.train_quantile_model first."
        )
    preds = pd.read_csv(preds_path, parse_dates=["ORIGIN_TIME", "TARGET_TIME"])
    preds["REGIME"] = assign_weather_regime(preds, config)
    preds.to_csv(preds_path, index=False, float_format="%.6g")

    results = evaluate_predictions(preds, config)
    tuning_path = reports_dir / "tuning.json"
    if tuning_path.exists():
        results["tuning"] = load_json(tuning_path)
    save_json(results, reports_dir / "metrics.json")
    write_results_markdown(results, reports_dir / "results.md")
    make_figures(preds, results, figures_dir)

    p = results["point"]
    iv90 = next(iv for iv in results["intervals"] if np.isclose(iv["nominal"], 0.9))
    logger.info("LightGBM MAE %.2f%% of capacity (persistence %.2f%%) -> %.1f%% better than persistence",
                p["lgbm"]["mae_pct"], p["persistence"]["mae_pct"], 100 * p["lgbm"]["skill_vs_persistence"])
    logger.info("90%% interval: empirical coverage %.1f%% (quantile regression), %.1f%% (conformal), "
                "mean width %.1f%% of capacity",
                100 * iv90["coverage_quantile"], 100 * iv90["coverage_conformal"], iv90["mean_width_pct"])
    if "overcast_to_clear_error_ratio" in results:
        logger.info("Overcast vs clear error ratio: %.1fx", results["overcast_to_clear_error_ratio"])
    logger.info("Wrote reports/metrics.json, reports/results.md and figures to %s", figures_dir)


if __name__ == "__main__":
    main()
