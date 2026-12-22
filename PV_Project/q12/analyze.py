"""Original Route B reproduction plots and a matched PVOD weather comparison."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COURSEWORK = Path(__file__).resolve().parent
UPSTREAM = COURSEWORK / "energy-expert"
sys.path[:0] = [str(UPSTREAM), str(UPSTREAM / "examples")]

from eneygyexpert.data import ForecastData
from eneygyexpert.pipeline import train_validation_test
from eneygyexpert.rolling_models import create_model
from eneygyexpert.rolling_models.report import save_pipeline_result
from eneygyexpert.test_rolling import rolling_test_forecast
from eneygyexpert.tuning import GridTunedWindowModel, direct_ridge_grid
from eneygyexpert.window_models import DirectRidgeWindowModel
from pvod_split_pipeline import load_station

H = 96
MODELS = ("SeasonalNaive", "AutoRidge", "NWPDirectRidge")
COLORS = dict(zip(MODELS, ["#d48142", "#5366a7", "#008276"], strict=True))
FUTURE_IRRADIANCE = ("nwp_globalirrad", "nwp_directirrad")
OBSERVED_IRRADIANCE = "lmd_totalirrad"
DAILY_LAG = "power_previous_day"


def save_figure(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=230)
    plt.close(fig)


def power_panel(axis, block, names):
    actual = block.loc[block.model == names[0]].sort_values("lead")
    axis.plot(actual.lead, actual.y, color="#172538", label="Observed", lw=2.3)
    for name in names:
        rows = block.loc[block.model == name].sort_values("lead")
        axis.plot(rows.lead, rows.y_pred, color=COLORS[name], label=name, lw=1.65)
    axis.set(ylabel="Power (dataset units)", xticks=[1, 24, 48, 72, 96], xlim=(1, 96))
    axis.legend(ncols=2, frameon=False, loc="best")
    axis.grid(alpha=0.2)


def q1_plot(out):
    table = pd.read_csv(out / "q1/test_comparison_forecasts.csv", parse_dates=["ds", "origin"])
    table = table.loc[table.model.isin(MODELS[:2])]
    origin = table.origin.min()
    group = table.loc[table.origin == origin]
    if len(group) != 2 * H:
        raise ValueError("The first test window must contain both model forecasts")
    fig, axis = plt.subplots(figsize=(8, 3.5), layout="constrained")
    power_panel(axis, group, MODELS[:2])
    axis.set(xlabel="Lead (15 min per step)", title=f"PVOD / first test window / issued after {origin:%Y-%m-%d %H:%M}")
    save_figure(fig, out, "q1_window")
    metrics = pd.read_csv(out / "q1/validation_scores.csv")[["model", "mae", "rmse", "n_origins"]]
    test = pd.read_csv(out / "q1/test_comparison_scores.csv")
    test = test.loc[test.model.isin(MODELS[:2]), ["model", "mae", "rmse", "n_origins"]]
    metrics.merge(test, on="model", suffixes=("_validation", "_test"), validate="one_to_one").to_csv(
        out / "q1_comparison.csv", index=False, float_format="%.8f")


def weather_change(irradiance, start):
    old = irradiance[start - H:start].sum()
    new = irradiance[start:start + H].sum()
    return abs(new - old) / max(new + old, 1e-12)


def scenario_analysis(frame, forecasts, boundaries, out):
    radiation = np.maximum(frame[FUTURE_IRRADIANCE[0]].to_numpy(), 0)
    position = pd.Index(frame.ds)
    train_end = position.get_loc(boundaries["train_end"])
    first_test = position.get_loc(boundaries["test_start"])
    train_starts = range(H + first_test % H, train_end - H + 2, H)
    changes = [weather_change(radiation, start) for start in train_starts]
    threshold = float(np.median(changes))
    records = []
    for origin, block in forecasts.groupby("origin", sort=True):
        change = weather_change(radiation, position.get_loc(origin) + 1)
        records.append({"origin": origin, "nwp_change": change,
                        "scenario": "high_change" if change > threshold else "low_change",
                        "shared_mae": block.absolute_error.mean()})
    windows = pd.DataFrame(records)
    joined = forecasts.merge(windows, on="origin", validate="many_to_one")
    scores = joined.groupby(["scenario", "model"], as_index=False).agg(
        windows=("origin", "nunique"), points=("lead", "size"),
        mae=("absolute_error", "mean"), mse=("squared_error", "mean"))
    scores["rmse"] = np.sqrt(scores.pop("mse"))
    scores.to_csv(out / "q2_scenarios.csv", index=False, float_format="%.8f")
    windows.to_csv(out / "q2_window_groups.csv", index=False, float_format="%.8f")

    worst = windows.nlargest(1, "shared_mae").iloc[0]
    case = joined.loc[joined.origin == worst.origin].merge(
        frame[["ds", FUTURE_IRRADIANCE[0], OBSERVED_IRRADIANCE]], on="ds", validate="many_to_one")
    actual = case.loc[case.model == MODELS[0]].sort_values("lead")
    diagnostics = case.assign(signed_error=case.y_pred - case.y).groupby("model", as_index=False).agg(
        mae=("absolute_error", "mean"), bias=("signed_error", "mean"), peak=("y_pred", "max"))
    diagnostics.to_csv(out / "q2_case_scores.csv", index=False, float_format="%.8f")
    pd.DataFrame([{"train_windows_for_threshold": len(changes), "threshold": threshold,
                   "case_origin": worst.origin, "case_scenario": worst.scenario,
                   "case_nwp_change": worst.nwp_change, "case_mean_mae": worst.shared_mae,
                   "case_peak_power": actual.y.max(),
                   "case_nwp_ghi_sum": actual[FUTURE_IRRADIANCE[0]].sum(),
                   "case_observed_ghi_sum": actual[OBSERVED_IRRADIANCE].sum()}]).to_csv(
                       out / "q2_diagnostics.csv", index=False, float_format="%.8f")

    fig, (power, weather) = plt.subplots(2, 1, figsize=(8, 5.1), sharex=True,
                                       layout="constrained", height_ratios=[1.35, 1])
    power_panel(power, case, MODELS)
    power.set_title(f"PVOD / highest pooled window MAE / {worst.origin:%Y-%m-%d %H:%M}")
    weather.plot(actual.lead, actual[OBSERVED_IRRADIANCE], color="#172538", lw=2.0,
                 label="Observed irradiance")
    weather.plot(actual.lead, actual[FUTURE_IRRADIANCE[0]], color="#bd8e2d", lw=1.7,
                 label="NWP global irradiance")
    weather.set(xlabel="Lead (15 min per step)", ylabel="Irradiance (dataset units)")
    weather.legend(frameon=False)
    weather.grid(alpha=0.2)
    save_figure(fig, out, "q2_case")
    print(scores.to_string(index=False), flush=True)
    return windows


def nwp_ablation(frame, result, windows, out):
    """Add the same available daily power lag to both arms, masking only NWP."""
    history = frame.assign(**{DAILY_LAG: frame.y.shift(H, fill_value=0)})
    known = (DAILY_LAG, *FUTURE_IRRADIANCE)
    data = ForecastData(history, "15min", historical_covariate_cols=(OBSERVED_IRRADIANCE, *known),
                        future_covariate_cols=known,
                        future_covariates=history[["unique_id", "ds", *known]])
    params = result.fixed_models[MODELS[-1]].get_params()

    def forecast(name, columns):
        model = DirectRidgeWindowModel(**(params | {"future_covariate_cols": columns, "alias": name}))
        return rolling_test_forecast(
            data, model, test_start=result.boundaries["test_start"],
            test_end=result.boundaries["test_end"], h=H, step_size=H, seasonality=H,
        ).forecasts[["origin", "lead", "absolute_error"]]

    full = forecast("DailyRidgeWithNWP", known)
    reduced = forecast("DailyRidgeWithoutNWP", (DAILY_LAG,))
    pairs = full.merge(
        reduced, on=["origin", "lead"],
        how="outer", validate="one_to_one", suffixes=("_with_nwp", "_without_nwp"),
    )
    if pairs.isna().any().any():
        raise ValueError("Weather ablation must have the same held-out points")
    per_window = pairs.groupby("origin", as_index=False).agg(
        mae_with_nwp=("absolute_error_with_nwp", "mean"),
        mae_without_nwp=("absolute_error_without_nwp", "mean"),
    ).merge(windows[["origin", "scenario"]], on="origin", validate="one_to_one")
    per_window["mae_reduction"] = per_window.mae_without_nwp - per_window.mae_with_nwp
    per_window["with_nwp_wins"] = per_window.mae_reduction.gt(0)
    by_scene = per_window.groupby("scenario").agg(
        windows=("origin", "size"), with_nwp_mae=("mae_with_nwp", "mean"),
        without_nwp_mae=("mae_without_nwp", "mean"),
        mean_reduction=("mae_reduction", "mean"), median_reduction=("mae_reduction", "median"),
        with_nwp_wins=("with_nwp_wins", "sum"),
    )
    per_window.to_csv(out / "q2_nwp_ablation_windows.csv", index=False, float_format="%.8f")
    by_scene.to_csv(out / "q2_nwp_ablation_summary.csv", float_format="%.8f")
    print(by_scene.to_string(), flush=True)


def q2(csv, out):
    frame = load_station(str(csv)).assign(unique_id="PVOD")
    data = ForecastData(frame, "15min", historical_covariate_cols=(OBSERVED_IRRADIANCE, *FUTURE_IRRADIANCE),
                        future_covariate_cols=FUTURE_IRRADIANCE,
                        future_covariates=frame[["unique_id", "ds", *FUTURE_IRRADIANCE]])
    direct = GridTunedWindowModel(
        direct_ridge_grid(historical_covariate_cols=(OBSERVED_IRRADIANCE,),
                          future_covariate_cols=FUTURE_IRRADIANCE, lags=(2, 4),
                          context_lengths=(672,), alphas=(0.1, 1.0), lower_bound=0),
        alias=MODELS[-1], inner_h=H, inner_step_size=H, seasonality=H,
    )
    result = train_validation_test(
        data, [create_model("SeasonalNaive", h=H, season_length=H),
               create_model("AutoRidge", h=H, season_length=H, num_samples=3, context_length=672), direct],
        h=H, step_size=H, seasonality=H, top_k=3,
    )
    save_pipeline_result(result, out / "q2")
    combined = pd.concat([result.test_results[name].forecasts for name in MODELS], ignore_index=True)
    expected = combined.groupby(["origin", "lead"]).model.nunique()
    if not expected.eq(len(MODELS)).all():
        raise ValueError("Methods do not share evaluation windows")
    windows = scenario_analysis(frame, combined, result.boundaries, out)
    nwp_ablation(frame, result, windows, out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("q1", "q2"))
    parser.add_argument("--csv", type=Path, default=UPSTREAM / "dataset/PVOD/station00.csv")
    parser.add_argument("--out", type=Path, default=COURSEWORK / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "q1":
        q1_plot(args.out)
    else:
        q2(args.csv, args.out)


if __name__ == "__main__":
    main()
