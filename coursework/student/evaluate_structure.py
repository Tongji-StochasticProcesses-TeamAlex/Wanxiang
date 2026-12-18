"""Compare model structures on fresh, non-overlapping pre-December windows."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import baseline
import solution
from analog_validation import FORECAST_COLUMNS, cases
from calibration import (WEATHER_HISTORY_DAYS, _conversion_features, fit_calibration,
                         predict_calibration, predict_irradiance)

HERE = Path(__file__).resolve().parent
SELECT = pd.date_range("2025-03-01", "2025-07-01", freq="MS")
CHECK = pd.date_range("2025-08-01", "2025-11-01", freq="MS")
DAYS = (5, 15, 23)
NEAR_TIE_PP = 0.03
MODELS = ("OriginalRidge", "PreviousStationBlend", "RawConversion", "CalibratedConversion",
          "PowerHistory", "WeatherHistory", "BothHistory")


def evaluate(table, months, phase):
    records = []
    for cutoff in months:
        print(f"{phase} {cutoff:%Y-%m}", flush=True)
        train = table.loc[table.time < cutoff]
        previous = solution.fit_previous(train)
        original = baseline.fit(train)
        no_history = fit_calibration(train, weather_warmup=WEATHER_HISTORY_DAYS)
        weather_history = fit_calibration(train, use_weather_history=True)
        for site, day, history, truth in cases(table, cutoff, DAYS):
            forecast = truth[FORECAST_COLUMNS]
            target = truth.power_mw.to_numpy()
            capacity = forecast.capacity_mw.to_numpy()
            observed_ghi = truth.lmd_ghi.to_numpy()
            predictions = {
                "OriginalRidge": baseline.predict(original, history, forecast),
                "PreviousStationBlend": solution.predict_previous(previous, history, forecast),
                "RawConversion": predict_calibration(no_history, None, forecast, calibrate_irradiance=False),
                "CalibratedConversion": predict_calibration(no_history, None, forecast),
                "PowerHistory": predict_calibration(no_history, history, forecast),
                "WeatherHistory": predict_calibration(weather_history, history, forecast, correct_efficiency=False),
                "BothHistory": predict_calibration(weather_history, history, forecast),
            }
            raw = float(np.abs(forecast.nwp_ghi.to_numpy() - observed_ghi).mean())
            calibrated = float(np.abs(predict_irradiance(no_history, None, forecast) - observed_ghi).mean())
            corrected = float(np.abs(predict_irradiance(weather_history, history, forecast) - observed_ghi).mean())
            # Replace only irradiance in the same power curve for an offline diagnostic.
            oracle_design = _conversion_features(np.maximum(observed_ghi, 0) / 1000,
                                                  forecast.nwp_temp.to_numpy())
            oracle = np.clip(oracle_design @ no_history.power_coefficients[site], 0, 1) * capacity
            oracle_error = 100 * np.mean(np.abs(target - oracle) / capacity)
            for model, predicted in predictions.items():
                if predicted.shape != (96,) or not np.isfinite(predicted).all():
                    raise ValueError(f"Invalid predictions from {model} for {site} on {day.date()}")
                records.append({"phase": phase, "month": f"{cutoff:%Y-%m}", "site": site,
                                "date": day.date(), "model": model,
                                "nmae_pct": 100 * np.mean(np.abs(target - predicted) / capacity)})
            records.append({"phase": phase, "month": f"{cutoff:%Y-%m}", "site": site,
                            "date": day.date(), "model": "GHI", "raw_ghi_mae": raw,
                            "calibrated_ghi_mae": calibrated, "history_ghi_mae": corrected,
                            "observed_ghi_power_nmae": oracle_error})
    return pd.DataFrame(records)


def select_model(selection):
    score = selection.loc[selection.model.ne("GHI")].groupby("model").nmae_pct.mean()
    near_best = score.le(score.min() + NEAR_TIE_PP)
    return next(name for name in MODELS if near_best.loc[name])


def confirmation_pass(check, selected):
    powered = check.loc[check.model.ne("GHI")]
    overall = powered.groupby("model").nmae_pct.mean()
    site_c = powered.loc[powered.site.eq("C")].groupby("model").nmae_pct.mean()
    return (overall[selected] < min(overall["PreviousStationBlend"], overall["OriginalRidge"])
            and site_c[selected] <= site_c["PreviousStationBlend"])


def save_results(data, selected, passed, out):
    power = data.loc[data.model.ne("GHI"), ["phase", "month", "site", "date", "model", "nmae_pct"]]
    weather = data.loc[data.model.eq("GHI")].drop(columns=["model", "nmae_pct"])
    weather_summary = weather.groupby(["phase", "site"], as_index=False)[
        ["raw_ghi_mae", "calibrated_ghi_mae", "history_ghi_mae", "observed_ghi_power_nmae"]].mean()
    monthly = power.pivot_table(index=["phase", "month", "site"], columns="model", values="nmae_pct")
    summary = monthly.groupby(["phase", "site"]).mean().reindex(columns=MODELS)
    for dataset, name, index in [(power, "cases", False), (monthly, "months", True),
                                 (summary, "sites", True), (weather_summary, "irradiance", False),
                                 (weather, "irradiance_cases", False)]:
        dataset.to_csv(out / f"q3_structure_{name}.csv", index=index, float_format="%.8f")
    pd.DataFrame([{"selected_on_march_july": selected, "passed_august_november": passed,
                   "near_tie_pp": NEAR_TIE_PP}]).to_csv(out / "q3_structure_decision.csv", index=False)

    means = summary.groupby("phase").mean()
    print(means.to_string(float_format="%.4f"), flush=True)
    print(summary.xs("C", level="site").to_string(float_format="%.4f"), flush=True)
    print(weather_summary.to_string(index=False, float_format="%.3f"), flush=True)
    scores = monthly.groupby("month").mean()
    fig, axis = plt.subplots(figsize=(8.1, 3.7), layout="constrained")
    idx = np.arange(len(scores))
    axis.axvspan(4.5, 8.4, color="#deeeea", label="Aug–Nov confirmation")
    styles = [("OriginalRidge", "#be6928", "--"), ("PreviousStationBlend", "#536685", ":"),
              (selected, "#007d72", "-")]
    for name, (color, line) in {name: (color, line) for name, color, line in styles}.items():
        axis.plot(idx, scores[name], color=color, linestyle=line, marker="o", lw=1.8, label=name)
    axis.set(xticks=idx, xticklabels=scores.index, ylabel="nMAE (%)",
             title="Fresh, non-overlapping forecast windows / three-station average", xlim=(-0.38, 8.38))
    axis.grid(axis="y", alpha=0.24)
    axis.legend(frameon=False, ncols=2)
    for extension in ("pdf", "png"):
        fig.savefig(out / f"q3_structure.{extension}", dpi=230)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=HERE / "train.csv")
    parser.add_argument("--out", type=Path, default=HERE.parent / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(args.data, parse_dates=["time"])
    table = table.loc[table.time < "2025-12-01"].sort_values(["site", "time"])
    selection = evaluate(table, SELECT, "Selection")
    selected = select_model(selection)
    print(f"Selected before confirmation: {selected}", flush=True)
    check = evaluate(table, CHECK, "Confirmation")
    passed = confirmation_pass(check, selected)
    save_results(pd.concat([selection, check], ignore_index=True), selected, passed, args.out)
    print(f"Confirmation passed: {passed}", flush=True)


if __name__ == "__main__":
    main()
