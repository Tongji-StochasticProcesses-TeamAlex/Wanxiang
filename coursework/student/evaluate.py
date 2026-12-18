"""Chronological development folds and the untouched course validation split."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import baseline
import solution

HANDED_OUT = Path(__file__).with_name("train.csv")
OUTPUT = Path(__file__).resolve().parents[1] / "results"
DEVELOPMENT = {"May": "2025-05-01", "August": "2025-08-01", "November": "2025-10-28"}
OFFICIAL = {"Course": "2025-11-30"}
FUTURE_COLUMNS = ["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]
METHODS = ("SeasonalNaive", "OriginalRidge", "NWPOnly", "NWPWithHistory")


def cases(table, start):
    for site, observed in table.groupby("site", sort=True):
        for index in range(4):
            left = start + pd.Timedelta(days=8 * index)
            issue = left + pd.Timedelta(days=7)
            stop = issue + pd.Timedelta(days=1)
            history = observed.loc[(observed.time >= left) & (observed.time < issue)]
            truth = observed.loc[(observed.time >= issue) & (observed.time < stop)]
            if len(history) != 672 or len(truth) != 96:
                raise ValueError(f"Incomplete sample for {site} on {issue.date()}")
            yield site, issue, history, truth


def evaluate(table, splits, *, initial=False):
    samples, traces = [], []
    for fold, cutoff in splits.items():
        print(f"Fitting {fold} < {cutoff}", flush=True)
        start = pd.Timestamp(cutoff)
        train = table.loc[table.time < start]
        ridge = baseline.fit(train)
        nwp = solution.fit_variant(train, False, irradiance_scaled=not initial)
        history_model = solution.fit_variant(train, True, irradiance_scaled=not initial)
        for site, issue, history, truth in cases(table, start):
            forecast = truth[FUTURE_COLUMNS].copy()
            target = truth.power_mw.to_numpy()
            capacity = forecast.capacity_mw.to_numpy()
            predictions = {
                "SeasonalNaive": history.power_mw.to_numpy()[-96:],
                "OriginalRidge": baseline.predict(ridge, history.copy(), forecast.copy()),
                "NWPOnly": solution.predict(nwp, history.copy(), forecast.copy()),
                "NWPWithHistory": solution.predict(history_model, history.copy(), forecast.copy()),
            }
            for method, prediction in predictions.items():
                if prediction.shape != (96,) or not np.isfinite(prediction).all():
                    raise ValueError(f"Invalid outputs for {method}, {site}, {issue}")
                samples.append({"fold": fold, "site": site, "date": issue.date(),
                                "method": method,
                                "nmae_pct": np.mean(np.abs(prediction - target) / capacity) * 100})
            traces.append(truth[["site", "time", "nwp_ghi", "lmd_ghi", "power_mw"]]
                          .assign(fold=fold, date=issue.date(), **predictions))
    return pd.DataFrame(samples), pd.concat(traces, ignore_index=True)


def plot_worst(samples, traces, out):
    final = "NWPWithHistory" if solution.USE_HISTORY else "NWPOnly"
    worst = samples.loc[samples.method == final].nlargest(1, "nmae_pct").iloc[0]
    plot = traces.loc[(traces.site == worst.site) & (traces.date == worst.date)]
    hour = np.arange(96) / 4
    fig, (ax, weather) = plt.subplots(2, 1, figsize=(8, 5), sharex=True,
                                     layout="constrained", height_ratios=[1.25, 1])
    ax.plot(hour, plot.power_mw, color="#18253a", label="Observed", lw=2.3)
    for method, color, style in [("OriginalRidge", "#dc7633", "--"),
                                 ("NWPOnly", "#02796f", "-"),
                                 ("NWPWithHistory", "#5366a7", ":")]:
        ax.plot(hour, plot[method], color=color, linestyle=style, label=method, lw=1.65)
    ax.set(ylabel="Power (MW)", title=f"Site {worst.site} / {worst.date} / hardest case for {final}")
    ax.legend(ncols=2, frameon=False)
    weather.plot(hour, plot.lmd_ghi, color="#18253a", label="Observed GHI", lw=2)
    weather.plot(hour, plot.nwp_ghi, color="#a27b37", label="Forecast GHI", lw=1.7)
    weather.set(xlabel="Local hour", ylabel="GHI (W/m²)", xticks=np.arange(0, 25, 4), xlim=(0, 24))
    weather.legend(frameon=False)
    for panel in (ax, weather):
        panel.grid(alpha=0.2)
    for extension in ("pdf", "png"):
        fig.savefig(out / f"q3_case.{extension}", dpi=230)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("dev", "official"))
    parser.add_argument("--data", type=Path, default=HANDED_OUT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--initial", action="store_true", help="Reproduce the initial direct-power fit on development folds")
    args = parser.parse_args()
    if args.initial and args.phase != "dev":
        parser.error("The initial model is a development-only diagnostic")
    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(args.data, parse_dates=["time"]).sort_values(["site", "time"])
    samples, traces = evaluate(table, DEVELOPMENT if args.phase == "dev" else OFFICIAL,
                               initial=args.initial)
    by_site = samples.pivot_table(index=["fold", "site"], columns="method", values="nmae_pct")
    by_fold = by_site.groupby("fold").mean().reindex(columns=METHODS)
    by_fold.loc["Mean"] = by_fold.mean()
    label = "initial_dev" if args.initial else args.phase
    samples.to_csv(args.out / f"q3_{label}_cases.csv", index=False, float_format="%.8f")
    by_site.to_csv(args.out / f"q3_{label}_sites.csv", float_format="%.8f")
    by_fold.to_csv(args.out / f"q3_{label}_summary.csv", float_format="%.8f")
    if args.phase == "official":
        traces.to_csv(args.out / "student_predictions.csv", index=False, float_format="%.8f")
        plot_worst(samples, traces, args.out)
    print(by_fold.to_string(float_format="%.4f"), flush=True)


if __name__ == "__main__":
    main()
