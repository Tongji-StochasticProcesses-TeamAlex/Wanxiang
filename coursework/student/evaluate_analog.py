"""Run the pre-December validation for the station-level analog candidate."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import solution
from analog_validation import ADDITIONAL_DAYS, choose_by_station, paired_errors, selection_months

HERE = Path(__file__).resolve().parent


def plot(monthly, output):
    c = monthly.loc[monthly.site.eq("C") & monthly.phase.isin(("Selection", "CombinedLater"))]
    c = c.sort_values("month").reset_index(drop=True)
    positions = list(range(len(c)))
    n_selection = c.phase.eq("Selection").sum()
    fig, axis = plt.subplots(figsize=(8, 3.6), layout="constrained")
    axis.axvspan(n_selection - 0.5, len(c) - 0.45, color="#dcefeb", alpha=0.7,
                 label="Later-month check")
    axis.plot(positions, c.current_nmae, "o--", color="#57688e", label="Previous ensemble", lw=1.8)
    axis.plot(positions, c.analog_nmae, "o-", color="#007d70", label="Analog + ridge", lw=2.1)
    axis.set(xticks=positions, xticklabels=c.month, ylabel="nMAE (%)",
             title="Site C / paired rolling validation", xlim=(-0.45, len(c) - 0.45))
    axis.grid(axis="y", alpha=0.22)
    axis.legend(frameon=False, ncols=2)
    for ext in ("pdf", "png"):
        fig.savefig(output / f"q3_analog_c_station.{ext}", dpi=230)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=HERE / "train.csv")
    parser.add_argument("--out", type=Path, default=HERE.parent / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(args.data, parse_dates=["time"])
    pre_december = table.loc[table.time < pd.Timestamp("2025-12-01")].sort_values(["site", "time"])

    early = paired_errors(pre_december, selection_months(pre_december),
                          solution.fit_candidates, solution.predict_candidates)
    chosen = choose_by_station(early)
    print("Chosen on March–July:", ", ".join(sorted(chosen)) or "none", flush=True)
    later_months = pd.date_range("2025-08-01", "2025-11-01", freq="MS")
    later = paired_errors(pre_december, later_months,
                          solution.fit_candidates, solution.predict_candidates)
    extra = paired_errors(pre_december.loc[pre_december.site.eq("C")], later_months,
                          solution.fit_candidates, solution.predict_candidates, days=ADDITIONAL_DAYS)
    cases = pd.concat([early.assign(phase="Selection"), later.assign(phase="LaterMonths"),
                       extra.assign(phase="AdditionalDays")], ignore_index=True)
    cases["selected_nmae"] = cases.analog_nmae.where(cases.site.isin(chosen), cases.current_nmae)
    later_c = cases.loc[cases.site.eq("C") & cases.phase.ne("Selection")]
    if later_c.duplicated(["site", "date"]).any():
        raise ValueError("The two later C-station date grids must be disjoint")
    comparison = pd.concat([cases, later_c.assign(phase="CombinedLater")], ignore_index=True)
    monthly = comparison.groupby(["phase", "site", "month"], as_index=False).agg(
        days=("date", "size"), current_nmae=("current_nmae", "mean"),
        analog_nmae=("analog_nmae", "mean"), selected_nmae=("selected_nmae", "mean"),
    )
    monthly["analog_gain_pp"] = monthly.current_nmae - monthly.analog_nmae
    monthly["use_analog"] = monthly.site.isin(chosen)
    scores = monthly.groupby(["phase", "site"], as_index=False).agg(
        months=("month", "size"), days=("days", "sum"), current_nmae=("current_nmae", "mean"),
        analog_nmae=("analog_nmae", "mean"), selected_nmae=("selected_nmae", "mean"),
        analog_month_wins=("analog_gain_pp", lambda gains: gains.gt(0).sum()),
    )
    scores["use_analog"] = scores.site.isin(chosen)
    for kind, frame in (("cases", cases), ("monthly", monthly), ("summary", scores)):
        frame.to_csv(args.out / f"q3_analog_{kind}.csv", index=False, float_format="%.8f")
    plot(monthly, args.out)
    print(scores.to_string(index=False, float_format="%.4f"), flush=True)


if __name__ == "__main__":
    main()
