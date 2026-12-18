"""Tune the locked weather-to-power structure on pre-December rolling folds."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from analog_validation import FORECAST_COLUMNS, cases
from calibration import (DEFAULT_SETTINGS, _conversion_features, _irradiance_features,
                         _mix_irradiance, _weather_arrays, fit_calibration)

HERE = Path(__file__).resolve().parent
EARLY_MONTHS = pd.date_range("2025-03-01", "2025-07-01", freq="MS")
LATE_MONTHS = pd.date_range("2025-08-01", "2025-11-01", freq="MS")
ARCHIVED_DAYS = (5, 15, 23)
FRESH_DAYS = {8: (1, 2, 3, 4, 12, 20, 28, 31), 9: (2, 3, 4, 12, 20, 28),
              10: (1, 2, 3, 4, 12, 20, 28, 31), 11: (1, 2, 3)}
WEIGHTS = (0.35, 0.50, 0.65, 0.75, 0.85, 1.00)
TREE_SETTINGS = (DEFAULT_SETTINGS,
                 replace(DEFAULT_SETTINGS, max_leaf_nodes=7),
                 replace(DEFAULT_SETTINGS, max_leaf_nodes=11),
                 replace(DEFAULT_SETTINGS, max_leaf_nodes=23),
                 replace(DEFAULT_SETTINGS, min_samples_leaf=192),
                 replace(DEFAULT_SETTINGS, quantile=0.45),
                 replace(DEFAULT_SETTINGS, quantile=0.55))
GRID = tuple(replace(tree, calibrated_weight=weight) for tree in TREE_SETTINGS for weight in WEIGHTS)
BASE = GRID.index(DEFAULT_SETTINGS)


def evaluate_month(table, cutoff, settings_ids, days, *, fit_before=None):
    train = table.loc[table.time < (cutoff if fit_before is None else fit_before)]
    raw, temp, features, targets, records = [], [], [], [], []
    for site, date, history, truth in cases(table, cutoff, days):
        ghi, temperature = _weather_arrays(truth[FORECAST_COLUMNS], "nwp")
        raw.append(ghi[0])
        temp.append(temperature[0])
        features.append(_irradiance_features(ghi, temperature, history))
        targets.append((truth.power_mw / truth.capacity_mw).to_numpy())
        records.append({"month": f"{cutoff:%Y-%m}", "site": site, "date": date.date()})

    raw, temp, targets = np.stack(raw), np.stack(temp), np.stack(targets)
    features = np.concatenate(features)
    metadata = pd.DataFrame(records)
    results = []
    for tree in TREE_SETTINGS:
        tree_ids = [index for index in settings_ids
                    if replace(GRID[index], calibrated_weight=DEFAULT_SETTINGS.calibrated_weight) == tree]
        if not tree_ids:
            continue
        fitted = fit_calibration(train, use_weather_history=True, settings=tree)
        multiplier = fitted.irradiance_model.predict(features).reshape(raw.shape)
        coefficients = np.stack([fitted.power_coefficients[site] for site in metadata.site])
        for index in tree_ids:
            irradiance = _mix_irradiance(raw, multiplier, GRID[index].calibrated_weight)
            design = _conversion_features(irradiance, temp).reshape(*raw.shape, -1)
            fraction = (design @ coefficients[:, :, None])[..., 0].clip(0, 1)
            errors = 100 * np.abs(fraction - targets).mean(axis=1)
            results.append(metadata.assign(setting_id=index, nmae_pct=errors))
    return pd.concat(results, ignore_index=True)


def phase_scores(cases_frame):
    monthly = cases_frame.groupby(["setting_id", "site", "month"], as_index=False).nmae_pct.mean()
    overall = monthly.groupby("setting_id").nmae_pct.mean()
    site_c = monthly.loc[monthly.site.eq("C")].groupby("setting_id").nmae_pct.mean()
    return pd.DataFrame({"mean_nmae": overall, "c_nmae": site_c})


def choose(early):
    improvement = 1 - early.divide(early.loc[BASE])
    wins = improvement.gt(0).all(axis=1)
    if not wins.any():
        return BASE
    joint_gain = improvement.loc[wins].mean(axis=1)
    return int(joint_gain.idxmax())


def save_results(early, confirmation, winner, out):
    grid = pd.DataFrame([asdict(settings) for settings in GRID]).rename_axis("setting_id")
    grid.join(early).assign(selected=lambda frame: frame.index == winner).to_csv(
        out / "q3_tuning_grid.csv", float_format="%.8f")
    confirmation.to_csv(out / "q3_tuning_confirmation_cases.csv", index=False, float_format="%.8f")

    fresh = confirmation.loc[confirmation.cohort.eq("FreshDates")]
    archived = confirmation.loc[confirmation.cohort.eq("ArchivedDates")]
    cohorts = {"FreshDates": fresh, "ArchivedDates": archived, "AllConfirmation": confirmation}
    scores = {name: phase_scores(frame) for name, frame in cohorts.items()}
    passed = winner != BASE and all(
        scores[name].loc[winner].lt(scores[name].loc[BASE]).all()
        for name in ("FreshDates", "AllConfirmation")
    )
    summary = pd.concat(scores, names=["cohort", "setting_id"])
    summary.to_csv(out / "q3_tuning_confirmation_summary.csv", float_format="%.8f")
    by_month = confirmation.groupby(["cohort", "month", "site", "setting_id"], as_index=False).agg(
        nmae_pct=("nmae_pct", "mean"), dates=("date", "size"))
    by_month.to_csv(out / "q3_tuning_confirmation_months.csv", index=False, float_format="%.8f")
    pd.DataFrame([{**asdict(GRID[winner]), "selected_setting_id": winner, "baseline_setting_id": BASE,
                   "passed_confirmation": passed}]).to_csv(out / "q3_tuning_decision.csv", index=False)
    print(early.loc[list(dict.fromkeys((BASE, winner)))].to_string(float_format="%.4f"), flush=True)
    print(summary.to_string(float_format="%.4f"), flush=True)
    print(f"Passed confirmation: {passed}", flush=True)


def december_check(table, out):
    frozen = pd.read_csv(out / "q3_tuning_decision.csv").iloc[0]
    winner = int(frozen.selected_setting_id)
    settings_ids = tuple(dict.fromkeys((BASE, winner)))
    december = evaluate_month(table, pd.Timestamp("2025-12-01"), settings_ids, (7, 15, 23, 31),
                              fit_before=pd.Timestamp("2025-11-30"))
    summary = (december.groupby(["site", "setting_id"]).nmae_pct.mean().unstack("setting_id")
               .reindex(columns=settings_ids))
    summary.loc["Mean"] = summary.mean()
    summary.to_csv(out / "q3_tuning_december.csv", float_format="%.8f")
    print(summary.to_string(float_format="%.4f"), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=HERE / "train.csv")
    parser.add_argument("--out", type=Path, default=HERE.parent / "results")
    parser.add_argument("--december-check", action="store_true",
                        help="Read the already frozen pair and run only the December comparison")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(args.data, parse_dates=["time"])
    if args.december_check:
        december_check(table, args.out)
        return
    table = table.loc[table.time < "2025-12-01"].sort_values(["site", "time"])

    early = []
    for cutoff in EARLY_MONTHS:
        print(f"Parameter search {cutoff:%Y-%m}", flush=True)
        early.append(evaluate_month(table, cutoff, range(len(GRID)), range(1, cutoff.days_in_month + 1)))
    early_scores = phase_scores(pd.concat(early, ignore_index=True))
    winner = choose(early_scores)
    print(f"Frozen selection {winner}: {GRID[winner]}", flush=True)

    confirmation = []
    for cutoff in LATE_MONTHS:
        fresh = FRESH_DAYS[cutoff.month]
        print(f"Confirmation {cutoff:%Y-%m}", flush=True)
        frame = evaluate_month(table, cutoff, tuple(dict.fromkeys((BASE, winner))),
                               (*ARCHIVED_DAYS, *fresh))
        dates = pd.to_datetime(frame.date).dt.day
        confirmation.append(frame.assign(cohort=np.where(dates.isin(fresh), "FreshDates", "ArchivedDates")))
    save_results(early_scores, pd.concat(confirmation, ignore_index=True), winner, args.out)


if __name__ == "__main__":
    main()
