"""Chronological monthly paired comparison used for station-level model choice."""

import numpy as np
import pandas as pd

FORECAST_COLUMNS = ["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]
MIN_GAIN = 0.10
N_FOLDS = 5
MONTHLY_DAYS = (9, 10, 11, 17, 18, 19, 25, 26, 27)
ADDITIONAL_DAYS = (6, 7, 13, 14, 21, 22, 29, 30)


def first_selection_month(earliest):
    """Start after two complete months of training observations."""
    first = earliest.normalize()
    if first.day != 1:
        first = first + pd.offsets.MonthBegin()
    return first + pd.offsets.MonthBegin(2)


def selection_months(table):
    months = pd.date_range(first_selection_month(table.time.min()), periods=N_FOLDS, freq="MS")
    return [cutoff for cutoff in months if cutoff + pd.Timedelta(days=26, hours=23, minutes=45) <= table.time.max()]


def cases(table, cutoff, days):
    """Get the seven available days and the target day at each forecast date."""
    for site, station in table.groupby("site", sort=True):
        station = station.set_index("time", drop=False).sort_index()
        for day_of_month in days:
            day = cutoff + pd.Timedelta(days=day_of_month - 1)
            history = station.loc[day - pd.Timedelta(days=7):day - pd.Timedelta(minutes=15)]
            truth = station.loc[day:day + pd.Timedelta(hours=23, minutes=45)]
            if len(history) != 672 or len(truth) != 96:
                raise ValueError(f"Incomplete monthly case for {site} on {day.date()}")
            yield site, day, history.reset_index(drop=True), truth.reset_index(drop=True)


def paired_errors(table, months, fit_candidates, predict_candidates, *, days=MONTHLY_DAYS):
    """Fit both candidates before each month and compare on identical cases."""
    rows = []
    for cutoff in months:
        candidates = fit_candidates(table.loc[table.time < cutoff])
        for site, day, history, truth in cases(table, cutoff, days):
            current, analog = predict_candidates(candidates, history, truth[FORECAST_COLUMNS])
            target = truth.power_mw.to_numpy()
            capacity = truth.capacity_mw.to_numpy()
            rows.append(dict(site=site, month=f"{cutoff:%Y-%m}", date=day.date(),
                             current_nmae=100 * np.mean(np.abs(current - target) / capacity),
                             analog_nmae=100 * np.mean(np.abs(analog - target) / capacity)))
    return pd.DataFrame(rows)


def choose_by_station(errors):
    """Require >=0.10 percentage points and a majority of months before switching."""
    monthly = errors.groupby(["site", "month"])[["current_nmae", "analog_nmae"]].mean()
    gain = monthly.current_nmae - monthly.analog_nmae
    return {
        site for site, gains in gain.groupby(level="site")
        if len(gains) == N_FOLDS and gains.mean() >= MIN_GAIN and gains.gt(0).sum() >= 3
    }
