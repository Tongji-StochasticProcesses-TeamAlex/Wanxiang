"""Compute the paired time splits, component comparisons and block intervals."""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
from pathlib import Path
import hashlib
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
Q3 = ROOT.parent / "q3"
sys.path.insert(0, str(Q3))
import solution as new
import baseline as ridge
import calibration as c

FORECAST = ["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]


@contextmanager
def three_features(c):
    original = c._forecast_features

    def extended(g, t):
        base = original(g, t)
        length = np.maximum((g > 0).sum(1), 1) / 48.
        def variability(x):
            return np.sqrt((np.diff(x, n=2, axis=1)**2).mean(1))
        day = np.column_stack([g.mean(1) / length**2, variability(g) / np.maximum(g.mean(1), 1e-6),
                               variability(t)])
        return np.concatenate([base, np.broadcast_to(day[:, None, :], (*g.shape, 3))], axis=2)

    c._forecast_features = extended
    try:
        yield
    finally:
        c._forecast_features = original


def evaluate_fold(task):
    mode, m = task
    table = pd.read_csv(Q3/"train.csv", parse_dates=["time"])
    cutoff = pd.Timestamp(2025, m, 1) if m < 12 else pd.Timestamp(2025, 11, 30)
    train = table[table.time < cutoff]
    candidate = new.fit(train)
    reference = c.fit_calibration(train, use_weather_history=True)
    with three_features(c):
        extra = c.fit_calibration(train, use_weather_history=True)
    linear = ridge.fit(train)
    if mode == "fixed":
        dates = pd.date_range(cutoff, "2025-11-30")
    else:
        dates = pd.date_range(pd.Timestamp(2025, m, 1), periods=pd.Timestamp(2025, m, 1).days_in_month)
    rows = []
    for site, d in table.groupby("site"):
        d = d.sort_values("time").reset_index(drop=True)
        ix = pd.Index(d.time)
        for date in dates:
            pos = ix.get_loc(date)
            h = d.iloc[pos-672:pos].reset_index(drop=True)
            y = d.iloc[pos:pos+96].reset_index(drop=True)
            fc = y[FORECAST].copy()
            assert len(h) == 672 and len(fc) == 96 and h.time.max() < fc.time.min()
            assert train.time.max() < date
            pred = dict(naive=h.power_mw.to_numpy()[-96:], ridge=ridge.predict(linear, h, fc))
            pred["original"] = c.predict_calibration(reference, h, fc, correct_efficiency=False)
            with three_features(c):
                pred["extra"] = c.predict_calibration(extra, h, fc, correct_efficiency=False)
            # Check the actual forecast API for every case, including the independent December days.
            pred["state"] = new.predict(candidate, h, fc)
            no_hist, _, _ = new._case(candidate, h, fc, previous=False)
            no_vol, _, _ = new._case(candidate, h, fc, volatility=False)
            pred["no_history"] = no_hist
            pred["no_variation"] = no_vol
            # Only now use the target to compute errors.
            case = dict(protocol=mode, cutoff=cutoff, date=date, site=site)
            for key, p in pred.items():
                assert p.shape == (96,) and np.isfinite(p).all()
                cap = y.capacity_mw.to_numpy()
                case[key] = 100 * np.mean(abs(p - y.power_mw.to_numpy()) / cap)
            assert (pred["state"] >= 0).all() and (pred["state"] <= cap).all()
            rows.append(case)
    print(mode, m, len(rows), flush=True)
    return pd.DataFrame(rows)


def interval(differences, block):
    rng = np.random.default_rng(42)
    n = len(differences)
    start = rng.integers(n, size=(10000, (n+block-1)//block))
    ix = (start[:, :, None] + np.arange(block)) % n
    sims = differences[ix.reshape(len(ix), -1)[:, :n]].mean(axis=1)
    return np.quantile(sims, [.025, .975])


def summarize(daily, out):
    metrics = ["naive", "ridge", "original", "extra", "state", "no_history", "no_variation"]
    monthly = daily[daily.protocol == "monthly"]
    late = monthly[monthly.date.dt.month >= 8]
    fixed = daily[daily.protocol == "fixed"]
    dec = daily[daily.protocol == "dec"]
    public = dec.date.dt.day.isin([7, 15, 23, 31])
    groups = {
        "Mar-Jul": monthly[monthly.date.dt.month < 8],
        "Aug-Nov": late, "Aug-Nov-fixed": fixed, "Dec-other": dec[~public],
        "Dec-public": dec[public], "Dec-all": dec,
    }
    for label, subset in [("Aug-Nov", late), ("fixed", fixed), ("Dec-other", dec[~public])]:
        for site, sub in subset.groupby("site"):
            groups[label+"-"+site] = sub
    for m, subset in monthly.groupby(monthly.date.dt.month):
        groups[f"month_{m:02d}"] = subset
    result = []
    for label, df in groups.items():
        # Equal daily counts across sites make this equivalent to the official score.
        days = df.groupby("date")[metrics].mean()
        row = dict(sample=label, dates=len(days), site_days=len(df), **days.mean().to_dict())
        for ref in ["original", "extra", "no_history", "no_variation"]:
            diff = (days[ref] - days.state).to_numpy()
            row[ref+"_gain_pp"] = diff.mean()
            row[ref+"_wins"] = (diff > 0).sum()
            if len(days) >= 100:
                for length in [8, 16, 24]:
                    row[f"{ref}_lo{length}"], row[f"{ref}_hi{length}"] = interval(diff, length)
        result.append(row)
    report = pd.DataFrame(result)
    report.to_csv(out/"summary.csv", index=False, float_format="%.8f")
    print(report.iloc[:, :10].round(4).to_string(index=False))
    intervals = []
    for label, sub in [("Aug-Nov", late), ("fixed", fixed)]:
        dates = sub.groupby("date")[metrics].mean()
        for i in range(len(dates)-24):
            block = dates.iloc[i:i+25:8]
            intervals.append(dict(sample=label, first=block.index[0], **block.mean().to_dict()))
    pd.DataFrame(intervals).to_csv(out/"four_dates.csv", index=False, float_format="%.8f")
    # Twelve disjoint 8-day cases per site. Every history starts in the evaluation period.
    days = fixed.groupby("date")[metrics].mean()
    assert len(days)==122 and fixed.groupby("date").site.nunique().eq(3).all()
    rows = []
    for i in range(len(days)-96+1):
        block = days.iloc[i+7:i+96:8]
        assert len(block)==12
        rows.append(dict(start=days.index[i], first=block.index[0], last=block.index[-1],
                         **block.mean().to_dict()))
    pd.DataFrame(rows).to_csv(out/"twelve_dates.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT/"results")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    tasks = [("monthly", m) for m in range(3, 12)]
    tasks += [("fixed", 8), ("dec", 12)]
    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            parts = list(pool.map(evaluate_fold, tasks))
    else:
        parts = list(map(evaluate_fold, tasks))
    combined = pd.concat(parts, ignore_index=True)
    assert len(combined) == 1284 and not combined.duplicated(["protocol", "site", "date"]).any()
    combined.to_csv(args.out/"daily.csv", index=False, float_format="%.9f")
    summarize(combined, args.out)
    print("solution.py SHA256", hashlib.sha256((Q3/"solution.py").read_bytes()).hexdigest())
