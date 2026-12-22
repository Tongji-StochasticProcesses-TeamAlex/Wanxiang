"""Paired, chronological check of the conversion layer only on January–July 2025.
Run from this script's directory using the Q3 Python dependencies.
The two oracle rows are only diagnostics, never inference inputs.
"""
from pathlib import Path
import sys
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

from evaluate import ROOT, Q3
import calibration

root = ROOT / "results" / "conversion"
root.mkdir(parents=True,exist_ok=True)
table = pd.read_csv(Q3 / "train.csv", parse_dates=["time"])
table = table.loc[table.time < pd.Timestamp("2025-08-01")].reset_index(drop=True)
assert table.time.max() < pd.Timestamp(2025, 8, 1)
original_features = calibration._forecast_features


def three_features(g, t):
    original = original_features(g, t)
    daylight = np.maximum((g > 0).sum(axis=1), 1) / 48
    mean = g.mean(axis=1)

    def roughness(x):
        return np.sqrt(np.mean(np.diff(x, n=2, axis=1)**2, axis=1))

    extra = np.column_stack((mean / daylight**2, roughness(g) / np.maximum(mean, 1e-6), roughness(t)))
    return np.concatenate((original, np.broadcast_to(extra[:, None, :], (*g.shape, 3))), axis=2)


def design(g, t):
    return np.stack([g, g*g, g*(t-20)/20], axis=-1)


def fit(x, y, penalty=0.01):
    x = x.reshape(-1, x.shape[-1])
    return np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y.ravel())


def within_day(g, t, p):
    """Estimate slopes through changes within each day, averaging daily intercepts."""
    x = np.stack([g, (t-20)/20], axis=-1)
    q = p / np.maximum(g, 1e-6)
    w = g**2
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-6)
    xbar = np.sum(w[:, :, None]*x, axis=1)
    qbar = np.sum(w*q, axis=1)
    slope = fit((x - xbar[:, None, :])*np.sqrt(w)[:, :, None], (q - qbar[:, None])*np.sqrt(w))
    return np.r_[np.mean(qbar - xbar@slope), slope]


def correction(g, t, p, coef, indices):
    """Correction from the previous seven days, using only available measurements."""
    past = indices[:, None] + np.arange(-7, 0)
    weights = 0.8 ** np.arange(6, -1, -1)
    error = p - design(g, t) @ coef
    scaled_error = (g * error).sum(axis=1)
    weight = (g ** 2).sum(axis=1)
    return 0.65 * (scaled_error[past] @ weights) / (weight[past] @ weights + 1e-4)


def run():
    diagnostics = []
    output = []
    for site, station in table.groupby("site"):
        g, t = calibration._weather_arrays(station, "lmd")
        p = (station.power_mw / station.capacity_mw).to_numpy().reshape(-1, 96)
        base = fit(design(g, t), p)
        error = p - design(g, t) @ base
        residual = (g * error).sum(axis=1) / (g**2).sum(axis=1)
        diagnostics.append(dict(site=site, days=len(g), lag1=np.corrcoef(residual[1:], residual[:-1])[0, 1],
                                fit_mae=100*np.mean(abs(error)), b1=base[0], b2=base[1], b3=base[2]))
    for month in range(3, 8):
        training = table[table.time.dt.month < month]
        calibration._forecast_features = three_features
        model = calibration.fit_calibration(training, use_weather_history=True)
        for site, station in table.groupby("site"):
            g, t = calibration._weather_arrays(station, "lmd")
            p = (station.power_mw / station.capacity_mw).to_numpy().reshape(-1, 96)
            n, u = calibration._weather_arrays(station, "nwp")
            m = station.time.dt.month.to_numpy().reshape(-1, 96)[:, 0]
            earlier = m < month
            j = np.flatnonzero(m == month)
            past = calibration._observed_weather_days(station)[j[:, None] + np.arange(-7, 0)]
            features = calibration._append_weather_history(three_features(n[j], u[j]), past)
            ratio = model.irradiance_model.predict(features.reshape(-1, features.shape[-1])).reshape(-1, 96)
            estimated = calibration._mix_irradiance(n[j], ratio, 0.75)
            x, y = design(g[earlier], t[earlier]), p[earlier]
            base = model.power_coefficients[site]
            weight = np.maximum(g[earlier], 0.02)
            coeffs = {
                "original": base,
                "weighted": fit(x/weight[:, :, None], y/weight),
                "within": within_day(g[earlier], t[earlier], y),
                "forecast_temp": fit(design(g[earlier], u[earlier]), y),
            }
            delta = correction(g, t, p, base, j)
            for source, ghi, temp in [
                ("raw", n[j], u[j]), ("three_features", estimated, u[j]),
                ("oracle_ghi", g[j], u[j]), ("oracle_weather", g[j], t[j]),
            ]:
                predictions = {key: design(ghi, temp) @ val for key, val in coeffs.items()}
                predictions["history"] = predictions["original"] + delta[:, None] * ghi
                loss = {key: np.mean(abs(pred.clip(0, 1) - p[j]), axis=1) * 100 for key, pred in predictions.items()}
                for i, day in enumerate(j):
                    output.append(dict(site=site, month=month, day=int(day)+1, source=source,
                                       **{key: val[i] for key, val in loss.items()}))
        print("validated", month, flush=True)
    result = pd.DataFrame(output)
    methods = list(predictions)
    print(pd.DataFrame(diagnostics).round(6).to_string(index=False))
    print(result.groupby("source")[methods].mean().round(6).to_string())
    focused = result[result.source == "three_features"]
    print(focused.groupby("month")[methods].mean().round(6).to_string())
    print(focused.groupby("site")[methods].mean().round(6).to_string())
    pd.DataFrame(diagnostics).to_csv(root / "diagnostics.csv", index=False)
    result.groupby(["source", "month", "site"])[methods].mean().to_csv(root / "monthly.csv")


if __name__ == "__main__":
    run()
