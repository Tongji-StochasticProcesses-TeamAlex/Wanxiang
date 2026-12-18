"""Estimate a station's daily irradiance-to-power ratio from similar forecasts."""

from dataclasses import dataclass

import numpy as np

from calibration import _moving_mean, _weather_arrays

ANALOG_DAYS = 24


@dataclass
class AnalogDays:
    descriptors: np.ndarray
    scale: np.ndarray
    ratios: np.ndarray


def _descriptors(ghi):
    smooth = _moving_mean(ghi, 13)
    mean = ghi.mean(axis=1)
    safe_mean = np.maximum(mean, 1e-6)
    return np.column_stack((
        mean, ghi.max(axis=1), (smooth > 0.025).mean(axis=1),
        np.abs(ghi - smooth).mean(axis=1) / safe_mean,
        np.abs(np.diff(ghi, axis=1)).mean(axis=1) / safe_mean,
    ))


def _weighted_median(values, weights):
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    position = np.searchsorted(cumulative, 0.5 * cumulative[-1])
    return float(values[order[position]])


def fit_analog(train):
    """Use complete historical days within each station and fit robust scales."""
    fitted = {}
    for site, table in train.groupby("site", sort=True):
        table = table.sort_values("time")
        ghi, _ = _weather_arrays(table, "nwp")
        power = (table.power_mw / table.capacity_mw).to_numpy().reshape(ghi.shape)
        descriptor = _descriptors(ghi)
        scale = np.maximum(np.quantile(descriptor, 0.75, axis=0)
                           - np.quantile(descriptor, 0.25, axis=0), 1e-4)
        ratio = power / np.maximum(ghi, 0.02)
        observed = np.asarray([_weighted_median(daily_ratio, daily_ghi)
                               for daily_ratio, daily_ghi in zip(ratio, ghi, strict=True)])
        fitted[site] = AnalogDays(descriptor / scale, scale, observed)
    return fitted


def predict_analog(fitted, forecast):
    training = fitted[forecast.site.iloc[0]]
    ghi, _ = _weather_arrays(forecast, "nwp")
    query = _descriptors(ghi)[0] / training.scale
    distances = np.sum((training.descriptors - query) ** 2, axis=1)
    nearest = np.argsort(distances, kind="stable")[:ANALOG_DAYS]
    selected = distances[nearest]
    weights = np.exp(-0.5 * (selected - selected[0]))
    ratio = _weighted_median(training.ratios[nearest], weights)
    return np.clip(ratio * ghi.ravel(), 0, 1) * forecast.capacity_mw.to_numpy()
