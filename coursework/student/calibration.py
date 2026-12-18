"""Pooled irradiance calibration and station-specific power conversion."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import HistGradientBoostingRegressor

POINTS = 96


@dataclass
class Calibration:
    power_coefficients: dict
    irradiance_model: HistGradientBoostingRegressor


def _weather_arrays(table, source):
    ghi = np.maximum(table[f"{source}_ghi"].to_numpy(dtype=float), 0).reshape(-1, POINTS)
    temperature = table[f"{source}_temp"].to_numpy(dtype=float).reshape(-1, POINTS)
    return ghi / 1000, temperature


def _moving_mean(ghi, width):
    pad = width // 2
    padded = np.pad(ghi, ((0, 0), (pad, pad)), mode="edge")
    return sliding_window_view(padded, width, axis=1).mean(axis=-1)


def _forecast_features(ghi, temperature):
    mean5 = _moving_mean(ghi, 5)
    mean13 = _moving_mean(ghi, 13)
    peak = mean5.max(axis=1)
    daylight = mean5 > 0.025
    daylight_count = np.maximum(daylight.sum(axis=1), 1)
    progress = daylight.cumsum(axis=1) / daylight_count[:, None]

    def daily(values):
        return np.broadcast_to(values[:, None], ghi.shape)

    return np.stack([
        ghi, mean5, mean13, np.broadcast_to(np.arange(POINTS) / POINTS, ghi.shape),
        temperature, progress, ghi / np.maximum(peak[:, None], 0.06),
        daily(ghi.mean(axis=1)), daily(peak), daily(daylight_count / POINTS),
        daily(np.abs(np.diff(ghi, axis=1)).mean(axis=1)), daily(temperature.mean(axis=1)),
    ], axis=-1)


def _conversion_features(ghi, temperature):
    """A zero-intercept power curve with irradiance and temperature efficiency terms."""
    return np.column_stack((ghi.ravel(), (ghi ** 2).ravel(), (ghi * (temperature - 20) / 20).ravel()))


def fit_calibration(train):
    coefficients = {}
    forecast_features = []
    irradiance_ratios = []
    for site, station in train.groupby("site", sort=True):
        station = station.sort_values("time")
        observed, observed_temp = _weather_arrays(station, "lmd")
        design = _conversion_features(observed, observed_temp)
        power = (station.power_mw / station.capacity_mw).to_numpy()
        coefficients[site] = np.linalg.solve(
            design.T @ design + 0.01 * np.eye(design.shape[1]), design.T @ power,
        )

        forecast, forecast_temp = _weather_arrays(station, "nwp")
        features = _forecast_features(forecast, forecast_temp)
        daylight = forecast >= 0.02
        forecast_features.append(features[daylight])
        irradiance_ratios.append(observed[daylight] / forecast[daylight])

    features = np.concatenate(forecast_features)
    irradiance_model = HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.07, max_iter=100, max_leaf_nodes=15,
        min_samples_leaf=96, l2_regularization=4, early_stopping=False, random_state=42,
    )
    irradiance_model.fit(features, np.concatenate(irradiance_ratios), sample_weight=features[:, 0])
    return Calibration(coefficients, irradiance_model)


def _recent_efficiency_residual(coefficients, history):
    history = history.sort_values("time")
    observed, temperature = _weather_arrays(history, "lmd")
    measured_power = (history.power_mw / history.capacity_mw).to_numpy()
    expected_power = _conversion_features(observed, temperature) @ coefficients
    residual = (measured_power - expected_power).reshape(observed.shape)
    weights = (0.8 ** np.arange(len(observed) - 1, -1, -1))[:, None]
    numerator = np.sum(weights * observed * residual)
    denominator = np.sum(weights * observed ** 2) + 1e-4
    return numerator / denominator


def predict_calibration(model, history, forecast, *, calibrate_irradiance=True):
    """Predict MW, using the raw NWP or an irradiance correction trained across sites."""
    coefficient = model.power_coefficients[forecast.site.iloc[0]]
    raw_ghi, temperature = _weather_arrays(forecast, "nwp")
    ghi = raw_ghi
    if calibrate_irradiance:
        features = _forecast_features(raw_ghi, temperature)
        multiplier = model.irradiance_model.predict(features[0]).reshape(raw_ghi.shape)
        ghi = np.clip(raw_ghi * (0.25 + 0.75 * multiplier), 0, 1.35)
    power = _conversion_features(ghi, temperature) @ coefficient
    if history is not None:
        delta = _recent_efficiency_residual(coefficient, history)
        power += 0.65 * delta * ghi.ravel()
    power[raw_ghi.ravel() <= 0] = 0
    return np.clip(power, 0, 1) * forecast.capacity_mw.to_numpy()
