"""Pooled irradiance calibration and station-specific power conversion."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import HistGradientBoostingRegressor

POINTS = 96
WEATHER_HISTORY_DAYS = 7


@dataclass(frozen=True)
class CalibrationSettings:
    max_leaf_nodes: int = 15
    min_samples_leaf: int = 96
    quantile: float = 0.50
    calibrated_weight: float = 0.75


DEFAULT_SETTINGS = CalibrationSettings()


@dataclass
class Calibration:
    power_coefficients: dict
    irradiance_model: HistGradientBoostingRegressor
    uses_weather_history: bool = False
    calibrated_weight: float = DEFAULT_SETTINGS.calibrated_weight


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


def _observed_weather_days(station):
    observed, _ = _weather_arrays(station, "lmd")
    forecast, _ = _weather_arrays(station, "nwp")
    mean_ghi = observed.mean(axis=1)
    bias = np.log((observed.sum(axis=1) + 0.5) / (forecast.sum(axis=1) + 0.5))
    variability = np.abs(np.diff(observed, axis=1)).mean(axis=1) / np.maximum(mean_ghi, 1e-6)
    return np.column_stack((mean_ghi, bias, variability))


def _append_weather_history(features, past):
    daily = np.column_stack((past[:, -1, :], past.mean(axis=1)))
    history_features = np.broadcast_to(daily[:, None, :], (*features.shape[:2], daily.shape[1]))
    return np.concatenate((features, history_features), axis=-1)


def fit_calibration(train, *, use_weather_history=False, weather_warmup=0,
                    settings=DEFAULT_SETTINGS):
    warmup = WEATHER_HISTORY_DAYS if use_weather_history else weather_warmup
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
        features = _forecast_features(forecast, forecast_temp)[warmup:]
        if use_weather_history:
            daily = _observed_weather_days(station)
            past = sliding_window_view(daily, WEATHER_HISTORY_DAYS, axis=0)[:-1].transpose(0, 2, 1)
            features = _append_weather_history(features, past)
        forecast = forecast[warmup:]
        observed = observed[warmup:]
        daylight = forecast >= 0.02
        forecast_features.append(features[daylight])
        irradiance_ratios.append(observed[daylight] / forecast[daylight])

    features = np.concatenate(forecast_features)
    median = settings.quantile == 0.50
    irradiance_model = HistGradientBoostingRegressor(
        loss="absolute_error" if median else "quantile", quantile=None if median else settings.quantile,
        learning_rate=0.07, max_iter=100, max_leaf_nodes=settings.max_leaf_nodes,
        min_samples_leaf=settings.min_samples_leaf, l2_regularization=4,
        early_stopping=False, random_state=42,
    )
    irradiance_model.fit(features, np.concatenate(irradiance_ratios), sample_weight=features[:, 0])
    return Calibration(coefficients, irradiance_model, use_weather_history, settings.calibrated_weight)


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


def _irradiance_features(raw_ghi, temperature, history):
    features = _forecast_features(raw_ghi, temperature)
    if history is not None:
        daily = _observed_weather_days(history.sort_values("time"))
        features = _append_weather_history(features, daily[None, :, :])
    return features[0]


def _mix_irradiance(raw_ghi, multiplier, calibrated_weight):
    return np.clip(raw_ghi * ((1 - calibrated_weight) + calibrated_weight * multiplier), 0, 1.35)


def _calibrated_irradiance(model, history, raw_ghi, temperature):
    weather_history = history if model.uses_weather_history else None
    features = _irradiance_features(raw_ghi, temperature, weather_history)
    multiplier = model.irradiance_model.predict(features).reshape(raw_ghi.shape)
    return _mix_irradiance(raw_ghi, multiplier, model.calibrated_weight)


def predict_irradiance(model, history, forecast):
    """Return calibrated NWP irradiance in W/m² for held-out error analysis."""
    raw_ghi, temperature = _weather_arrays(forecast, "nwp")
    return 1000 * _calibrated_irradiance(model, history, raw_ghi, temperature).ravel()


def predict_calibration(model, history, forecast, *, calibrate_irradiance=True,
                        correct_efficiency=True):
    """Predict MW, using the raw NWP or an irradiance correction trained across sites."""
    coefficient = model.power_coefficients[forecast.site.iloc[0]]
    raw_ghi, temperature = _weather_arrays(forecast, "nwp")
    ghi = raw_ghi
    if calibrate_irradiance:
        ghi = _calibrated_irradiance(model, history, raw_ghi, temperature)
    power = _conversion_features(ghi, temperature) @ coefficient
    if history is not None and correct_efficiency:
        delta = _recent_efficiency_residual(coefficient, history)
        power += 0.65 * delta * ghi.ravel()
    power[raw_ghi.ravel() <= 0] = 0
    return np.clip(power, 0, 1) * forecast.capacity_mw.to_numpy()
