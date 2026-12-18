"""Calibrate next-day irradiance with recent weather, then convert it to power."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import HistGradientBoostingRegressor

import baseline
from analog_validation import N_FOLDS, choose_by_station, paired_errors, selection_months
from calibration import fit_calibration, predict_calibration
from station_analog import fit_analog, predict_analog

POINTS = 96
DAYS = 7
HISTORY_COLUMNS = ["nwp_ghi", "lmd_ghi", "power_mw", "capacity_mw"]


def _weather(frame):
    ghi = np.maximum(frame.nwp_ghi.to_numpy(dtype=float).reshape(-1, POINTS), 0) / 1000
    temp = frame.nwp_temp.to_numpy(dtype=float).reshape(-1, POINTS)
    time = frame.time.dt
    slot = (time.hour.to_numpy() * 4 + time.minute.to_numpy() // 15).reshape(ghi.shape)
    season = 2 * np.pi * (time.dayofyear.to_numpy().reshape(ghi.shape) - 1) / 365.25
    padded = np.pad(ghi, ((0, 0), (2, 2)), mode="edge")
    smooth = sliding_window_view(padded, 5, axis=1).mean(axis=-1)

    def daily(values):
        return np.broadcast_to(values[:, None], ghi.shape)

    return np.stack(
        [ghi, temp, slot, np.sin(season), np.cos(season), smooth,
         daily(ghi.mean(axis=1)), daily(ghi.max(axis=1)), daily(temp.mean(axis=1)),
         daily(np.abs(np.diff(ghi, axis=1)).mean(axis=1))],
        axis=-1,
    )


def _observed_days(frame):
    forecast, observed, power, capacity = (
        frame[col].to_numpy(dtype=float).reshape(-1, POINTS) for col in HISTORY_COLUMNS
    )
    total_observed = observed.sum(axis=1)
    return np.column_stack([
        total_observed / (1000 * POINTS),
        (observed - forecast).mean(axis=1) / 1000,
        (power / capacity).sum(axis=1) / np.maximum(total_observed / 1000, 1),
    ])


def _with_history(weather, memory):
    # Per day: realized irradiance, past NWP error, normalized power conversion.
    summaries = np.column_stack((memory[:, -1, :], memory[:, -3:, :].mean(axis=1),
                                 memory.mean(axis=1)))
    summaries = np.broadcast_to(summaries[:, None, :], (*weather.shape[:2], 9))
    return np.concatenate((weather, summaries), axis=-1)


def fit_variant(train, use_history, *, irradiance_scaled=True):
    fitted = {}
    for site, table in train.groupby("site", sort=False):
        table = table.sort_values("time")
        if len(table) < (DAYS + 1) * POINTS or len(table) % POINTS:
            raise ValueError("Training requires at least eight complete days per site")
        weather = _weather(table)[DAYS:]
        if use_history:
            days = _observed_days(table)
            memory = sliding_window_view(days, DAYS, axis=0)[:-1].transpose(0, 2, 1)
            weather = _with_history(weather, memory)
        y = (table.power_mw / table.capacity_mw).to_numpy()[DAYS * POINTS:]
        model = HistGradientBoostingRegressor(
            loss="absolute_error", learning_rate=0.06, max_iter=160,
            max_leaf_nodes=23, min_samples_leaf=64, l2_regularization=5.0,
            early_stopping=False, random_state=42,
        )
        features = weather.reshape(len(y), -1)
        if irradiance_scaled:
            irradiance = features[:, 0]
            daylight = irradiance >= 0.02
            g = irradiance[daylight]
            # g * |y/g - estimate| equals absolute normalized power error.
            model.fit(features[daylight], y[daylight] / g, sample_weight=g)
        else:
            model.fit(features, y)
        fitted[site] = model
    return fitted, use_history, irradiance_scaled


def fit_candidates(train):
    return fit_variant(train, True), baseline.fit(train), fit_analog(train)


def predict_candidates(candidates, history, forecast):
    tree, ridge, analog = candidates
    ridge_prediction = baseline.predict(ridge, history, forecast)
    tree_prediction = predict_variant(tree, history, forecast)
    analog_prediction = predict_analog(analog, forecast)
    return (average_predictions(ridge_prediction, tree_prediction),
            average_predictions(ridge_prediction, analog_prediction))


def fit_previous(train):
    """Choose each station's branch inside training, then refit both on the prefix."""
    months = selection_months(train)
    analog_sites = set()
    if len(months) == N_FOLDS:
        errors = paired_errors(train, months, fit_candidates, predict_candidates)
        analog_sites = choose_by_station(errors)
    return fit_candidates(train), frozenset(analog_sites)


def predict_variant(models, history, forecast):
    """Estimate power using the previously submitted conversion-ratio tree."""
    fitted, use_history, irradiance_scaled = models
    if len(forecast) != POINTS or len(history) != DAYS * POINTS:
        raise ValueError("Expected 96 forecast rows and 672 history rows")
    weather = _weather(forecast)
    if use_history:
        days = _observed_days(history.sort_values("time"))
        weather = _with_history(weather, days[None, :, :])
    regressor = fitted[forecast.site.iloc[0]]
    fraction = regressor.predict(weather.reshape(POINTS, -1))
    if irradiance_scaled:
        fraction *= weather[0, :, 0]
    prediction = np.clip(fraction, 0, 1) * forecast.capacity_mw.to_numpy()
    prediction[forecast.nwp_ghi.to_numpy() <= 0] = 0
    return prediction


def predict_previous(models, history, forecast):
    """Return the 96 forecast slots in the supplied order, in MW."""
    if len(forecast) != POINTS or len(history) != DAYS * POINTS:
        raise ValueError("Expected 96 forecast rows and 672 history rows")
    (tree, ridge, analog), analog_sites = models
    irradiance_ridge = baseline.predict(ridge, history, forecast)
    if forecast.site.iloc[0] in analog_sites:
        adaptive = predict_analog(analog, forecast)
    else:
        adaptive = predict_variant(tree, history, forecast)
    return average_predictions(adaptive, irradiance_ridge)


def average_predictions(left, right):
    """The fixed equal-weight combination used for training comparisons and inference."""
    return 0.5 * (left + right)


def fit(train):
    """Fit a pooled irradiance correction and a power curve for each station."""
    return fit_calibration(train, use_weather_history=True)


def predict(models, history, forecast):
    """Return one day's 96 MW forecasts in the given order."""
    if len(forecast) != POINTS or len(history) != DAYS * POINTS:
        raise ValueError("Expected 96 forecast rows and 672 history rows")
    return predict_calibration(models, history, forecast, correct_efficiency=False)
