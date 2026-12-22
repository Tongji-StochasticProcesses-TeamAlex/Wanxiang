"""State-conditioned day-ahead PV forecasting for the course simulator.

Only fit() uses the multi-site training table. predict() reads one local case.
The three statistical regimes are proxies, not observed simulator labels.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.special import expit, ndtr, softmax
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

SLOT = np.arange(96, dtype=float)
HARMONIC = np.stack([np.cos(SLOT * np.pi / 48), np.sin(SLOT * np.pi / 48)], axis=1)
STATES = 3


def _solar_curve(center, width, exponent):
    phase = (SLOT - center) / width
    return np.where(abs(phase) < 0.5, np.maximum(np.cos(np.pi * phase), 0.) ** exponent, 0.)


def _profile(g, temp, common=None):
    """Fit a positive daylight lobe modulated by the forecast temperature residual.

    g is in kW/m². The first pass also estimates the shared exponent and
    temperature harmonic. No observed weather is used in this decomposition.
    """
    light = np.flatnonzero(g > 0)
    if len(light) < 8:
        raise ValueError("Too few positive irradiance samples for a profile")
    center, width = light.mean(), len(light)
    dt = temp - temp.mean()
    initial = [center, width, g.max(), 0.2]
    lower = [center - 1, width - 1.1, 0, 0.01]
    upper = [center + 1, width + 1.1, 2.5, 2.]
    if common is None:
        initial += [1.2, *np.linalg.lstsq(HARMONIC, dt, rcond=None)[0]]
        lower += [0.7, -10, -10]
        upper += [1.8, 10, 10]
    else:
        residual_temp = dt - HARMONIC @ common[1:]

    def error(z):
        if common is None:
            trend_free = dt - HARMONIC @ z[5:]
            exponent = z[4]
        else:
            trend_free = residual_temp
            exponent = common[0]
        return _solar_curve(z[0], z[1], exponent) * (z[2] + z[3] * trend_free) - g

    opt = least_squares(error, np.clip(initial, lower, upper), bounds=(lower, upper), max_nfev=50)
    if common is None:
        return opt.x[4:]
    mid, length, offset, slope = opt.x
    # A relative scale for comparing days of different lengths.
    scale = _solar_curve(mid, length, common[0]) * (length / 48.) ** 1.2
    latent = offset / slope + residual_temp
    relative_error = np.linalg.norm(opt.fun) / max(np.linalg.norm(g), 1e-6)
    return scale, latent, relative_error


def _bounds(k, regimes):
    """Profile likelihood of short increments with a separate variance per state."""
    kmin, kmax = k.min(), k.max()
    counts = np.bincount(regimes, minlength=STATES)

    def objective(gaps):
        low, high = kmin - np.exp(gaps[0]), kmax + np.exp(gaps[1])
        left, right = np.log(k - low), np.log(high - k)
        diff = np.diff(left - right, axis=1)
        ss = np.bincount(regimes, weights=(diff**2).mean(1), minlength=STATES)
        jacobian = np.log(high - low) - left - right
        return (0.5 * diff.shape[1] * (counts @ np.log(ss / counts))
                - jacobian[:, 1:-1].sum() - 0.5 * jacobian[:, [0, -1]].sum())

    res = minimize(objective, np.log([0.01, 0.01]), method="Nelder-Mead",
                   bounds=[(-10, 0), (-10, 0)], options={"maxiter": 120})
    return kmin - np.exp(res.x[0]), kmax + np.exp(res.x[1])


def _transform(x, bounds):
    low, high = bounds
    p = np.clip((x - low) / (high - low), 0.001, 0.999)
    return np.log(p) - np.log1p(-p)


def _observations(measurement, scale):
    """Use the central part of daylight for stable observed state estimates."""
    mask = scale > .07
    clear_index = measurement / np.maximum(scale, .01)
    value = _transform(clear_index, (.10, .81))
    level = (value * mask).sum(1) / mask.sum(1).clip(1)
    pairs = mask[:, 1:] & mask[:, :-1]
    rough = ((np.diff(value, axis=1)**2 * pairs).sum(1) / pairs.sum(1).clip(1))**.5
    return value, mask, np.column_stack([level, np.log(rough.clip(1e-5))])


def _design(q):
    level = q.mean(axis=1, keepdims=True)
    return np.stack([np.ones_like(q), np.broadcast_to(level, q.shape), q - level], axis=2)


def _summary(q):
    variation = np.sqrt(np.mean(np.diff(q, axis=1)**2, axis=1))
    return np.column_stack([q.mean(1), np.log(variation.clip(1e-6))])


def _power(g, t):
    return np.column_stack([g, g*g, g*(t-20)/20])


@dataclass
class Model:
    common: np.ndarray
    limits: tuple
    cluster: GaussianMixture
    transition: np.ndarray
    frequency: np.ndarray
    location: np.ndarray
    spread: np.ndarray
    regression: np.ndarray
    noise: np.ndarray
    power: dict


def fit(train):
    """Train the day's state probabilities, within-state curves and site power maps."""
    train = train.sort_values(["site", "time"])
    g = train.nwp_ghi.to_numpy().reshape(-1, 96) / 1000
    t = train.nwp_temp.to_numpy().reshape(-1, 96)
    obs = train.lmd_ghi.to_numpy().reshape(-1, 96) / 1000
    sites = train.site.to_numpy()[::96]
    # Estimate the common profile from a small, deterministic spread of training days.
    sample = np.linspace(0, len(g)-1, min(len(g), 18), dtype=int)
    common = np.median([_profile(g[n], t[n]) for n in sample], axis=0)
    parts = [_profile(a, b, common) for a, b in zip(g, t)]
    scale = np.array([p[0] for p in parts])
    latent = np.array([p[1] for p in parts])
    return _fit_summary(train, sites, obs, common, scale, latent)


def _fit_summary(train, sites, obs, common, scale, latent):
    v, mask, actual = _observations(obs, scale)
    with threadpool_limits(limits=1):
        cluster = GaussianMixture(n_components=STATES, n_init=3, random_state=42).fit(actual)
    labels = cluster.predict(actual)
    transitions = np.full((STATES, STATES), 1.5)
    same_site = sites[1:] == sites[:-1]
    np.add.at(transitions, (labels[:-1][same_site], labels[1:][same_site]), 1)
    transitions /= transitions.sum(1, keepdims=True)
    frequency = np.bincount(labels, minlength=STATES) / len(labels)

    limits = _bounds(latent, labels)
    q = _transform(latent, limits)
    forecast = _summary(q)
    features = _design(q)
    location, spread, regression, noise = [], [], [], []
    for j in range(STATES):
        days = labels == j
        a = forecast[days]
        location.append(a.mean(0))
        # Approximate noise of log RMS from 95 increments, pooling across states.
        spread.append([max(a[:, 0].std(), .4), 1 / np.sqrt(2 * 95)])
        X = features[days][mask[days]]
        z = v[days][mask[days]]
        beta = np.linalg.solve(X.T @ X + np.diag([0., 1., 1.]), X.T @ z)
        regression.append(beta)
        noise.append(max((z - X @ beta).std(), .05))

    curves = {}
    for site, df in train.groupby("site"):
        design = _power(df.lmd_ghi.to_numpy() / 1000, df.lmd_temp.to_numpy())
        target = (df.power_mw / df.capacity_mw).to_numpy()
        curves[site] = np.linalg.solve(design.T @ design + 0.01 * np.eye(3), design.T @ target)
    return Model(common, limits, cluster, transitions, frequency, np.array(location),
                 np.array(spread), np.array(regression), np.array(noise), curves)

def _posterior(model, q, prior, volatility=True):
    score = (_summary(q)[:, None, :] - model.location) / model.spread
    ll = -0.5 * score**2 - np.log(model.spread)
    return softmax(ll[:, :, :2 if volatility else 1].sum(2) + np.log(prior), axis=1)


def _median(model, q, posterior):
    # Minimize absolute error by using the mixture median at each slot.
    means = _design(q) @ model.regression.T
    low, high = means.min(2), means.max(2)
    for _ in range(19):
        center = (low + high) / 2
        prob = ndtr((center[:, :, None] - means) / model.noise)
        above = (prob * posterior[:, None, :]).sum(2) >= .5
        high = np.where(above, center, high)
        low = np.where(above, low, center)
    return .10 + .71 * expit((low + high) / 2)


def _case(model, history, forecast, *, previous=True, volatility=True):
    g = forecast.nwp_ghi.to_numpy() / 1000
    temp = forecast.nwp_temp.to_numpy()
    site = forecast.site.iloc[0]
    scale, latent, error = _profile(g, temp, model.common)
    q = _transform(latent[None, :], model.limits)
    prior = model.frequency
    if previous:
        # With a first-order Markov approximation the most recent day is sufficient.
        last = history.sort_values("time").iloc[-96:]
        old_g = last.nwp_ghi.to_numpy()/1000
        if (old_g > 0).sum() >= 8:
            base, _, old_error = _profile(old_g, last.nwp_temp.to_numpy(), model.common)
            if old_error <= .002:
                _, _, state = _observations(last.lmd_ghi.to_numpy()[None, :]/1000, base[None, :])
                prior = model.cluster.predict_proba(state) @ model.transition
    posterior = _posterior(model, q, prior, volatility)
    irradiance = _median(model, q, posterior)[0] * scale
    # At a different measurement precision avoid relying on an inconsistent profile.
    trust = np.clip((.002 - error) / .0018, 0., 1.)
    irradiance = trust * irradiance + (1 - trust) * g
    pred = _power(irradiance, temp) @ model.power[site]
    pred[g <= 0] = 0.
    return pred.clip(0, 1) * forecast.capacity_mw.to_numpy(), posterior[0], error


def predict(models, history, forecast):
    """Forecast 96 MW values in the supplied order, without cross-case state."""
    if len(history) != 672 or len(forecast) != 96:
        raise ValueError("Expected seven 96-point days and a 96-point forecast")
    order = np.argsort(forecast.time.to_numpy(), kind="stable")
    ordered = forecast.iloc[order]
    g = ordered.nwp_ghi.to_numpy()/1000
    if (g > 0).sum() < 8:
        temp = ordered.nwp_temp.to_numpy()
        fraction = _power(g, temp) @ models.power[ordered.site.iloc[0]]
        pred = fraction.clip(0, 1) * ordered.capacity_mw.to_numpy()
    else:
        pred, _, _ = _case(models, history, ordered)
    return pred[np.argsort(order)]

