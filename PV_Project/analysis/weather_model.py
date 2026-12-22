"""Approximate clear-sky scaling and a conditional median of cloud attenuation.

The envelope and temperature harmonic are empirical profiles from early 2025.
Only weather forecasts are needed for the target day.
"""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

class CloudTrees:
    """Average irradiance-weighted empirical leaf CDFs, then extract their median."""

    def __init__(self):
        self.forest=ExtraTreesRegressor(n_estimators=72, max_features=.6, min_samples_leaf=60, random_state=42)

    def fit(self, x, y, sample_weight):
        self.forest.fit(x, y, sample_weight=sample_weight)
        bins = np.arange(0, 1.4, .01)  # Resolution of conditional attenuation quantiles
        targets = np.clip((y*100).astype(int), 0, len(bins)-1)
        self.cdfs=[]
        for tree in self.forest.estimators_:
            leaf = tree.apply(x)
            arr = np.zeros((tree.tree_.node_count, len(bins)))
            np.add.at(arr, (leaf, targets), sample_weight)
            arr = arr.cumsum(axis=1)
            self.cdfs.append(arr/np.maximum(arr[:, [-1]], 1.e-12))

    def predict(self, x):
        pred = sum(cdf[tree.apply(x)] for tree, cdf in zip(self.forest.estimators_, self.cdfs))
        return ((pred < .5*len(self.cdfs)).sum(axis=1)+.5)/100



def _matrix(df, column):
    return df[column].to_numpy(dtype=float).reshape(-1, 96)


def _physical(g):
    # Daily approximation to a clear-sky envelope. Smooth over daylight boundaries.
    h = np.arange(96)
    daylight = g > 0
    length = np.maximum(daylight.sum(axis=1), 1)
    center = (daylight * h).sum(axis=1)/length
    length = length[:, None]
    phase = (h[None,:]-center[:, None])/length
    env = .76*(length/48)**1.2 * np.maximum(0, np.cos(np.pi*phase))**1.2
    env[~daylight] = 0
    return env


def _features(g, t, obs):
    env = _physical(g)
    k = g / np.maximum(env, .01)
    mid = slice(33, 62)
    residual = t + 5*np.sin(2*np.pi*np.arange(96)/96 + np.pi/3)
    residual = residual - residual.mean(axis=1)[:, None]
    k_day = g.sum(1)/np.maximum(env.sum(1), 1e-6)
    kobs = obs / np.maximum(env, .01)
    def diff_rms(x):
        return np.sqrt(np.mean(np.diff(x, axis=1)**2, axis=1))
    def roll7(x):
        return np.lib.stride_tricks.sliding_window_view(x, 7, axis=0)[:-1].mean(axis=1)
    def smooth(x, width):
        return np.lib.stride_tricks.sliding_window_view(np.pad(x, ((0, 0), (width//2, width//2)), mode='edge'), width, axis=1).mean(axis=-1)
    # Forecast temperature fluctuations proxy the variability of predicted cloudiness.
    daily = [
        k_day, k[:, mid].std(1), diff_rms(k[:, mid]),
        residual.std(axis=1), diff_rms(residual), diff_rms(np.diff(residual, axis=1)),
        np.ptp(residual, axis=1),
    ]
    prev = [obs.sum(1)/np.maximum(env.sum(1), 1e-6), kobs[:, mid].std(1), diff_rms(kobs[:, mid])]
    # For target day i use observations ending strictly on i-1.
    d = np.column_stack([x[7:] for x in daily]+[x[6:-1] for x in prev]+[roll7(x) for x in prev])
    point = np.stack([k, smooth(k, 5), smooth(k, 13), k-k_day[:, None], residual], axis=-1)[7:]
    return np.concatenate([point, np.broadcast_to(d[:, None,:], (*point.shape[:2], d.shape[-1]))], axis=2), env[7:]


def _curve(g, t):
    return np.column_stack([g.ravel(), (g*g).ravel(), (g*(t-20)/20).ravel()])


def fit(train):
    xx, yy, ww = [], [], []
    coef = {}
    for site, table in train.groupby('site'):
        table = table.sort_values('time')
        g, t, o, r, p, cap = [_matrix(table, k) for k in ['nwp_ghi','nwp_temp','lmd_ghi','lmd_temp','power_mw','capacity_mw']]
        a = _curve(o/1000, r)
        coef[site]=np.linalg.solve(a.T@a+.01*np.eye(3), a.T@(p/cap).ravel())
        x, env = _features(g/1000, t, o/1000)
        day = env>.02
        xx.append(x[day])
        yy.append(o[7:][day]/1000/env[day])
        ww.append(env[day])
    reg = CloudTrees()
    reg.fit(np.concatenate(xx), np.concatenate(yy), sample_weight=np.concatenate(ww))
    return reg, coef


def _predict(models, g, t, o, site):
    reg, coef = models
    x, env = _features(g/1000, t, o/1000)
    k = reg.predict(x.reshape(-1, x.shape[-1])).reshape(env.shape)
    f = np.maximum(0, k*env)
    return np.clip((_curve(f, t[7:])@coef[site]).reshape(env.shape), 0, 1)
    

def predict(models, history, forecast):
    if len(history) != 672 or len(forecast) != 96:
        raise ValueError("Expected 672 observations and 96 forecast points")
    hist = history.sort_values('time')
    g, t = [np.vstack([_matrix(hist, k), _matrix(forecast, k)]) for k in ['nwp_ghi','nwp_temp']]
    o = np.vstack([_matrix(hist,'lmd_ghi'), np.zeros((1, 96))])
    return _predict(models, g, t, o, forecast.site.iloc[0]).ravel()*forecast.capacity_mw.to_numpy()
