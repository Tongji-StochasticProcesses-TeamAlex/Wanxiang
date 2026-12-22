"""Reconstruct the daylight component when forecast temperatures are rounded."""
from evaluate import Q3
from solution import _solar_curve, HARMONIC, _transform
import numpy as np
from scipy.optimize import least_squares
from scipy.special import softmax

def _geometry(g, t, common):
    light = np.flatnonzero(g > 0)
    if len(light) < 8:
        return None
    h, w = light.mean(), len(light)
    dt = t - t.mean() - HARMONIC @ common[1:]
    def residual(z):
        return _solar_curve(z[0], z[1], common[0]) * (z[2] + z[3]*dt) - g
    opt = least_squares(residual, [h, w, g.max(), .2],
                        bounds=([h-1, w-1.1, 0, .01], [h+1, w+1.1, 2.5, 2]))
    if np.linalg.norm(opt.fun) > .0001 * np.linalg.norm(g):
        return None
    return opt.x[:2]


def _recover(model, g, temp, prev, last, decimals):
    if prev is None or last is None or abs(prev[0]-last[0]) > .05:
        return None
    h = .5*(prev[0]+last[0])
    w = 2*last[1]-prev[1] + 2*(last[1]-48)*(np.cos(2*np.pi/365.25)-1)
    scale = _solar_curve(h, w, model.common[0])*(w/48)**1.2
    eps = 10.**(-decimals)
    mask = scale > .05
    if np.any(g[scale==0] > 0) or mask.sum()<20:
        return None
    k = g/np.maximum(scale,.001)
    y = temp - HARMONIC @ model.common[1:]
    x = k[mask] - k[mask].mean()
    z = y[mask] - y[mask].mean()
    # Inverse regression: nearly all quantization noise is in temperature.
    prior = 1/.225
    penalty = (eps/np.sqrt(12)/.25)**2
    c = (x @ z + penalty*prior) / (x @ x + penalty)
    # Uniform rounding puts a bound on every individual residual. Integrate
    # the feasible intercept range over a grid centered at the ridge estimate.
    se = (eps/np.sqrt(12)) / np.sqrt(x @ x + penalty)
    values = c + np.linspace(-4.,4.,161)*se
    intercepts = y[mask,None] - values[None,:]*k[mask,None]
    margins = (eps/2)*(1 + .005/scale[mask,None]) + .00005
    low = (intercepts - margins).max(0)
    high = (intercepts + margins).min(0)
    mass = (high-low).clip(0) * np.exp(-.5*((values-prior)/.25)**2)
    if mass.sum()>0:
        c = np.average(values, weights=mass)
        bias = np.average(.5*(low+high), weights=mass)
    else:
        bias = y[mask].mean()-c*k[mask].mean()
    err = (y[mask]-bias-c*k[mask])
    if np.max(abs(err)) > max(eps,.0005) or not 3.2 < c < 6.:
        return None
    latent = y-bias
    latent[mask] = k[mask]*c
    q = _transform(latent[None,:],model.limits)
    valid = mask[1:] & mask[:-1]
    return scale, q, valid


def _robust_post(model, q, valid, prior, decimals):
    # Keep night increments when their expected quantization errors are small.
    dq = np.diff(q[0])
    if decimals >= 2:
        lo,hi = model.limits
        sd = (2+2*np.cosh(q[0])) / (hi-lo)*(10.**-decimals / np.sqrt(12))
        var = sd[1:]**2+sd[:-1]**2
        var[valid] = 0.
        weights = (1 + var/.02)**-2
        sigma2 = np.average(dq**2-var,weights=weights)
        n = max(weights.sum(),1.)
    else:
        sigma2 = np.mean(dq[valid]**2)
        n = valid.sum()
    features = np.array([q.mean(), .5*np.log(np.maximum(1.e-8,sigma2))])
    spread = model.spread.copy()
    spread[:,1] = (1./(2*n) + (0.025 if decimals>=2 else 0.08)**2)**.5
    ll = -.5*((features-model.location)/spread)**2-np.log(spread)
    return softmax(ll.sum(1) + np.log(np.atleast_2d(prior)),axis=1)
