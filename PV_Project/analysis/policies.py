"""Sensitivity to lag information. The reference module lives one level up."""
import numpy as np
from scipy.special import expit
from evaluate import new as state

def _to_mw(model, site, ghi, temp, capacity, g, err):
    trust = np.clip((.002-err)/.0018, 0., 1.)
    power = state._power(trust * ghi + (1-trust) * g, temp) @ model.power[site]
    power[g <= 0] = 0.
    return np.clip(power,0,1) * capacity


def compare(model, history, forecast):
    # No target observations or cases other than this one are available here.
    g = forecast.nwp_ghi.to_numpy() / 1000
    temp = forecast.nwp_temp.to_numpy()
    cap = forecast.capacity_mw.to_numpy()
    site = forecast.site.iloc[0]
    base, latent, err = state._profile(g, temp, model.common)
    q = state._transform(latent[None,:], model.limits)
    old = history.sort_values("time").iloc[-96:]
    scale, _, _ = state._profile(old.nwp_ghi.to_numpy()/1000, old.nwp_temp.to_numpy(), model.common)
    _, _, measurement = state._observations(old.lmd_ghi.to_numpy()[None,:]/1000,scale[None,:])
    before = model.cluster.predict_proba(measurement)
    prior = before @ model.transition
    p = state._posterior(model, q, prior)[0]
    free = state._posterior(model, q, model.frequency)[0]
    weak = state._posterior(model, q, np.sqrt(prior*model.frequency))[0]
    def mw(ghi):
        return _to_mw(model,site,ghi,temp,cap,g,err)
    def median(weights):
        return mw(base * state._median(model,q,weights[None,:])[0])
    # Classwise medians, blended on the MW scale.
    conditional = (.10+.71*expit(state._design(q)[0] @ model.regression.T))
    curves = np.stack([mw(base * c) for c in conditional.T])
    usual, independent, tempered = median(p), median(free), median(weak)
    avg = p @ curves
    result = dict(state=usual, free=independent, weak=tempered, mean_state=avg,
                  blend=(usual+independent)/2, hedge=(usual+avg)/2,
                  tempered=(tempered+weak @ curves)/2)
    order = np.argsort(model.cluster.means_[:,0])
    meta = dict(prev=before[0,order].argmax(), p_low=p[order[0]],p_high=p[order[-1]],
                nf_low=free[order[0]],nf_high=free[order[-1]],
                conflict=.5*np.abs(p-free).sum(), spread=100*np.abs(usual-independent).mean()/cap[0])
    return result, meta, base
