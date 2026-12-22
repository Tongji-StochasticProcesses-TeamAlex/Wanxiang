"""One fixed ablation: use seven historical observation likelihoods in the forward filter."""
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import pandas as pd
from scipy.special import softmax

from evaluate import ROOT, Q3
HERE = ROOT / "results" / "markov"
HERE.mkdir(parents=True,exist_ok=True)
import solution as pv

CUTOFF = pd.Timestamp("2025-08-01")
FORECAST = ["site","time","capacity_mw","nwp_ghi","nwp_temp"]
NAMES = np.array(["low","variable","high"])


def extract(model, history):
    observed = history.lmd_ghi.to_numpy().reshape(-1,96)/1000
    g = history.nwp_ghi.to_numpy().reshape(-1,96)/1000
    t = history.nwp_temp.to_numpy().reshape(-1,96)
    prof = [pv._profile(x, y, model.common) for x, y in zip(g, t)]
    assert max(p[2] for p in prof) <= .002
    _, _, stats = pv._observations(observed, np.stack([p[0] for p in prof]))
    return stats


def filter_steps(model, x):
    # Each component's Gaussian log-density, up to a state-independent constant.
    # No GMM mixing weight enters the emission likelihood.
    cluster = model.cluster
    delta = x[:, None, :] - cluster.means_[None, :, :]
    q = np.einsum("nji,jik,njk->nj", delta, cluster.precisions_, delta)
    ll = -.5 * (q + np.linalg.slogdet(cluster.covariances_)[1])
    # The one-day comparator must reproduce sklearn's responsibilities.
    weight = cluster.weights_
    independent = softmax(ll + np.log(weight), axis=1)
    np.testing.assert_allclose(independent, cluster.predict_proba(x), atol=1e-11)
    prior = weight
    for likelihood in ll:
        alpha = softmax(likelihood + np.log(prior))
        prior = alpha @ model.transition
    return independent[-1], alpha


def forecast_power(model, forecast, previous):
    g = forecast.nwp_ghi.to_numpy()/1000
    t = forecast.nwp_temp.to_numpy()
    scale, k, err = pv._profile(g,t,model.common)
    q = pv._transform(k[None,:], model.limits)
    post = pv._posterior(model, q, previous @ model.transition)
    calibrated = pv._median(model, q, post)[0] * scale
    trust = np.clip((.002-err)/.0018, 0., 1.)
    irradiance = trust * calibrated + (1-trust) * g
    pred = pv._power(irradiance,t) @ model.power[forecast.site.iloc[0]]
    pred[g<=0] = 0.
    return pred.clip(0,1) * forecast.capacity_mw.to_numpy(), post[0]


def tv(p,q):
    return np.abs(p-q).sum()*.5


def evaluate(model, data):
    order = np.argsort(model.cluster.means_[:,0])
    rows = []
    for site, d in data.groupby("site"):
        d = d.sort_values("time").reset_index(drop=True)
        for j in range(672,len(d),96):
            date = d.time.iloc[j]
            if date < CUTOFF:
                continue
            h = d.iloc[j-672:j].reset_index(drop=True)
            fc = d.iloc[j:j+96][FORECAST].reset_index(drop=True)
            assert h.time.max()<fc.time.min() and len(h)==672 and len(fc)==96
            p1, p7 = filter_steps(model, extract(model,h))
            y1, post1, _ = pv._case(model,h,fc)
            y7, post7 = forecast_power(model,fc,p7)
            # Same preprocessing and all parameters as the original one-day model.
            q = pv._transform(pv._profile(fc.nwp_ghi.to_numpy()/1000,
                             fc.nwp_temp.to_numpy(),model.common)[1][None,:], model.limits)
            np.testing.assert_allclose(post1, pv._posterior(model,q,p1@model.transition)[0], atol=1e-11)
            # Score only after both versions have produced all 96 forecasts.
            truth = d.power_mw.to_numpy()[j:j+96]
            cap = fc.capacity_mw.to_numpy()
            loss1, loss7 = [100*np.mean(np.abs(p-truth)/cap) for p in (y1,y7)]
            rows.append(dict(
                period="Dec" if date.month==12 else "Aug-Nov", date=date, site=site,
                yesterday=NAMES[np.argmax(p1[order])], confidence=p1.max(), confidence7=p7.max(),
                change_yesterday=int(np.argmax(p1)!=np.argmax(p7)), history_tv=tv(p1,p7),
                prior_tv=tv(p1@model.transition,p7@model.transition), posterior_tv=tv(post1,post7),
                change_forecast=int(np.argmax(post1)!=np.argmax(post7)),
                delta_mw=np.max(abs(y1-y7)), changed_slots=np.count_nonzero(y1!=y7),
                loss1=loss1, loss7=loss7, gain=loss1-loss7))
        print("Completed",site,flush=True)
    return pd.DataFrame(rows)


def summarize(d):
    records = []
    for period, subset in d.groupby("period"):
        records.append(dict(
            period=period, n=len(subset), confidence_min=subset.confidence.min(),
            confidence_mean=subset.confidence.mean(), below99=(subset.confidence<.99).sum(),
            below999=(subset.confidence<.999).sum(), yesterday_changed=subset.change_yesterday.sum(),
            history_tv_max=subset.history_tv.max(), history_tv_mean=subset.history_tv.mean(),
            prior_tv_max=subset.prior_tv.max(), posterior_tv_max=subset.posterior_tv.max(),
            posterior_tv_mean=subset.posterior_tv.mean(),
            forecast_changed=subset.change_forecast.sum(),
            power_changed_days=(subset.changed_slots>0).sum(), changed_slots=subset.changed_slots.sum(),
            max_mw_gap=subset.delta_mw.max(), one_day=subset.loss1.mean(),
            seven_days=subset.loss7.mean(), gain_pp=subset.gain.mean()))
    return pd.DataFrame(records)


def homogeneity(counts, initial):
    """Descriptive check for a common time-homogeneous transition law on training labels."""
    def statistic(arr):
        def maximized(c):
            totals = c.sum(-1,keepdims=True)
            prob = c / np.maximum(totals, 1)
            return (c * np.log(prob.clip(1e-15))).sum(axis=(-2,-1))
        return 2*(maximized(arr).sum(-1)-maximized(arr.sum(-3)))

    pooled = counts.sum(0)
    transition = pooled/pooled.sum(1,keepdims=True)
    cdf = np.cumsum(transition,axis=1)[:, :-1]
    n = counts.shape[0]
    assert np.unique(counts.sum((1,2))).size == 1
    rng = np.random.default_rng(42)
    reps = 5000
    simulated = np.zeros((reps,n,3,3),dtype=int)
    now = np.broadcast_to(initial, (reps,n))
    for _ in range(counts[0].sum()):
        nxt = (rng.random((reps,n,1)) > cdf[now]).sum(-1)
        simulated[np.arange(reps)[:,None],np.arange(n),now,nxt] += 1
        now = nxt
    observed = statistic(counts)
    boot = statistic(simulated)
    p = (1+np.sum(boot>=observed))/(reps+1)
    out = pd.DataFrame([dict(days_per_site=1+counts[0].sum(),observed_g2=observed,
                        simulations=reps, null95=np.quantile(boot,.95), bootstrap_p=p)])
    out.to_csv(HERE/"homogeneity.csv",index=False,float_format="%.9g")
    print(out.to_string(index=False))


def training_diagnostic(model,train):
    order = np.argsort(model.cluster.means_[:,0])
    records = []
    matrices, initial = [], []
    for site, station in train.groupby("site"):
        labels = np.argmax(model.cluster.predict_proba(extract(model,station))[:,order],axis=1)
        counts = np.zeros((3,3),dtype=int)
        np.add.at(counts, (labels[:-1],labels[1:]),1)
        matrices.append(counts)
        initial.append(labels[0])
        for name, line in zip(NAMES,counts):
            records.append(dict(site=site,previous=name, n=line.sum(),
                                **dict(zip(NAMES,line/line.sum())),
                                **dict(zip(["n_"+s for s in NAMES],line))))
    homogeneity(np.stack(matrices), np.array(initial))
    return pd.DataFrame(records)


def main():
    data = pd.read_csv(Q3/"train.csv", parse_dates=["time"]).sort_values(["site","time"])
    train = data.loc[data.time<CUTOFF].copy()
    model = pv.fit(train)
    d = evaluate(model,data)
    assert len(d)==459 and not d.duplicated(["site","date"]).any()
    summary = summarize(d)
    print(summary.T.to_string(),flush=True)
    print(d.nsmallest(5,"confidence").to_string(index=False),flush=True)
    d.to_csv(HERE/"markov_daily.csv",index=False,float_format="%.16g")
    summary.to_csv(HERE/"markov_summary.csv",index=False,float_format="%.16g")
    transition = training_diagnostic(model,train)
    transition.to_csv(HERE/"site_transitions.csv",index=False,float_format="%.10g")
    print(transition.to_string(index=False))


if __name__=="__main__":
    main()
