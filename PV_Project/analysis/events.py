"""Frozen, time-forward tests of weather-change signals on the public PV data.

Run python events.py. This script never alters the submitted forecast model.
"""
from pathlib import Path
import sys
import os

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax, log_softmax
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

from evaluate import ROOT, Q3
HERE = ROOT / "results" / "changes"
HERE.mkdir(parents=True,exist_ok=True)
import solution as pv

CUTOFF = pd.Timestamp("2025-08-01")
PUBLIC = ["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]
STATES = np.array(["low", "variable", "high"])
DRIVERS = ["prior", "history7", "posterior", "nohistory", "temperature"]
HIST = ["power_last", "power7", "power_std", "bias_last", "bias7", "mae7",
        "obs_temp_delta", "temperature_bias7", "temperature_vol7", "power_eff7", "k7", "k_last"]
TEMP = ["forecast_temp_vs_last", "forecast_temp_vs7"]


def profile(model, forecast):
    return pv._profile(forecast.nwp_ghi.to_numpy() / 1000., forecast.nwp_temp.to_numpy(), model.common)


def probabilities(model, scale, measured):
    _, _, stats = pv._observations(measured.reshape(1, 96)/1000., scale[None, :])
    return model.cluster.predict_proba(stats)[0]


def predictors(model, history, forecast, order):
    """Never pass a target-day observation or any other site's history to this function."""
    assert list(forecast.columns) == PUBLIC and len(history) == 672 and len(forecast) == 96
    assert history.site.eq(forecast.site.iloc[0]).all()
    assert forecast.time.min() - history.time.max() == pd.Timedelta(minutes=15)
    old_scale, _, old_fit_error = profile(model, history.iloc[-96:])
    old = probabilities(model, old_scale, history.lmd_ghi.to_numpy()[-96:])
    state = int(np.argmax(old[order]))
    scale, latent, fit_error = profile(model, forecast)
    if max(fit_error, old_fit_error) > .002:
        raise ValueError("The NWP fit needs the original precision")
    q = pv._transform(latent.reshape(1, 96), model.limits)
    prior = old @ model.transition
    with_hist = pv._posterior(model, q, prior)[0]
    without_hist = pv._posterior(model, q, model.frequency)[0]
    def hist(name):
        return history[name].to_numpy().reshape(7, 96)
    power = hist("power_mw") / hist("capacity_mw")
    g, o = hist("nwp_ghi") / 1000., hist("lmd_ghi") / 1000.
    t, w = hist("nwp_temp"), hist("lmd_temp")
    daylight = ((g > 0).sum(1) / 48.).clip(.1)
    k = o.mean(1) / daylight**2
    tmean = forecast.nwp_temp.mean()
    result = dict(
        prev=state, prev_confidence=old.max(),
        power_last=power[-1].mean(), power7=power.mean(), power_std=power.mean(1).std(),
        bias_last=(o[-1]-g[-1]).mean(), bias7=(o-g).mean(), mae7=np.abs(o-g).mean(),
        obs_temp_delta=w[-1].mean()-w.mean(), temperature_bias7=(w-t).mean(),
        temperature_vol7=w.mean(1).std(), power_eff7=power.sum()/max(1., o.sum()),
        k7=k.mean(), k_last=k[-1],
        forecast_temp_vs_last=tmean-w[-1].mean(), forecast_temp_vs7=tmean-w.mean(),
        forecast_level=q.mean(), forecast_volatility=pv._summary(q)[0,1])
    for tag, p in [("prior", prior), ("posterior", with_hist), ("nohistory", without_hist)]:
        result.update({f"{tag}_{name}": prob for name, prob in zip(STATES, p[order])})
    return result, scale


def cases(table, model):
    order = np.argsort(model.cluster.means_[:,0])
    rows = []
    for site, station in table.groupby("site"):
        station = station.sort_values("time").reset_index(drop=True)
        for start in range(672, len(station), 96):
            history = station.iloc[start-672:start].reset_index(drop=True)
            day = station.iloc[start:start+96].reset_index(drop=True)
            forecast = day[PUBLIC].copy()
            result, scale = predictors(model, history, forecast, order)
            date = forecast.time.iloc[0]
            # Only label yesterday/target transition after constructing predictors.
            label = int(np.argmax(probabilities(model, scale, day.lmd_ghi.to_numpy())[order]))
            prev = result["prev"]
            result.update(site=site, date=date, previous=STATES[prev], actual=STATES[label],
                          label=label, change=int(prev != label), extreme=int(abs(prev-label) == 2),
                          obs_mean_mw=day.power_mw.mean(), prev_mean_mw=history.power_mw.iloc[-96:].mean())
            rows.append(result)
        print("Completed site", site, flush=True)
    return pd.DataFrame(rows)


def matrix(df, key):
    return df[[key + "_" + state for state in STATES]].to_numpy()


def update_probs(df, training, key, predictors, name):
    """Fixed-offset softmax. Only predictors listed here are used in the correction."""
    x = df[predictors].to_numpy()
    x = (x-x[training].mean(0))/x[training].std(0).clip(1e-6)
    offset = np.log(matrix(df, key).clip(1e-20))
    xt, fixed = x[training], offset[training]
    target = np.eye(3)[df.loc[training, "label"].to_numpy()]
    # Preset N(0, 0.25**2) shrinkage on each standardized covariate coefficient.
    def objective(params):
        beta = params.reshape(-1, 3)
        scores = fixed + xt @ beta
        value = -(target*log_softmax(scores, axis=1)).sum() + 8*np.sum(beta**2)
        grad = xt.T @ (softmax(scores, axis=1)-target) + 16*beta
        return value, grad.ravel()
    fit = minimize(objective, np.zeros(3*x.shape[1]), method="L-BFGS-B", jac=True)
    if not fit.success:
        raise RuntimeError(fit.message)
    p = softmax(offset + x @ fit.x.reshape(-1,3), axis=1)
    df[[name + "_" + state for state in STATES]] = p


def add_risks(df):
    training = (df.date < CUTOFF).to_numpy()
    assert training.sum() == 615
    update_probs(df, training, "prior", HIST, "history7")
    update_probs(df, training, "posterior", TEMP, "temperature")
    prev = df.prev.to_numpy()
    for key in DRIVERS:
        prob = matrix(df, key)
        np.testing.assert_allclose(prob.sum(1), 1., atol=1e-10)
        df[key+"_change"] = 1-prob[np.arange(len(df)), prev]
        df[key+"_extreme"] = np.where(prev == 1, 0., prob[np.arange(len(df)), 2-prev])
    return df.loc[~training].copy()


def metrics(name, subset, event, driver, signal):
    target = subset[event].to_numpy()
    score = subset[driver+"_"+signal].to_numpy()
    out = dict(period=name, event=event, driver=driver, signal=signal, n=len(target),
               positives=target.sum(), prevalence=target.mean(), mean_score=score.mean(),
               auroc=np.nan, average_precision=np.nan, brier=np.nan)
    if len(np.unique(target)) == 2:
        out.update(auroc=roc_auc_score(target, score),
                   average_precision=average_precision_score(target, score))
    if signal == event:
        out.update(brier=brier_score_loss(target,score))
    flagged = score >= .5
    hits = target[flagged].sum()
    out.update(alerts=flagged.sum(), hits=hits,
               precision=hits/flagged.sum() if flagged.any() else np.nan,
               recall=hits/target.sum() if target.any() else np.nan)
    return out


def summarize(df):
    rows = []
    for tag, d in df.groupby("period"):
        for key in DRIVERS:
            rows.append(metrics(tag, d, "change", key, "change"))
        # When yesterday was 'variable', an extreme flip is impossible by definition.
        # Report both marginal and conditional performance to separate that artifact.
        for cond, sub in [("all", d), ("eligible", d[d.prev != 1])]:
            for key in DRIVERS:
                rows.append(dict(**metrics(tag, sub, "extreme", key, "extreme"), subset=cond))
                if key in ["posterior","nohistory"]:
                    rows.append(dict(**metrics(tag, sub, "extreme", key, "change"), subset=cond))
    result = pd.DataFrame(rows)
    result["subset"] = result.subset.fillna("all")
    return result


def power_checks(df, model, data):
    """Map event probabilities to power for evaluation without changing the fitted solution."""
    order = np.argsort(model.cluster.means_[:, 0])
    sites = {s: d.sort_values("time").set_index("time", drop=False) for s, d in data.groupby("site")}
    for i, row in df.iterrows():
        station = sites[row.site]
        start = station.index.get_loc(row.date)
        history = station.iloc[start-672:start].reset_index(drop=True)
        day = station.iloc[start:start+96].reset_index(drop=True)
        forecast = day[PUBLIC]
        scale, latent, fit_error = profile(model, forecast)
        assert fit_error <= .0002
        q = pv._transform(latent[None,:], model.limits)
        estimates = {}
        for driver, prev in [("posterior", True), ("nohistory", False)]:
            est, prob, _ = pv._case(model, history, forecast, previous=prev)
            np.testing.assert_allclose(prob[order], [row[f"{driver}_{label}"] for label in STATES])
            estimates[driver] = est
        temp = forecast.nwp_temp.to_numpy()
        temp_prob = np.array([row["temperature_" + label] for label in STATES])[np.argsort(order)]
        irrad = pv._median(model, q, temp_prob[None,:])[0] * scale
        pred = pv._power(irrad, temp) @ model.power[row.site]
        pred[forecast.nwp_ghi.to_numpy()<=0] = 0.
        estimates["temperature"] = pred.clip(0,1) * forecast.capacity_mw.to_numpy()
        # Score only after computing all predictions.
        for src, v in estimates.items():
            df.loc[i, src + "_prediction_mw"] = v.mean()
            df.loc[i, src + "_nmae"] = 100*np.mean(np.abs(v-day.power_mw)/day.capacity_mw)
    df["disagree"] = ((df.posterior_extreme >= .5) != (df.nohistory_extreme >= .5)).astype(int)
    return df


def diagnostic(df):
    """Describe Brier and power changes with paired eight-day blocks."""
    rows = []
    for tag, d in df.groupby("period"):
        for scope, s in [("all",d), ("disagree",d[d.disagree == 1]), ("extreme",d[d.extreme == 1])]:
            row = dict(period=tag, scope=scope, n=len(s), extreme_count=s.extreme.sum())
            for key in ["posterior", "nohistory", "temperature"]:
                row[key + "_nmae"] = s[key+"_nmae"].mean()
            rows.append(row)
    pd.DataFrame(rows).to_csv(HERE/"power_summary.csv", index=False, float_format="%.10g")
    rows = []
    for tag, d in df.groupby("period"):
        n = d.date.nunique()
        rng = np.random.default_rng(42)
        starts = rng.integers(n, size=(10000,(n+7)//8))
        indices = ((starts[:,:,None]+np.arange(8)) % n).reshape(len(starts),-1)[:,:n]
        for event in ["change","extreme","nmae"]:
            def error(key):
                if event == "nmae":
                    return d[key + "_nmae"]
                return (d[key + "_" + event] - d[event])**2
            comparisons = [("prior","history7"), ("nohistory","posterior"), ("posterior","temperature")]
            for old, new in comparisons:
                if event == "nmae" and old == "prior":
                    continue
                diff = (error(old)-error(new)).groupby(d.date).mean().to_numpy()
                lo, hi = np.quantile(diff[indices].mean(1), [.025,.975])
                rows.append(dict(period=tag, metric="nmae" if event=="nmae" else "brier_"+event,
                                 old=old, new=new, gain=diff.mean(), lo=lo, hi=hi))
    pd.DataFrame(rows).to_csv(HERE/"paired_intervals.csv",index=False,float_format="%.10g")


def main():
    data = pd.read_csv(Q3/"train.csv", parse_dates=["time"])
    model = pv.fit(data.loc[data.time < CUTOFF].copy())
    d = add_risks(cases(data, model))
    d["period"] = np.where(d.date.dt.month == 12, "Dec", "Aug-Nov")
    assert len(d) == 459 and not d.duplicated(["site", "date"]).any()
    d = d.sort_values(["date", "site"]).reset_index(drop=True)
    d = power_checks(d, model, data)
    diagnostic(d)
    summary = summarize(d)
    first = ["period", "date", "site", "previous", "actual", "change", "extreme"]
    d = d[first + [key for key in d if key not in first]]
    d.to_csv(HERE/"event_daily.csv", index=False, float_format="%.10g")
    summary.to_csv(HERE/"event_summary.csv", index=False, float_format="%.10g")
    print(summary.round(4).to_string(index=False))
    print(d[(d.site == "C") & (d.date == "2025-09-02")].T.to_string(header=False))


if __name__=="__main__":
    main()
