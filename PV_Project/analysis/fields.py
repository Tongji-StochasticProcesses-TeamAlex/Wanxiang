"""Study what the two NWP curves reveal on top of the daily state classifier.
This work is separate from the scoring code. Only the public student table is used.
"""
from pathlib import Path
import sys, os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from types import SimpleNamespace
from evaluate import ROOT, Q3
HERE=ROOT/"results"/"latent"
HERE.mkdir(exist_ok=True,parents=True)
import solution as s

def load(end_month=7):
    df=pd.read_csv(Q3/"train.csv",parse_dates=['time'])
    assert df.shape==(105120,8) and not df.isna().any().any()
    df=df[df.time.dt.month<=end_month].sort_values(['site','time']).reset_index(drop=True)
    return df

def extract(df,cutoff='2025-08-01'):
    train=df.loc[df.time<cutoff]
    def mat(c):
        return df[c].to_numpy().reshape(-1,96)
    dates=pd.DatetimeIndex(df.time.iloc[::96])
    sites=mat('site')[:,0]
    g,t=mat('nwp_ghi')/1000,mat('nwp_temp')
    obs,temp=mat('lmd_ghi')/1000,mat('lmd_temp')
    y=mat('power_mw')/mat('capacity_mw')
    tr=dates<cutoff
    sample=np.linspace(0,tr.sum()-1,min(tr.sum(),18),dtype=int)
    common=np.median([s._profile(g[i], t[i]) for i in np.flatnonzero(tr)[sample]],axis=0)
    parts=[s._profile(a,b,common) for a,b in zip(g,t)]
    scale,k,err=[np.stack(x) for x in zip(*parts)]
    assert np.max(err)<.0002
    model=s._fit_summary(train,sites[tr],obs[tr],common,scale[tr],k[tr])
    q=s._transform(k,model.limits)
    stats=s._summary(q)
    v,mask,obsstats=s._observations(obs,scale)
    labels=model.cluster.predict(obsstats)
    resp=model.cluster.predict_proba(obsstats)
    order=np.argsort(model.cluster.means_[:,0])
    # After dividing the irradiance forecast by the known shape, what multiplier is left?
    amplitude=(g*k*scale).sum(axis=1)/((k*scale)**2).sum(axis=1)
    days=dates.dayofyear.to_numpy()
    width=48*scale.max(axis=1)**(1/1.2)
    base_temp=t.mean(axis=1)-k.mean(axis=1)
    seasonal=base_temp-1.5*(width-48)
    return SimpleNamespace(**locals())
