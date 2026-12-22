import os, sys, pathlib
from pathlib import Path
import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from evaluate import ROOT, Q3
OUT=ROOT/"results"/"precision"
OUT.mkdir(exist_ok=True,parents=True)
import solution as s
import restore as r

def task(arg):
    month,confirm = arg
    d=pd.read_csv(Q3/"train.csv",parse_dates=['time'])
    last_month = 11 if confirm else month
    d=d[d.time.dt.month <= last_month]
    model=s.fit(d[d.time.dt.month<month])
    rows=[]
    for site, df in d.groupby("site"):
        dates=df.time.iloc[::96].reset_index(drop=True)
        g,t,o,p,cap=[df[k].to_numpy().reshape(-1,96) for k in ["nwp_ghi","nwp_temp","lmd_ghi","power_mw","capacity_mw"]]
        geom={}
        for i,date in dates[dates.dt.month>=month].items():
            for k in [i-2,i-1]:
                if k not in geom:
                    geom[k]=r._geometry(g[k]/1000,t[k],model.common)
            hist=s._profile(g[i-1]/1000,t[i-1],model.common)[0]
            state=s._observations(o[i-1,None,:]/1000,hist[None,:])[2]
            prior=model.cluster.predict_proba(state)@model.transition
            for digits in (5,3,2,1):
                gi,ti=g[i].round(digits)/1000,t[i].round(digits)
                scale,latent,error=s._profile(gi,ti,model.common)
                q=s._transform(latent[None,:],model.limits)
                post=s._posterior(model,q,prior)
                trust=np.clip((.002-error)/.0018,0,1)
                orig=s._median(model,q,post)[0]*scale*trust+(1-trust)*gi
                def loss(x):
                    pr=(s._power(x,ti)@model.power[site]).clip(0,1)
                    pr[gi<=0]=0
                    return 100*np.mean(np.abs(pr-p[i]/cap[i]))
                row=dict(month=date.month,date=date,site=site,digits=digits,base=loss(orig),err=error)
                packet=None if digits>=3 else r._recover(model,gi,ti,geom[i-2],geom[i-1],digits)
                row['use']=packet is not None
                if packet is not None:
                    a,b,c=packet
                    ps=r._robust_post(model,b,c,prior,digits)
                    rec=s._median(model,b,ps)[0]*a
                    row['robust']=loss(rec)
                else:
                    row['robust']=row['base']
                rows.append(row)
    out=pd.DataFrame(rows)
    print(month, out.groupby("digits")[["use","base","robust"]].mean().round(5), flush=True)
    return out

if __name__=="__main__":
    out=task((8,True))
    out.to_csv(OUT/"daily.csv",index=False)
    out.groupby("digits")[["base","robust"]].mean().to_csv(OUT/"summary.csv")
    print(out.groupby("digits")[["base","robust"]].mean().round(5))
