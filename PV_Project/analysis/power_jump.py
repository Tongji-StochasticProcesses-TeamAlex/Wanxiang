"""Independent physical event labels. Training through July, no threshold fitting on later months."""
from pathlib import Path
import sys, os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from evaluate import ROOT, Q3
here = ROOT / "results" / "power"
here.mkdir(exist_ok=True,parents=True)
import solution as state
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

def physical_data():
    data = pd.read_csv(Q3/"train.csv",parse_dates=['time'])
    model=state.fit(data.loc[data.time.dt.month<8])
    records=[]
    for site,table in data.groupby("site"):
        table=table.sort_values("time").reset_index(drop=True)
        for pos in range(672,len(table),96):
            h=table.iloc[pos-672:pos]
            fc=table.iloc[pos:pos+96][['site','time','capacity_mw','nwp_ghi','nwp_temp']]
            mean=lambda col: h[col].to_numpy().reshape(-1,96).mean(1)
            capacity=fc.capacity_mw.iloc[0]
            power=mean('power_mw')/capacity
            temp=mean('lmd_temp')
            bias=(mean('lmd_ghi')-mean('nwp_ghi'))/1000
            out=dict(site=site,date=fc.time.iloc[0],previous=power[-1],past=power.mean(),
                     variability=power.std(),change=power[-1]-power[-2],
                     temp=temp[-1]-temp.mean(),bias=bias[-1],bias7=bias.mean())
            if out['date'].month>=8:
                pred=state.predict(model,h,fc)
                raw=(state._power(fc.nwp_ghi.to_numpy()/1000,fc.nwp_temp.to_numpy()) @ model.power[site]).clip(0,1)
                out['score']=abs(pred.mean()/capacity-power[-1])
                out['raw']=abs(raw.mean()-power[-1])
            actual=table.iloc[pos:pos+96].power_mw.mean()/capacity
            out["gap"]=abs(actual-power[-1])
            records.append(out)
    return pd.DataFrame(records)

def main():
    d=physical_data()
    d.to_csv(here/'power_daily.csv',index=False)
    rows=[]
    features=['previous','past','variability','change','temp','bias','bias7']
    tr=d.date.dt.month<8
    for threshold in [.08,.10,.12]:
        y=d.gap>=threshold
        model=make_pipeline(StandardScaler(), LogisticRegression(C=.1))
        model.fit(d.loc[tr,features], y[tr])
        d['history']=model.predict_proba(d[features])[:,1]
        for period, mask in [('Aug-Nov',d.date.dt.month.between(8,11)),('Dec',d.date.dt.month==12)]:
            for method in ['history','raw','score']:
                s=d.loc[mask,method]; e=y[mask]
                flagged=s>=(.5 if method=='history' else threshold)
                rows.append(dict(threshold=threshold,period=period,method=method,n=len(e),events=e.sum(),
                                 auroc=roc_auc_score(e,s) if e.nunique()>1 else np.nan,
                                 auprc=average_precision_score(e,s) if e.nunique()>1 else np.nan,
                                 flagged=flagged.sum(),hit=(flagged&e).sum()))
    results=pd.DataFrame(rows)
    print(results.round(4).to_string(index=False))
    results.to_csv(here/'power_summary.csv',index=False)

if __name__=='__main__':
    main()
