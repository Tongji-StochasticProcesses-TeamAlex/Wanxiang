"""Time-forward, paired evaluation, in the same units as run.py."""
from pathlib import Path
import sys, os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name] = '1'
from evaluate import ROOT, Q3
root = ROOT / "results" / "policies"
root.mkdir(exist_ok=True,parents=True)
import solution as st
import pandas as pd, numpy as np
from policies import compare
from concurrent.futures import ProcessPoolExecutor

def run(test):
    month, mode = test
    start=pd.Timestamp(2025,month,1)
    end=pd.Timestamp(2025,12,31) if mode=='fixed' else start+pd.offsets.MonthEnd()
    cutoff=pd.Timestamp(2025,11,30) if month==12 else start
    train=pd.read_csv(Q3/"train.csv",parse_dates=['time'])
    model=st.fit(train[train.time<cutoff])
    result=[]
    for site, table in train.groupby('site'):
        station=table.set_index('time',drop=False)
        for day in pd.date_range(start, end):
            pos=station.index.get_loc(day)
            y=station.iloc[pos:pos+96].reset_index(drop=True)
            h=station.iloc[pos-672:pos].reset_index(drop=True)
            f=y[['site','time','capacity_mw','nwp_ghi','nwp_temp']]
            pred, meta, base=compare(model,h,f)
            cap=y.capacity_mw.to_numpy()
            _,_,actual=st._observations(y.lmd_ghi.to_numpy()[None,:]/1000,base[None,:])
            target=int(model.cluster.predict_proba(actual)[0,np.argsort(model.cluster.means_[:,0])].argmax())
            row=dict(protocol=mode,site=site,date=day,**meta,actual=target,delta=abs(target-meta["prev"]))
            for key,val in pred.items():
                row[key]=100*np.mean(abs(y.power_mw.to_numpy()-val)/cap)
            result.append(row)
    return pd.DataFrame(result)

def summarize(df):
    keys=['state','free','weak','mean_state','blend','hedge','tempered']
    out=df[keys].mean().to_frame('mean')
    for q in [.95,.99,1.]: out[str(q)]=df[keys].quantile(q)
    out['worst5pct']=df[keys].apply(lambda s:s.nlargest(int(np.ceil(.05*len(s)))).mean())
    for k,g in df.groupby("delta"):out['delta'+str(k)+'_'+str(len(g))]=g[keys].mean()
    return out

if __name__=='__main__':
    df=run((8,'fixed'))
    df=df[df.date.dt.month.between(8,11)]
    df.to_csv(root/'daily.csv',index=False)
    result=summarize(df)
    result.to_csv(root/'summary.csv')
    print(result.round(5).to_string())
