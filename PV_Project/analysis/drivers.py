"""Fixed comparisons of candidate signals, evaluating power rather than proxy accuracy alone.
No tuning or selection. For each forecast only prior days in that sample and its NWP are used.
"""
from fields import HERE, load, extract, s
from audit import power, score, proxies, basic
from scipy.special import softmax, log_softmax
from scipy.optimize import minimize
import numpy as np
import pandas as pd

def zscore(x,training):
    mean=x[training].mean(axis=0)
    std=x[training].std(axis=0)
    return (x-mean)/np.where(std>1.e-9,std,1.)

def transition(x,prev,prior,training,labels):
    # Estimate adjustments separately for each previous state. Fixed penalty is
    # the same L2 precision of 16 used in the earlier history experiment.
    features=zscore(x,training)
    features=(np.eye(3)[prev,:,None]*features[:,None,:]).reshape(len(x),-1)
    offset=np.log(prior.clip(1.e-30))
    past=features[training]
    actual=np.eye(3)[labels]
    def loss(theta):
        mat=theta.reshape(-1,3)
        ll=log_softmax(offset[training]+past@mat,axis=1)
        val=-np.sum(actual*ll)+8.*np.square(theta).sum()
        grad=past.T@(np.exp(ll)-actual)+16.*mat
        return val,grad.ravel()
    res=minimize(loss,np.zeros(3*past.shape[1]),method='L-BFGS-B',jac=True)
    assert res.success
    return softmax(offset+features@res.x.reshape(-1,3),axis=1)

def conditional_level(x,training,labels,residual):
    # Conditional on each state separately, model a shift of the day's mean
    # irradiance in logit units, in addition to the original within-day profile.
    # A fixed penalty of 100 standardized site-days shrinks weak associations.
    shifts=[]
    for j in range(3):
        fit=labels==j
        group=training.copy()
        group[training]=fit
        f=zscore(x,group)
        z=f[group]
        slope=np.linalg.solve(z.T@z+100.*np.eye(z.shape[1]),z.T@residual[fit])
        shifts.append(f@slope)
    return np.column_stack(shifts)

def fold(month):
    import time
    start=time.monotonic()
    cutoff=f'2025-{month:02d}-01'
    d=extract(load(12 if month==8 else month),cutoff)
    idx=np.flatnonzero(d.days>7)
    tr=d.tr[idx]
    fit=idx[tr]
    test=idx[~tr]
    prior,post,features,length=proxies(d,idx)
    if month==8:
        diagnostic=basic(d,test)
        diagnostic.to_csv(HERE/'diagnosis.csv',index=False)
    base=power(d,test,post[~tr])
    base_score=score(d,test,base)
    prev=d.labels[idx-1]
    # All regression targets use the fitted prefix only.
    mu=np.einsum("dtc,dc->dt",s._design(d.q[fit]),d.model.regression[d.labels[fit]])
    resid=((d.v[fit]-mu)*d.mask[fit]).sum(1)/d.mask[fit].sum(1)
    before=prev[~tr]
    values=[]
    def record(group,layer,p,post_p,forecast):
        rows=pd.DataFrame(dict(site=d.sites[test],date=d.dates[test],month=d.dates[test].month,
                               until=cutoff,layer=layer,feature=group,state=base_score,
                               score=score(d,test,forecast),run=length[~tr],previous=before,
                               previous_label=d.order.argsort()[before],label=d.order.argsort()[d.labels[test]],
                               switch=(before!=d.labels[test]).astype(int),change_prior=1-p[np.arange(len(p)),before],
                               change_post=1-post_p[np.arange(len(p)),before]))
        rows['diff']=rows.state-rows.score
        rows['brier_prior']=(rows.switch-rows.change_prior)**2
        rows['brier_post']=(rows.switch-rows.change_post)**2
        values.append(rows)
    record('reference','base',prior[~tr],post[~tr],base)
    for key,x in features.items():
        if key in ['streak','annual','site','recent']:
            p=transition(x,prev,prior,tr,d.labels[fit])[~tr]
            update=s._posterior(d.model,d.q[test],p)
            forecast=power(d,test,update)
            record(key,'transition',p,update,forecast)
        adjustment=conditional_level(x,tr,d.labels[fit],resid)[~tr]
        forecast=power(d,test,post[~tr],adjustment)
        record(key,'level',prior[~tr],post[~tr],forecast)
    # Count transitions of the historical seven-day run preceding the outcome,
    # not the eventual duration. Never allow any day beyond the current target.
    if month==8:
        m=pd.DataFrame(dict(site=d.sites[idx],date=d.dates[idx],run=length,
                            previous=d.order.argsort()[prev],actual=d.order.argsort()[d.labels[idx]],
                            observed_change=(prev!=d.labels[idx]).astype(int),
                            expected_change=1-prior[np.arange(len(idx)),prev]))
        m['period']=np.where(tr,'train',np.where(m.date.dt.month<12,'Aug-Nov','Dec'))
        m['run7']=m.run==7
        counts=m.groupby(['period','run7']).agg(n=('run','size'),switches=('observed_change','sum'),
                  switch_rate=('observed_change','mean'),expected=('expected_change','mean')).reset_index()
        counts.to_csv(HERE/'duration.csv',index=False)
    result=pd.concat(values,ignore_index=True)
    reference=pd.read_csv(HERE.parent/'daily.csv',parse_dates=['date'])
    reference=reference[reference.protocol==('fixed' if month==8 else 'monthly')]
    ref=result[(result.layer=='base')&(result.month<12)].merge(reference[['site','date','state']],on=['site','date'],validate='1:1')
    assert len(ref)==np.sum(d.dates[test].month<12)
    np.testing.assert_allclose(ref.state_x,ref.state_y,atol=1.e-6,rtol=0)
    print('fitted before',cutoff,'in',round(time.monotonic()-start,1),'seconds',flush=True)
    return result

def ci(rows):
    daily=rows.groupby('date').mean(numeric_only=True)['diff'].to_numpy()
    gen=np.random.default_rng(42)
    starts=gen.integers(0,len(daily),size=(10000,(len(daily)+7)//8))
    index=((starts[:,:,None]+np.arange(8))%len(daily)).reshape(len(starts),-1)[:,:len(daily)]
    return np.quantile(daily[index].mean(axis=1),[.025,.975])

def summarize(a):
    summary=[]
    a['period']=np.where(a.month<8,'Mar-Jul',np.where(a.month<12,'Aug-Nov','Dec'))
    for (period,layer,feat),u in a.groupby(['period','layer','feature'],sort=False):
        lo,hi=ci(u)
        by_site=u.groupby('site')['diff'].mean()
        by_month=u.groupby('month')['diff'].mean()
        summary.append(dict(period=period,layer=layer,feature=feat,n=len(u),state=u.state.mean(),
            test=u.score.mean(),gain_pp=u['diff'].mean(),lo=lo,hi=hi,
            brier_prior=u.brier_prior.mean(),brier_post=u.brier_post.mean(),
            sites_better=(by_site>0).sum(),months_better=(by_month>0).sum()))
    return pd.DataFrame(summary)

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=pd.concat(pool.map(fold,[8,3,4,5,6,7]),ignore_index=True)
    summary=summarize(data)
    data.to_csv(HERE/'paired.csv',index=False,float_format='%.10g')
    summary.to_csv(HERE/'summary.csv',index=False,float_format='%.10g')
    print(summary.pivot(index=['layer','feature'],columns='period',values='gain_pp').round(5))
    print(summary.loc[summary.period=='Aug-Nov'].round(6).to_string(index=False))
