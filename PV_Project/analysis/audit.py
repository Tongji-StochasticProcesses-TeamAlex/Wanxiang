"""Audit additional signals, without editing the graded model or training on later targets."""
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.optimize import minimize
from fields import HERE, load, extract, s

def power(d, idx, posterior, adjustment=None):
    # No measured weather, power or target-day labels enter the standard calls.
    model=d.model
    q=d.q[idx]
    if adjustment is None:
        c=s._median(model,q,posterior)
    else:
        # A day-level shift of conditional *logits*. Use exactly the same mixture median.
        # Temporarily alter the design values with a copy, do not alter the trained model.
        from scipy.special import ndtr, expit
        means=s._design(q) @ model.regression.T + adjustment[:,None,:]
        lo,hi=means.min(2),means.max(2)
        for _ in range(19):
            mid=(lo+hi)/2
            above=(ndtr((mid[:,:,None]-means)/model.noise)*posterior[:,None,:]).sum(2)>=.5
            hi=np.where(above,mid,hi)
            lo=np.where(above,lo,mid)
        c=.10+.71*expit((lo+hi)/2)
    ghi=c*d.scale[idx]
    coef=np.stack([model.power[a] for a in d.sites[idx]])
    p=(ghi*coef[:,0,None]+ghi**2*coef[:,1,None]+ghi*(d.t[idx]-20)/20*coef[:,2,None])
    return np.where(d.g[idx]>0,p.clip(0,1),0.)

def score(d,idx,yp):
    return np.abs(yp-d.y[idx]).mean(axis=1)*100.

def proxies(d,idx):
    """Only forecast fields and the seven days before each target are used."""
    history=idx[:,None]-np.arange(1,8)[None,:]
    assert (d.sites[idx,None]==d.sites[history]).all()
    assert (d.days[idx,None]-d.days[history]==np.arange(1,8)[None,:]).all()
    old=d.labels[history]
    run=(old==old[:,0:1]).cumprod(axis=1).sum(1)
    angle=2*np.pi*(d.days[idx]-1)/365.25
    q=d.q[idx]
    delta=np.diff(q,axis=1)
    def rms(a):
        return np.sqrt(np.mean(a**2,axis=1))
    prior=d.resp[idx-1] @ d.model.transition
    post=s._posterior(d.model,q,prior)
    predictors={
        'streak':np.log(run)[:,None],
        'annual':np.column_stack((np.sin(angle),np.cos(angle))),
        'site':np.column_stack((d.sites[idx]=='A', d.sites[idx]=='B')).astype(float),
        'scale':np.column_stack((d.amplitude[idx],d.seasonal[idx])),
        'intraday':np.column_stack((q[:,:48].mean(1)-q[:,48:].mean(1),
                                   np.log(rms(delta[:,:47])/rms(delta[:,-47:])),
                                   q[:,32:64].mean(1)-q.mean(1),q.std(1))),
        'recent':np.column_stack(((d.obs[history]-d.g[history]).mean((1,2)),
                                  (d.temp[history]-d.t[history]).mean((1,2)),
                                  (d.y[history].sum((1,2))/d.obs[history].sum((1,2))).clip(0,2))),
    }
    return prior, post, predictors, run

def observed_diagnostics(d,idx,post,base):
    # Retrospective only. Fix operational parameters, change the mixing weights to
    # a one-hot proxy obtained from *observed* daily irradiance. Never used in predict.
    y=d.y[idx]
    measured_class=d.labels[idx]
    onehot=np.eye(3)[measured_class]
    diagnostic=power(d,idx,onehot)
    best=post.argmax(1)
    mistakes=best!=measured_class
    err=base-y
    result=pd.DataFrame(dict(site=d.sites[idx],date=d.dates[idx],label=d.order.argsort()[measured_class],
                              inferred=d.order.argsort()[best],disagree=mistakes,confidence=post.max(1),
                              state=score(d,idx,base),observed_class=score(d,idx,diagnostic),
                              signed_daily_error=100.*err.mean(1),daily_mean_gap=100.*np.abs(err.mean(1)),
                              actual_mean=100*y.mean(1),forecast_mean=100*base.mean(1)))
    # Absolute day-mean error is a lower bound on pointwise MAE by Jensen's inequality.
    result['class_gain']=result.state-result.observed_class
    result['within_day_excess']=result.state-result.daily_mean_gap
    result['observed_class_mean_gap']=100*np.abs((diagnostic-y).mean(1))
    return result

def basic(d,idx):
    prior,post,features,run=proxies(d,idx)
    base=power(d,idx,post)
    audit=observed_diagnostics(d,idx,post,base)
    audit['run']=run
    audit['prior_stay']=prior[np.arange(len(idx)),d.labels[idx-1]]
    audit['change']=(d.labels[idx-1]!=d.labels[idx]).astype(int)
    check=pd.read_csv(HERE.parent/'changes'/'event_daily.csv',parse_dates=['date'])
    chk=audit.merge(check[['site','date','posterior_nmae','label','change']],on=['site','date'],suffixes=['','_ref'],validate='1:1')
    assert len(chk)==len(idx) and (chk.label==chk.label_ref).all() and (chk.change==chk.change_ref).all()
    np.testing.assert_allclose(chk.state,chk.posterior_nmae,rtol=0,atol=1.e-7)
    return audit
