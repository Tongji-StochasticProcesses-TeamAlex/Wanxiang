"""Low-dimensional normalized irradiance residual regression for the PV task."""
import numpy as np
from scipy.optimize import least_squares, minimize

SLOT = np.arange(96)
DIURNAL = 5 * np.cos(2 * np.pi * (SLOT - 56) / 96)


def profile(ghi, temperature):
    """Estimate a smooth daylight envelope from the available forecast alone."""
    lit = ghi > 0
    x = SLOT[lit]
    t = temperature - temperature.mean() - DIURNAL
    if len(x) < 8:
        return np.array([48., 48., .15, .225])

    def error(p):
        h, w, a, b = p
        shape = np.maximum(0, np.cos((x-h)*np.pi/w))**1.18
        return shape * (a+b*t[lit]) - ghi[lit]

    h, w = x.mean(), len(x)
    return least_squares(error, [h,w,min(ghi.max(),1.9),.2],
                         bounds=([h-1,w-1,0,0], [h+1,w+1,2,2])).x


def envelope(profiles):
    h, width, _, _ = profiles.T
    shape = np.cos((SLOT[None,:]-h[:,None])*np.pi/width[:,None]).clip(0)**1.18
    return shape * (.76 * (width/48)**1.2)[:,None]


def rough(x):
    return np.sqrt(np.mean(np.diff(x,n=2,axis=1)**2,axis=1))[:,None]


def features(profiles, t, previous, yesterday):
    # All four arguments have the target day along the leading dimension.
    _, width, a, b = profiles.T
    clear = envelope(profiles)
    den = envelope(previous).mean(1,keepdims=True).clip(.001)
    z = yesterday.mean(1,keepdims=True)/den - .62
    v = rough(yesterday)/den - .26
    y = t - t.mean(1,keepdims=True) - DIURNAL
    r = rough(y) - .13
    amplitude = (a / np.maximum(.08, b))[:,None]
    m = amplitude*.3 - .62
    x = m + .3*y
    # A bounded logit describes fluctuations close to the extremes of the
    # forecast signal. Bounds are deliberately slightly outside its support.
    p = np.clip((amplitude+y-.5)/3.1,.004,.996)
    logit = np.log(p/(1-p))
    level = logit.mean(1,keepdims=True)
    fluct = logit-level
    variability = rough(logit)-.27
    scale = (b/(width/48)**1.2-.2265)[:,None]*10
    parts = [
        x,z,v,r,.3*y,m*z,m*r,m*v,z*r,z*v,v*r,m*m,
        m**3,m*m*z,m*m*r,z*z*m,r*r*m,v*v*m,.3*y*r,m*.3*y,z*z,z*m*r,
        scale,level,fluct,variability,variability*m,variability*z,level*z,level*r,
    ]
    return clear, np.stack(np.broadcast_arrays(*parts),axis=-1)


def _fit(ff,residual,sample,pen=0.1):
    ff=ff.reshape(-1,ff.shape[2])
    residual=residual.ravel()
    sample=sample.ravel()
    keep=sample>0.03
    ff=ff[keep]; residual=residual[keep]; sample=sample[keep]
    weight=sample/sample.sum()
    center=np.average(ff,axis=0,weights=weight)
    scale=np.average((ff-center)**2,axis=0,weights=weight)**.5+1e-5
    def X(ff):return np.concatenate([np.ones((*ff.shape[:-1],1)),(ff-center)/scale],axis=-1)
    X0=X(ff)
    def loss(b):
        e=X0@b-residual
        z=np.sqrt(e*e+.015**2)
        return (weight@z+pen*(b@b),X0.T@(weight*(e/z))+2*pen*b)
    beta=minimize(loss,np.zeros(X0.shape[1]),jac=True,method="L-BFGS-B",tol=1e-8).x
    return beta,center,scale

def _predict(model,ff):
    b,center,scale=model
    return b[0]+((ff-center)/scale)@b[1:]


def _weather(table):
    g = table.nwp_ghi.to_numpy(dtype=float).reshape(-1,96).clip(0)/1000
    t = table.nwp_temp.to_numpy(dtype=float).reshape(-1,96)
    return g,t


def _design(g,t):
    return np.stack([g,g*g,g*(t-20)/20],axis=-1)


def fit(train, cached=None):
    coeff = {}
    xs, ys, weights = [], [], []
    for s, station in train.groupby('site'):
        station = station.sort_values('time')
        g,t = _weather(station)
        o = station.lmd_ghi.to_numpy().reshape(-1,96)/1000
        temp = station.lmd_temp.to_numpy().reshape(-1,96)
        power = (station.power_mw/station.capacity_mw).to_numpy()
        design = _design(o,temp).reshape(-1,3)
        coeff[s] = np.linalg.solve(design.T@design+.01*np.eye(3),design.T@power)
        profiles = (np.stack([profile(gi,ti) for gi,ti in zip(g,t)]) if cached is None
                    else cached[s][:len(g)])
        clear, ff = features(profiles[7:],t[7:],profiles[6:-1],o[6:-1])
        xs.append(ff)
        ys.append((o[7:]-g[7:])/clear.clip(.01))
        weights.append(clear)
    model = _fit(np.concatenate(xs), np.concatenate(ys), np.concatenate(weights))
    return coeff, model


def predict_ghi(models, history, forecast):
    _, model = models
    g,t = _weather(forecast)
    last = history.sort_values('time').iloc[-96:]
    gp,tp = _weather(last)
    obs = last.lmd_ghi.to_numpy()[None,:]/1000
    clear, ff = features(profile(g[0],t[0])[None,:],t,
                         profile(gp[0],tp[0])[None,:],obs)
    result = np.clip(g+clear*_predict(model,ff),0,1.35)
    return np.where(g>0,result,0).ravel()


def predict(models, history, forecast):
    coeff, _ = models
    ghi = predict_ghi(models,history,forecast)
    t = forecast.nwp_temp.to_numpy()
    fraction = _design(ghi,t) @ coeff[forecast.site.iloc[0]]
    return np.clip(fraction,0,1)*forecast.capacity_mw.to_numpy()
