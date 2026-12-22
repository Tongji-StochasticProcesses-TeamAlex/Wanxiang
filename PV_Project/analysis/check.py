"""Independent public-data protocol test. Does not modify the official driver or data."""
import pickle
import numpy as np
import pandas as pd
from evaluate import Q3, FORECAST, new as solution, ridge as baseline


def replay(table, cutoff, dates, solver):
    model=solver.fit(table.loc[table.time<cutoff].copy())
    initial=pickle.dumps(model)
    cases=[]
    errors=[]
    for site,day_table in table.groupby('site'):
        station=day_table.sort_values('time').reset_index(drop=True)
        last=None
        for date in dates:
            start=date-pd.Timedelta(days=7)
            assert start>=pd.Timestamp(cutoff) and (last is None or start>=last)
            last=date+pd.Timedelta(days=1)
            history=station[(station.time>=start)&(station.time<date)].copy()
            day=station[(station.time>=date)&(station.time<last)].copy()
            forecast=day[FORECAST].copy()
            assert len(history)==672 and len(forecast)==96
            # No observation or power from the target day is passed into predict().
            yhat=np.asarray(solver.predict(model,history.copy(),forecast.copy()))
            assert yhat.shape==(96,) and np.isfinite(yhat).all()
            assert ((yhat>=0)&(yhat<=forecast.capacity_mw.to_numpy())).all()
            error=100*np.abs((day.power_mw.to_numpy()-yhat)/day.capacity_mw.to_numpy()).mean()
            errors.append(dict(site=site,date=date,nmae=error))
            cases.append((history,forecast,yhat))
    if solver is solution:
        for h,f,yhat in reversed(cases):
            check=solver.predict(model,h.copy(),f.copy())
            np.testing.assert_allclose(check,yhat,rtol=0,atol=1e-10)
        # The grading API requires predictions to follow the rows in forecast.
        order=np.random.default_rng(42).permutation(96)
        for h,f,yhat in cases[::len(dates)]:
            shuffled=solver.predict(model,h.sample(frac=1.,random_state=42),f.iloc[order].copy())
            np.testing.assert_allclose(shuffled,yhat[order],rtol=0,atol=1e-10)
        assert initial==pickle.dumps(model), "predict modified the fitted model"
    scores=pd.DataFrame(errors)
    assert scores.shape[0]==len(dates)*3
    return scores.groupby("site").nmae.mean().mean()


def main():
    data=pd.read_csv(Q3/"train.csv",parse_dates=["time"])
    official=pd.date_range("2025-12-07",periods=4,freq="8D")
    trial=pd.date_range("2025-08-08",periods=12,freq="8D")
    for label,solver in [("Student ridge",baseline),("Weather model",solution)]:
        value=replay(data,"2025-11-30",official,solver)
        print(f"{label} / December check: {value:.4f}%",flush=True)
    value=replay(data,"2025-08-01",trial,solution)
    print(f"Weather model / 36 non-overlapping cases: {value:.4f}%")
    print("Length, finite values, bounds, reversed cases, row order and unchanged model verified.")


if __name__=="__main__":
    main()
