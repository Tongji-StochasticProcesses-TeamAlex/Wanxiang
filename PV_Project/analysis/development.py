"""Evaluate alternative models on development months only."""
from evaluate import ROOT, Q3, pd, np, FORECAST
import signal_residual
import weather_model


def main():
    table = pd.read_csv(Q3/"train.csv", parse_dates=["time"])
    table = table[table.time.dt.month < 8]
    out = ROOT/"results"
    out.mkdir(exist_ok=True)
    results = []
    for month in range(3, 8):
        train = table[table.time.dt.month < month]
        tr = weather_model.fit(train)
        lr = signal_residual.fit(train)
        for site, station in table.groupby("site"):
            d = station.reset_index(drop=True)
            for pos in np.flatnonzero((d.time.dt.month == month) & (d.index % 96 == 0)):
                history, test = d.iloc[pos-672:pos], d.iloc[pos:pos+96]
                forecast = test[FORECAST].copy()
                tree = weather_model.predict(tr, history, forecast)
                linear = signal_residual.predict(lr, history, forecast)
                def score(pred):
                    return 100 * np.mean(abs(pred-test.power_mw)/test.capacity_mw)
                results.append(dict(site=site, date=test.time.iloc[0], month=month,
                                    cloud_tree=score(tree), residual=score(linear)))
        print("completed", month, flush=True)
    df = pd.DataFrame(results)
    print(df.groupby("month")[["cloud_tree", "residual"]].mean())
    print(df[["cloud_tree", "residual"]].mean())
    df.to_csv(out/"development.csv", index=False)


if __name__ == "__main__":
    main()
