"""Verify the trading-frictions characteristics against direct evaluations.

Run: ``python tests/test_trading.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_package"))
from lib import trading  # noqa: E402

TOL = 1e-9
results = []


def report(name, ok, detail=""):
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:40s} {detail}")


def fixture(n_days=1400, seed=11):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2000-01-03", periods=n_days)
    vol = pd.DataFrame(
        {"A": rng.integers(1_000, 50_000, n_days).astype(float),
         "B": rng.integers(500, 9_000, n_days).astype(float)}, index=idx)
    vol.iloc[40, 0] = 0.0                                # one genuine zero-volume day
    px = pd.DataFrame({"A": 50 + np.cumsum(rng.normal(0, 0.5, n_days)),
                       "B": 900 + np.cumsum(rng.normal(0, 4, n_days))}, index=idx)
    ret = px.pct_change()
    oi_w = trading.weekly_volume(vol) * rng.uniform(3, 6, (len(trading.weekly_volume(vol)), 2))
    oi_m = trading.monthly_volume(vol) * rng.uniform(0.5, 1.5, (len(trading.monthly_volume(vol)), 2))
    return vol, px, ret, oi_w, oi_m


def main() -> int:
    vol, px, ret, oi_w, oi_m = fixture()
    vol_w, vol_m = trading.weekly_volume(vol), trading.monthly_volume(vol)
    units = {"A": 1000, "B": None}
    print(f"Definition checks, tolerance={TOL:g}\n")

    wk = vol_w.index[10]
    report("weekly volume is the week's total",
           abs(vol_w.loc[wk, "A"] - vol.loc[wk - pd.Timedelta(days=6):wk, "A"].sum()) < TOL)
    mo = vol_m.index[5]
    report("monthly volume is the month's total",
           abs(vol_m.loc[mo, "A"] - vol.loc[mo.strftime("%Y-%m"), "A"].sum()) < TOL)

    dvol = trading.dollar_volume_daily(px, vol, units)
    report("dollar volume = price x contracts x units",
           (dvol["A"] - px["A"] * vol["A"] * 1000).abs().max() < 1e-6 and "B" not in dvol,
           "commodity without a contract size is excluded")

    to = trading.turnover(vol_w, oi_w)
    t = 40
    expected = np.log(vol_w["A"] / oi_w["A"]).iloc[t - 11 : t + 1].mean()
    report("turnover = 12-week mean of ln(vol/oi)", abs(to["A"].iloc[t] - expected) < TOL)

    ret_w = (1 + ret).resample("W").prod(min_count=1) - 1
    ato = trading.abnormal_turnover(vol_w, oi_w, ret_w, window=52)
    lto = np.log(vol_w["A"] / oi_w["A"])
    f = pd.DataFrame({"to": lto})
    for k in range(1, 7):
        f[f"l{k}"] = lto.shift(k)
    r = ret_w["A"]
    f["a"], f["na"] = r.abs(), (r < 0) * r.abs()
    f["a1"], f["na1"] = f["a"].shift(1), f["na"].shift(1)
    f = f.dropna()
    win = f.iloc[-52:]
    X = np.column_stack([np.ones(52), win.drop(columns="to").to_numpy()])
    beta = np.linalg.lstsq(X, win["to"].to_numpy(), rcond=None)[0]
    expected = win["to"].iloc[-1] - X[-1] @ beta
    report("abnormal turnover = last in-window residual",
           abs(ato["A"].loc[win.index[-1]] - expected) < 1e-8)

    dto = trading.de_trended_turnover(vol_m, oi_m)
    lm = np.log(vol_m["A"] / oi_m["A"])
    t = 30
    report("de-trended turnover uses prior 12 months",
           abs(dto["A"].iloc[t] - (lm.iloc[t] - lm.iloc[t - 12 : t].mean())) < TOL,
           "current month excluded from the average")

    vt = trading.volume_trend(vol_m)
    report("volume trend = vol_t / vol_{t-6} - 1",
           abs(vt["A"].iloc[t] - (vol_m["A"].iloc[t] / vol_m["A"].iloc[t - 6] - 1)) < TOL)

    vv = trading.volume_volatility(vol_m)
    t = 50
    report("volume volatility = ln(sd over 36 months)",
           abs(vv["A"].iloc[t] - np.log(vol_m["A"].iloc[t - 35 : t + 1].std(ddof=0))) < TOL)

    cvt = trading.coefficient_of_variation_turnover(vol_m, oi_m)
    w = lm.iloc[t - 35 : t + 1]
    report("CV of turnover = ln(var / |mean|)",
           abs(cvt["A"].iloc[t] - np.log(w.var() / abs(w.mean()))) < TOL)

    dvol_m = dvol.resample("ME").sum(min_count=1)
    cvd = trading.coefficient_of_variation_dollar_volume(dvol_m)
    g = dvol_m["A"].pct_change().iloc[t - 35 : t + 1]
    report("CV of dollar volume = ln(var / |mean|) of %chg",
           abs(cvd["A"].iloc[t] - np.log(g.var() / abs(g.mean()))) < TOL)

    ill = trading.illiquidity(ret, dvol)
    m = ill.index[8].strftime("%Y-%m")
    impact = (ret["A"].abs() / dvol["A"]).loc[m]
    report("illiquidity = monthly mean |r|/$vol x 1e6", abs(ill["A"].loc[m].iloc[0] - (impact * 1e6).mean()) < 1e-6)

    zd = trading.zero_trading_days(vol)
    t = 260
    w = vol["A"].iloc[t - 251 : t + 1]
    s = w.sum()
    expected = ((w == 0).sum() + (1 / s) / (2 * s / 1e6)) * 252 / w.notna().sum()
    report("zero trading days per Liu (2006)", abs(zd["A"].iloc[t] - expected) < TOL,
           f"window holds {(w == 0).sum()} zero-volume day")

    ret_m = (1 + ret).resample("ME").prod(min_count=1) - 1
    mhv = trading.momentum_high_volume(ret_m, vol_m)
    t = 20
    mom = np.prod(1 + ret_m["A"].iloc[t - 8 : t + 1]) - 1
    report("momentum high volume = mom9 / mean vol9",
           abs(mhv["A"].iloc[t] - mom / vol_m["A"].iloc[t - 8 : t + 1].mean()) < TOL)

    print()
    if all(results):
        print("All trading-frictions characteristics match their definitions.")
        return 0
    print("MISMATCH")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
