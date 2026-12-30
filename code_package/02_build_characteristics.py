"""Build every characteristic and determine sample membership.

Reads ``Data/commodity_panel.h5`` for prices and returns and the raw HDF store
(``Commodity_HDFStore.h5``) for volume, open interest, trader positions and macro series. Writes each characteristic to
``/characteristics/<name>``, monthly, from the earliest month it can be formed through
June 2024, and records which characteristics enter each of the paper's three samples. Also
writes month-end open interest to ``/liquidity/open_interest_monthly``, under the same
availability rule, for the descriptive statistics of the Internet Appendix.

Run from anywhere::

    python code_package/02_build_characteristics.py

Availability
------------
A commodity carries a characteristic only in months in which it has a return.

Sample membership
-----------------
Each sample uses the characteristics that are continuously available over its window. The
tercile sort needs at least ten commodities, and the signal formed at month t-1 is applied
to returns at t, so a characteristic is continuously available over [start, end] when at
least ten commodities carry it in every month from the one before ``start`` to the one
before ``end``.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import betas, curve, moments, positions, regressions, signals, tails, trading  # noqa: E402
from lib.raw_inputs import load_hdf_raw, project_root  # noqa: E402

PANEL = "commodity_panel.h5"
DATA_END = "2024-06-30"
MIN_CROSS_SECTION = 10

#: The paper's three samples.
SAMPLES = {
    "main": ("1987-03-31", DATA_END),
    "extended": ("1969-08-31", DATA_END),
    "recent": ("1996-01-31", DATA_END),
}


def _monthly(frame: pd.DataFrame) -> pd.DataFrame:
    """Last observation of each calendar month."""
    return frame.resample("ME").last()


def _load():
    path = project_root() / "Data" / PANEL
    with pd.HDFStore(path, "r") as store:
        d = {
            "px1_d": store.select("/prices/fut_1_daily"),
            "px1_m": store.select("/prices/fut_1_monthly"),
            "px2_m": store.select("/prices/fut_2_monthly"),
            "px3_m": store.select("/prices/fut_3_monthly"),
            "ret_d": store.select("/returns/daily"),
            "ret_w": store.select("/returns/weekly"),
            "ret_m": store.select("/returns/monthly"),
            "ret2_m": store.select("/returns/second_monthly"),
        }
    d["px1_w"] = d["px1_d"].resample("W").last()
    d["bmk_d"] = d["ret_d"].mean(axis=1)
    d["bmk_m"] = d["ret_m"].mean(axis=1)

    other_m = load_hdf_raw("Other_monthly")
    d["cpi_m"] = other_m["CPI_MoM"]
    d["usd_m"] = other_m["USD_DXY"]
    d["vix_m"] = other_m["VIX_Index"]

    d["oi_m"] = load_hdf_raw("OI_monthly")
    d["oi_w"] = load_hdf_raw("OI_weekly")
    d["hp_w"] = load_hdf_raw("HP_weekly")
    d["sp_w"] = load_hdf_raw("SP_weekly")
    d["nl_w"] = load_hdf_raw("NL_weekly")

    d["vol_d"] = load_hdf_raw("Fut_1st_Vol_daily")
    d["vol_w"] = trading.weekly_volume(d["vol_d"])
    d["vol_m"] = trading.monthly_volume(d["vol_d"])
    d["dvol_d"] = trading.dollar_volume_daily(d["px1_d"], d["vol_d"])
    d["dvol_m"] = d["dvol_d"].resample("ME").sum(min_count=1)
    return d


def build(d) -> dict:
    """Compute every characteristic, keyed by its panel name."""
    out = {}

    # realized moments
    out["volatility"] = moments.realized_volatility(d["ret_d"])
    out["skew"] = moments.realized_skewness(d["ret_d"])
    out["kurtosis"] = moments.realized_kurtosis(d["ret_d"])
    out["co_skew"] = moments.coskewness(d["ret_d"], d["bmk_d"])
    out["co_kurt"] = moments.cokurtosis(d["ret_d"], d["bmk_d"])
    out["semi_dev"] = moments.semi_deviation(d["ret_d"])
    out["VaR_CF"] = moments.var_cornish_fisher(d["ret_d"])

    # tails
    out["tail_risk"] = tails.tail_risk(d["ret_d"])
    out["system_tail_risk"] = tails.systematic_tail_risk(d["ret_d"], d["bmk_d"])

    # market-model regressions
    out["CAPM_alpha"] = regressions.capm_alpha(d["ret_d"], d["bmk_d"])
    out["mkt_beta"] = regressions.market_beta(d["ret_d"], d["bmk_d"])
    out["idio_vol"] = regressions.idiosyncratic_volatility(d["ret_d"], d["bmk_d"])
    out["idio_skew"] = regressions.idiosyncratic_skewness(d["ret_d"], d["bmk_d"])
    out["downside_beta"] = regressions.downside_beta(d["ret_d"], d["bmk_d"])
    out["dimson_beta"] = regressions.dimson_beta(d["ret_d"], d["bmk_d"])
    out["delay"] = regressions.price_delay(d["ret_d"], d["bmk_d"])
    out["mkt_corr"] = regressions.market_correlation(d["ret_d"], d["bmk_d"])
    out["bac"] = regressions.betting_against_correlation(d["ret_d"], d["bmk_d"])
    out["bab"] = betas.betting_against_beta(d["ret_d"], d["bmk_d"])

    # macro betas
    out["infl_beta"] = betas.inflation_beta(d["ret_m"], d["cpi_m"])
    out["vix_beta"] = betas.vix_beta(d["ret_m"], d["bmk_m"], d["vix_m"])
    out["usd_beta"] = regressions.usd_beta(d["ret_m"], d["usd_m"])

    # momentum and reversal
    for horizon in (3, 6, 9, 12, 24, 36, 60):
        out[f"mom_{horizon}"] = signals.momentum(d["ret_m"], horizon)
    out["mom_2_1"] = signals.short_term_reversal(d["ret_m"])
    out["mom_12_7"] = signals.intermediate_momentum(d["ret_m"])
    out["lt_reversal"] = signals.long_term_reversal(d["ret_m"])
    out["chg_6m_mom"] = signals.change_in_6m_momentum(d["ret_m"])
    out["basis_mom"] = signals.basis_momentum(d["ret_m"], d["ret2_m"])
    out["coefvar"] = signals.coefficient_of_variation(d["ret_m"])
    out["resid_mom_6m"] = signals.residual_momentum(d["ret_d"], d["bmk_d"], months=6)
    out["resid_mom_12m"] = signals.residual_momentum(d["ret_d"], d["bmk_d"], months=12)
    out["info_discret"] = signals.information_discreteness(d["ret_d"])

    # curve and price level
    out["basis"] = curve.basis(d["px1_m"], d["px2_m"])
    out["rel_basis"] = curve.relative_basis(d["px1_m"], d["px2_m"], d["px3_m"])
    out["value"] = curve.value(d["px1_m"])
    out["seasonality"] = curve.seasonality(d["px1_m"])
    out["weeks_52high"] = curve.weeks_52_high(d["px1_w"])

    # open interest and trader positions
    out["growth_oi"] = signals.growth_rate_open_interest(d["oi_m"], d["px1_m"])
    out["hedging_press"] = positions.hedging_pressure(d["hp_w"])
    out["spec_pressure"] = positions.speculative_pressure(d["sp_w"])
    out["net_trading"] = positions.net_trading(d["nl_w"], d["oi_w"])

    # trading frictions
    out["turnover"] = trading.turnover(d["vol_w"], d["oi_w"])
    out["abn_turn"] = trading.abnormal_turnover(d["vol_w"], d["oi_w"], d["ret_w"])
    out["volume"] = trading.dollar_trading_volume(d["dvol_m"])
    out["de_trend_turn"] = trading.de_trended_turnover(d["vol_m"], d["oi_m"])
    out["vol_trend"] = trading.volume_trend(d["vol_m"])
    out["vol_vola"] = trading.volume_volatility(d["vol_m"])
    out["coefvar_turn"] = trading.coefficient_of_variation_turnover(d["vol_m"], d["oi_m"])
    out["coefvar_vol"] = trading.coefficient_of_variation_dollar_volume(d["dvol_m"])
    out["illiq"] = trading.illiquidity(d["ret_d"], d["dvol_d"])
    out["zero_days"] = trading.zero_trading_days(d["vol_d"])
    out["mom_high_vol"] = trading.momentum_high_volume(d["ret_m"], d["vol_m"])
    return out


def membership(characteristics: dict, samples: dict) -> pd.DataFrame:
    """Which characteristics are continuously available in each sample."""
    rows = {}
    for name, frame in characteristics.items():
        count = frame.notna().sum(axis=1)
        row = {}
        for sample, (start, end) in samples.items():
            signal_months = pd.date_range(
                pd.Timestamp(start) - pd.offsets.MonthEnd(1),
                pd.Timestamp(end) - pd.offsets.MonthEnd(1),
                freq="ME",
            )
            # Cast explicitly: a month outside the characteristic's own index reindexes to
            # missing and counts as zero commodities available. The explicit cast avoids
            # relying on pandas' deprecated silent downcast after fillna.
            available = count.reindex(signal_months).fillna(0).astype(int)
            row[sample] = bool((available >= MIN_CROSS_SECTION).all())
        rows[name] = row
    return pd.DataFrame.from_dict(rows, orient="index")[list(samples)]


def main() -> int:
    started = time.time()
    d = _load()
    commodities = list(d["ret_m"].columns)
    live = d["ret_m"].notna()
    print(f"panel loaded: {len(commodities)} commodities")

    monthly = {}
    for name, frame in build(d).items():
        frame = _monthly(frame).reindex(columns=commodities)
        frame = frame.replace([np.inf, -np.inf], np.nan)
        # A characteristic is kept only where the commodity has a monthly return. The mask is
        # reindexed with an explicit fill value rather than reindexed and then filled, which
        # would introduce missing entries into a boolean frame and rely on a pandas downcast
        # that is deprecated and changes behavior between versions.
        mask = live.reindex(index=frame.index, columns=frame.columns, fill_value=False)
        frame = frame.where(mask)
        frame = frame.loc[:DATA_END].dropna(how="all")
        monthly[name] = frame

    members = membership(monthly, SAMPLES)

    open_interest = _monthly(d["oi_m"]).reindex(columns=commodities)
    open_interest = open_interest.where(
        live.reindex(index=open_interest.index, columns=commodities, fill_value=False))
    open_interest = open_interest.loc[:DATA_END].dropna(how="all")

    path = project_root() / "Data" / PANEL
    with pd.HDFStore(path, "a") as store:
        for key in [k for k in store.keys() if k.startswith("/characteristics/")]:
            store.remove(key)
        for name, frame in monthly.items():
            store.put(f"/characteristics/{name}", frame, format="table")
        store.put(
            "/meta/sample",
            pd.DataFrame(
                [
                    {
                        "sample": s,
                        "start": pd.Timestamp(a),
                        "end": pd.Timestamp(b),
                        "months": len(pd.date_range(a, b, freq="ME")),
                        "characteristics": int(members[s].sum()),
                    }
                    for s, (a, b) in SAMPLES.items()
                ]
            ),
            format="table",
        )
        store.put("/meta/membership", members.astype(int), format="table")
        store.put("/liquidity/open_interest_monthly", open_interest, format="table")

    print(f"\n{len(monthly)} characteristics written\n")
    print(f"{'sample':10s} {'window':25s} {'characteristics':>15s}")
    for s, (a, b) in SAMPLES.items():
        print(f"{s:10s} {a} to {b}   {int(members[s].sum()):>10d}")
    print(f"\nelapsed {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
