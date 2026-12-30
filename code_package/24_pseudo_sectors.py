"""Pseudo-sector placebo: the decomposition under random partitions of the commodities.

Each of ``DRAWS`` placebo draws assigns the commodities at random to pseudo-sectors with the
sizes of the actual sectors, following the industry placebo of Moskowitz and Grinblatt (1999),
and rebuilds the sector-wide and sector-adjusted portfolios of every main-sample characteristic
exactly as ``03_build_portfolios.py`` does: the tercile portfolios from the characteristic
decomposed on its own scale and then rank standardized (``lib.decomposition``,
``lib.portfolios.high_minus_low``), and the linear-weight portfolios
(``lib.portfolios.linear_weights``). The unadjusted portfolios do not depend on the partition.

Statistics, each computed under the actual sectors and under every draw:

* ``T1``, the median across characteristics of ``R2_SW - R2_SA``, the univariate R-squared of
  the unadjusted tercile return on each component;
* ``T2``, the share of characteristics with ``R2_SW > R2_SA``;
* ``T3``, the GRS statistic of the sector-adjusted high-minus-low panel against each benchmark
  with the market factor (``lib.benchmarks.WITH_MARKET``), with the test assets and balancing
  of ``08_benchmark_alphas.py``;
* ``T4``, the median sector-wide variance share ``theta_SW`` under linear weights
  (``23_linear_decomposition.py``);
* ``M1``, the median annualized volatility of the sector-wide (and sector-adjusted) tercile
  returns, with the population standard deviation as in ``16_descriptive_figures.py``;
* ``M2``, the median between-sector share of the ranked signal's cross-sectional variance,
  averaged over months.

For each, ``p = share of draws with T_draw >= T_actual``. The run also prints, for each actual
sector, the median across characteristics of the time-series standard deviation of the
sector's average ranked signal, against the sector's size.

Writes ``Table_pseudo_sectors`` to ``Latex/TablesNew/``. The draws use a generator seeded with
``SEED`` and are spread over worker processes, each with single-threaded linear algebra, so
the results do not depend on the number of workers.

Run from anywhere::

    python code_package/24_pseudo_sectors.py
"""

from __future__ import annotations

import os

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Dict, List  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import decomposition as dec, portfolios as pf, tables as tb  # noqa: E402
from lib.benchmarks import WITH_MARKET, benchmark_factors  # noqa: E402
from lib.inference import grs_full_rank  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402

PANEL = "commodity_panel.h5"
DRAWS = 1000
SEED = 20260924
WORKERS = max(1, (os.cpu_count() or 2) - 1)
MONTHS = 12
LEVEL = 0.05

_DATA: dict = {}


def load() -> dict:
    """Returns, main-sample signals (from the month before the sample), signs and sectors."""
    with pd.HDFStore(project_root() / "Data" / PANEL, "r") as store:
        sample = store.select("/meta/sample").set_index("sample").loc["main"]
        members = store.select("/meta/membership").astype(bool)
        returns = store.select("/returns/monthly")
        start, end = pd.Timestamp(sample["start"]), pd.Timestamp(sample["end"])
        names = sorted(n for n in members.index[members["main"]])
        first = start - pd.offsets.MonthEnd(1)
        signals = {n: store.select(f"/characteristics/{n}").loc[first:end] for n in names}
    signs = pf.load_signs()
    return {"returns": returns, "signals": signals, "names": names, "signs": signs,
            "window": slice(start, end), "sectors": dec.load_sectors()}


def _init(data: dict) -> None:
    _DATA.update(data)


def build(sectors: Dict[str, str], data: dict) -> dict:
    """Sector-wide and sector-adjusted returns of every characteristic under ``sectors``."""
    window, returns = data["window"], data["returns"]
    out = {k: {} for k in ("sw", "sa", "lin_u", "lin_sw", "lin_sa", "between")}
    for name in data["names"]:
        raw, sign = data["signals"][name], data["signs"][name]
        _, wide, adjusted = dec.decompose(raw, sectors)
        out["sw"][name] = pf.high_minus_low(returns, wide, sign=sign)[0].loc[window]
        out["sa"][name] = pf.high_minus_low(returns, adjusted, sign=sign)[0].loc[window]
        weights = pf.linear_weights(raw, sectors, sign=sign)
        for key, construction in (("lin_u", "unadjusted"), ("lin_sw", "sector_wide"),
                                  ("lin_sa", "sector_adjusted")):
            out[key][name] = pf.linear_returns(returns, weights[construction]).loc[window]
        # The weights share one scaling constant each month, so the ratio of their
        # cross-sectional variances is the between-sector share of the ranked signal.
        held = weights["unadjusted"].loc[window.start - pd.offsets.MonthEnd(1):
                                         window.stop - pd.offsets.MonthEnd(1)]
        ratio = (weights["sector_wide"].loc[held.index].var(axis=1, ddof=0)
                 / held.var(axis=1, ddof=0))
        out["between"][name] = float(ratio.mean())
    return {k: (pd.DataFrame(v) if k != "between" else pd.Series(v)) for k, v in out.items()}


def statistics(parts: dict, unadjusted: pd.DataFrame, factors_all: pd.DataFrame,
               names: List[str]) -> Dict[str, float]:
    """T1 to T4, M1 and M2 for one partition."""
    r2_sw = pd.Series({n: unadjusted[n].corr(parts["sw"][n]) ** 2 for n in names})
    r2_sa = pd.Series({n: unadjusted[n].corr(parts["sa"][n]) ** 2 for n in names})
    out = {"T1": float((r2_sw - r2_sa).median()), "T2": float((r2_sw > r2_sa).mean())}
    for benchmark, factor_names in WITH_MARKET.items():
        test_names = [n for n in names if n not in factor_names]
        frame = pd.concat([unadjusted[test_names].add_prefix("u:"),
                           parts["sw"][test_names].add_prefix("sw:"),
                           parts["sa"][test_names].add_prefix("sa:"),
                           factors_all[factor_names].add_prefix("F:")], axis=1).dropna()
        factors = frame[[f"F:{f}" for f in factor_names]]
        test = frame[[f"sa:{n}" for n in test_names]]
        out[f"T3_{benchmark}"] = float(grs_full_rank(test, factors)[0])
    theta = {}
    for n in names:
        frame = pd.DataFrame({"u": parts["lin_u"][n], "sw": parts["lin_sw"][n],
                              "sa": parts["lin_sa"][n]}).dropna()
        cov = np.cov(frame["sw"], frame["sa"], ddof=1)[0, 1]
        theta[n] = (frame["sw"].var(ddof=1) + cov) / frame["u"].var(ddof=1)
    out["T4"] = float(pd.Series(theta).median())
    out["M1_sw"] = float((parts["sw"][names].std(ddof=0) * np.sqrt(MONTHS) * 100).median())
    out["M1_sa"] = float((parts["sa"][names].std(ddof=0) * np.sqrt(MONTHS) * 100).median())
    out["M2"] = float(parts["between"][names].median())
    return out


def _draw(partition: Dict[str, str]) -> Dict[str, float]:
    parts = build(partition, _DATA)
    return statistics(parts, _DATA["unadjusted"], _DATA["factors"], _DATA["names"])


def partitions(sectors: Dict[str, str], draws: int, seed: int) -> List[Dict[str, str]]:
    """Random assignments of the commodities to groups with the actual sector sizes."""
    commodities = list(sectors)
    sizes = pd.Series(sectors).value_counts().sort_index()
    labels = np.repeat([f"G{i + 1}" for i in range(len(sizes))], sizes.to_numpy())
    rng = np.random.default_rng(seed)
    return [dict(zip(commodities, rng.permutation(labels))) for _ in range(draws)]


def sector_signal_dispersion(data: dict) -> pd.DataFrame:
    """By actual sector: size, and the median across characteristics of the time-series
    standard deviation of the sector's average ranked signal."""
    sectors = data["sectors"]
    sizes = pd.Series(sectors).value_counts()
    rows = {s: [] for s in sizes.index}
    for name in data["names"]:
        signed = data["signals"][name].loc[data["window"]] * data["signs"][name]
        _, wide, _ = dec.decompose(dec.rank_standardize(signed), sectors, restandardize=False)
        for s in sizes.index:
            members = [c for c in wide.columns if sectors[c] == s]
            rows[s].append(float(wide[members].mean(axis=1).std()))
    return pd.DataFrame({"commodities": sizes,
                         "sd_sector_signal": {s: np.median(v) for s, v in rows.items()}}
                        ).sort_values("commodities")


def write_table(actual: Dict[str, float], draws: pd.DataFrame, n_names: int) -> Path:
    rows = [
        ("T1", "Median $R^2_{SW} - R^2_{SA}$, terciles", 3),
        ("T2", "Share with $R^2_{SW} > R^2_{SA}$, terciles", 3),
        ("T4", "Median $\\theta^{SW}$, linear weights", 3),
        ("T3_4-factor", "GRS, sector-adjusted, 4-factor", 2),
        ("T3_6-factor", "GRS, sector-adjusted, 6-factor", 2),
        ("M1_sw", "Median volatility, sector-wide (\\% p.a.)", 2),
        ("M1_sa", "Median volatility, sector-adjusted (\\% p.a.)", 2),
        ("M2", "Median between-sector share of signal variance", 3),
    ]
    caption = (
        f"The table compares statistics computed under the five economic sectors with their "
        f"distribution over {len(draws):,} partitions of the 46 commodities into five "
        "pseudo-sectors of the same sizes, drawn at random. Under each partition, the "
        f"sector-wide and sector-adjusted portfolios of the {n_names} main-sample "
        "characteristics are rebuilt exactly as for the actual sectors, under the tercile "
        "construction and under linear weights; the unadjusted portfolios are unchanged. "
        "$R^2_{SW}$ and $R^2_{SA}$ are the univariate $R^2$ of the unadjusted tercile return "
        "on each component; $\\theta^{SW}$ is the sector-wide share of the variance of the "
        "unadjusted linear-weight return (Table~3 of the main text); GRS is the "
        "statistic of the joint test that the sector-adjusted intercepts against each "
        "benchmark with the commodity market factor (4- and 6-factor, Table~6 of the main text) are zero; volatilities are those of the "
        "tercile high-minus-low returns; the between-sector share is that of the "
        "cross-sectional variance of the ranked signal, averaged over months. The last "
        "column is the share of draws in which the statistic is at least as large as under "
        "the actual sectors. Sample: March 1987 to June 2024."
    )
    table = tb.Table("lcccc", caption=caption, label="tab:pseudo_sectors",
                     title="Pseudo-sector placebo.")
    table.group([("", 1), ("", 1), ("Pseudo-sectors", 2), ("", 1)])
    table.header(["", "Actual sectors", "Median", "95th percentile", "$p$"])
    table.rule()
    for key, label, dp in rows:
        values = draws[key]
        p = float((values >= actual[key]).mean())
        table.row(label, [actual[key], values.median(), values.quantile(0.95),
                          "$<$0.001" if p == 0 else f"{p:.3f}"], dp=dp)
    path = tb.tables_dir() / "Table_pseudo_sectors.tex"
    path.write_text(tb.resized(table.render(script=Path(__file__).name)))
    return path


def main() -> int:
    started = time.time()
    data = load()
    names = data["names"]
    window = data["window"]

    # The unadjusted returns and the benchmark factors do not depend on the partition.
    unadjusted = {}
    for name in names:
        full, _, _ = dec.decompose(data["signals"][name], data["sectors"])
        unadjusted[name] = pf.high_minus_low(data["returns"], full,
                                             sign=data["signs"][name])[0].loc[window]
    data["unadjusted"] = pd.DataFrame(unadjusted)
    data["factors"] = benchmark_factors(data["unadjusted"], data["returns"].loc[window])

    print(f"{len(names)} main-sample characteristics, {window.start:%Y-%m} to "
          f"{window.stop:%Y-%m}; {DRAWS} pseudo-sector draws on {WORKERS} workers, seed {SEED}")
    sizes = pd.Series(data["sectors"]).value_counts().sort_index()
    print("sector sizes: " + ", ".join(f"{s} {n}" for s, n in sizes.items()))

    actual = statistics(build(data["sectors"], data), data["unadjusted"],
                        data["factors"], names)
    print("\nactual sectors: " + ", ".join(f"{k} {v:.4f}" for k, v in actual.items()))

    draws_in = partitions(data["sectors"], DRAWS, SEED)
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init, initargs=(data,)) as pool:
        draws = pd.DataFrame(list(pool.map(_draw, draws_in, chunksize=4)))
    print(f"placebo done in {time.time() - started:.0f} s")

    print(f"\n{'statistic':14s} {'actual':>9s} {'median':>9s} {'95th':>9s} {'p':>7s}")
    for key in actual:
        q = draws[key].quantile([0.5, 0.95])
        p = float((draws[key] >= actual[key]).mean())
        print(f"{key:14s} {actual[key]:9.4f} {q.iloc[0]:9.4f} {q.iloc[1]:9.4f} {p:7.3f}")

    print("\nBY ACTUAL SECTOR: median across characteristics of the time-series sd of the "
          "sector's average ranked signal")
    print(sector_signal_dispersion(data).round(4).to_string())

    path = write_table(actual, draws, len(names))
    print(f"\nwrote {path.relative_to(project_root())}")
    print(f"total run time {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
