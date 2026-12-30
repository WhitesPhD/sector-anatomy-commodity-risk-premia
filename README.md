# Replication package: The Sector Anatomy of Commodity Risk Premia

Bianchi and Jung, *Journal of Financial and Quantitative Analysis*.

The code builds the data used in the paper from the raw inputs and produces every table and
figure of the paper and its Internet Appendix.

## Data

The programs read the raw inputs from `Data/`, or from the directory named by the environment
variable `SECTOR_COMMODITY_DATA` (`lib/raw_inputs.py`).

| File | Content | Source |
|---|---|---|
| `Fut_{1st,2nd,3rd}_N_NoAdj.csv` | daily settlement prices of the first three nearby contracts | Bloomberg |
| `Commodity_HDFStore.h5` | futures returns and the other series read by the build stage | Bloomberg |
| `COT/f_year_*.xls` | Disaggregated Commitments of Traders reports | CFTC |
| `USRECD.csv` | daily US recession indicator | FRED |

The Bloomberg data are proprietary and cannot be redistributed. In their place, `Data/` holds
a pseudo dataset: files with the same names, formats, column names and date ranges, filled
with simulated numbers by `code_package/00_make_pseudo_data.py` (the docstring of the script
describes the simulation). Every program of the package runs on the pseudo dataset. The
tables and figures produced from it do not reproduce the numbers of the paper; in
particular, the number of characteristics in each sample differs. The CFTC reports and the
recession indicator are public and are included as downloaded.

To reproduce the paper, replace the three price files and `Commodity_HDFStore.h5` with the
Bloomberg data and run the build stage. `00_make_pseudo_data.py` stops when these files are
already present, unless called with `--force`.

## Portfolio returns

The monthly returns of the high-minus-low portfolios used in the paper, from March 1987 to
June 2024, are available at
<https://drive.google.com/drive/folders/1lU4ewjmqk8YCco30JNifJAyKfwgmV6WW>:

| File | Portfolios |
|---|---|
| `hml_unadjusted.csv` | sorted on the characteristic |
| `hml_sector_wide.csv` | sorted on the sector-wide component |
| `hml_sector_adjusted.csv` | sorted on the sector-adjusted component |

Each file has one row per month and one column per characteristic of the main sample, named
as in `code_package/config/characteristics.yaml`. Returns are decimal fractions. These are
the series that `03_build_portfolios.py` writes to `/hml/` in `Data/commodity_panel.h5` when
the build stage runs on the Bloomberg data.

## Requirements

Python 3.12.7 and the packages pinned in `requirements.txt`:

```
pip install -r code_package/requirements.txt
```

## Running

```
python code_package/00_make_pseudo_data.py --force   # optional: simulate the pseudo dataset again
python code_package/run_all.py --build   # build stage, then analysis stage
python code_package/run_all.py           # analysis stage only
```

The build stage writes the intermediate data to `Data/`. The analysis stage reads them and
the recession indicator, and writes tables to `Latex/TablesNew/` and figures, as PDF, to
`Latex/FiguresNew/`. Every script also runs on its own, from any working directory, in the
order of `run_all.py`.
A full run takes about 35 minutes on an eight-core desktop: about 8 for the build stage
and 26 for the analysis stage, of which `24_pseudo_sectors.py` takes 18.

Scripts that draw random numbers fix their seeds. When LAPACK's default SVD fails to converge,
`lib/momentum_panel.py` computes the same pseudo-inverse with the `gesvd` driver.

## Build stage

| Script | Output |
|---|---|
| `01_build_panel.py` | prices and returns, in `Data/commodity_panel.h5` |
| `02_build_characteristics.py` | characteristics and sample membership, in the same file |
| `03_build_portfolios.py` | tercile, high-minus-low and linear-weight portfolio returns, in the same file |
| `05_build_cftc_positions.py` | monthly positions by trader category, in `Data/cftc_monthly_positions.csv` |

A characteristic enters a sample when at least ten commodities carry it in every signal
month of the sample window: March 1987 to June 2024 (main sample), January 1996 to June 2024
and August 1969 to June 2024. `02_build_characteristics.py` records the windows in
`/meta/sample` and the characteristics of each sample in `/meta/membership`.

## Analysis stage

The script that writes each table and figure:

| Script | Exhibits |
|---|---|
| `06_table_cftc_segmentation.py` | Table 7 |
| `07_effective_dimension.py` | Table IA.19; Figure IA.19 |
| `08_benchmark_alphas.py` | Table 6; Tables IA.20, IA.21, IA.22 |
| `09_latent_factors.py` | Table 4; Tables IA.5, IA.6, IA.12, IA.15 |
| `10_descriptive_tables.py` | Tables 2, 5; Tables IA.10, IA.11 |
| `11_figures_spanning.py` | Figure 1; Figures IA.3, IA.8 |
| `12_figures_rppca.py` | Figures IA.4, IA.6, IA.7, IA.9, IA.10, IA.11 |
| `13_figures_cftc.py` | Figure IA.18 |
| `14_reverse_spanning.py` | Tables IA.3, IA.4 |
| `15_alternative_samples.py` | Tables IA.13, IA.14 |
| `16_descriptive_figures.py` | Figures IA.1, IA.2, IA.5 |
| `17_figure_delta_sr.py` | Figure IA.16 |
| `18_commodity_tables.py` | Tables IA.1, IA.2 |
| `19_section2_tables.py` | Tables IA.7, IA.8 |
| `20_figures_cycle_premia.py` | Figure IA.17 |
| `21_figures_spca.py` | Figures IA.12, IA.13, IA.14, IA.15 |
| `22_table_characteristics.py` | Table 1 |
| `23_linear_decomposition.py` | Table 3; Table IA.9 |
| `24_pseudo_sectors.py` | Table IA.18 |
| `25_lead_lag.py` | Table IA.16 |
| `26_slow_moving_capital.py` | Table 9; Table IA.17 |
| `27_model_assumptions.py` | Table 8 |
| `28_momentum_frictions.py` | Table IA.25 |
| `29_premia_hedging_pressure.py` | Table IA.24 |
| `30_calendar_spreads.py` | Table IA.26 |
| `31_model_checks.py` | Table IA.23 |

Some statistics reported in the text are printed to the console rather than written to a
file; `04_spanning.py` writes no file.

## Library and configuration

```
lib/
  raw_inputs.py       reads the raw inputs
  curve.py            basis, relative basis, value, seasonality, 52-week high, and the
                      maturity gaps of the delivery cycles
  moments.py          realized volatility, skewness, kurtosis, co-skewness, co-kurtosis,
                      semi-deviation, Cornish-Fisher VaR
  regressions.py      CAPM alpha, market beta, USD beta, Dimson beta, downside beta,
                      idiosyncratic volatility and skewness, market correlation, betting
                      against correlation, price delay
  betas.py            inflation beta, VIX beta, betting against beta
  signals.py          momentum, reversals, basis momentum, residual momentum, coefficient of
                      variation, open-interest growth, information discreteness
  positions.py        hedging pressure, speculative pressure, net trading
  tails.py            tail risk, systematic tail risk
  trading.py          turnover, dollar volume, volume trend and volatility, illiquidity, zero
                      trading days, momentum high volume
  cftc.py             positions by trader category from the CFTC reports, weekly to monthly
  decomposition.py    the sector map, and the sector-wide and sector-adjusted components of a
                      signal
  portfolios.py       tercile sorts, high-minus-low returns, linear weights, characteristic
                      signs
  inference.py        Newey-West lag, GRS test, Benjamini-Hochberg, Driscoll-Kraay standard
                      errors
  benchmarks.py       benchmark factors and the commodity market factor
  rppca.py            RP-PCA estimator, SDF and signal-strength statistics, test-asset loader
  common_pricing.py   pricing one set of test assets with RP-PCA factors from another
  spca.py             supervised PCA
  business_cycle.py   recession months from the recession indicator
  lead_lag.py         lead-lag regressions between the sector-adjusted and sector-wide
                      components of momentum
  momentum_panel.py   commodity-month panels for the momentum regressions
  labels.py           names of the characteristics in tables and figures
  tables.py           writes every LaTeX table
config/
  const.yaml                  commodities (names, tickers, sectors) and the commodities with
                              trader positions
  characteristic_signs.yaml   orientation of each characteristic
  characteristics.yaml        category, description, short name and source of each
                              characteristic
  contract_units.yaml         units of the underlying per contract, for dollar volume
```

## Tests

```
python tests/test_moments.py
python tests/test_betas_signals.py
python tests/test_curve.py
python tests/test_tails.py
python tests/test_trading.py
python tests/test_membership.py
python tests/test_decomposition.py
python tests/test_portfolios.py
python tests/test_cftc.py
python tests/test_tables.py
python tests/test_rppca.py
python tests/test_regressions.py
python tests/test_spca.py
python tests/test_linear_weights.py
python tests/test_multiple_testing.py
python tests/test_driscoll_kraay.py
```

Each test checks library functions against their definitions on simulated inputs, without
reading the data, and exits with status 1 if a check fails.
