"""Produce every table and figure of the package.

Runs the analysis-stage scripts in order, each in its own process, and stops at the first
failure. With ``--build``, the build-stage scripts run first and write the intermediate data
in ``../Data/`` from the raw inputs.

Run from anywhere::

    python code_package/run_all.py
    python code_package/run_all.py --build
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

BUILD = (
    "01_build_panel.py",
    "02_build_characteristics.py",
    "03_build_portfolios.py",
    "05_build_cftc_positions.py",
)

ANALYSIS = (
    "04_spanning.py",
    "06_table_cftc_segmentation.py",
    "07_effective_dimension.py",
    "08_benchmark_alphas.py",
    "09_latent_factors.py",
    "10_descriptive_tables.py",
    "11_figures_spanning.py",
    "12_figures_rppca.py",
    "13_figures_cftc.py",
    "14_reverse_spanning.py",
    "15_alternative_samples.py",
    "16_descriptive_figures.py",
    "17_figure_delta_sr.py",
    "18_commodity_tables.py",
    "19_section2_tables.py",
    "20_figures_cycle_premia.py",
    "21_figures_spca.py",
    "22_table_characteristics.py",
    "23_linear_decomposition.py",
    "24_pseudo_sectors.py",
    "25_lead_lag.py",
    "26_slow_moving_capital.py",
    "27_model_assumptions.py",
    "28_momentum_frictions.py",
    "29_premia_hedging_pressure.py",
    "30_calendar_spreads.py",
    "31_model_checks.py",
)


def run(script: str) -> float:
    """Run one script with the current interpreter; return its run time in seconds."""
    started = time.time()
    subprocess.run([sys.executable, str(HERE / script)], check=True)
    return time.time() - started


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true",
                        help="rebuild the intermediate data from the raw inputs first")
    args = parser.parse_args()

    scripts = (BUILD if args.build else ()) + ANALYSIS
    timings = []
    for script in scripts:
        print(f"\n{'=' * 88}\n{script}\n{'=' * 88}", flush=True)
        timings.append((script, run(script)))

    print(f"\n{'=' * 88}")
    for script, seconds in timings:
        print(f"  {script:34s} {seconds:7.1f} s")
    print(f"  {'total':34s} {sum(s for _, s in timings):7.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
