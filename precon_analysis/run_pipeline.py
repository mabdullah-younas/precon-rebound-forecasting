"""
run_pipeline.py
---------------
Entry-point to execute the full PRECON Post-Outage Rebound Forecasting pipeline.

Usage
-----
    # From repository root or precon_analysis/:
    python precon_analysis/run_pipeline.py                   # run all 9 sections
    python precon_analysis/run_pipeline.py --section 7       # run only section 7
    python precon_analysis/run_pipeline.py --from 5 --to 8   # run sections 5 through 8

Each section runs in a clean subprocess with working directory set to
`precon_analysis/`, saving tabular/model outputs to `../precon-house-1-42/`
and figures to `../results/plots/<section>/`.
"""

import argparse
import os
import subprocess
import sys
import time

ANALYSIS_DIR = os.path.dirname(os.path.abspath(__file__))

SECTION_MODULES = [
    (1, "section1_data_loading.py",         "Setup & Data Loading"),
    (2, "section2_rebound_analysis.py",     "Phase 1 - Core Rebound Analysis"),
    (3, "section3_appliance_insights.py",   "Phase 2 - Appliance Insights & NILM"),
    (4, "section4_advanced_modeling.py",    "Phase 3 - Baseline Modeling, Clustering & DiD"),
    (5, "section5_metadata_integration.py", "Metadata Integration & Statistical Analysis"),
    (6, "section6_enhanced_modeling.py",    "Enhanced Modeling with Metadata & SHAP"),
    (7, "section7_validation.py",           "Cross-House, Temporal & Sensitivity Validation"),
    (8, "section8_policy_analysis.py",      "DSM Policy Simulations"),
    (9, "summary.py",                       "Comprehensive Pipeline Summary"),
]


def run_section(num: int, script_name: str, label: str) -> None:
    script_path = os.path.join(ANALYSIS_DIR, script_name)
    print(f"\n{'=' * 72}")
    print(f"  SECTION {num}: {label} ({script_name})")
    print(f"{'=' * 72}")

    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("PYTHONIOENCODING", "utf-8")

    t0 = time.perf_counter()
    result = subprocess.run(
        [sys.executable, script_path],
        cwd=ANALYSIS_DIR,
        env=env,
    )
    elapsed = time.perf_counter() - t0

    if result.returncode != 0:
        print(f"  [ERROR] Section {num} ({script_name}) exited with code {result.returncode} after {elapsed:.1f}s.")
        sys.exit(result.returncode)
    print(f"  [OK] Section {num} completed in {elapsed:.1f}s.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the PRECON Post-Outage Rebound Forecasting pipeline."
    )
    parser.add_argument(
        "--section",
        type=int,
        default=None,
        help="Run only this single section number (1-9).",
    )
    parser.add_argument(
        "--from",
        dest="start_section",
        type=int,
        default=1,
        help="First section to run when executing a range (default: 1).",
    )
    parser.add_argument(
        "--to",
        dest="end_section",
        type=int,
        default=9,
        help="Last section to run when executing a range (default: 9).",
    )
    args = parser.parse_args()

    if args.section is not None:
        selected = [entry for entry in SECTION_MODULES if entry[0] == args.section]
        if not selected:
            print(f"Unknown section {args.section}. Choose 1-9.")
            sys.exit(1)
    else:
        selected = [
            entry for entry in SECTION_MODULES
            if args.start_section <= entry[0] <= args.end_section
        ]
        if not selected:
            print(f"No sections matched range {args.start_section}-{args.end_section}.")
            sys.exit(1)

    total_start = time.perf_counter()
    for entry in selected:
        run_section(*entry)

    total_elapsed = time.perf_counter() - total_start
    print(f"\nPipeline complete ({len(selected)} section(s) in {total_elapsed:.1f}s).")


if __name__ == "__main__":
    main()
