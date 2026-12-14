"""
SECTION 9: COMPREHENSIVE PIPELINE SUMMARY
=========================================
Dynamically aggregates and reports verified metrics from all pipeline stages
(Sections 1-8) by reading the generated CSV and PKL artifacts.
"""

import os
import pickle
from datetime import datetime
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(HERE, "..", "precon-house-1-42"))
RESULTS_DIR = os.path.normpath(os.path.join(HERE, "..", "results"))


def _load_pkl(filename):
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def _load_csv(filename):
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def main():
    print("=" * 78)
    print("PRECON POST-OUTAGE REBOUND FORECASTING - PIPELINE SUMMARY")
    print("=" * 78)
    print(f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Data Dir  : {DATA_DIR}")

    # 1. Core Rebound Dataset
    rebound = _load_csv("rebound_with_metadata.csv")
    if rebound is None:
        rebound = _load_csv("rebound_main.csv")

    if rebound is not None:
        target_col = (
            "rebound_kWh_primary"
            if "rebound_kWh_primary" in rebound.columns
            else "rebound_excess_kWh"
        )
        print("\n[1] CORE REBOUND DATASET (Sections 1-2)")
        print(f"  Houses analyzed         : {rebound['house'].nunique()}")
        print(f"  Total outage events     : {len(rebound):,}")
        print(f"  Mean rebound excess     : {rebound[target_col].mean():.3f} kWh")
        print(f"  Median rebound excess   : {rebound[target_col].median():.3f} kWh")
        print(f"  Max rebound excess      : {rebound[target_col].max():.3f} kWh")
        if "outage_duration_hours" in rebound.columns:
            print(f"  Mean outage duration    : {rebound['outage_duration_hours'].mean():.2f} hours")
        if "baseline_type" in rebound.columns:
            counts = rebound["baseline_type"].value_counts().to_dict()
            print(f"  Baseline breakdown      : {counts}")

    # 2. Baseline Modeling (Section 4)
    s4 = _load_pkl("phase3_model_metadata_fixed.pkl")
    if s4:
        tm = s4.get("test_metrics", {})
        bm = s4.get("baseline_metrics", {})
        print("\n[2] BASELINE XGBOOST MODEL - NO METADATA (Section 4)")
        print(f"  Features / Train / Test : {s4.get('n_features')} / {s4.get('n_train')} / {s4.get('n_test')}")
        print(f"  Test R2                 : {tm.get('r2', np.nan):.4f} (naive baseline: {bm.get('r2', np.nan):.4f})")
        print(f"  Test MAE / RMSE         : {tm.get('mae', np.nan):.4f} / {tm.get('rmse', np.nan):.4f} kWh")

    # 3. Metadata Correlations (Section 5)
    corr = _load_csv("metadata_correlations.csv")
    if corr is not None and not corr.empty:
        print("\n[3] TOP METADATA CORRELATIONS (Section 5)")
        for _, row in corr.head(5).iterrows():
            print(
                f"  {row['rebound_metric']:24s} vs {row['metadata_feature']:20s}: "
                f"r = {row['pearson_r']:+.3f} ({row['category']})"
            )

    # 4. Enhanced Modeling & SHAP (Section 6)
    s6 = _load_pkl("section6_xgboost_enhanced_final.pkl")
    s6_shap = _load_csv("section6_shap_importance.csv")
    if s6:
        print("\n[4] ENHANCED XGBOOST + METADATA & SHAP (Section 6)")
        print(f"  5-Fold CV R2            : {s6.get('cv_r2_mean', np.nan):.4f} +/- {s6.get('cv_r2_std', np.nan):.4f}")
        print(f"  Test R2                 : {s6.get('test_r2', np.nan):.4f}")
        print(f"  Test MAE / RMSE         : {s6.get('test_mae', np.nan):.4f} / {s6.get('test_rmse', np.nan):.4f} kWh")
        print(f"  Test MdAPE              : {s6.get('test_mdape', np.nan):.2f}%")
    if s6_shap is not None and not s6_shap.empty:
        print("  Top 5 SHAP drivers      :")
        for _, row in s6_shap.head(5).iterrows():
            tag = "metadata" if bool(row.get("is_metadata", False)) else "dynamics"
            print(f"    - {row['feature']:26s}: mean|SHAP| = {row['mean_abs_shap']:.4f} ({tag})")

    # 5. Cross-House, Temporal & Seasonal Validation (Section 7)
    s7_loho = _load_pkl("section7_validation_summary.pkl")
    s7_temp = _load_pkl("section7_temporal_results.pkl")
    s7_seas = _load_csv("section7_season_results.csv")
    if s7_loho or s7_temp:
        print("\n[5] VALIDATION & ROBUSTNESS (Section 7)")
    if s7_loho:
        print(
            f"  LOHO-CV ({s7_loho.get('n_houses')} houses)     : "
            f"Median R2 = {s7_loho.get('median_r2', np.nan):.3f}, "
            f"Mean MAE = {s7_loho.get('mean_mae', np.nan):.3f} kWh, "
            f"Max R2 = {s7_loho.get('max_r2', np.nan):.3f}"
        )
    if s7_temp:
        print(
            f"  Temporal split          : "
            f"Test R2 = {s7_temp.get('test_r2', np.nan):.3f}, "
            f"MAE = {s7_temp.get('test_mae', np.nan):.3f} kWh "
            f"(delta vs random = {s7_temp.get('temporal_degradation', np.nan):+.4f})"
        )
    if s7_seas is not None and not s7_seas.empty:
        seas_str = ", ".join(
            f"{r['season']}={r['r2']:.3f}" for _, r in s7_seas.iterrows()
        )
        print(f"  Seasonal R2             : {seas_str}")

    # 6. DSM Policy Simulation (Section 8)
    s8 = _load_pkl("section8_dsm_results.pkl")
    if s8:
        red = s8.get("reductions", {})
        print("\n[6] DEMAND-SIDE MANAGEMENT POLICY SIMULATIONS (Section 8)")
        print(f"  Baseline feeder peak    : {s8.get('baseline_peak', np.nan):.2f} kW (20-house LV feeder)")
        print(f"  Staggered restoration   : {s8.get('staggered_peak', np.nan):.2f} kW (-{red.get('staggered_%', np.nan):.2f}%)")
        print(f"  Smart AC sequencing     : {s8.get('sequenced_peak', np.nan):.2f} kW (-{red.get('sequenced_%', np.nan):.2f}%)")
        print(f"  Combined DSM strategy   : {s8.get('combined_peak', np.nan):.2f} kW (-{red.get('combined_%', np.nan):.2f}%)")

    print("\n" + "=" * 78)
    print("SUMMARY COMPLETE")
    print("=" * 78)


if __name__ == "__main__":
    main()
