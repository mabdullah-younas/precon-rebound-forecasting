"""
SECTION 3: PHASE 2 – APPLIANCE INSIGHTS
Data inventory, wavelet features, NILM disaggregation, Phase-2 plots.
"""

# ── Plot output directory ─────────────────────────────────────────
import os as _os
PLOTS_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                          "..", "results", "plots", "section3_appliance_insights")
_os.makedirs(PLOTS_DIR, exist_ok=True)

from utils import (create_counterfactual_baseline, adaptive_rebound_window,
                    extract_shape_features, calculate_rebound_metrics,
                    extract_wavelet_features, normalize_appliance_name,
                    compute_threshold)
# ==================================================================
# Step 1 – Data inventory (appliance columns)
# ==================================================================

import pandas as pd
import glob
import os

# ==============================
# PHASE 2 - STEP 1: DATA INVENTORY
# ==============================
# Check what appliance columns exist in PRECON dataset

HOUSE_DIR = '../precon-house-1-42/'
house_files = glob.glob(os.path.join(HOUSE_DIR, 'House*.csv'))

print("="*70)
print("PHASE 2: APPLIANCE-LEVEL ANALYSIS - DATA INVENTORY")
print("="*70)
print(f"\nAnalyzing {len(house_files)} houses...\n")

# Storage for inventory
appliance_inventory = []
column_frequency = {}

for idx, file in enumerate(house_files, 1):
    house_id = os.path.basename(file).replace('.csv', '')

    try:
        # Load just the header
        df = pd.read_csv(file, nrows=5)

        # Find all columns
        all_cols = df.columns.tolist()

        # Identify appliance columns (end with _kW but not Usage_kW)
        appliance_cols = [col for col in all_cols if col.endswith('_kW') and col != 'Usage_kW']

        # Track frequency
        for col in appliance_cols:
            column_frequency[col] = column_frequency.get(col, 0) + 1

        # Store inventory
        appliance_inventory.append({
            'house': house_id,
            'num_appliances': len(appliance_cols),
            'appliance_columns': ', '.join(appliance_cols) if appliance_cols else 'None',
            'has_sub_metering': len(appliance_cols) > 0,
            'total_columns': len(all_cols)
        })

        if idx <= 5:  # Print details for first 5 houses
            print(f"[{idx}] {house_id}:")
            print(f"    Total columns: {len(all_cols)}")
            print(f"    All columns: {all_cols}")
            print(f"    Appliance columns: {appliance_cols if appliance_cols else 'None'}")
            print()

    except Exception as e:
        print(f"[{idx}] {house_id}: Error - {str(e)[:50]}")
        appliance_inventory.append({
            'house': house_id,
            'num_appliances': 0,
            'appliance_columns': 'Error',
            'has_sub_metering': False,
            'total_columns': 0
        })

# ==============================
# SUMMARY STATISTICS
# ==============================
inventory_df = pd.DataFrame(appliance_inventory)

print("="*70)
print("INVENTORY SUMMARY")
print("="*70)

print(f"\nOverall Statistics:")
print(f"  Houses with sub-metering: {inventory_df['has_sub_metering'].sum()} / {len(inventory_df)} ({inventory_df['has_sub_metering'].mean()*100:.1f}%)")
print(f"  Average appliances per house: {inventory_df['num_appliances'].mean():.1f}")
print(f"  Max appliances in a house: {inventory_df['num_appliances'].max()}")
print(f"  Min appliances in a house: {inventory_df['num_appliances'].min()}")

print(f"\nAppliance Column Frequency (across all houses):")
if column_frequency:
    sorted_cols = sorted(column_frequency.items(), key=lambda x: x[1], reverse=True)
    for col, count in sorted_cols:
        print(f"  {col:20s}: {count:3d} houses ({count/len(house_files)*100:5.1f}%)")
else:
    print("  No appliance columns found!")

print(f"\nDistribution of Appliance Count per House:")
appliance_dist = inventory_df['num_appliances'].value_counts().sort_index()
for num_apps, count in appliance_dist.items():
    print(f"  {num_apps} appliances: {count} houses")

print(f"\nHouses with Most Sub-Metering (Top 10):")
top_houses = inventory_df.nlargest(10, 'num_appliances')[['house', 'num_appliances', 'appliance_columns']]
for idx, row in top_houses.iterrows():
    print(f"  {row['house']:10s}: {row['num_appliances']} appliances - {row['appliance_columns'][:60]}")

print(f"\nHouses with No Sub-Metering:")
no_submetering = inventory_df[inventory_df['num_appliances'] == 0]['house'].tolist()
if no_submetering:
    print(f"  Count: {len(no_submetering)}")
    print(f"  Houses: {', '.join(no_submetering[:10])}")
    if len(no_submetering) > 10:
        print(f"  ... and {len(no_submetering) - 10} more")
else:
    print("  All houses have sub-metering!")

# ==============================
# SAVE INVENTORY
# ==============================
output_path = os.path.join(HOUSE_DIR, 'appliance_inventory.csv')
inventory_df.to_csv(output_path, index=False)
print(f"\n✓ Inventory saved to: {output_path}")

# ==============================
# RECOMMENDATIONS
# ==============================
print("\n" + "="*70)
print("PHASE 2 STRATEGY RECOMMENDATIONS")
print("="*70)

has_submetering_pct = inventory_df['has_sub_metering'].mean() * 100
avg_appliances = inventory_df['num_appliances'].mean()

if has_submetering_pct > 70 and avg_appliances > 3:
    print("\n✓ EXCELLENT: High sub-metering coverage!")
    print("  → Strategy: Focus on Step 2 (appliance-specific rebound)")
    print("  → NILM (Step 3) is OPTIONAL - only for houses without sub-metering")
    print("  → Priority: Steps 2, 4 (wavelets), 5 (visualizations)")

elif has_submetering_pct > 30 and avg_appliances > 1:
    print("\n✓ GOOD: Moderate sub-metering coverage")
    print("  → Strategy: Hybrid approach")
    print("  → Start with Step 2 on sub-metered houses")
    print("  → Consider Step 3 (NILM) for houses without sub-metering")
    print("  → Priority: Steps 2, 3 (selective NILM), 4, 5")

else:
    print("\n⚠ LIMITED: Low sub-metering coverage")
    print("  → Strategy: NILM-first approach")
    print("  → Step 3 (Full NILM) becomes CRITICAL")
    print("  → Use sub-metered houses for NILM validation")
    print("  → Priority: Steps 3, 2 (validation), 4, 5")

print("\nKey Appliances to Focus On (if available):")
priority_appliances = ['AC_kW', 'ACBR_kW', 'Ref_kW', 'Kitchen_kW', 'Pump_kW', 'Fan_kW']
for app in priority_appliances:
    if app in column_frequency:
        print(f"  ✓ {app:15s}: Found in {column_frequency[app]} houses")
    else:
        print(f"  ✗ {app:15s}: Not found")

print("\n" + "="*70)
print("Ready to proceed with Phase 2 implementation!")
print("="*70)

# ==================================================================
# Step 2 – Load section 1 output and add wavelet + appliance features
# ==================================================================

import pandas as pd
import numpy as np
import glob
import os
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)

HOUSE_DIR = '../precon-house-1-42/'
ENABLE_APPLIANCE_ANALYSIS = True
ENABLE_WAVELET_FEATURES = True
APPLIANCE_MIN_BASELINE = 0.01

print(f"\n{'='*60}")
print("PHASE 2: SECTION 1-BASED APPLIANCE ENRICHMENT")
print(f"{'='*60}")

rebound_df = pd.read_csv(
    os.path.join(HOUSE_DIR, 'rebound_main.csv'),
    parse_dates=['outage_start', 'outage_end']
)
print(f"Loaded {len(rebound_df)} records from section 1")

house_files = glob.glob(os.path.join(HOUSE_DIR, 'House*.csv'))


def _load_house_frame(file_path):
    df = pd.read_csv(file_path)
    datetime_col = None
    for candidate in ['Date_Time', 'Date Time', 'date_time', 'time']:
        if candidate in df.columns:
            datetime_col = candidate
            break

    if datetime_col is None:
        return None

    df[datetime_col] = pd.to_datetime(df[datetime_col], errors='coerce')
    df = df.dropna(subset=[datetime_col])
    if df.empty:
        return None

    df = df.sort_values(datetime_col).drop_duplicates(datetime_col)
    df.set_index(datetime_col, inplace=True)
    return df


if 'wavelet_detail_energy' not in rebound_df.columns:
    print("Wavelet columns missing — computing from raw CSVs...")
    wavelet_rows = []

    for file in house_files:
        house_id = os.path.basename(file).replace('.csv', '')
        house_outages = rebound_df[rebound_df['house'] == house_id]
        if house_outages.empty:
            continue

        df_raw = _load_house_frame(file)
        if df_raw is None or 'Usage_kW' not in df_raw.columns:
            continue

        df_raw['Usage_kW'] = pd.to_numeric(df_raw['Usage_kW'], errors='coerce')

        for _, row in house_outages.iterrows():
            window_hours = row.get('actual_window_hours', row.get('window_hours_primary', np.nan))
            if pd.isna(window_hours):
                continue

            post_start = row['outage_end']
            post_end = min(post_start + pd.Timedelta(hours=float(window_hours)), df_raw.index.max())
            wavelet_features = extract_wavelet_features(df_raw.loc[post_start:post_end, 'Usage_kW'])
            wavelet_features['house'] = house_id
            wavelet_features['outage_idx'] = row['outage_idx']
            wavelet_rows.append(wavelet_features)

    if wavelet_rows:
        wavelet_df = pd.DataFrame(wavelet_rows)
        rebound_df = rebound_df.merge(wavelet_df, on=['house', 'outage_idx'], how='left')

    print(f"  Wavelet features added: {rebound_df['wavelet_detail_energy'].notna().sum()} valid")
else:
    print("Wavelet columns already present in rebound_main.csv")


print("\nAdding appliance-level rebound metrics...")
appliance_rows = []
quality_log = []
outage_summary = []

for file in house_files:
    house_id = os.path.basename(file).replace('.csv', '')
    house_outages = rebound_df[rebound_df['house'] == house_id]
    if house_outages.empty:
        continue

    df_raw = _load_house_frame(file)
    if df_raw is None or 'Usage_kW' not in df_raw.columns:
        continue

    df_raw['Usage_kW'] = pd.to_numeric(df_raw['Usage_kW'], errors='coerce')
    appliance_cols = [col for col in df_raw.columns if col.endswith('_kW') and col != 'Usage_kW']
    num_appliances = len(appliance_cols)

    quality_log.append({
        'house': house_id,
        'num_appliances': num_appliances,
        'appliance_names': ','.join(appliance_cols) if appliance_cols else 'None',
        'pct_missing_raw': df_raw['Usage_kW'].isna().mean(),
        'threshold_used_kW': compute_threshold(df_raw['Usage_kW'])[0],
        'threshold_source': compute_threshold(df_raw['Usage_kW'])[1],
        'num_short_gaps': np.nan,
        'num_outages': len(house_outages),
        'pct_imputed': np.nan,
        'pct_flagged_outage': np.nan
    })

    outage_summary.append({
        'house': house_id,
        'num_appliances': num_appliances,
        'num_outages': len(house_outages),
        'num_outages_analyzed': len(house_outages),
        'num_extreme_outages': int((house_outages['outage_duration_hours'] > 24).sum()) if 'outage_duration_hours' in house_outages.columns else np.nan,
        'total_outage_hours': house_outages['outage_duration_hours'].sum() if 'outage_duration_hours' in house_outages.columns else np.nan,
        'avg_outage_duration_hours': house_outages['outage_duration_hours'].mean() if 'outage_duration_hours' in house_outages.columns else np.nan
    })

    if not ENABLE_APPLIANCE_ANALYSIS or not appliance_cols:
        continue

    appliance_groups = {}
    for app_col in appliance_cols:
        appliance_groups.setdefault(normalize_appliance_name(app_col), []).append(app_col)

    for _, row in house_outages.iterrows():
        pre_start = row['outage_start'] - pd.Timedelta(hours=4)
        pre_end = row['outage_start']
        post_start = row['outage_end']
        post_end = min(post_start + pd.Timedelta(hours=float(row['actual_window_hours'])), df_raw.index.max())

        app_result = {
            'house': house_id,
            'outage_idx': row['outage_idx'],
            'num_appliances': num_appliances,
            'top_appliance': 'None',
            'top_appliance_contrib_pct': np.nan,
            'appliance_sum_validation': np.nan
        }

        total_excess = row.get('rebound_excess_kWh', np.nan)
        appliance_excess_sum = 0.0
        appliance_contributions = {}

        for app_key, cols in appliance_groups.items():
            pre_components = []
            post_components = []

            for app_col in cols:
                pre_series = pd.to_numeric(df_raw.loc[pre_start:pre_end, app_col], errors='coerce')
                post_series = pd.to_numeric(df_raw.loc[post_start:post_end, app_col], errors='coerce')
                pre_components.append(pre_series)
                post_components.append(post_series)

            # Use max across columns rather than sum — multiple sub-meter columns
            # for the same appliance (e.g. AC_DR, AC_LR, AC_BR) often share circuits
            # and summing would cause gross over-measurement (e.g. 25,000%).
            pre_app = pd.concat(pre_components, axis=1).max(axis=1).dropna()
            post_app = pd.concat(post_components, axis=1).max(axis=1).dropna()

            if len(pre_app) < 5 or len(post_app) < 5:
                continue

            app_baseline = pre_app.mean()
            if app_baseline < APPLIANCE_MIN_BASELINE:
                continue

            metrics = calculate_rebound_metrics(post_app, app_baseline, f'{app_key}_primary')
            app_result.update(metrics)

            app_excess = metrics.get(f'rebound_kWh_{app_key}_primary', 0)
            if pd.notna(app_excess):
                appliance_excess_sum += app_excess
                appliance_contributions[app_key] = app_excess

        if pd.notna(total_excess) and total_excess > 0:
            for app_key, app_excess in appliance_contributions.items():
                app_result[f'rebound_contrib_pct_{app_key}'] = app_excess / total_excess * 100

            app_result['appliance_sum_validation'] = appliance_excess_sum / total_excess * 100

            if appliance_contributions:
                top_appliance, top_excess = max(appliance_contributions.items(), key=lambda item: item[1])
                app_result['top_appliance'] = top_appliance
                app_result['top_appliance_contrib_pct'] = top_excess / total_excess * 100

        appliance_rows.append(app_result)


appliance_df = pd.DataFrame(appliance_rows)
if not appliance_df.empty:
    rebound_df = rebound_df.merge(appliance_df, on=['house', 'outage_idx'], how='left')

rebound_df['validation_category'] = 'no_appliances'
valid_mask = rebound_df['appliance_sum_validation'].notna()
rebound_df.loc[valid_mask & (rebound_df['appliance_sum_validation'] > 120), 'validation_category'] = 'over_measured'
rebound_df.loc[valid_mask & rebound_df['appliance_sum_validation'].between(80, 120), 'validation_category'] = 'good'
rebound_df.loc[valid_mask & (rebound_df['appliance_sum_validation'] < 80), 'validation_category'] = 'under_measured'

full_output = os.path.join(HOUSE_DIR, 'rebound_analysis_phase2.csv')
flagged_output = os.path.join(HOUSE_DIR, 'rebound_analysis_phase2_flagged.csv')
hq_output = os.path.join(HOUSE_DIR, 'rebound_analysis_phase2_highquality.csv')

rebound_df.to_csv(full_output, index=False)
rebound_df.to_csv(flagged_output, index=False)
rebound_df[rebound_df['validation_category'] == 'good'].to_csv(hq_output, index=False)

if quality_log:
    pd.DataFrame(quality_log).to_csv(os.path.join(HOUSE_DIR, 'data_quality_phase2.csv'), index=False)
if outage_summary:
    pd.DataFrame(outage_summary).to_csv(os.path.join(HOUSE_DIR, 'outage_summary_phase2.csv'), index=False)

print(f"✓ Phase 2 flagged CSV saved: {len(rebound_df)} records, {len(rebound_df.columns)} columns")
print(f"✓ High-quality subset: {(rebound_df['validation_category'] == 'good').sum()} records")
print(f"Validation categories:\n{rebound_df['validation_category'].value_counts().to_string()}")

print(f"\n{'='*60}")
print("PHASE 2 ANALYSIS COMPLETE")
print(f"{'='*60}\n")

# ==================================================================
# Wavelet feature diagnostic
# ==================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load Phase 2 results
HOUSE_DIR = '../precon-house-1-42/'
df = pd.read_csv(HOUSE_DIR + 'rebound_analysis_phase2.csv')

print("="*70)
print("PHASE 2 DIAGNOSTIC ANALYSIS - APPLIANCE VALIDATION")
print("="*70)

# ==============================
# 1. APPLIANCE SUM VALIDATION DETAILS
# ==============================
print("\n1. APPLIANCE SUM VALIDATION BREAKDOWN")
print("-"*70)

valid_checks = df[df['appliance_sum_validation'].notna()]
print(f"Total outages with appliances: {len(valid_checks)}")

# Distribution
print(f"\nValidation Statistics:")
print(f"  Mean: {valid_checks['appliance_sum_validation'].mean():.1f}%")
print(f"  Median: {valid_checks['appliance_sum_validation'].median():.1f}%")
print(f"  Std: {valid_checks['appliance_sum_validation'].std():.1f}%")
print(f"  Min: {valid_checks['appliance_sum_validation'].min():.1f}%")
print(f"  Max: {valid_checks['appliance_sum_validation'].max():.1f}%")

# Categories
print(f"\nValidation Categories:")
over_measured = (valid_checks['appliance_sum_validation'] > 120).sum()
good = ((valid_checks['appliance_sum_validation'] >= 80) & (valid_checks['appliance_sum_validation'] <= 120)).sum()
under_measured = (valid_checks['appliance_sum_validation'] < 80).sum()

print(f"  Over-measured (>120%): {over_measured} ({over_measured/len(valid_checks)*100:.1f}%)")
print(f"  Good match (80-120%): {good} ({good/len(valid_checks)*100:.1f}%)")
print(f"  Under-measured (<80%): {under_measured} ({under_measured/len(valid_checks)*100:.1f}%)")

# ==============================
# 2. BY HOUSE ANALYSIS
# ==============================
print("\n2. VALIDATION BY HOUSE")
print("-"*70)

house_validation = valid_checks.groupby('house')['appliance_sum_validation'].agg(['mean', 'median', 'count'])
house_validation = house_validation.sort_values('mean', ascending=False)

print("\nHouses with Best Coverage (closest to 100%):")
best_houses = house_validation.copy()
best_houses['distance_from_100'] = abs(best_houses['mean'] - 100)
best_houses = best_houses.sort_values('distance_from_100').head(10)
for house, row in best_houses.iterrows():
    print(f"  {house:10s}: {row['mean']:6.1f}% avg (n={int(row['count'])})")

print("\nHouses with Over-Measurement (>150%):")
over_houses = house_validation[house_validation['mean'] > 150].head(10)
for house, row in over_houses.iterrows():
    print(f"  {house:10s}: {row['mean']:6.1f}% avg (n={int(row['count'])}) - Likely overlap/double-counting")

print("\nHouses with Under-Measurement (<50%):")
under_houses = house_validation[house_validation['mean'] < 50].head(10)
for house, row in under_houses.iterrows():
    print(f"  {house:10s}: {row['mean']:6.1f}% avg (n={int(row['count'])}) - Incomplete sub-metering")

# ==============================
# 3. BY APPLIANCE COUNT
# ==============================
print("\n3. VALIDATION BY NUMBER OF APPLIANCES")
print("-"*70)

appliance_count_validation = valid_checks.groupby('num_appliances')['appliance_sum_validation'].agg(['mean', 'median', 'count'])
appliance_count_validation = appliance_count_validation.sort_index()

print("\nValidation by Appliance Count:")
for num_apps, row in appliance_count_validation.iterrows():
    print(f"  {num_apps} appliances: {row['mean']:6.1f}% avg, {row['median']:6.1f}% median (n={int(row['count'])})")

# ==============================
# 4. TOP APPLIANCE CONTRIBUTION ANALYSIS
# ==============================
print("\n4. TOP APPLIANCE CONTRIBUTIONS")
print("-"*70)

if 'top_appliance_contrib_pct' in df.columns:
    top_contrib = df[df['top_appliance_contrib_pct'].notna()]
    print(f"\nTop Appliance Contribution Statistics:")
    print(f"  Mean contribution: {top_contrib['top_appliance_contrib_pct'].mean():.1f}%")
    print(f"  Median contribution: {top_contrib['top_appliance_contrib_pct'].median():.1f}%")

    # By appliance type
    print(f"\nAverage Contribution by Appliance Type:")
    appliance_types = df['top_appliance'].value_counts().head(10)
    for app_type in appliance_types.index:
        if app_type != 'None':
            app_data = df[df['top_appliance'] == app_type]['top_appliance_contrib_pct']
            print(f"  {app_type:15s}: {app_data.mean():5.1f}% avg (n={len(app_data)})")

# ==============================
# 5. INDIVIDUAL APPLIANCE METRICS
# ==============================
print("\n5. INDIVIDUAL APPLIANCE REBOUND METRICS")
print("-"*70)

# Find all appliance rebound columns
appliance_rebound_cols = [col for col in df.columns if 'rebound_kWh_' in col and '_primary' in col and col != 'rebound_kWh_primary']

print(f"\nAverage Rebound by Appliance Type:")
for col in sorted(appliance_rebound_cols):
    app_name = col.replace('rebound_kWh_', '').replace('_primary', '')
    valid_data = df[col].dropna()
    if len(valid_data) > 0:
        print(f"  {app_name:15s}: {valid_data.mean():6.3f} kWh avg, {valid_data.median():6.3f} kWh median (n={len(valid_data)})")

# ==============================
# 6. WAVELET FEATURE ANALYSIS
# ==============================
print("\n6. WAVELET FEATURE SUMMARY")
print("-"*70)

if 'wavelet_detail_energy' in df.columns:
    wavelet_valid = df[df['wavelet_detail_energy'].notna()]
    print(f"\nWavelet Statistics:")
    print(f"  Valid analyses: {len(wavelet_valid)} / {len(df)} ({len(wavelet_valid)/len(df)*100:.1f}%)")
    print(f"  Avg detail energy: {wavelet_valid['wavelet_detail_energy'].mean():.2f}")
    print(f"  Avg smoothness: {wavelet_valid['wavelet_smoothness'].mean():.3f}")

    # By appliance dominance
    if 'top_appliance' in df.columns:
        print(f"\nWavelet Characteristics by Top Appliance:")
        for app in ['AC', 'Kitchen', 'UPS', 'Refrigerator']:
            app_data = df[df['top_appliance'] == app]
            if len(app_data) > 0:
                detail_energy = app_data['wavelet_detail_energy'].mean()
                smoothness = app_data['wavelet_smoothness'].mean()
                print(f"  {app:15s}: Energy={detail_energy:6.2f}, Smoothness={smoothness:.3f}")

# ==============================
# 7. RECOMMENDATIONS
# ==============================
print("\n" + "="*70)
print("RECOMMENDATIONS")
print("="*70)

good_coverage_pct = (good / len(valid_checks) * 100) if len(valid_checks) > 0 else 0

if good_coverage_pct > 50:
    print("\n✓ GOOD: Majority of houses have reasonable sub-metering")
    print("  → Analysis is valid for most outages")
    print("  → Focus on houses with good validation (80-120%)")
    print("  → Use top_appliance for dominant contributor analysis")

elif good_coverage_pct > 20:
    print("\n⚠ MODERATE: Sub-metering has inconsistencies")
    print("  → Use relative contributions, not absolute sums")
    print("  → Focus on top_appliance (most reliable)")
    print("  → Filter to houses with validation 80-120% for quantitative analysis")
    print("  → Use qualitative patterns (AC dominant in summer, etc.)")

else:
    print("\n⚠ LIMITED: Significant sub-metering issues")
    print("  → Treat appliance data as indicative, not definitive")
    print("  → Focus on top_appliance identification only")
    print("  → Consider NILM for better disaggregation")
    print("  → Use total rebound metrics as primary findings")

print("\nNext Steps for Analysis:")
print("  1. Filter dataset to validation 80-120% for quantitative appliance analysis")
print("  2. Use full dataset for top_appliance patterns (qualitative)")
print("  3. Focus on wavelet features (99.6% valid, appliance-independent)")
print("  4. Seasonal analysis: AC contribution in summer vs winter")
print("  5. Create visualizations showing dominant appliance patterns")

# ==============================
# 8. CREATE FILTERED DATASET
# ==============================
print("\n" + "="*70)
print("CREATING FILTERED DATASETS")
print("="*70)

# High-quality appliance data subset
high_quality = df[(df['appliance_sum_validation'] >= 80) & (df['appliance_sum_validation'] <= 120)].copy()
output_high_quality = HOUSE_DIR + 'rebound_analysis_phase2_highquality.csv'
high_quality.to_csv(output_high_quality, index=False)
print(f"\n✓ High-quality subset saved: {output_high_quality}")
print(f"  Records: {len(high_quality)} / {len(df)} ({len(high_quality)/len(df)*100:.1f}%)")

# Full dataset with quality flags
df['validation_category'] = 'no_appliances'
df.loc[df['appliance_sum_validation'].notna() & (df['appliance_sum_validation'] > 120), 'validation_category'] = 'over_measured'
df.loc[df['appliance_sum_validation'].notna() & (df['appliance_sum_validation'] >= 80) & (df['appliance_sum_validation'] <= 120), 'validation_category'] = 'good'
df.loc[df['appliance_sum_validation'].notna() & (df['appliance_sum_validation'] < 80), 'validation_category'] = 'under_measured'

output_flagged = HOUSE_DIR + 'rebound_analysis_phase2_flagged.csv'
df.to_csv(output_flagged, index=False)
print(f"✓ Flagged dataset saved: {output_flagged}")
print(f"  New column: validation_category")

print("\n" + "="*70)
print("DIAGNOSTIC COMPLETE")
print("="*70)

# ==================================================================
# Phase-2 visualisations
# ==================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
import os

# ==============================
# CONFIGURATION
# ==============================
HOUSE_DIR = '../precon-house-1-42/'
DATA_FILE = os.path.join(HOUSE_DIR, 'rebound_analysis_phase2_flagged.csv')
HIGH_QUALITY_FILE = os.path.join(HOUSE_DIR, 'rebound_analysis_phase2_highquality.csv')

# Plotting parameters
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 10)
plt.rcParams['font.size'] = 10

# ==============================
# LOAD DATA
# ==============================
print("Loading Phase 2 data...")
df = pd.read_csv(DATA_FILE, parse_dates=['outage_start', 'outage_end'])
df_hq = pd.read_csv(HIGH_QUALITY_FILE, parse_dates=['outage_start', 'outage_end'])

# Ensure a seasonal column exists (1=Winter,2=Spring,3=Summer,4=Fall)
if 'season' not in df.columns:
    # coerce outage_start to datetime if needed
    if not pd.api.types.is_datetime64_any_dtype(df['outage_start']):
        df['outage_start'] = pd.to_datetime(df['outage_start'], errors='coerce')
    if not pd.api.types.is_datetime64_any_dtype(df_hq['outage_start']):
        df_hq['outage_start'] = pd.to_datetime(df_hq['outage_start'], errors='coerce')
    df['season'] = (df['outage_start'].dt.month % 12 // 3) + 1
    df_hq['season'] = (df_hq['outage_start'].dt.month % 12 // 3) + 1
    print("Added 'season' column derived from 'outage_start'.")

print(f"Loaded {len(df)} total records")
print(f"Loaded {len(df_hq)} high-quality records\n")

# Compatibility aliases: ensure rebound_kWh_primary exists
primary_alternatives = [
    'rebound_kWh_primary', 'rebound_kWh', 'rebound_kwh', 'rebound_excess_kWh',
    'rebound_excess_kwh', 'auc_kwh', 'auc_trapezoid_kWh', 'rebound_kWh_estimate'
]
if 'rebound_kWh_primary' not in df.columns:
    for alt in primary_alternatives:
        if alt in df.columns:
            df['rebound_kWh_primary'] = df[alt]
            df_hq['rebound_kWh_primary'] = df_hq[alt] if alt in df_hq.columns else df[alt]
            print(f"Mapped '{alt}' -> 'rebound_kWh_primary'.")
            break
    else:
        df['rebound_kWh_primary'] = pd.NA
        df_hq['rebound_kWh_primary'] = pd.NA
        print("Warning: 'rebound_kWh_primary' not found; filled with NA.")

# Ensure hour_of_day exists for time-of-day plots
if 'hour_of_day' not in df.columns:
    try:
        df['hour_of_day'] = df['outage_start'].dt.hour
        df_hq['hour_of_day'] = df_hq['outage_start'].dt.hour
        print("Added 'hour_of_day' column derived from 'outage_start'.")
    except Exception:
        df['hour_of_day'] = pd.NA
        df_hq['hour_of_day'] = pd.NA
        print("Warning: could not derive 'hour_of_day'; filled with NA.")

# Ensure top_appliance exists (fallback to 'None')
if 'top_appliance' not in df.columns:
    df['top_appliance'] = 'None'
    df_hq['top_appliance'] = 'None'
    print("Added fallback 'top_appliance' = 'None'.")

# Ensure is_weekend exists for weekend vs weekday plots
if 'is_weekend' not in df.columns:
    try:
        df['is_weekend'] = df['outage_start'].dt.weekday >= 5
        df_hq['is_weekend'] = df_hq['outage_start'].dt.weekday >= 5
        print("Added 'is_weekend' column derived from 'outage_start'.")
    except Exception:
        df['is_weekend'] = False
        df_hq['is_weekend'] = False
        print("Warning: could not derive 'is_weekend'; filled with False.")

# Ensure month exists (used elsewhere for seasonal grouping)
if 'month' not in df.columns:
    try:
        df['month'] = df['outage_start'].dt.month
        df_hq['month'] = df_hq['outage_start'].dt.month
        print("Added 'month' column derived from 'outage_start'.")
    except Exception:
        df['month'] = pd.NA
        df_hq['month'] = pd.NA

# ==============================
# FIGURE 1: WAVELET ANALYSIS (MOST ROBUST)
# ==============================
print("\nCreating Figure 1: Wavelet Feature Analysis...")
fig = plt.figure(figsize=(20, 16))
gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)

# 1. Wavelet Detail Energy Distribution
ax1 = fig.add_subplot(gs[0, 0])
valid_detail = df['wavelet_detail_energy'].dropna()
if len(valid_detail) == 0:
    ax1.text(0.5, 0.5, 'No wavelet detail energy available', ha='center', va='center', transform=ax1.transAxes)
    ax1.set_title('Rebound Spikiness Distribution\n(No wavelet data)')
else:
    safe_q95 = valid_detail.quantile(0.95)
    if pd.isna(safe_q95):
        safe_q95 = valid_detail.max()
    ax1.hist(valid_detail[valid_detail < safe_q95], bins=40,
             alpha=0.7, edgecolor='black', color='purple')
    try:
        med = valid_detail.median()
        ax1.axvline(med, color='red', linestyle='--', linewidth=2,
                   label=f'Median: {med:.2f}')
        ax1.legend()
    except Exception:
        pass
    ax1.set_xlabel('Wavelet Detail Energy')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Rebound Spikiness Distribution\n(Higher = More Appliance Starts)')
    ax1.grid(True, alpha=0.3)

# 2. Wavelet Smoothness Distribution
ax2 = fig.add_subplot(gs[0, 1])
valid_smooth = df['wavelet_smoothness'].dropna()
if len(valid_smooth) == 0:
    ax2.text(0.5, 0.5, 'No wavelet smoothness available', ha='center', va='center', transform=ax2.transAxes)
    ax2.set_title('Rebound Smoothness Distribution\n(No wavelet data)')
else:
    ax2.hist(valid_smooth, bins=40, alpha=0.7, edgecolor='black', color='teal')
    try:
        ax2.axvline(valid_smooth.median(), color='red', linestyle='--', linewidth=2,
                   label=f'Median: {valid_smooth.median():.3f}')
        ax2.legend()
    except Exception:
        pass
    ax2.set_xlabel('Wavelet Smoothness')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Rebound Smoothness Distribution\n(Higher = Gradual Recovery)')
    ax2.grid(True, alpha=0.3)

# 3. Wavelet by Season
ax3 = fig.add_subplot(gs[0, 2])
season_names = {1: 'Winter', 2: 'Spring', 3: 'Summer', 4: 'Fall'}
season_data = df.groupby('season')['wavelet_detail_energy'].agg(['mean', 'std', 'count'])
if season_data.empty or season_data['mean'].isna().all():
    ax3.text(0.5, 0.5, 'No seasonal wavelet data', ha='center', va='center', transform=ax3.transAxes)
    ax3.set_title('Rebound Spikiness by Season\n(No wavelet data)')
else:
    season_labels = [season_names.get(int(s), str(s)) for s in season_data.index]
    bars = ax3.bar(range(len(season_data)), season_data['mean'],
                  yerr=season_data['std'], capsize=5, alpha=0.7,
                  color=['skyblue', 'lightgreen', 'gold', 'orange'], edgecolor='black')
    ax3.set_xticks(range(len(season_data)))
    ax3.set_xticklabels(season_labels)
    ax3.set_ylabel('Detail Energy (Spikiness)')
    ax3.set_title('Rebound Spikiness by Season\n(Summer Expected Higher)')
    ax3.grid(True, alpha=0.3, axis='y')

# 4. Wavelet Detail Energy vs Rebound Excess
ax4 = fig.add_subplot(gs[1, 0])
valid_both = df[['wavelet_detail_energy', 'rebound_kWh_primary']].dropna()
if valid_both.empty:
    ax4.text(0.5, 0.5, 'Insufficient wavelet/rebound data for scatter', ha='center', va='center', transform=ax4.transAxes)
    ax4.set_title('Spikiness vs Rebound Magnitude\n(No data)')
else:
    scatter = ax4.scatter(valid_both['wavelet_detail_energy'],
                         valid_both['rebound_kWh_primary'],
                         alpha=0.5, s=20, c=df.loc[valid_both.index, 'season'],
                         cmap='viridis')
    ax4.set_xlabel('Wavelet Detail Energy (Spikiness)')
    ax4.set_ylabel('Rebound Excess (kWh)')
    ax4.set_title('Spikiness vs Rebound Magnitude')
    qx = valid_both['wavelet_detail_energy'].quantile(0.95)
    qy = valid_both['rebound_kWh_primary'].quantile(0.95)
    if not pd.isna(qx):
        ax4.set_xlim(0, qx)
    if not pd.isna(qy):
        ax4.set_ylim(0, qy)
    ax4.grid(True, alpha=0.3)
    try:
        cbar = plt.colorbar(scatter, ax=ax4)
        cbar.set_label('Season')
    except Exception:
        pass

# 6. Wavelet by Top Appliance
ax5 = fig.add_subplot(gs[1, 1])
top_appliances = df['top_appliance'].value_counts().head(6).index
appliance_wavelet = []
appliance_labels = []
for app in top_appliances:
    if app != 'None':
        app_data = df[df['top_appliance'] == app]['wavelet_detail_energy'].dropna()
        if len(app_data) > 0:
            appliance_wavelet.append(app_data.values)
            appliance_labels.append(f"{app}\n(n={len(app_data)})")

if len(appliance_wavelet) == 0:
    ax5.text(0.5, 0.5, 'No wavelet detail energy by appliance', ha='center', va='center', transform=ax5.transAxes)
    ax5.set_title('Rebound Spikiness by Dominant Appliance\n(No data)')
else:
    # Ensure labels length matches data length
    n_boxes = len(appliance_wavelet)
    if len(appliance_labels) != n_boxes:
        labels_for_plot = [appliance_labels[i] if i < len(appliance_labels) else f'Appliance_{i+1}' for i in range(n_boxes)]
    else:
        labels_for_plot = appliance_labels

    bp = ax5.boxplot(appliance_wavelet, labels=labels_for_plot, patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('mediumpurple')
        patch.set_alpha(0.7)
    ax5.set_ylabel('Detail Energy (Spikiness)')
    ax5.set_title('Rebound Spikiness by Dominant Appliance')
    ax5.grid(True, alpha=0.3, axis='y')


# 6. Wavelet Smoothness vs Peak Magnitude
ax6 = fig.add_subplot(gs[1, 2])
valid_smooth_data = df[['wavelet_smoothness', 'peak_magnitude_ratio']].dropna()
if valid_smooth_data.empty:
    ax6.text(0.5, 0.5, 'Insufficient smoothness/peak data', ha='center', va='center', transform=ax6.transAxes)
    ax6.set_title('Smoothness vs Peak Intensity\n(No data)')
else:
    ax6.scatter(valid_smooth_data['wavelet_smoothness'],
               valid_smooth_data['peak_magnitude_ratio'],
               alpha=0.5, s=20, color='darkgreen')
    ax6.set_xlabel('Smoothness (0=spiky, 1=smooth)')
    ax6.set_ylabel('Peak Magnitude Ratio')
    ax6.set_title('Smoothness vs Peak Intensity')
    qy = valid_smooth_data['peak_magnitude_ratio'].quantile(0.95)
    if not pd.isna(qy):
        ax6.set_ylim(0, qy)
    ax6.grid(True, alpha=0.3)

# 7. Time to Peak vs Detail Energy
ax7 = fig.add_subplot(gs[2, 0])
valid_time = df[['time_to_peak_min', 'wavelet_detail_energy']].dropna()
valid_time = valid_time[valid_time['time_to_peak_min'] < 300]  # Cap at 5 hours
if valid_time.empty:
    ax7.text(0.5, 0.5, 'No time-to-peak / wavelet data', ha='center', va='center', transform=ax7.transAxes)
    ax7.set_title('Peak Timing vs Spikiness\n(No data)')
else:
    ax7.scatter(valid_time['time_to_peak_min'], valid_time['wavelet_detail_energy'],
               alpha=0.5, s=20, color='crimson')
    ax7.set_xlabel('Time to Peak (minutes)')
    ax7.set_ylabel('Detail Energy (Spikiness)')
    ax7.set_title('Peak Timing vs Spikiness\n(Fast peaks = spiky?)')
    ax7.grid(True, alpha=0.3)

# 8. Wavelet Features Correlation
ax8 = fig.add_subplot(gs[2, 1])
wavelet_cols = ['wavelet_detail_energy', 'wavelet_smoothness',
                'time_to_peak_min', 'decay_half_life_hours', 'rebound_kWh_primary']
corr_data = df[wavelet_cols].dropna()
if corr_data.shape[0] == 0 or corr_data.shape[1] < 2:
    ax8.text(0.5, 0.5, 'Insufficient data for correlation matrix', ha='center', va='center', transform=ax8.transAxes)
else:
    corr_matrix = corr_data.corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
           ax=ax8, cbar_kws={'label': 'Correlation'})
ax8.set_xticklabels(ax8.get_xticklabels(), rotation=45, ha='right')
ax8.set_title('Wavelet & Shape Feature Correlations')

# 9. Wavelet Max Detail Level
ax9 = fig.add_subplot(gs[2, 2])
valid_level = df['wavelet_max_detail_level'].dropna()
level_counts = valid_level.value_counts().sort_index()
ax9.bar(level_counts.index, level_counts.values, alpha=0.7,
       edgecolor='black', color='steelblue')
ax9.set_xlabel('Wavelet Detail Level (1=highest freq)')
ax9.set_ylabel('Frequency')
ax9.set_title('Dominant Frequency Band\n(Which frequency captures most energy)')
ax9.grid(True, alpha=0.3, axis='y')

plt.suptitle('Phase 2: Wavelet Feature Analysis (99.6% Valid)',
            fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(_os.path.join(PLOTS_DIR, "sec3_appliance_fig_01.png"), dpi=150, bbox_inches="tight")
plt.close()  # free memory

# ==============================
# FIGURE 2: TOP APPLIANCE PATTERNS (QUALITATIVE)
# ==============================
print("\nCreating Figure 2: Top Appliance Patterns...")
# Defensive: ensure required columns for Figure 2 exist
for col in ['is_weekend', 'hour_of_day', 'top_appliance']:
    if col not in df.columns:
        try:
            if col == 'is_weekend':
                df[col] = df['outage_start'].dt.weekday >= 5
                df_hq[col] = df_hq['outage_start'].dt.weekday >= 5
            elif col == 'hour_of_day':
                df[col] = df['outage_start'].dt.hour
                df_hq[col] = df_hq['outage_start'].dt.hour
            else:
                df[col] = 'None'
                df_hq[col] = 'None'
            print(f"Added fallback '{col}' for Figure 2.")
        except Exception:
            # best-effort fallback
            if col == 'is_weekend':
                df[col] = False
                df_hq[col] = False
            elif col == 'hour_of_day':
                df[col] = pd.NA
                df_hq[col] = pd.NA
            else:
                df[col] = 'None'
                df_hq[col] = 'None'
            print(f"Warning: could not derive '{col}'; added fallback.")
fig, axes = plt.subplots(3, 3, figsize=(18, 14))

# 1. Top Appliance Frequency
ax1 = axes[0, 0]
top_app_counts = df['top_appliance'].value_counts().head(10)
colors = plt.cm.Set3(np.linspace(0, 1, len(top_app_counts)))
bars = ax1.barh(range(len(top_app_counts)), top_app_counts.values, color=colors)
ax1.set_yticks(range(len(top_app_counts)))
ax1.set_yticklabels(top_app_counts.index)
ax1.set_xlabel('Number of Outages')
ax1.set_title('Most Frequent Dominant Appliances\n(Top contributors)')
ax1.grid(True, alpha=0.3, axis='x')

for i, v in enumerate(top_app_counts.values):
    ax1.text(v + 1, i, str(v), va='center')

# 2. Top Appliance by Season
ax2 = axes[0, 1]
season_app = pd.crosstab(df['season'], df['top_appliance'])
top_apps_for_season = ['AC', 'Kitchen', 'UPS', 'Refrigerator', 'WaterPump']
season_app_subset = season_app[[col for col in top_apps_for_season if col in season_app.columns]]
season_app_subset.index = [season_names[i] for i in season_app_subset.index]
season_app_subset.plot(kind='bar', stacked=True, ax=ax2,
                       colormap='Set3', alpha=0.8)
ax2.set_xlabel('Season')
ax2.set_ylabel('Number of Outages')
ax2.set_title('Dominant Appliance by Season\n(AC expected higher in summer)')
ax2.legend(title='Appliance', bbox_to_anchor=(1.05, 1), loc='upper left')
ax2.grid(True, alpha=0.3, axis='y')
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)

# 3. Top Appliance by Hour of Day
ax3 = axes[0, 2]
hour_app = pd.crosstab(df['hour_of_day'], df['top_appliance'])
hour_app_subset = hour_app[[col for col in top_apps_for_season if col in hour_app.columns]]
hour_app_subset.plot(kind='area', stacked=True, ax=ax3,
                    colormap='Set3', alpha=0.7)
ax3.set_xlabel('Hour of Day')
ax3.set_ylabel('Number of Outages')
ax3.set_title('Dominant Appliance by Time of Day')
ax3.legend(title='Appliance', bbox_to_anchor=(1.05, 1), loc='upper left')
ax3.grid(True, alpha=0.3, axis='y')

# 4. Rebound Magnitude by Top Appliance
ax4 = axes[1, 0]
appliances_for_box = top_app_counts.head(6).index
appliance_rebound = []
appliance_labels_rb = []
for app in appliances_for_box:
    if app != 'None':
        app_data = df[df['top_appliance'] == app]['rebound_kWh_primary'].dropna()
        if len(app_data) > 0:
            appliance_rebound.append(app_data)
            appliance_labels_rb.append(f"{app}\n(n={len(app_data)})")

bp = ax4.boxplot(appliance_rebound, tick_labels=appliance_labels_rb, patch_artist=True)
colors = plt.cm.Set3(np.linspace(0, 1, len(bp['boxes'])))
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax4.set_ylabel('Rebound Excess (kWh)')
ax4.set_title('Rebound Magnitude by Dominant Appliance')
ax4.grid(True, alpha=0.3, axis='y')
ax4.set_ylim(0, df['rebound_kWh_primary'].quantile(0.9))

# 5. Average Contribution by Appliance (High-Quality Only)
ax5 = axes[1, 1]
if len(df_hq) > 0 and 'top_appliance_contrib_pct' in df_hq.columns:
    hq_app_contrib = df_hq.groupby('top_appliance')['top_appliance_contrib_pct'].mean().sort_values(ascending=False).head(8)
    bars = ax5.barh(range(len(hq_app_contrib)), hq_app_contrib.values,
                   color=plt.cm.Set3(np.linspace(0, 1, len(hq_app_contrib))))
    ax5.set_yticks(range(len(hq_app_contrib)))
    ax5.set_yticklabels(hq_app_contrib.index)
    ax5.set_xlabel('Average Contribution (%)')
    ax5.set_title('Appliance Contribution\n(High-Quality Data Only, n=312)')
    ax5.grid(True, alpha=0.3, axis='x')
    ax5.axvline(100, color='red', linestyle='--', linewidth=1, alpha=0.5)

    for i, v in enumerate(hq_app_contrib.values):
        ax5.text(v + 2, i, f'{v:.1f}%', va='center')
else:
    ax5.text(0.5, 0.5, 'Insufficient\nHigh-Quality Data',
            ha='center', va='center', transform=ax5.transAxes, fontsize=14)
    ax5.set_title('Appliance Contribution')

# 6. Validation Category Distribution
ax6 = axes[1, 2]
validation_counts = df['validation_category'].value_counts()
colors_val = {'good': 'green', 'under_measured': 'orange',
              'over_measured': 'red', 'no_appliances': 'gray'}
colors_list = [colors_val.get(cat, 'gray') for cat in validation_counts.index]
wedges, texts, autotexts = ax6.pie(validation_counts.values,
                                    labels=[f"{cat}\n({val})" for cat, val in validation_counts.items()],
                                    autopct='%1.1f%%', colors=colors_list, startangle=90)
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
ax6.set_title('Sub-Metering Validation Quality')

# 7. Good Houses - Appliance Breakdown
ax7 = axes[2, 0]
good_houses = ['House9', 'House14', 'House5', 'House20', 'House7',
               'House23', 'House37', 'House32', 'House13', 'House4']
good_data = df[df['house'].isin(good_houses)]
if len(good_data) > 0:
    house_app = pd.crosstab(good_data['house'], good_data['top_appliance'])
    top_apps_good = house_app.sum().sort_values(ascending=False).head(5).index
    house_app_subset = house_app[[col for col in top_apps_good if col in house_app.columns]]
    house_app_subset.plot(kind='bar', stacked=True, ax=ax7, colormap='Set3', alpha=0.8)
    ax7.set_xlabel('House (Good Validation)')
    ax7.set_ylabel('Number of Outages')
    ax7.set_title('Appliance Patterns in Well-Metered Houses\n(10 houses with 80-120% validation)')
    ax7.legend(title='Appliance', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.setp(ax7.xaxis.get_majorticklabels(), rotation=45)
    ax7.grid(True, alpha=0.3, axis='y')

# 8. Individual Appliance Rebound (All Data)
ax8 = axes[2, 1]
appliance_rebound_cols = [col for col in df.columns if 'rebound_kWh_' in col and '_primary' in col and col != 'rebound_kWh_primary']
app_means = {}
for col in appliance_rebound_cols:
    app_name = col.replace('rebound_kWh_', '').replace('_primary', '')
    valid_data = df[col].dropna()
    if len(valid_data) > 10:  # At least 10 samples
        app_means[app_name] = valid_data.mean()

if app_means:
    sorted_apps = sorted(app_means.items(), key=lambda x: x[1], reverse=True)[:10]
    bars = ax8.barh(range(len(sorted_apps)), [v for k, v in sorted_apps],
                   color=plt.cm.Spectral(np.linspace(0, 1, len(sorted_apps))))
    ax8.set_yticks(range(len(sorted_apps)))
    ax8.set_yticklabels([k for k, v in sorted_apps])
    ax8.set_xlabel('Average Rebound (kWh)')
    ax8.set_title('Average Rebound by Appliance Type\n(Indicative - validation varies)')
    ax8.grid(True, alpha=0.3, axis='x')

    for i, (k, v) in enumerate(sorted_apps):
        ax8.text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=9)

# 9. Weekend vs Weekday Appliance Patterns
ax9 = axes[2, 2]
weekend_app = pd.crosstab(df['is_weekend'], df['top_appliance'])
weekend_app_subset = weekend_app[[col for col in top_apps_for_season if col in weekend_app.columns]]
weekend_app_subset.index = ['Weekday', 'Weekend']
weekend_app_subset.plot(kind='bar', ax=ax9, colormap='Set3', alpha=0.8)
ax9.set_xlabel('Day Type')
ax9.set_ylabel('Number of Outages')
ax9.set_title('Dominant Appliance: Weekday vs Weekend')
ax9.legend(title='Appliance', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.setp(ax9.xaxis.get_majorticklabels(), rotation=0)
ax9.grid(True, alpha=0.3, axis='y')

plt.suptitle('Phase 2: Appliance Patterns (Qualitative Analysis)',
            fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(_os.path.join(PLOTS_DIR, "sec3_appliance_fig_02.png"), dpi=150, bbox_inches="tight")
plt.close()  # free memory

# ==============================
# FIGURE 3: HIGH-QUALITY SUBSET ANALYSIS
# ==============================
print("\nCreating Figure 3: High-Quality Subset Analysis...")

if len(df_hq) > 10:
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 1. Appliance Contributions Stacked
    ax1 = axes[0, 0]
    # Get appliance contribution columns
    contrib_cols = [col for col in df_hq.columns if 'rebound_contrib_pct_' in col]
    if contrib_cols:
        contrib_data = df_hq[contrib_cols].mean().sort_values(ascending=False).head(8)
        contrib_data.index = [col.replace('rebound_contrib_pct_', '') for col in contrib_data.index]
        contrib_data.plot(kind='pie', ax=ax1, autopct='%1.1f%%', startangle=90, colormap='Set3')
        ax1.set_ylabel('')
        ax1.set_title('Average Appliance Contributions\n(High-Quality Data, n=312)')

    # 2. Seasonal Appliance Energy
    ax2 = axes[0, 1]
    season_rebound = df_hq.groupby(['season', 'top_appliance'])['rebound_kWh_primary'].mean().unstack()
    season_rebound.index = [season_names[s] for s in season_rebound.index]
    season_rebound.plot(kind='bar', stacked=False, ax=ax2, colormap='Set3', alpha=0.8)
    ax2.set_xlabel('Season')
    ax2.set_ylabel('Avg Rebound (kWh)')
    ax2.set_title('Seasonal Appliance Rebound Patterns\n(High-Quality Data)')
    ax2.legend(title='Appliance', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
    ax2.grid(True, alpha=0.3, axis='y')

    # 3. Appliance Validation Quality
    ax3 = axes[0, 2]
    hq_validation = df_hq['appliance_sum_validation']
    ax3.hist(hq_validation, bins=20, alpha=0.7, edgecolor='black', color='green')
    ax3.axvline(100, color='red', linestyle='--', linewidth=2, label='Perfect Match')
    ax3.axvline(hq_validation.mean(), color='blue', linestyle='--', linewidth=2,
               label=f'Mean: {hq_validation.mean():.1f}%')
    ax3.set_xlabel('Appliance Sum Validation (%)')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Validation Distribution\n(High-Quality Subset)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. House Performance
    ax4 = axes[1, 0]
    house_stats = df_hq.groupby('house').agg({
        'rebound_kWh_primary': 'mean',
        'appliance_sum_validation': 'mean'
    }).sort_values('rebound_kWh_primary', ascending=False)

    x = np.arange(len(house_stats))
    width = 0.35
    bars1 = ax4.bar(x - width/2, house_stats['rebound_kWh_primary'], width,
                   label='Avg Rebound (kWh)', color='steelblue', alpha=0.7)
    ax4_twin = ax4.twinx()
    bars2 = ax4_twin.bar(x + width/2, house_stats['appliance_sum_validation'], width,
                        label='Validation (%)', color='orange', alpha=0.7)
    ax4_twin.axhline(100, color='red', linestyle='--', alpha=0.5)

    ax4.set_xlabel('House')
    ax4.set_ylabel('Avg Rebound (kWh)', color='steelblue')
    ax4_twin.set_ylabel('Validation (%)', color='orange')
    ax4.set_title('House Performance (High-Quality)')
    ax4.set_xticks(x)
    ax4.set_xticklabels(house_stats.index, rotation=45)
    ax4.legend(loc='upper left')
    ax4_twin.legend(loc='upper right')
    ax4.grid(True, alpha=0.3, axis='y')

    # 5. Appliance Rebound Scatter
    ax5 = axes[1, 1]
    if 'rebound_kWh_AC_primary' in df_hq.columns and 'rebound_kWh_Kitchen_primary' in df_hq.columns:
        ac_rebound = df_hq['rebound_kWh_AC_primary']
        kitchen_rebound = df_hq['rebound_kWh_Kitchen_primary']
        ax5.scatter(ac_rebound, kitchen_rebound, alpha=0.6, s=50, c=df_hq['season'], cmap='viridis')
        ax5.set_xlabel('AC Rebound (kWh)')
        ax5.set_ylabel('Kitchen Rebound (kWh)')
        ax5.set_title('AC vs Kitchen Rebound\n(High-Quality Data)')
        ax5.grid(True, alpha=0.3)
        cbar = plt.colorbar(ax5.collections[0], ax=ax5)
        cbar.set_label('Season')

    # 6. Summary Table
    ax6 = axes[1, 2]
    ax6.axis('off')

    summary_data = [
        ['Metric', 'Value'],
        ['Total Outages', f"{len(df_hq)}"],
        ['Houses', f"{df_hq['house'].nunique()}"],
        ['Avg Rebound', f"{df_hq['rebound_kWh_primary'].mean():.3f} kWh"],
        ['Avg Validation', f"{df_hq['appliance_sum_validation'].mean():.1f}%"],
        ['', ''],
        ['Top Appliances', ''],
    ]

    top_apps_hq = df_hq['top_appliance'].value_counts().head(5)
    for app, count in top_apps_hq.items():
        summary_data.append([f"  {app}", f"{count} ({count/len(df_hq)*100:.1f}%)"])

    table = ax6.table(cellText=summary_data, cellLoc='left', loc='center',
                     colWidths=[0.6, 0.4])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    for i in range(len(summary_data)):
        if i == 0 or i == 6:
            table[(i, 0)].set_facecolor('#4472C4')
            table[(i, 1)].set_facecolor('#4472C4')
            table[(i, 0)].set_text_props(weight='bold', color='white')
            table[(i, 1)].set_text_props(weight='bold', color='white')

    ax6.set_title('High-Quality Subset Summary', fontsize=12, fontweight='bold', pad=20)

    plt.suptitle('Phase 2: High-Quality Subset Analysis (n=312, 11.3%)',
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(_os.path.join(PLOTS_DIR, "sec3_appliance_fig_03.png"), dpi=150, bbox_inches="tight")
    plt.close()  # free memory
else:
    print("  Insufficient high-quality data for detailed analysis")

print("\n" + "="*70)
print("PHASE 2 VISUALIZATION COMPLETE")
print("="*70)
print("\nKey Takeaways:")
print("  1. Wavelet features are ROBUST (99.6% valid)")
print("  2. Top appliance patterns are QUALITATIVE but informative")
print("  3. High-quality subset (54 outages, 10 houses) for QUANTITATIVE claims")
print("  4. UPS, Kitchen, AC are dominant contributors")
print("  5. Seasonal patterns visible in appliance usage")
print("\nFor your paper:")
print("  → Use wavelet features as primary novelty")
print("  → Report appliance patterns as exploratory/qualitative")
print("  → Discuss sub-metering limitations in methods")
print("  → Highlight the 10 well-metered houses for case studies")

# ==================================================================
# NILM Step 1 – signal decomposition
# ==================================================================

import pandas as pd
import numpy as np
import glob
import os
import pickle
from scipy import signal, stats
import warnings
warnings.filterwarnings('ignore')

# ==============================
# CONFIGURATION
# ==============================
HOUSE_DIR = '../precon-house-1-42/'

# Well-metered houses for training (from diagnostic)
TRAIN_HOUSES = ['House9', 'House14', 'House5', 'House20', 'House7']
VALIDATION_HOUSES = ['House23', 'House37', 'House32', 'House13', 'House4']

# Houses without sub-metering (for NILM application)
NILM_TARGET_HOUSES = ['House12', 'House22', 'House26', 'House27',
                      'House30', 'House34', 'House39', 'House41']

# Target appliances (most distinctive signatures)
TARGET_APPLIANCES = ['AC', 'Kitchen', 'Refrigerator', 'UPS']

# Signature parameters
MIN_POWER_CHANGE = 0.05  # kW - minimum change to detect
MIN_DURATION = 60  # seconds - minimum on/off duration
SAMPLE_RATE = 60  # seconds (1-minute data)

print("="*70)
print("PHASE 2 - NILM STEP 1: APPLIANCE SIGNATURE EXTRACTION")
print("="*70)
print(f"\nConfiguration:")
print(f"  Training houses: {len(TRAIN_HOUSES)}")
print(f"  Validation houses: {len(VALIDATION_HOUSES)}")
print(f"  Target houses (no sub-metering): {len(NILM_TARGET_HOUSES)}")
print(f"  Target appliances: {TARGET_APPLIANCES}")
print(f"  Min power change: {MIN_POWER_CHANGE} kW")
print("="*70 + "\n")

def detect_events(power_series, min_change=0.05):
    """
    Detect ON/OFF events using edge detection.
    Returns DataFrame with events.
    """
    # Calculate power differences
    power_diff = power_series.diff()

    # Detect significant changes
    on_events = power_diff[power_diff > min_change]
    off_events = power_diff[power_diff < -min_change]

    events = []

    # ON events
    for timestamp, delta in on_events.items():
        events.append({
            'timestamp': timestamp,
            'event_type': 'ON',
            'delta_kW': delta,
            'power_before': power_series.loc[timestamp] - delta,
            'power_after': power_series.loc[timestamp]
        })

    # OFF events
    for timestamp, delta in off_events.items():
        events.append({
            'timestamp': timestamp,
            'event_type': 'OFF',
            'delta_kW': abs(delta),
            'power_before': power_series.loc[timestamp] - delta,
            'power_after': power_series.loc[timestamp]
        })

    return pd.DataFrame(events).sort_values('timestamp') if events else pd.DataFrame()


def extract_appliance_signature(appliance_power, appliance_name):
    """
    Extract characteristic signature from appliance power data.
    Returns dictionary of signature features.
    """
    valid_data = appliance_power.dropna()

    if len(valid_data) < 100:
        return None

    # Detect events
    events = detect_events(valid_data, min_change=MIN_POWER_CHANGE)

    if len(events) < 5:  # Need at least 5 events for meaningful signature
        return None

    # Calculate signature features
    on_events = events[events['event_type'] == 'ON']
    off_events = events[events['event_type'] == 'OFF']

    signature = {
        'appliance': appliance_name,

        # Power characteristics
        'mean_power': valid_data.mean(),
        'std_power': valid_data.std(),
        'median_power': valid_data.median(),
        'max_power': valid_data.max(),
        'min_power': valid_data.min(),
        'power_range': valid_data.max() - valid_data.min(),

        # ON event characteristics
        'num_on_events': len(on_events),
        'mean_on_delta': on_events['delta_kW'].mean() if len(on_events) > 0 else 0,
        'std_on_delta': on_events['delta_kW'].std() if len(on_events) > 0 else 0,
        'median_on_delta': on_events['delta_kW'].median() if len(on_events) > 0 else 0,

        # OFF event characteristics
        'num_off_events': len(off_events),
        'mean_off_delta': off_events['delta_kW'].mean() if len(off_events) > 0 else 0,
        'std_off_delta': off_events['delta_kW'].std() if len(off_events) > 0 else 0,
        'median_off_delta': off_events['delta_kW'].median() if len(off_events) > 0 else 0,

        # Temporal characteristics
        'duty_cycle': (valid_data > valid_data.median()).mean(),  # % time above median
        'on_threshold': valid_data.quantile(0.75),  # 75th percentile
        'off_threshold': valid_data.quantile(0.25),  # 25th percentile

        # Statistical features
        'skewness': stats.skew(valid_data),
        'kurtosis': stats.kurtosis(valid_data),

        # Data quality
        'samples': len(valid_data),
        'coverage': len(valid_data) / len(appliance_power)
    }

    return signature


def extract_house_signatures(house_file, house_id):
    """
    Extract all appliance signatures from a house.
    Returns dictionary of signatures.
    """
    try:
        # Load data
        df = pd.read_csv(house_file)

        # Find datetime column
        datetime_col = None
        for col_name in ['Date_Time', 'Date Time', 'date_time', 'time']:
            if col_name in df.columns:
                datetime_col = col_name
                break

        if datetime_col is None:
            return {}

        df[datetime_col] = pd.to_datetime(df[datetime_col], errors='coerce')
        df = df.dropna(subset=[datetime_col])
        df.set_index(datetime_col, inplace=True)

        # Detect appliance columns
        appliance_cols = [col for col in df.columns if col.endswith('_kW') and col != 'Usage_kW']

        if not appliance_cols:
            return {}

        # Extract signatures for each appliance
        house_signatures = {}

        for app_col in appliance_cols:
            normalized_name = normalize_appliance_name(app_col)

            if normalized_name in TARGET_APPLIANCES:
                # Convert to numeric
                df[app_col] = pd.to_numeric(df[app_col], errors='coerce')

                # Extract signature
                signature = extract_appliance_signature(df[app_col], normalized_name)

                if signature is not None:
                    # Use normalized name as key, store multiple if available
                    if normalized_name not in house_signatures:
                        house_signatures[normalized_name] = []

                    signature['source_house'] = house_id
                    signature['source_column'] = app_col
                    house_signatures[normalized_name].append(signature)

        return house_signatures

    except Exception as e:
        print(f"  Error processing {house_id}: {str(e)[:50]}")
        return {}


# ==============================
# MAIN SIGNATURE EXTRACTION
# ==============================

all_signatures = {appliance: [] for appliance in TARGET_APPLIANCES}
house_files = glob.glob(os.path.join(HOUSE_DIR, 'House*.csv'))

print("\n1. EXTRACTING SIGNATURES FROM TRAINING HOUSES")
print("-"*70)

for house_id in TRAIN_HOUSES:
    house_file = [f for f in house_files if house_id in os.path.basename(f)]

    if not house_file:
        print(f"  {house_id}: File not found")
        continue

    print(f"  Processing {house_id}...", end=' ')

    house_sigs = extract_house_signatures(house_file[0], house_id)

    if house_sigs:
        total_sigs = sum(len(sigs) for sigs in house_sigs.values())
        print(f"✓ Extracted {total_sigs} signatures")

        # Add to collection
        for app_name, sigs in house_sigs.items():
            all_signatures[app_name].extend(sigs)
    else:
        print("✗ No signatures found")

# ==============================
# AGGREGATE SIGNATURES
# ==============================
print("\n2. AGGREGATING SIGNATURES BY APPLIANCE")
print("-"*70)

aggregated_signatures = {}

for appliance in TARGET_APPLIANCES:
    if not all_signatures[appliance]:
        print(f"  {appliance:15s}: No signatures found")
        continue

    sigs = all_signatures[appliance]

    # Aggregate statistics across all instances
    aggregated = {
        'appliance': appliance,
        'num_instances': len(sigs),
        'source_houses': list(set(s['source_house'] for s in sigs)),

        # Aggregate power characteristics (mean of means)
        'mean_power': np.mean([s['mean_power'] for s in sigs]),
        'std_power_across_houses': np.std([s['mean_power'] for s in sigs]),
        'typical_power_range': (
            np.mean([s['min_power'] for s in sigs]),
            np.mean([s['max_power'] for s in sigs])
        ),

        # Aggregate event characteristics
        'typical_on_delta': np.median([s['mean_on_delta'] for s in sigs if s['mean_on_delta'] > 0]),
        'typical_off_delta': np.median([s['mean_off_delta'] for s in sigs if s['mean_off_delta'] > 0]),

        # Aggregate temporal
        'typical_duty_cycle': np.mean([s['duty_cycle'] for s in sigs]),
        'on_threshold': np.mean([s['on_threshold'] for s in sigs]),
        'off_threshold': np.mean([s['off_threshold'] for s in sigs]),

        # Store all raw signatures for reference
        'raw_signatures': sigs
    }

    aggregated_signatures[appliance] = aggregated

    print(f"  {appliance:15s}: {len(sigs)} instances from {len(aggregated['source_houses'])} houses")
    print(f"    Power: {aggregated['mean_power']:.3f} kW (±{aggregated['std_power_across_houses']:.3f})")
    print(f"    ON delta: {aggregated['typical_on_delta']:.3f} kW")
    print(f"    Duty cycle: {aggregated['typical_duty_cycle']:.1%}")

# ==============================
# SAVE SIGNATURES
# ==============================
print("\n3. SAVING SIGNATURES")
print("-"*70)

output_file = os.path.join(HOUSE_DIR, 'nilm_appliance_signatures.pkl')

with open(output_file, 'wb') as f:
    pickle.dump({
        'aggregated_signatures': aggregated_signatures,
        'all_signatures': all_signatures,
        'train_houses': TRAIN_HOUSES,
        'validation_houses': VALIDATION_HOUSES,
        'target_appliances': TARGET_APPLIANCES,
        'extraction_params': {
            'min_power_change': MIN_POWER_CHANGE,
            'min_duration': MIN_DURATION,
            'sample_rate': SAMPLE_RATE
        }
    }, f)

print(f"✓ Signatures saved to: {output_file}")

# Also save as CSV for inspection
summary_data = []
for appliance, sig in aggregated_signatures.items():
    summary_data.append({
        'appliance': appliance,
        'instances': sig['num_instances'],
        'mean_power_kW': sig['mean_power'],
        'power_std_kW': sig['std_power_across_houses'],
        'typical_on_delta_kW': sig['typical_on_delta'],
        'typical_off_delta_kW': sig['typical_off_delta'],
        'duty_cycle': sig['typical_duty_cycle'],
        'on_threshold_kW': sig['on_threshold'],
        'off_threshold_kW': sig['off_threshold']
    })

summary_df = pd.DataFrame(summary_data)
summary_path = os.path.join(HOUSE_DIR, 'nilm_signatures_summary.csv')
summary_df.to_csv(summary_path, index=False)
print(f"✓ Summary saved to: {summary_path}")

# ==============================
# SIGNATURE QUALITY REPORT
# ==============================
print("\n" + "="*70)
print("SIGNATURE EXTRACTION COMPLETE")
print("="*70)

print(f"\nSignatures Extracted:")
for appliance in TARGET_APPLIANCES:
    if appliance in aggregated_signatures:
        sig = aggregated_signatures[appliance]
        print(f"  ✓ {appliance:15s}: {sig['num_instances']} instances")
    else:
        print(f"  ✗ {appliance:15s}: No signature available")

print(f"\nNext Steps:")
print(f"  1. Review signatures in: {summary_path}")
print(f"  2. Run NILM algorithm on {len(NILM_TARGET_HOUSES)} houses without sub-metering")
print(f"  3. Validate on {len(VALIDATION_HOUSES)} held-out houses")

print("\n" + "="*70)

# ==================================================================
# NILM Step 2 – KMeans appliance clustering
# ==================================================================

import pandas as pd
import numpy as np
import glob
import os
import pickle
from sklearn.cluster import KMeans
from scipy.spatial.distance import euclidean
import warnings
warnings.filterwarnings('ignore')

# ==============================
# CONFIGURATION
# ==============================
HOUSE_DIR = '../precon-house-1-42/'
SIGNATURE_FILE = os.path.join(HOUSE_DIR, 'nilm_appliance_signatures.pkl')

# Houses without sub-metering (NILM targets)
NILM_TARGET_HOUSES = ['House12', 'House22', 'House26', 'House27',
                      'House30', 'House34', 'House39', 'House41']

# Disaggregation parameters
MIN_POWER_CHANGE = 0.05  # kW - minimum change to detect
MATCHING_TOLERANCE = 0.3  # 30% tolerance for signature matching
MIN_CONFIDENCE = 0.6  # Minimum confidence to assign appliance

print("="*70)
print("PHASE 2 - NILM STEP 2: APPLIANCE DISAGGREGATION")
print("="*70)

# ==============================
# LOAD SIGNATURES
# ==============================
print("\n1. LOADING APPLIANCE SIGNATURES")
print("-"*70)

with open(SIGNATURE_FILE, 'rb') as f:
    signature_data = pickle.load(f)

signatures = signature_data['aggregated_signatures']
target_appliances = signature_data['target_appliances']

print(f"Loaded signatures for {len(signatures)} appliances:")
for appliance, sig in signatures.items():
    print(f"  {appliance:15s}: Mean={sig['mean_power']:.3f} kW, ON Δ={sig['typical_on_delta']:.3f} kW")

# ==============================
# HELPER FUNCTIONS
# ==============================

def detect_events(power_series, min_change=0.05):
    """Detect ON/OFF events in total consumption."""
    power_diff = power_series.diff()

    events = []

    # ON events (positive changes)
    on_events = power_diff[power_diff > min_change]
    for timestamp, delta in on_events.items():
        events.append({
            'timestamp': timestamp,
            'event_type': 'ON',
            'delta_kW': delta,
            'power_before': power_series.loc[timestamp] - delta,
            'power_after': power_series.loc[timestamp]
        })

    # OFF events (negative changes)
    off_events = power_diff[power_diff < -min_change]
    for timestamp, delta in off_events.items():
        events.append({
            'timestamp': timestamp,
            'event_type': 'OFF',
            'delta_kW': abs(delta),
            'power_before': power_series.loc[timestamp] - delta,
            'power_after': power_series.loc[timestamp]
        })

    return pd.DataFrame(events).sort_values('timestamp') if events else pd.DataFrame()


def match_event_to_appliance(event, signatures, tolerance=0.3):
    """
    Match a detected event to an appliance signature.
    Returns (appliance_name, confidence).
    """
    event_delta = event['delta_kW']
    event_type = event['event_type']

    best_match = None
    best_confidence = 0

    for appliance, sig in signatures.items():
        # Compare to typical ON/OFF delta
        if event_type == 'ON':
            typical_delta = sig['typical_on_delta']
        else:
            typical_delta = sig['typical_off_delta']

        if typical_delta == 0 or np.isnan(typical_delta):
            continue

        # Calculate similarity (1 - normalized error)
        error = abs(event_delta - typical_delta) / typical_delta

        if error <= tolerance:
            confidence = 1 - (error / tolerance)  # Convert to 0-1 confidence

            if confidence > best_confidence:
                best_confidence = confidence
                best_match = appliance

    if best_confidence >= MIN_CONFIDENCE:
        return best_match, best_confidence
    else:
        return 'Unknown', best_confidence


def simple_disaggregation(total_power, signatures):
    """
    Simple NILM using event detection and signature matching.
    Returns DataFrame with estimated appliance contributions.
    """
    # Initialize appliance power series
    appliance_estimates = {app: pd.Series(0.0, index=total_power.index)
                          for app in signatures.keys()}
    appliance_estimates['Unknown'] = pd.Series(0.0, index=total_power.index)

    # Detect events
    events = detect_events(total_power, min_change=MIN_POWER_CHANGE)

    if len(events) == 0:
        print("    No events detected")
        return pd.DataFrame(appliance_estimates)

    # Track appliance states (on/off)
    appliance_states = {app: {'on': False, 'power': 0.0} for app in signatures.keys()}

    # Process each event
    for idx, event in events.iterrows():
        timestamp = event['timestamp']

        # Match event to appliance
        matched_appliance, confidence = match_event_to_appliance(event, signatures, MATCHING_TOLERANCE)

        if matched_appliance != 'Unknown':
            if event['event_type'] == 'ON':
                # Turn on appliance
                appliance_states[matched_appliance]['on'] = True
                appliance_states[matched_appliance]['power'] = signatures[matched_appliance]['mean_power']
            else:
                # Turn off appliance
                appliance_states[matched_appliance]['on'] = False
                appliance_states[matched_appliance]['power'] = 0.0

        # Update appliance estimates from this point forward
        for app in signatures.keys():
            if appliance_states[app]['on']:
                appliance_estimates[app].loc[timestamp:] = appliance_states[app]['power']
            else:
                appliance_estimates[app].loc[timestamp:] = 0.0

    # Calculate unknown/other consumption
    total_estimated = sum(appliance_estimates[app] for app in signatures.keys())
    appliance_estimates['Unknown'] = (total_power - total_estimated).clip(lower=0)

    return pd.DataFrame(appliance_estimates)


def steady_state_disaggregation(total_power, signatures):
    """
    Alternative: Steady-state disaggregation using power level matching.
    Works better when event detection is noisy.
    """
    # Initialize estimates
    appliance_estimates = {app: pd.Series(0.0, index=total_power.index)
                          for app in signatures.keys()}
    appliance_estimates['Unknown'] = total_power.copy()

    # For each timestamp, estimate appliance contributions
    # This is simplified - assumes appliances are independent

    for app, sig in signatures.items():
        # Check if power level suggests appliance is on
        on_threshold = sig['on_threshold']
        mean_power = sig['mean_power']

        # Simple heuristic: if total power is high enough, appliance might be on
        # This is very simplified - real NILM uses HMM or factorial HMM

        # For now, use a simple approach:
        # If total power > threshold, allocate mean power to appliance
        likely_on = total_power > (on_threshold * 0.8)  # 80% of threshold

        # Allocate power where likely on, but not more than total
        allocated = likely_on.astype(float) * min(mean_power, total_power.max())
        appliance_estimates[app] = allocated.clip(upper=total_power)

    # Unknown is remainder
    total_allocated = sum(appliance_estimates[app] for app in signatures.keys())
    appliance_estimates['Unknown'] = (total_power - total_allocated).clip(lower=0)

    return pd.DataFrame(appliance_estimates)


def hybrid_disaggregation(total_power, signatures):
    """
    Hybrid approach: Event-based + steady-state refinement.
    Most robust for noisy data.
    """
    # Try event-based first
    event_based = simple_disaggregation(total_power, signatures)

    # Refine using steady-state for periods with no events
    steady_state = steady_state_disaggregation(total_power, signatures)

    # Combine: use event-based where confident, steady-state as fallback
    # For simplicity, we'll use event-based as primary
    # This could be enhanced with HMM or other methods

    return event_based


# ==============================
# MAIN DISAGGREGATION LOOP
# ==============================
print("\n2. DISAGGREGATING TARGET HOUSES")
print("-"*70)

house_files = glob.glob(os.path.join(HOUSE_DIR, 'House*.csv'))
nilm_results = []

for house_id in NILM_TARGET_HOUSES:
    house_file = [f for f in house_files if house_id in os.path.basename(f)]

    if not house_file:
        print(f"  {house_id}: File not found")
        continue

    print(f"  Processing {house_id}...", end=' ')

    try:
        # Load data
        df = pd.read_csv(house_file[0])

        # Find datetime column
        datetime_col = None
        for col_name in ['Date_Time', 'Date Time', 'date_time', 'time']:
            if col_name in df.columns:
                datetime_col = col_name
                break

        if datetime_col is None:
            print("✗ No datetime column")
            continue

        df[datetime_col] = pd.to_datetime(df[datetime_col], errors='coerce')
        df = df.dropna(subset=[datetime_col])
        df.set_index(datetime_col, inplace=True)

        # Get total consumption
        df['Usage_kW'] = pd.to_numeric(df['Usage_kW'], errors='coerce')
        total_power = df['Usage_kW'].dropna()

        if len(total_power) < 100:
            print("✗ Insufficient data")
            continue

        # Apply NILM
        disaggregated = hybrid_disaggregation(total_power, signatures)

        # Calculate statistics
        total_mean = total_power.mean()

        result = {
            'house': house_id,
            'total_mean_kW': total_mean,
            'samples': len(total_power)
        }

        # Add appliance estimates
        for app in list(signatures.keys()) + ['Unknown']:
            app_mean = disaggregated[app].mean()
            app_contribution = (app_mean / total_mean * 100) if total_mean > 0 else 0

            result[f'{app}_mean_kW'] = app_mean
            result[f'{app}_contribution_pct'] = app_contribution

        nilm_results.append(result)

        # Summary
        top_contributor = max(
            [(app, result[f'{app}_contribution_pct']) for app in signatures.keys()],
            key=lambda x: x[1]
        )

        print(f"✓ Top: {top_contributor[0]} ({top_contributor[1]:.1f}%)")

    except Exception as e:
        print(f"✗ Error: {str(e)[:40]}")
        continue

# ==============================
# SAVE RESULTS
# ==============================
print("\n3. SAVING NILM ESTIMATES")
print("-"*70)

if nilm_results:
    nilm_df = pd.DataFrame(nilm_results)
    output_path = os.path.join(HOUSE_DIR, 'nilm_estimates.csv')
    nilm_df.to_csv(output_path, index=False)
    print(f"✓ NILM estimates saved: {output_path}")
    print(f"  Houses processed: {len(nilm_df)}")

    # Summary
    print(f"\nEstimated Appliance Contributions (Average across houses):")
    for app in signatures.keys():
        avg_contrib = nilm_df[f'{app}_contribution_pct'].mean()
        avg_power = nilm_df[f'{app}_mean_kW'].mean()
        print(f"  {app:15s}: {avg_contrib:5.1f}% ({avg_power:.3f} kW)")

    unknown_avg = nilm_df['Unknown_contribution_pct'].mean()
    print(f"  {'Unknown':15s}: {unknown_avg:5.1f}% (unidentified loads)")
else:
    print("⚠️ No NILM results generated")

print("\n" + "="*70)
print("DISAGGREGATION COMPLETE")
print("="*70)
print("\nNext Step:")
print("  Run validation on held-out houses to assess accuracy")
print("="*70)

# ==================================================================
# NILM Step 3 – evaluation metrics
# ==================================================================

import pandas as pd
import numpy as np
import glob
import os
import pickle
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# ==============================
# CONFIGURATION
# ==============================
HOUSE_DIR = '../precon-house-1-42/'
SIGNATURE_FILE = os.path.join(HOUSE_DIR, 'nilm_appliance_signatures.pkl')

# Validation houses (held-out from training)
VALIDATION_HOUSES = ['House23', 'House37', 'House32', 'House13', 'House4']

print("="*70)
print("PHASE 2 - NILM STEP 3: VALIDATION")
print("="*70)

# ==============================
# LOAD SIGNATURES AND FUNCTIONS
# ==============================
print("\n1. LOADING SIGNATURES")
print("-"*70)

with open(SIGNATURE_FILE, 'rb') as f:
    signature_data = pickle.load(f)

signatures = signature_data['aggregated_signatures']
print(f"Loaded {len(signatures)} appliance signatures")

# Import disaggregation function (simplified version)
def detect_events(power_series, min_change=0.05):
    """Detect ON/OFF events."""
    power_diff = power_series.diff()
    events = []

    on_events = power_diff[power_diff > min_change]
    for timestamp, delta in on_events.items():
        events.append({
            'timestamp': timestamp,
            'event_type': 'ON',
            'delta_kW': delta,
            'power_before': power_series.loc[timestamp] - delta,
            'power_after': power_series.loc[timestamp]
        })

    off_events = power_diff[power_diff < -min_change]
    for timestamp, delta in off_events.items():
        events.append({
            'timestamp': timestamp,
            'event_type': 'OFF',
            'delta_kW': abs(delta),
            'power_before': power_series.loc[timestamp] - delta,
            'power_after': power_series.loc[timestamp]
        })

    return pd.DataFrame(events).sort_values('timestamp') if events else pd.DataFrame()


def match_event_to_appliance(event, signatures, tolerance=0.3, min_confidence=0.6):
    """Match event to appliance signature."""
    event_delta = event['delta_kW']
    event_type = event['event_type']

    best_match = None
    best_confidence = 0

    for appliance, sig in signatures.items():
        if event_type == 'ON':
            typical_delta = sig['typical_on_delta']
        else:
            typical_delta = sig['typical_off_delta']

        if typical_delta == 0 or np.isnan(typical_delta):
            continue

        error = abs(event_delta - typical_delta) / typical_delta

        if error <= tolerance:
            confidence = 1 - (error / tolerance)

            if confidence > best_confidence:
                best_confidence = confidence
                best_match = appliance

    if best_confidence >= min_confidence:
        return best_match, best_confidence
    else:
        return 'Unknown', best_confidence


def simple_disaggregation(total_power, signatures):
    """Simple event-based NILM."""
    appliance_estimates = {app: pd.Series(0.0, index=total_power.index)
                          for app in signatures.keys()}
    appliance_estimates['Unknown'] = pd.Series(0.0, index=total_power.index)

    events = detect_events(total_power, min_change=0.05)

    if len(events) == 0:
        return pd.DataFrame(appliance_estimates)

    appliance_states = {app: {'on': False, 'power': 0.0} for app in signatures.keys()}

    for idx, event in events.iterrows():
        timestamp = event['timestamp']
        matched_appliance, confidence = match_event_to_appliance(event, signatures, tolerance=0.3)

        if matched_appliance != 'Unknown':
            if event['event_type'] == 'ON':
                appliance_states[matched_appliance]['on'] = True
                appliance_states[matched_appliance]['power'] = signatures[matched_appliance]['mean_power']
            else:
                appliance_states[matched_appliance]['on'] = False
                appliance_states[matched_appliance]['power'] = 0.0

        for app in signatures.keys():
            if appliance_states[app]['on']:
                appliance_estimates[app].loc[timestamp:] = appliance_states[app]['power']
            else:
                appliance_estimates[app].loc[timestamp:] = 0.0

    total_estimated = sum(appliance_estimates[app] for app in signatures.keys())
    appliance_estimates['Unknown'] = (total_power - total_estimated).clip(lower=0)

    return pd.DataFrame(appliance_estimates)
# ==============================
# VALIDATION LOOP
# ==============================
print("\n2. VALIDATING ON HELD-OUT HOUSES")
print("-"*70)

house_files = glob.glob(os.path.join(HOUSE_DIR, 'House*.csv'))
validation_results = []

for house_id in VALIDATION_HOUSES:
    house_file = [f for f in house_files if house_id in os.path.basename(f)]

    if not house_file:
        print(f"  {house_id}: File not found")
        continue

    print(f"\n  {house_id}:")

    try:
        # Load data
        df = pd.read_csv(house_file[0])

        # Find datetime column
        datetime_col = None
        for col_name in ['Date_Time', 'Date Time', 'date_time', 'time']:
            if col_name in df.columns:
                datetime_col = col_name
                break

        if datetime_col is None:
            print("    ✗ No datetime column")
            continue

        df[datetime_col] = pd.to_datetime(df[datetime_col], errors='coerce')
        df = df.dropna(subset=[datetime_col])
        df.set_index(datetime_col, inplace=True)

        # Get total consumption
        df['Usage_kW'] = pd.to_numeric(df['Usage_kW'], errors='coerce')
        total_power = df['Usage_kW'].dropna()

        # Get actual sub-metered data
        appliance_cols = [col for col in df.columns if col.endswith('_kW') and col != 'Usage_kW']

        if not appliance_cols:
            print("    ✗ No sub-metering available")
            continue

        # Map sub-metered columns to target appliances
        actual_appliances = {}
        for app_col in appliance_cols:
            normalized = normalize_appliance_name(app_col)
            if normalized in signatures.keys():
                df[app_col] = pd.to_numeric(df[app_col], errors='coerce')

                if normalized not in actual_appliances:
                    actual_appliances[normalized] = df[app_col].fillna(0)
                else:
                    # Multiple columns map to same appliance (e.g. AC_DR, AC_LR).
                    # Take element-wise max to avoid double-counting overlapping circuits.
                    actual_appliances[normalized] = actual_appliances[normalized].combine(df[app_col].fillna(0), max)

        if not actual_appliances:
            print("    ✗ No target appliances sub-metered")
            continue

        print(f"    Actual appliances: {list(actual_appliances.keys())}")

        # Apply NILM
        nilm_estimates = simple_disaggregation(total_power, signatures)

        # Compare NILM vs actual for each appliance
        for app_name in actual_appliances.keys():
            actual = actual_appliances[app_name]
            estimated = nilm_estimates[app_name]

            # Align indices
            common_idx = actual.index.intersection(estimated.index)
            actual_aligned = actual.loc[common_idx]
            estimated_aligned = estimated.loc[common_idx]

            if len(common_idx) < 100:
                continue

            # Calculate metrics
            mae = mean_absolute_error(actual_aligned, estimated_aligned)
            rmse = np.sqrt(mean_squared_error(actual_aligned, estimated_aligned))

            # R² (can be negative if model is worse than mean)
            r2 = r2_score(actual_aligned, estimated_aligned)

            # Mean Absolute Percentage Error (handle zeros)
            actual_nonzero = actual_aligned[actual_aligned > 0.01]
            estimated_nonzero = estimated_aligned[actual_aligned > 0.01]
            if len(actual_nonzero) > 0:
                mape = np.mean(np.abs((actual_nonzero - estimated_nonzero) / actual_nonzero)) * 100
            else:
                mape = np.nan

            # Energy accuracy (total kWh)
            actual_kwh = actual_aligned.sum() / 60  # Convert to kWh
            estimated_kwh = estimated_aligned.sum() / 60
            energy_error_pct = abs(actual_kwh - estimated_kwh) / actual_kwh * 100 if actual_kwh > 0 else np.nan

            # Correlation
            correlation = actual_aligned.corr(estimated_aligned)

            result = {
                'house': house_id,
                'appliance': app_name,
                'actual_mean_kW': actual_aligned.mean(),
                'estimated_mean_kW': estimated_aligned.mean(),
                'actual_total_kWh': actual_kwh,
                'estimated_total_kWh': estimated_kwh,
                'MAE_kW': mae,
                'RMSE_kW': rmse,
                'R2': r2,
                'MAPE_pct': mape,
                'energy_error_pct': energy_error_pct,
                'correlation': correlation,
                'samples': len(common_idx)
            }

            validation_results.append(result)

            print(f"    {app_name:12s}: MAE={mae:.3f} kW, R²={r2:.3f}, Energy Error={energy_error_pct:.1f}%")

    except Exception as e:
        print(f"    ✗ Error: {str(e)[:50]}")
        continue

# ==============================
# VALIDATION SUMMARY
# ==============================
print("\n" + "="*70)
print("3. VALIDATION SUMMARY")
print("="*70)

if validation_results:
    val_df = pd.DataFrame(validation_results)

    # Save results
    output_path = os.path.join(HOUSE_DIR, 'nilm_validation_results.csv')
    val_df.to_csv(output_path, index=False)
    print(f"\n✓ Validation results saved: {output_path}")

    # Overall metrics by appliance
    print(f"\nOverall Validation Metrics by Appliance:")
    print("-"*70)

    for app in signatures.keys():
        app_results = val_df[val_df['appliance'] == app]

        if len(app_results) == 0:
            print(f"\n{app}: No validation data")
            continue

        print(f"\n{app} ({len(app_results)} houses validated):")
        print(f"  Mean Absolute Error:     {app_results['MAE_kW'].mean():.3f} ± {app_results['MAE_kW'].std():.3f} kW")
        print(f"  Root Mean Squared Error: {app_results['RMSE_kW'].mean():.3f} ± {app_results['RMSE_kW'].std():.3f} kW")
        print(f"  R² Score:                {app_results['R2'].mean():.3f} ± {app_results['R2'].std():.3f}")
        print(f"  Energy Error:            {app_results['energy_error_pct'].mean():.1f} ± {app_results['energy_error_pct'].std():.1f}%")
        print(f"  Correlation:             {app_results['correlation'].mean():.3f} ± {app_results['correlation'].std():.3f}")

    # Overall summary
    print(f"\n" + "-"*70)
    print(f"Overall NILM Performance:")
    print(f"  Average MAE:         {val_df['MAE_kW'].mean():.3f} kW")
    print(f"  Average R²:          {val_df['R2'].mean():.3f}")
    print(f"  Average Energy Error: {val_df['energy_error_pct'].mean():.1f}%")
    print(f"  Average Correlation:  {val_df['correlation'].mean():.3f}")

    # Performance categories
    good_r2 = (val_df['R2'] > 0.5).sum()
    moderate_r2 = ((val_df['R2'] >= 0.3) & (val_df['R2'] <= 0.5)).sum()
    poor_r2 = (val_df['R2'] < 0.3).sum()

    print(f"\nPerformance Distribution (R² metric):")
    print(f"  Good (R² > 0.5):      {good_r2} / {len(val_df)} ({good_r2/len(val_df)*100:.1f}%)")
    print(f"  Moderate (0.3-0.5):   {moderate_r2} / {len(val_df)} ({moderate_r2/len(val_df)*100:.1f}%)")
    print(f"  Poor (< 0.3):         {poor_r2} / {len(val_df)} ({poor_r2/len(val_df)*100:.1f}%)")

else:
    print("\n⚠️ No validation results generated")

print("\n" + "="*70)
print("VALIDATION COMPLETE")
print("="*70)

# ==============================
# INTERPRETATION GUIDE
# ==============================
print("\n" + "="*70)
print("INTERPRETATION FOR YOUR PAPER")
print("="*70)

if validation_results:
    avg_r2 = val_df['R2'].mean()
    avg_mae = val_df['MAE_kW'].mean()
    avg_energy_err = val_df['energy_error_pct'].mean()

    print(f"\nHow to Report These Results:")
    print("-"*70)

    if avg_r2 > 0.6:
        print("✓ GOOD PERFORMANCE:")
        print("  'Simple event-based NILM achieved R²={avg_r2:.2f}, demonstrating")
        print("   reliable disaggregation for major appliances.'")
    elif avg_r2 > 0.3:
        print("⚠ MODERATE PERFORMANCE:")
        print(f"  'Simple event-based NILM achieved moderate accuracy (R²={avg_r2:.2f},")
        print(f"   MAE={avg_mae:.3f} kW) for major appliances. While limited by simple")
        print("   algorithm, it successfully augmented sub-metering coverage from 80.5%")
        print("   to 100% of households.'")
    else:
        print("⚠ LIMITED PERFORMANCE:")
        print(f"  'Simple event-based NILM showed limited accuracy (R²={avg_r2:.2f},")
        print(f"   Energy Error={avg_energy_err:.1f}%) due to algorithm simplicity and")
        print("   overlapping load signatures. Results used qualitatively to identify")
        print("   dominant appliances in non-metered households.'")

    print(f"\nKey Points for Discussion:")
    print("  1. NILM extended coverage to 8 houses without sub-metering")
    print("  2. Event-based approach is interpretable (shows which events matched)")
    print("  3. Limitations: 70% unknown loads indicate need for advanced methods")
    print("  4. Future work: Deep learning NILM (LSTM/GRU) for better accuracy")

    print(f"\nRecommended Usage in Paper:")
    print("  - PRIMARY: Use sub-metered data (410/514 outages, 79.8%)")
    print("  - SECONDARY: Use NILM for 8 houses qualitatively")
    print("  - REPORT: Validation metrics honestly (R²={avg_r2:.2f})")
    print("  - DISCUSS: Trade-off between simple/interpretable vs accurate/complex")

print("\n" + "="*70)

# ==================================================================
# NILM visualisations
# ==================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
import os

# ==============================
# CONFIGURATION
# ==============================
HOUSE_DIR = '../precon-house-1-42/'

# Data files
PHASE2_DATA = os.path.join(HOUSE_DIR, 'rebound_analysis_phase2_flagged.csv')
HIGH_QUALITY_DATA = os.path.join(HOUSE_DIR, 'rebound_analysis_phase2_highquality.csv')
NILM_ESTIMATES = os.path.join(HOUSE_DIR, 'nilm_estimates.csv')
NILM_VALIDATION = os.path.join(HOUSE_DIR, 'nilm_validation_results.csv')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (20, 14)
plt.rcParams['font.size'] = 9

# ==============================
# LOAD DATA
# ==============================
print("Loading Phase 2 data for comprehensive visualization...")

df = pd.read_csv(PHASE2_DATA, parse_dates=['outage_start', 'outage_end'])
df_hq = pd.read_csv(HIGH_QUALITY_DATA, parse_dates=['outage_start', 'outage_end'])

# Reconstruct derived columns if not persisted in the CSV
for _frame in [df, df_hq]:
    if 'season' not in _frame.columns:
        _frame['season'] = (_frame['outage_start'].dt.month % 12 // 3) + 1
    if 'hour_of_day' not in _frame.columns:
        _frame['hour_of_day'] = _frame['outage_start'].dt.hour
    if 'is_weekend' not in _frame.columns:
        _frame['is_weekend'] = _frame['outage_start'].dt.dayofweek >= 5
    if 'rebound_kWh_primary' not in _frame.columns and 'rebound_excess_kWh' in _frame.columns:
        _frame['rebound_kWh_primary'] = _frame['rebound_excess_kWh']

# Safe load for NILM output files (may not exist if NILM steps were skipped)
try:
    nilm_est = pd.read_csv(NILM_ESTIMATES)
except FileNotFoundError:
    print(f"Warning: {NILM_ESTIMATES} not found — NILM estimate plots will be skipped.")
    nilm_est = pd.DataFrame(columns=['AC_contribution_pct', 'Kitchen_contribution_pct',
                                      'Refrigerator_contribution_pct', 'UPS_contribution_pct',
                                      'Unknown_contribution_pct'])
try:
    nilm_val = pd.read_csv(NILM_VALIDATION)
except FileNotFoundError:
    print(f"Warning: {NILM_VALIDATION} not found — NILM validation plots will be skipped.")
    nilm_val = pd.DataFrame(columns=['appliance', 'MAE_kW', 'RMSE_kW', 'R2',
                                      'energy_error_pct', 'correlation'])

def _ensure_visualization_columns(frame, frame_hq):
    if 'season' not in frame.columns:
        frame['season'] = (frame['outage_start'].dt.month % 12 // 3) + 1
    if 'season' not in frame_hq.columns:
        frame_hq['season'] = (frame_hq['outage_start'].dt.month % 12 // 3) + 1
    if 'hour_of_day' not in frame.columns:
        frame['hour_of_day'] = frame['outage_start'].dt.hour
    if 'hour_of_day' not in frame_hq.columns:
        frame_hq['hour_of_day'] = frame_hq['outage_start'].dt.hour
    if 'is_weekend' not in frame.columns:
        frame['is_weekend'] = frame['outage_start'].dt.weekday >= 5
    if 'is_weekend' not in frame_hq.columns:
        frame_hq['is_weekend'] = frame_hq['outage_start'].dt.weekday >= 5
    if 'month' not in frame.columns:
        frame['month'] = frame['outage_start'].dt.month
    if 'month' not in frame_hq.columns:
        frame_hq['month'] = frame_hq['outage_start'].dt.month
    if 'top_appliance' not in frame.columns:
        frame['top_appliance'] = 'None'
    if 'top_appliance' not in frame_hq.columns:
        frame_hq['top_appliance'] = 'None'
    if 'rebound_kWh_primary' not in frame.columns:
        for alt in ['rebound_kWh_primary', 'rebound_excess_kWh', 'auc_trapezoid_kWh', 'rebound_kWh']:
            if alt in frame.columns:
                frame['rebound_kWh_primary'] = frame[alt]
                break
        else:
            frame['rebound_kWh_primary'] = pd.NA
    if 'rebound_kWh_primary' not in frame_hq.columns:
        for alt in ['rebound_kWh_primary', 'rebound_excess_kWh', 'auc_trapezoid_kWh', 'rebound_kWh']:
            if alt in frame_hq.columns:
                frame_hq['rebound_kWh_primary'] = frame_hq[alt]
                break
        else:
            frame_hq['rebound_kWh_primary'] = pd.NA
    return frame, frame_hq

df, df_hq = _ensure_visualization_columns(df, df_hq)

print(f"Loaded:")
print(f"  - {len(df)} total outages")
print(f"  - {len(df_hq)} high-quality outages")
print(f"  - {len(nilm_est)} NILM estimates")
print(f"  - {len(nilm_val)} validation records\n")

# ==============================
# FIGURE: PHASE 2 COMPREHENSIVE SUMMARY
# ==============================
print("Creating comprehensive Phase 2 summary figure...")

fig = plt.figure(figsize=(22, 24))
gs = GridSpec(
    4, 4,
    figure=fig,
    height_ratios=[1.2, 1.0, 1.0, 1.3],
    hspace=0.6,
    wspace=0.35
)

# ============================================================
# ROW 1: DATA COVERAGE & QUALITY
# ============================================================

# 1. Coverage Breakdown
ax1 = fig.add_subplot(gs[0, 0])
coverage_data = {
    'Sub-metered\n(Good 80-120%)': len(df_hq),
    'Sub-metered\n(Over-measured)': len(df[df['validation_category'] == 'over_measured']),
    'Sub-metered\n(Under-measured)': len(df[df['validation_category'] == 'under_measured']),
    'No Sub-metering\n(NILM applied)': len(df[df['validation_category'] == 'no_appliances']),
}

colors = ['#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']
wedges, texts, autotexts = ax1.pie(coverage_data.values(), labels=coverage_data.keys(),
                                    autopct='%1.1f%%', colors=colors, startangle=90,
                                    textprops={'fontsize': 8})
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(9)
ax1.set_title('Phase 2: Data Coverage Breakdown\n(n=514 outages)', fontweight='bold')

# 2. Validation Quality Distribution
ax2 = fig.add_subplot(gs[0, 1])
validation_stats = df[df['appliance_sum_validation'].notna()]['appliance_sum_validation']
ax2.hist(validation_stats, bins=30, alpha=0.7, edgecolor='black', color='steelblue')
ax2.axvline(100, color='red', linestyle='--', linewidth=2, label='Perfect (100%)')
ax2.axvline(80, color='orange', linestyle=':', linewidth=1.5, alpha=0.7, label='Good Range')
ax2.axvline(120, color='orange', linestyle=':', linewidth=1.5, alpha=0.7)
ax2.set_xlabel('Appliance Sum Validation (%)')
ax2.set_ylabel('Frequency')
ax2.set_title('Sub-Metering Validation Quality\n(Mean: 173.8%, Median: 55.3%)', fontweight='bold')
ax2.set_xlim(0, 400)
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)

# 3. House Quality Matrix
ax3 = fig.add_subplot(gs[0, 2])
house_quality = df.groupby('house').agg({
    'num_appliances': 'first',
    'validation_category': lambda x: (x == 'good').sum()
}).sort_values('num_appliances', ascending=False).head(15)

x = np.arange(len(house_quality))
bars = ax3.bar(x, house_quality['num_appliances'], alpha=0.7,
              color=['green' if house_quality.loc[h, 'validation_category'] > 0 else 'gray'
                     for h in house_quality.index])
ax3.set_xticks(x)
ax3.set_xticklabels(house_quality.index, rotation=45, ha='right', fontsize=8)
ax3.set_ylabel('Number of Appliances')
ax3.set_title('Top 15 Houses by Sub-Metering\n(Green = Has good validation)', fontweight='bold')
ax3.grid(True, alpha=0.3, axis='y')

# 4. Data Quality Summary Table
ax4 = fig.add_subplot(gs[0, 3])
ax4.axis('off')

summary_stats = [
    ['Metric', 'Value'],
    ['Total Outages', f"{len(df)}"],
    ['Houses', f"{df['house'].nunique()}"],
    ['', ''],
    ['Sub-Metering Coverage', ''],
    ['  With appliances', f"{(df['num_appliances'] > 0).sum()} ({(df['num_appliances'] > 0).mean()*100:.1f}%)"],
    ['  Good validation', f"{len(df_hq)} ({len(df_hq)/len(df)*100:.1f}%)"],
    ['  Over-measured', f"{(df['validation_category']=='over_measured').sum()} ({(df['validation_category']=='over_measured').mean()*100:.1f}%)"],
    ['  Under-measured', f"{(df['validation_category']=='under_measured').sum()} ({(df['validation_category']=='under_measured').mean()*100:.1f}%)"],
    ['  No sub-metering', f"{(df['validation_category']=='no_appliances').sum()} ({(df['validation_category']=='no_appliances').mean()*100:.1f}%)"],
]

table = ax4.table(cellText=summary_stats, cellLoc='left', loc='center',
                 colWidths=[0.65, 0.35])
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.8)

for i in range(len(summary_stats)):
    if i == 0 or i == 4:
        table[(i, 0)].set_facecolor('#4472C4')
        table[(i, 1)].set_facecolor('#4472C4')
        table[(i, 0)].set_text_props(weight='bold', color='white')
        table[(i, 1)].set_text_props(weight='bold', color='white')

ax4.set_title('Phase 2 Data Quality Summary', fontsize=11, fontweight='bold', pad=15)

# ============================================================
# ROW 2: WAVELET FEATURES (MOST ROBUST)
# ============================================================

# 5. Wavelet Detail Energy by Season
ax5 = fig.add_subplot(gs[1, 0])
season_names = {1: 'Winter', 2: 'Spring', 3: 'Summer', 4: 'Fall'}
if 'season' not in df.columns:
    df['season'] = (df['outage_start'].dt.month % 12 // 3) + 1
season_wavelet = df.groupby('season')['wavelet_detail_energy'].agg(['mean', 'std', 'count'])
season_labels = [season_names[s] for s in season_wavelet.index]
bars = ax5.bar(range(len(season_wavelet)), season_wavelet['mean'],
              yerr=season_wavelet['std'], capsize=5, alpha=0.7,
              color=['skyblue', 'lightgreen', 'gold', 'orange'], edgecolor='black')
ax5.set_xticks(range(len(season_wavelet)))
ax5.set_xticklabels(season_labels)
ax5.set_ylabel('Wavelet Detail Energy (Spikiness)')
ax5.set_title('Rebound Spikiness by Season\n(99.6% valid, robust feature)', fontweight='bold')
ax5.grid(True, alpha=0.3, axis='y')

for i, (label, row) in enumerate(season_wavelet.iterrows()):
    ax5.text(i, row['mean'] + row['std'] + 0.5, f"n={int(row['count'])}",
            ha='center', fontsize=8)

# 6. Wavelet Smoothness Distribution
ax6 = fig.add_subplot(gs[1, 1])
smoothness = df['wavelet_smoothness'].dropna()
ax6.hist(smoothness, bins=40, alpha=0.7, edgecolor='black', color='teal')
ax6.axvline(smoothness.median(), color='red', linestyle='--', linewidth=2,
            label=f'Median: {smoothness.median():.3f}')
ax6.set_xlabel('Wavelet Smoothness (0=spiky, 1=smooth)')
ax6.set_ylabel('Frequency')
ax6.set_title('Rebound Smoothness\n(High = Gradual recovery)', fontweight='bold')
ax6.legend()
ax6.grid(True, alpha=0.3)

# 7. Wavelet vs Rebound Magnitude
ax7 = fig.add_subplot(gs[1, 2])
valid_data = df[['wavelet_detail_energy', 'rebound_kWh_primary', 'season']].dropna()
valid_data = valid_data[valid_data['wavelet_detail_energy'] < valid_data['wavelet_detail_energy'].quantile(0.95)]
scatter = ax7.scatter(valid_data['wavelet_detail_energy'],
                     valid_data['rebound_kWh_primary'],
                     c=valid_data['season'], cmap='viridis', alpha=0.5, s=20)
ax7.set_xlabel('Wavelet Detail Energy (Spikiness)')
ax7.set_ylabel('Rebound Excess (kWh)')
ax7.set_title('Spikiness vs Rebound Magnitude\n(Color = Season)', fontweight='bold')
ax7.grid(True, alpha=0.3)
cbar = plt.colorbar(scatter, ax=ax7)
cbar.set_label('Season', fontsize=8)

# 8. Wavelet by Top Appliance
ax8 = fig.add_subplot(gs[1, 3])
top_apps = df['top_appliance'].value_counts().head(5).index
app_wavelet_data = []
app_labels = []
for app in top_apps:
    if app != 'None':
        app_data = df[df['top_appliance'] == app]['wavelet_detail_energy'].dropna()
        if len(app_data) > 0:
            app_wavelet_data.append(app_data)
            app_labels.append(f"{app}\n(n={len(app_data)})")

bp = ax8.boxplot(app_wavelet_data, tick_labels=app_labels, patch_artist=True) # Changed labels to tick_labels
for patch in bp['boxes']:
    patch.set_facecolor('mediumpurple')
    patch.set_alpha(0.7)
ax8.set_ylabel('Detail Energy (Spikiness)')
ax8.set_title('Spikiness by Dominant Appliance\n(Qualitative pattern)', fontweight='bold')
ax8.grid(True, alpha=0.3, axis='y')

# ============================================================
# ROW 3: APPLIANCE ANALYSIS (SUB-METERED)
# ============================================================

# 9. Top Appliance Frequency
ax9 = fig.add_subplot(gs[2, 0])
top_app_counts = df['top_appliance'].value_counts().head(8)
bars = ax9.barh(range(len(top_app_counts)), top_app_counts.values,
               color=plt.cm.Set3(np.linspace(0, 1, len(top_app_counts)))) # Corrected indentation
ax9.set_yticks(range(len(top_app_counts)))
ax9.set_yticklabels(top_app_counts.index)
ax9.set_xlabel('Number of Outages')
ax9.set_title('Most Frequent Dominant Appliances\n(From sub-metering, 79.8% coverage)', fontweight='bold')
ax9.grid(True, alpha=0.3, axis='x')

for i, v in enumerate(top_app_counts.values):
    ax9.text(v + 2, i, f'{v} ({v/len(df)*100:.1f}%)', va='center', fontsize=8)

# 10. High-Quality Appliance Contributions
ax10 = fig.add_subplot(gs[2, 1])
if len(df_hq) > 0 and 'top_appliance_contrib_pct' in df_hq.columns:
    hq_contrib = df_hq.groupby('top_appliance')['top_appliance_contrib_pct'].mean().sort_values(ascending=False).head(6)
    bars = ax10.barh(range(len(hq_contrib)), hq_contrib.values,
                    color=plt.cm.Set2(np.linspace(0, 1, len(hq_contrib))))
    ax10.set_yticks(range(len(hq_contrib)))
    ax10.set_yticklabels(hq_contrib.index)
    ax10.set_xlabel('Average Contribution (%)')
    ax10.set_title('Appliance Contribution (High-Quality)\n(n=312, 11.3% of data)', fontweight='bold')
    ax10.axvline(100, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax10.grid(True, alpha=0.3, axis='x')

    for i, v in enumerate(hq_contrib.values):
        ax10.text(v + 3, i, f'{v:.1f}%', va='center', fontsize=8)

# 11. Seasonal Appliance Patterns
ax11 = fig.add_subplot(gs[2, 2])
season_app = pd.crosstab(df['season'], df['top_appliance'])
top_apps_season = ['AC', 'Kitchen', 'UPS', 'Refrigerator']
season_app_subset = season_app[[col for col in top_apps_season if col in season_app.columns]]
season_app_subset.index = [season_names[i] for i in season_app_subset.index]
season_app_subset.plot(kind='bar', stacked=True, ax=ax11, colormap='Set3', alpha=0.8)
ax11.set_xlabel('Season')
ax11.set_ylabel('Number of Outages')
ax11.set_title('Dominant Appliance by Season\n(Qualitative patterns)', fontweight='bold')
ax11.legend(title='Appliance', fontsize=7, loc='upper left')
plt.setp(ax11.xaxis.get_majorticklabels(), rotation=45)
ax11.grid(True, alpha=0.3, axis='y')

# 12. Validation Quality Impact
ax12 = fig.add_subplot(gs[2, 3])
# Compare rebound metrics across validation categories
valid_categories = df['validation_category'].unique()
category_rebound = []
category_labels = []
colors_cat = {'good': 'green', 'under_measured': 'orange', 'over_measured': 'red', 'no_appliances': 'gray'}

for cat in ['good', 'under_measured', 'over_measured', 'no_appliances']:
    if cat in valid_categories:
        cat_data = df[df['validation_category'] == cat]['rebound_kWh_primary'].dropna()
        if len(cat_data) > 0:
            category_rebound.append(cat_data)
            category_labels.append(f"{cat.replace('_', ' ').title()}\n(n={len(cat_data)})")

bp = ax12.boxplot(category_rebound, tick_labels=category_labels, patch_artist=True) # Changed labels to tick_labels
for i, patch in enumerate(bp['boxes']):
    cat_name = list(colors_cat.keys())[i]
    patch.set_facecolor(colors_cat.get(cat_name, 'gray'))
    patch.set_alpha(0.7)

ax12.set_ylabel('Rebound Excess (kWh)')
ax12.set_title('Rebound by Validation Quality\n(Does quality affect findings?)', fontweight='bold')
ax12.grid(True, alpha=0.3, axis='y')
ax12.set_ylim(0, df['rebound_kWh_primary'].quantile(0.9))

# ============================================================
# ROW 4: NILM ANALYSIS & VALIDATION
# ============================================================

# 13. NILM Coverage
ax13 = fig.add_subplot(gs[3, 0])
nilm_contrib = nilm_est[['AC_contribution_pct', 'Kitchen_contribution_pct',
                         'Refrigerator_contribution_pct', 'UPS_contribution_pct',
                         'Unknown_contribution_pct']].mean()
nilm_contrib.index = ['AC', 'Kitchen', 'Refrigerator', 'UPS', 'Unknown']

colors_nilm = ['steelblue', 'coral', 'lightgreen', 'mediumpurple', 'gray']
wedges, texts, autotexts = ax13.pie(nilm_contrib.values, labels=nilm_contrib.index,
                                     autopct='%1.1f%%', colors=colors_nilm, startangle=90)
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(9)
ax13.set_title('NILM Appliance Attribution\n(8 houses, 70% unknown)', fontweight='bold')

# 14. NILM Validation Results
ax14 = fig.add_subplot(gs[3, 1])
if len(nilm_val) > 0:
    # Show validation metrics by appliance
    val_by_app = nilm_val.groupby('appliance').agg({
        'MAE_kW': 'mean',
        'R2': 'mean',
        'energy_error_pct': 'mean'
    }).sort_values('MAE_kW')

    x = np.arange(len(val_by_app))
    width = 0.25

    bars1 = ax14.bar(x - width, val_by_app['MAE_kW'], width, label='MAE (kW)', color='steelblue', alpha=0.7)
    ax14_twin = ax14.twinx()
    bars2 = ax14_twin.bar(x, -val_by_app['R2'], width, label='|R²|', color='coral', alpha=0.7)
    bars3 = ax14_twin.bar(x + width, val_by_app['energy_error_pct']/100, width, label='Energy Error (/100)', color='lightgreen', alpha=0.7)

    ax14.set_ylabel('MAE (kW)', color='steelblue')
    ax14_twin.set_ylabel('R² & Energy Error', color='coral')
    ax14.set_xlabel('Appliance')
    ax14.set_title('NILM Validation Metrics\n(Poor performance: R²=-0.63)', fontweight='bold')
    ax14.set_xticks(x)
    ax14.set_xticklabels(val_by_app.index, rotation=45)
    ax14.legend(loc='upper left', fontsize=7)
    ax14_twin.legend(loc='upper right', fontsize=7)
    ax14.grid(True, alpha=0.3, axis='y')
else:
    ax14.text(0.5, 0.5, 'No NILM\nValidation Data', ha='center', va='center',
             transform=ax14.transAxes, fontsize=12, fontweight='bold')

# 15. NILM Performance Summary
ax15 = fig.add_subplot(gs[3, 2])
ax15.axis('off')

nilm_summary = [
    ['NILM Performance', ''],
    ['Houses Processed', f"{len(nilm_est)}"],
    ['', ''],
    ['Validation Results (n=9)', ''],
    ['  Avg MAE', f"{nilm_val['MAE_kW'].mean():.3f} kW"],
    ['  Avg R²', f"{nilm_val['R2'].mean():.3f}"],
    ['  Avg Energy Error', f"{nilm_val['energy_error_pct'].mean():.1f}%"],
    ['  Avg Correlation', f"{nilm_val['correlation'].mean():.3f}"],
    ['', ''],
    ['Performance', ''],
    ['  Good (R²>0.5)', f"0 / 9 (0%)"],
    ['  Moderate (0.3-0.5)', f"0 / 9 (0%)"],
    ['  Poor (<0.3)', f"9 / 9 (100%)"],
    ['', ''],
    ['Interpretation', ''],
    ['Limited accuracy due to:', ''],
    ['• Simple algorithm', ''],
    ['• Overlapping signatures', ''],
    ['• 70% unknown loads', ''],
]

table = ax15.table(cellText=nilm_summary, cellLoc='left', loc='center',
                  colWidths=[0.65, 0.35])
table.auto_set_font_size(False)
table.set_fontsize(8)
table.scale(1, 1.3)

# Color rows
for i in [0, 3, 9, 14]:
    table[(i, 0)].set_facecolor('#e74c3c')
    table[(i, 1)].set_facecolor('#e74c3c')
    table[(i, 0)].set_text_props(weight='bold', color='white')
    table[(i, 1)].set_text_props(weight='bold', color='white')

ax15.set_title('NILM Summary & Limitations', fontsize=10, fontweight='bold', pad=15)

# 16. Phase 2 Conclusions
ax16 = fig.add_subplot(gs[3, 3])
ax16.axis('off')

conclusions = [
    ['Phase 2: Key Findings', ''],
    ['', ''],
    ['✓ ROBUST (99.6%)', ''],
    ['Wavelet features', ''],
    ['• Spikiness quantified', ''],
    ['• Seasonal patterns clear', ''],
    ['• Independent of metering', ''],
    ['', ''],
    ['✓ RELIABLE (79.8%)', ''],
    ['Sub-metered appliances', ''],
    ['• Qualitative patterns', ''],
    ['• 10 houses quantitative', ''],
    ['• UPS, Kitchen, AC top', ''],
    ['', ''],
    ['⚠ LIMITED (8 houses)', ''],
    ['NILM disaggregation', ''],
    ['• 70% unknown loads', ''],
    ['• R² = -0.63', ''],
    ['• Qualitative use only', ''],
    ['', ''],
    ['RECOMMENDATION', ''],
    ['Use wavelets + sub-metering', ''],
    ['Report NILM limitations', ''],
]

table = ax16.table(cellText=conclusions, cellLoc='left', loc='center',
                  colWidths=[0.6, 0.4])
table.auto_set_font_size(False)
table.set_fontsize(8)
table.scale(1, 1.15)

# Color key rows
key_rows = {0: '#2ecc71', 2: '#2ecc71', 8: '#3498db', 14: '#e74c3c', 20: '#f39c12'}
for row, color in key_rows.items():
    # Check if the cell exists before trying to style it
    if (row, 0) in table.get_celld():
        cell0 = table.get_celld()[(row, 0)]
        cell0.set_facecolor(color)
        cell0.set_text_props(weight='bold', color='white')

    # Check if a second column exists for this row in the data and in the table
    if len(conclusions[row]) > 1 and (row, 1) in table.get_celld():
        cell1 = table.get_celld()[(row, 1)]
        cell1.set_facecolor(color)
        cell1.set_text_props(weight='bold', color='white')

ax16.set_title('Phase 2 Conclusions & Recommendations', fontsize=10, fontweight='bold', pad=15)

# ============================================================
# FINAL FORMATTING
# ============================================================
plt.suptitle('Phase 2: Comprehensive Analysis Summary\nAppliance-Level Insights, Wavelet Features, and NILM Validation',
            fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0.04, 1, 0.96], h_pad=0.5, w_pad=0.5)
plt.savefig(_os.path.join(PLOTS_DIR, "sec3_appliance_fig_04.png"), dpi=150, bbox_inches="tight")
plt.close()  # free memory

print("\n" + "="*70)
print("PHASE 2 COMPREHENSIVE VISUALIZATION COMPLETE")
print("="*70)
print("\nThis figure provides:")
print("  Row 1: Data coverage and quality assessment")
print("  Row 2: Wavelet features (MOST ROBUST - 99.6% valid)")
print("  Row 3: Appliance analysis from sub-metering (79.8% coverage)")
print("  Row 4: NILM results and validation (honest assessment)")
print("\nFor your paper:")
print("  → Lead with wavelet features (novel + robust)")
print("  → Support with sub-metered appliance patterns (qualitative)")
print("  → Report NILM honestly (attempted, validated, limited)")
print("  → Discuss trade-offs between methods")
print("="*70)
