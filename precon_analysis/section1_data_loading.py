"""
SECTION 1: SETUP & DATA LOADING
Inventory of household CSV files, outage detection, baseline exploration.
"""

import pandas as pd
import numpy as np
import glob
import os
import matplotlib.pyplot as plt
from scipy import stats, integrate
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
from utils import (create_counterfactual_baseline, adaptive_rebound_window,
                   extract_shape_features, calculate_rebound_metrics,
                   compute_threshold)

import os as _os
PLOTS_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                          "..", "results", "plots", "section1_data_loading")
_os.makedirs(PLOTS_DIR, exist_ok=True)


household_dir = '../precon-house-1-42/'
house_files = glob.glob(os.path.join(household_dir, 'House*.csv'))

outage_summary = []
rebound_results = []

def plot_rebound_analysis(df, outage, pre_start, post_end, baseline, result, house_id, outage_idx):
    """Visualize rebound analysis."""
    try:
        # Extended window for visualization
        viz_start = pre_start - pd.Timedelta(hours=1)
        viz_end = post_end + pd.Timedelta(hours=1)
        viz_data = df.loc[viz_start:viz_end].copy()

        # Create figure
        fig, axes = plt.subplots(3, 1, figsize=(15, 12),
                                gridspec_kw={'height_ratios': [2, 1, 1]})

        # Upper plot: Consumption
        ax1 = axes[0]
        ax1.plot(viz_data.index, viz_data['Usage_kW_clean'],
                label='Consumption', linewidth=1.5, color='blue', alpha=0.8)

        # Highlight periods
        ax1.axvspan(outage['start'], outage['end'],
                   color='red', alpha=0.2, label='Outage')
        ax1.axvspan(pre_start, outage['start'],
                   color='green', alpha=0.1, label='Pre-outage')
        ax1.axvspan(outage['end'], post_end,
                   color='yellow', alpha=0.2, label='Post-outage analysis')

        # Baselines
        ax1.axhline(baseline, color='green', linestyle='--',
                   linewidth=2, label=f'Baseline ({baseline:.2f} kW)')
        ax1.axhline(baseline * 1.1, color='orange', linestyle=':',
                   alpha=0.7, label='110% Baseline')
        ax1.axhline(baseline * 1.2, color='red', linestyle=':',
                   alpha=0.7, label='120% Baseline')

        ax1.set_ylabel('Power (kW)')
        ax1.set_title(f'House {house_id} - Outage {outage_idx+1}\n'
                     f'Duration: {outage["duration_hours"]:.1f}h | '
                     f'Rebound: {result["rebound_excess_kWh"]:.2f} kWh ({result["rebound_percent"]:.0f}%)')
        ax1.legend(loc='upper left', fontsize=9)
        ax1.grid(True, alpha=0.3)

        # Middle plot: Excess consumption
        ax2 = axes[1]
        post_period = df.loc[outage['end']:post_end]
        excess = (post_period['Usage_kW_clean'] - baseline).clip(lower=0)

        ax2.fill_between(excess.index, 0, excess.values,
                        alpha=0.5, color='orange', label='Excess Consumption')
        ax2.plot(excess.index, excess.values, linewidth=1, color='darkorange')

        # Mark peak if found
        if not pd.isna(result['time_to_peak_min']) and result['time_to_peak_min'] > 0:
            peak_time = excess.index[0] + pd.Timedelta(minutes=result['time_to_peak_min'])
            if peak_time in excess.index:
                ax2.axvline(peak_time, color='red', linestyle='--', alpha=0.8,
                           label=f'Peak at {result["time_to_peak_min"]:.0f} min')
                ax2.plot(peak_time, excess.loc[peak_time], 'ro', markersize=8)

        ax2.set_ylabel('Excess Power (kW)')
        ax2.set_title('Excess Consumption Above Baseline')
        ax2.legend(loc='upper left', fontsize=9)
        ax2.grid(True, alpha=0.3)

        # Lower plot: Shape analysis
        ax3 = axes[2]

        # Plot normalized excess (relative to peak)
        if not pd.isna(result['peak_magnitude_ratio']) and result['peak_magnitude_ratio'] > 1:
            normalized_excess = excess / (baseline * (result['peak_magnitude_ratio'] - 1))
            ax3.plot(normalized_excess.index, normalized_excess.values,
                    linewidth=2, color='purple', label='Normalized Excess')

            # Add decay curve if available
            if not pd.isna(result['decay_half_life_hours']) and result['decay_half_life_hours'] < 100:
                decay_times = np.linspace(0, len(normalized_excess)-1, 100)
                decay_curve = np.exp(-decay_times / (result['decay_half_life_hours'] * 60))
                decay_index = normalized_excess.index[0] + pd.to_timedelta(decay_times, unit='m')
                ax3.plot(decay_index, decay_curve, 'r--', alpha=0.7,
                        label=f'Half-life: {result["decay_half_life_hours"]:.1f}h')

        ax3.set_xlabel('Time')
        ax3.set_ylabel('Normalized Excess')
        ax3.set_title('Rebound Shape Analysis')
        ax3.legend(loc='upper right', fontsize=9)
        ax3.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_name = f"sec1_data_loading_{house_id}_outage_{outage_idx+1:02d}_shape.png"
        plt.savefig(_os.path.join(PLOTS_DIR, plot_name), dpi=150, bbox_inches="tight")
        plt.close()  # free memory

    except Exception as e:
        print(f"    Plot error: {e}")


def get_typical_consumption(df, post_start, post_end, lookback_days=14):
    """
    Get median consumption at same hours on non-outage days
    in the previous lookback_days. Returns (median, std, n_days).
    """
    post_hours = pd.date_range(post_start, post_end, freq='1min').hour.unique()

    typical_values = []
    for days_back in range(1, lookback_days + 1):
        ref_start = post_start - pd.Timedelta(days=days_back)
        ref_end = post_end - pd.Timedelta(days=days_back)

        if ref_start < df.index.min():
            continue

        ref_data = df.loc[ref_start:ref_end, 'Usage_kW_clean']
        ref_outage = df.loc[ref_start:ref_end, 'in_outage']

        # Only use if this reference period had no outage
        if ref_outage.any():
            continue

        valid = ref_data.dropna()
        if len(valid) > 30:   # at least 30 minutes of valid data
            typical_values.append(valid.median())

    if len(typical_values) >= 3:
        return (
            np.median(typical_values),
            np.std(typical_values),
            len(typical_values)
        )

    return np.nan, np.nan, 0

# Main processing loop - limit to fewer houses for testing
plot_limit = 20  # Only plot first N houses
houses_plotted = 0

for file_idx, file in enumerate(house_files):  # Process first 10 houses for testing
    house_id = os.path.basename(file).replace('.csv', '')

    print(f"\n{'='*60}")
    print(f"Processing {house_id} ({file_idx+1}/{len(house_files)})")
    print(f"{'='*60}")

    try:
        # ---------------- Load ----------------
        df = pd.read_csv(file, parse_dates=['Date_Time'])
        df = df.sort_values('Date_Time').drop_duplicates('Date_Time')
        df.set_index('Date_Time', inplace=True)

        # ---------------- Reindex to 1-min ----------------
        full_index = pd.date_range(
            start=df.index.min(),
            end=df.index.max(),
            freq='1min'
        )
        df = df.reindex(full_index)
        df['Usage_kW'] = pd.to_numeric(df['Usage_kW'], errors='coerce')

        # Create clean copy for analysis
        df['Usage_kW_clean'] = df['Usage_kW'].copy()

        # ---------------- Outage Detection ----------------
        threshold_kw, threshold_source = compute_threshold(df['Usage_kW'])
        df['is_missing'] = df['Usage_kW'].isna() | (df['Usage_kW'] < threshold_kw)

        # Detect gaps
        df['gap_group'] = (df['is_missing'] != df['is_missing'].shift()).cumsum()

        df_reset = df.reset_index()

        gap_bounds = (
            df_reset[df_reset['is_missing']]
            .groupby('gap_group')
            .agg(
                start=('index', 'first'),
                end=('index', 'last')
            )
            .reset_index(drop=True)
        )

        if not gap_bounds.empty:
            gap_bounds['duration_min'] = (
                (gap_bounds['end'] - gap_bounds['start'])
                .dt.total_seconds() / 60 + 1
            )

            # Separate short and long gaps
            long_outages = gap_bounds[
                (gap_bounds['duration_min'] >= 60) &
                (gap_bounds['duration_min'] <= 4320)  # cap at 3 days (3*24*60)
            ].copy()

            if not long_outages.empty:
                long_outages['duration_hours'] = long_outages['duration_min'] / 60

                # Impute short gaps only
                df['Usage_kW_clean'] = df['Usage_kW_clean'].interpolate(method='linear', limit=59)

                # Flag outage periods
                df['in_outage'] = False
                for _, outage in long_outages.iterrows():
                    mask = (df.index >= outage['start']) & (df.index <= outage['end'])
                    df.loc[mask, 'in_outage'] = True
                    df.loc[mask, 'Usage_kW_clean'] = np.nan

                # ---------------- Rebound Analysis ----------------
                # Analyze only first 5 outages per house for testing
                outages_to_analyze = len(long_outages)

                for idx in range(outages_to_analyze):
                    outage = long_outages.iloc[idx]
                    outage_start = outage['start']
                    outage_end = outage['end']
                    outage_duration_hours = outage['duration_hours']

                    print(f"  Analyzing outage {idx+1}/{outages_to_analyze}: "
                          f"{outage_start} to {outage_end} ({outage_duration_hours:.1f}h)")

                    # Use medium window for main analysis
                    pre_hours = 4
                    max_post_hours = 8

                    # Define windows
                    pre_start = outage_start - pd.Timedelta(hours=pre_hours)
                    pre_end = outage_start
                    post_start = outage_end
                    post_end_initial = outage_end + pd.Timedelta(hours=max_post_hours)

                    # Ensure within bounds
                    pre_start = max(pre_start, df.index.min())
                    post_end_initial = min(post_end_initial, df.index.max())

                    # Extract data
                    pre_data = df.loc[pre_start:pre_end, 'Usage_kW_clean']
                    pre_data = pre_data[~df.loc[pre_start:pre_end, 'in_outage']]

                    post_data_initial = df.loc[post_start:post_end_initial, 'Usage_kW_clean']

                    if len(pre_data) < 10 or len(post_data_initial) < 10:
                        print(f"    Skipping: insufficient data (pre: {len(pre_data)}, post: {len(post_data_initial)})")
                        continue

                    # Calculate baseline
                    simple_baseline = pre_data.mean()
                    counterfactual_baseline, baseline_diagnostics = create_counterfactual_baseline(
                        df, outage_start, window_hours=pre_hours
                    )

                    # Use counterfactual if available, otherwise simple
                    if (not pd.isna(counterfactual_baseline) and
                        counterfactual_baseline > 0 and
                        not baseline_diagnostics['fallback']):

                        # Sanity check: counterfactual should not deviate >50% from simple
                        if simple_baseline > 0:
                            deviation = abs(counterfactual_baseline - simple_baseline) / simple_baseline
                        else:
                            deviation = np.inf

                        if deviation < 0.50:
                            baseline = counterfactual_baseline
                            baseline_type = 'counterfactual'
                        else:
                            baseline = simple_baseline
                            baseline_type = 'simple_cf_rejected'
                    else:
                        baseline = simple_baseline
                        baseline_type = 'simple'

                    if baseline < 0.01 or baseline > 5:
                        print(f"    Skipping: unrealistic baseline ({baseline:.2f} kW)")
                        continue

                    # Adaptive window
                    rebound_mask, adaptive_window_hours = adaptive_rebound_window(
                        post_data_initial, baseline,
                        min_window_hours=1,
                        max_window_hours=max_post_hours
                    )

                    if adaptive_window_hours > 0:
                        post_end = post_start + pd.Timedelta(hours=adaptive_window_hours)
                        post_end = min(post_end, df.index.max())
                        post_data = df.loc[post_start:post_end, 'Usage_kW_clean']
                        window_type = 'adaptive'
                    else:
                        post_data = post_data_initial
                        adaptive_window_hours = max_post_hours
                        window_type = 'fixed'

                    # Keep a common post-window end for downstream metrics and plots.
                    post_end = post_start + pd.Timedelta(hours=adaptive_window_hours)
                    post_end = min(post_end, df.index.max())

                    # ── Statistical rebound test ──────────────────────────────────────
                    # Compare post-outage consumption against household's typical
                    # consumption at the same hours on non-outage days (last 14 days)
                    typical_median, typical_std, n_ref_days = get_typical_consumption(
                        df, post_start, post_end
                    )

                    # Extract shape features
                    shape_features = extract_shape_features(
                        post_data, baseline, outage_duration_hours
                    )

                    # Calculate traditional metrics
                    excess_kW = (post_data - baseline).clip(lower=0)
                    rebound_excess_kWh = excess_kW.sum() * (1/60)  # kW to kWh
                    rebound_duration_hours = (post_data > baseline * 1.1).sum() / 60
                    peak_rebound_kW = excess_kW.max()
                    post_mean = post_data.mean()
                    rebound_ratio = post_mean / baseline if baseline > 0 else 0

                    # Compute time-of-day expected baseline for post window
                    # Match post-window start hour against same hour in historical data
                    post_expected_baseline, _ = create_counterfactual_baseline(
                        df, post_start,          # key change: use post_start, not outage_start
                        window_hours=adaptive_window_hours
                    )

                    # Use ToD-adjusted baseline for percent calculation
                    if not pd.isna(post_expected_baseline) and post_expected_baseline > 0.01:
                        rebound_percent = ((post_mean - post_expected_baseline) /
                                           post_expected_baseline * 100)
                    else:
                        rebound_percent = ((post_mean - baseline) / baseline * 100) if baseline > 0 else 0

                    if not np.isnan(typical_median) and typical_std > 0 and n_ref_days >= 3:
                        rebound_z_score = (post_mean - typical_median) / typical_std
                        rebound_percent_tod = ((post_mean - typical_median) / typical_median * 100
                                               ) if typical_median > 0 else np.nan
                        rebound_significant = rebound_z_score > 1.0  # >1 std above typical
                    else:
                        rebound_z_score = np.nan
                        rebound_percent_tod = np.nan
                        rebound_significant = np.nan
                        n_ref_days = 0

                    # Store results
                    result = {
                        'house': house_id,
                        'outage_idx': idx + 1,
                        'outage_start': outage_start,
                        'outage_end': outage_end,
                        'outage_duration_hours': outage_duration_hours,
                        'window_type': window_type,
                        'actual_window_hours': adaptive_window_hours,
                        'baseline_type': baseline_type,
                        'baseline_kW': baseline,
                        'pre_mean_kW': pre_data.mean(),
                        'counterfactual_baseline_kW': counterfactual_baseline,
                        'rebound_excess_kWh': rebound_excess_kWh,
                        'rebound_duration_hours': rebound_duration_hours,
                        'peak_rebound_kW': peak_rebound_kW,
                        'rebound_ratio': rebound_ratio,
                        'rebound_percent': rebound_percent_tod if not pd.isna(rebound_percent_tod) else rebound_percent,
                        'post_mean_kW': post_mean,
                        'pre_std_kW': pre_data.std(),
                        'post_std_kW': post_data.std(),
                        'typical_consumption_kW': typical_median,
                        'typical_std_kW': typical_std,
                        'n_reference_days': n_ref_days,
                        'rebound_z_score': rebound_z_score,
                        'rebound_percent_tod': rebound_percent_tod,
                        'rebound_significant': rebound_significant
                    }

                    # Add shape features
                    result.update(shape_features)

                    rebound_results.append(result)

                    # Plot if we haven't plotted too many
                    if houses_plotted < plot_limit:
                        plot_rebound_analysis(df, outage, pre_start, post_end,
                                            baseline, result, house_id, idx)
                        if idx == outages_to_analyze - 1:
                            houses_plotted += 1

                # Store outage summary
                outage_summary.append({
                    'house': house_id,
                    'threshold_kw': threshold_kw,          
                    'threshold_source': threshold_source,
                    'num_outages': len(long_outages),
                    'total_outage_hours': long_outages['duration_hours'].sum(),
                    'avg_outage_duration_hours': long_outages['duration_hours'].mean(),
                    'max_outage_duration_hours': long_outages['duration_hours'].max(),
                    'median_outage_duration_hours': long_outages['duration_hours'].median()
                })

                print(f"  Found {len(long_outages)} outages, analyzed {outages_to_analyze}")

    except Exception as e:
        print(f"  Error processing {house_id}: {e}")
        continue

# ---------------- Analysis and Reporting ----------------
print(f"\n{'='*60}")
print("ANALYSIS COMPLETE")
print(f"{'='*60}")

if rebound_results:
    rebound_df = pd.DataFrame(rebound_results)

    # Save detailed results
    output_path = os.path.join(household_dir, 'rebound_main.csv')
    rebound_df.to_csv(output_path, index=False)
    print(f"\n[OK] Detailed results saved to: {output_path}")

    # Basic statistics
    print(f"\nTotal outages analyzed: {len(rebound_df)}")
    print(f"Houses with rebound data: {rebound_df['house'].nunique()}")
    print(f"Baseline types: {rebound_df['baseline_type'].value_counts().to_dict()}")
    print(f"Negative rebound rate: {(rebound_df['rebound_percent'] < 0).mean() * 100:.1f}%")

    # Valid shape features
    valid_shape_features = rebound_df[['time_to_peak_min', 'peak_magnitude_ratio',
                                      'auc_trapezoid_kWh', 'decay_half_life_hours']].notna().sum()

    print("\nValid shape features (count):")
    for feature, count in valid_shape_features.items():
        print(f"  {feature}: {count} ({count/len(rebound_df)*100:.1f}%)")

    # Summary statistics for valid features
    print("\n=== Summary Statistics ===")

    if valid_shape_features['time_to_peak_min'] > 0:
        valid_times = rebound_df['time_to_peak_min'].dropna()
        print(f"Time to peak: {valid_times.mean():.1f} ± {valid_times.std():.1f} min "
              f"(range: {valid_times.min():.0f}-{valid_times.max():.0f} min)")

    if valid_shape_features['peak_magnitude_ratio'] > 0:
        valid_ratios = rebound_df['peak_magnitude_ratio'].dropna()
        print(f"Peak magnitude ratio: {valid_ratios.mean():.2f} ± {valid_ratios.std():.2f} "
              f"(range: {valid_ratios.min():.2f}-{valid_ratios.max():.2f})")

    if valid_shape_features['auc_trapezoid_kWh'] > 0:
        valid_auc = rebound_df['auc_trapezoid_kWh'].dropna()
        print(f"AUC (excess energy): {valid_auc.mean():.3f} ± {valid_auc.std():.3f} kWh "
              f"(range: {valid_auc.min():.3f}-{valid_auc.max():.3f} kWh)")

    # Top houses by rebound
    print("\n=== Top 10 Houses by Rebound Excess ===")
    top_houses = rebound_df.groupby('house').agg({
        'rebound_excess_kWh': 'mean',
        'rebound_percent': 'mean',
        'outage_idx': 'count'
    }).round(3)

    top_houses.columns = ['avg_rebound_kWh', 'avg_rebound_percent', 'outages_analyzed']
    top_houses = top_houses[top_houses['outages_analyzed'] >= 10]
    top_houses = top_houses.sort_values('avg_rebound_kWh', ascending=False).head(10)
    print(top_houses.to_string())

    # Correlation analysis
    print("\n=== Correlation Analysis ===")
    numeric_cols = rebound_df.select_dtypes(include=[np.number]).columns
    corr_vars = ['outage_duration_hours', 'rebound_excess_kWh',
                'rebound_percent', 'time_to_peak_min', 'auc_trapezoid_kWh']

    available_vars = [v for v in corr_vars if v in numeric_cols]

    if len(available_vars) > 1:
        corr_matrix = rebound_df[available_vars].corr()
        print("Correlation matrix:")
        print(corr_matrix.round(3).to_string())

        # Specific correlations of interest
        if 'outage_duration_hours' in available_vars and 'rebound_excess_kWh' in available_vars:
            corr = rebound_df['outage_duration_hours'].corr(rebound_df['rebound_excess_kWh'])
            print(f"\nOutage duration vs rebound excess correlation: {corr:.3f}")

    # Create comprehensive report
    report_path = os.path.join(household_dir, 'rebound_analysis_report.txt')
    with open(report_path, 'w') as f:
        f.write("REBOUND EFFECT ANALYSIS REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total houses processed: {len(house_files)}\n")
        f.write(f"Total outages analyzed: {len(rebound_df)}\n")
        f.write(f"Houses with rebound data: {rebound_df['house'].nunique()}\n\n")
        f.write(f"Baseline types: {rebound_df['baseline_type'].value_counts().to_dict()}\n")
        f.write(f"Negative rebound rate: {(rebound_df['rebound_percent'] < 0).mean() * 100:.1f}%\n\n")

        f.write("SUMMARY STATISTICS:\n")
        f.write("-" * 30 + "\n")
        f.write(f"Average rebound excess: {rebound_df['rebound_excess_kWh'].mean():.3f} kWh\n")
        f.write(f"Average rebound percentage: {rebound_df['rebound_percent'].mean():.1f}%\n")
        f.write(f"Average outage duration: {rebound_df['outage_duration_hours'].mean():.2f} hours\n")
        f.write(f"Counterfactual baseline used: {rebound_df['baseline_type'].value_counts().get('counterfactual', 0)} times\n")
        f.write(f"Adaptive window used: {rebound_df['window_type'].value_counts().get('adaptive', 0)} times\n\n")
        corr_dur_rebound = rebound_df['outage_duration_hours'].corr(rebound_df['rebound_excess_kWh'])
        f.write(f"Outage duration vs rebound correlation: {corr_dur_rebound:.3f}\n")
        f.write("Note: Near-zero correlation may reflect fixed post-window length masking true duration effect.\n\n")

        f.write("TOP 5 HOUSES BY REBOUND:\n")
        f.write("-" * 30 + "\n")
        for i, (house, row) in enumerate(top_houses.head(5).iterrows(), 1):
            f.write(f"{i}. {house}: {row['avg_rebound_kWh']:.2f} kWh ({row['avg_rebound_percent']:.0f}%)\n")

    print(f"\n[OK] Detailed report saved to: {report_path}")

else:
    print("\n[WARN] No rebound data found.")
    rebound_df = pd.DataFrame()
    top_houses = pd.DataFrame()

if outage_summary:
    outage_df = pd.DataFrame(outage_summary).sort_values('num_outages', ascending=False)
    print("\n=== Outage Summary (Top 20) ===")
    print(outage_df.head(20).to_string())

# Additional visualizations
if not rebound_df.empty and 'rebound_excess_kWh' in rebound_df.columns:
    # Create summary plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 1. Distribution of rebound excess
    ax1 = axes[0, 0]
    valid_excess = rebound_df['rebound_excess_kWh'].dropna()
    ax1.hist(valid_excess, bins=30, alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Rebound Excess (kWh)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Distribution of Rebound Excess Energy')
    ax1.grid(True, alpha=0.3)

    # 2. Rebound vs outage duration
    ax2 = axes[0, 1]
    ax2.scatter(rebound_df['outage_duration_hours'], rebound_df['rebound_excess_kWh'],
               alpha=0.5, s=20)
    ax2.set_xlabel('Outage Duration (hours)')
    ax2.set_ylabel('Rebound Excess (kWh)')
    ax2.set_title('Rebound vs Outage Duration')
    ax2.grid(True, alpha=0.3)

    # 3. Rebound percentage distribution
    ax3 = axes[1, 0]
    valid_percent = rebound_df['rebound_percent'].dropna()
    ax3.hist(valid_percent[valid_percent < 500], bins=30, alpha=0.7, edgecolor='black', color='orange')
    ax3.set_xlabel('Rebound Percentage (%)')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Distribution of Rebound Percentage (capped at 500%)')
    ax3.grid(True, alpha=0.3)

    # 4. Top houses by average rebound
    ax4 = axes[1, 1]
    top_10_houses = top_houses.head(10)
    bars = ax4.bar(range(len(top_10_houses)), top_10_houses['avg_rebound_kWh'])
    ax4.set_xlabel('House')
    ax4.set_ylabel('Average Rebound Excess (kWh)')
    ax4.set_title('Top 10 Houses by Average Rebound')
    ax4.set_xticks(range(len(top_10_houses)))
    ax4.set_xticklabels(top_10_houses.index, rotation=45, ha='right')
    ax4.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(_os.path.join(PLOTS_DIR, "sec1_data_loading_fig_03.png"), dpi=150, bbox_inches="tight")
    plt.close()  # free memory
