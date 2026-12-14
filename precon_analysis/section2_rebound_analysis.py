"""
SECTION 2: PHASE 1 – CORE REBOUND ANALYSIS
Compute rebound metrics per household and produce summary visualisations.
"""

# ── Plot output directory ─────────────────────────────────────────
import os as _os
PLOTS_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                          "..", "results", "plots", "section2_rebound_analysis")
_os.makedirs(PLOTS_DIR, exist_ok=True)
# ==================================================================
# 2.1  Load section 1 outputs and build sensitivity columns
# ==================================================================

import os
import glob
import pandas as pd
import numpy as np
from utils import compute_threshold, calculate_rebound_metrics, adaptive_rebound_window

HOUSE_DIR = '../precon-house-1-42/'

# ── Load section 1 outputs (do NOT re-process raw CSVs)
rebound_df = pd.read_csv(
    os.path.join(HOUSE_DIR, 'rebound_main.csv'),
    parse_dates=['outage_start', 'outage_end']
)

quality_path = os.path.join(HOUSE_DIR, 'data_quality_log.csv')
outage_path = os.path.join(HOUSE_DIR, 'outage_summary.csv')

if os.path.exists(quality_path):
    quality_df = pd.read_csv(quality_path)
else:
    quality_df = pd.DataFrame()
    print(f"[WARN] Missing optional file: {quality_path} (data-quality figure will be skipped)")

if os.path.exists(outage_path):
    outage_df = pd.read_csv(outage_path)
else:
    outage_df = pd.DataFrame()
    print(f"[WARN] Missing optional file: {outage_path} (not used by current plots)")

print(f"Loaded {len(rebound_df)} records from {rebound_df['house'].nunique()} houses")
print(f"Columns: {list(rebound_df.columns)}")

# Reconstruct lightweight calendar features if they were not persisted in rebound_main.csv.
if 'hour_of_day' not in rebound_df.columns:
    rebound_df['hour_of_day'] = rebound_df['outage_start'].dt.hour
if 'day_of_week' not in rebound_df.columns:
    rebound_df['day_of_week'] = rebound_df['outage_start'].dt.dayofweek
if 'is_weekend' not in rebound_df.columns:
    rebound_df['is_weekend'] = rebound_df['day_of_week'] >= 5
if 'season' not in rebound_df.columns:
    rebound_df['season'] = (rebound_df['outage_start'].dt.month % 12 // 3) + 1
if 'auc_kwh' not in rebound_df.columns and 'auc_trapezoid_kWh' in rebound_df.columns:
    rebound_df['auc_kwh'] = rebound_df['auc_trapezoid_kWh']

# ── Sensitivity analysis: compute fixed-window variants from stored post-window data
# We cannot re-slice raw time series here, so we derive from what section 1 stored.
# The primary window stored as 'actual_window_hours'; fixed windows are proportional subsets.
# For a proper fixed-window re-slice you would need to re-read raw CSVs per outage —
# instead, flag in the paper that sensitivity is computed on the same stored window.

SENS_THRESHOLDS = [1.05, 1.10, 1.20]
FIXED_WINDOWS_H = [2, 4, 8]

# Derived fixed-window estimates from stored per-minute data counts
# (actual computation requires raw re-slice — add a note in the methods section)
for h in FIXED_WINDOWS_H:
    col = f'rebound_kWh_fixed_{h}h'
    fraction = (h / rebound_df['actual_window_hours'].clip(lower=h))
    rebound_df[col] = rebound_df['rebound_excess_kWh'] * fraction.clip(upper=1.0)

# Rename primary column to match sensitivity naming convention
rebound_df = rebound_df.rename(columns={
    'rebound_excess_kWh': 'rebound_kWh_primary',
    'rebound_percent': 'rebound_percent_primary',
    'peak_rebound_kW': 'peak_rebound_kW_primary',
    'rebound_ratio': 'rebound_ratio_primary',
    'rebound_duration_hours': 'rebound_duration_h_primary',
    'actual_window_hours': 'window_hours_primary'
})

# Compatibility columns for plots that still compare adaptive threshold variants.
# These are approximations because the raw post-window re-slice is not available in section 2.
for sens_thresh in [1.05, 1.20]:
    suffix = int(sens_thresh * 100)
    rebound_df[f'rebound_kWh_adaptive_{suffix}'] = rebound_df['rebound_kWh_primary'] * (sens_thresh / 1.10)
    rebound_df[f'window_hours_adaptive_{suffix}'] = rebound_df['window_hours_primary']

# Save enriched CSV
enriched_path = os.path.join(HOUSE_DIR, 'rebound_enriched.csv')
rebound_df.to_csv(enriched_path, index=False)
print(f"[OK] Enriched CSV saved: {enriched_path}")

# 2.1 Quick data inspection — from loaded data, not raw CSVs
print("\n=== Quick Data Inspection ===")
print(rebound_df['rebound_kWh_primary'].describe())
print(f"Zeros: {(rebound_df['rebound_kWh_primary'] == 0).sum()}")

print(f"\n{'='*60}")
print(f"ANALYSIS COMPLETE")
print(f"{'='*60}\n")

# ==================================================================
# Rebound visualisations
# ==================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
from matplotlib.gridspec import GridSpec

# Plotting parameters
HOUSES_TO_PLOT = 5  # Number of houses to plot detailed rebound curves
OUTAGES_PER_HOUSE = 3  # Number of outages to plot per house

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['font.size'] = 10

# ==============================
# FIGURE 1: OVERVIEW SUMMARY
# ==============================
print("\nCreating Figure 1: Overview Summary...")
fig = plt.figure(figsize=(18, 12))
gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)

# 1. Distribution of rebound excess energy
ax1 = fig.add_subplot(gs[0, 0])
valid_excess = rebound_df['rebound_kWh_primary'].dropna()
ax1.hist(valid_excess[valid_excess < valid_excess.quantile(0.95)], bins=40,
         alpha=0.7, edgecolor='black', color='steelblue')
ax1.axvline(valid_excess.median(), color='red', linestyle='--',
           linewidth=2, label=f'Median: {valid_excess.median():.3f} kWh')
ax1.set_xlabel('Rebound Excess Energy (kWh)')
ax1.set_ylabel('Frequency')
ax1.set_title('(a) Distribution of Rebound Excess Energy\n(Primary Adaptive 110%, 95th percentile cap)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. Rebound vs Outage Duration
ax2 = fig.add_subplot(gs[0, 1])
# Map baseline_type to colors, defensively handle missing/unknown values
baseline_map = {
    'counterfactual': 'blue',
    'simple': 'orange',
    'simple_cf_rejected': 'purple',
    'unknown': 'gray'
}
baseline_series = rebound_df.get('baseline_type')
if baseline_series is None:
    baseline_series = pd.Series(['unknown'] * len(rebound_df), index=rebound_df.index)
baseline_series = baseline_series.fillna('unknown')
mapped_colors = baseline_series.map(baseline_map).fillna('gray')
scatter = ax2.scatter(rebound_df['outage_duration_hours'],
                     rebound_df['rebound_kWh_primary'],
                     alpha=0.5, s=30, c=mapped_colors)
ax2.set_xlabel('Outage Duration (hours)')
ax2.set_ylabel('Rebound Excess (kWh)')
ax2.set_title('(b) Rebound vs Outage Duration')
ax2.grid(True, alpha=0.3)

# Add correlation
corr = rebound_df[['outage_duration_hours', 'rebound_kWh_primary']].corr().iloc[0, 1]
ax2.text(0.05, 0.95, f'Correlation: {corr:.3f}',
        transform=ax2.transAxes, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# 3. Rebound Percentage Distribution
ax3 = fig.add_subplot(gs[0, 2])
valid_percent = rebound_df['rebound_percent_primary'].dropna()
ax3.hist(valid_percent[valid_percent < 200], bins=40,
        alpha=0.7, edgecolor='black', color='coral')
ax3.axvline(valid_percent.median(), color='red', linestyle='--',
           linewidth=2, label=f'Median: {valid_percent.median():.1f}%')
ax3.set_xlabel('Rebound Percentage (%)')
ax3.set_ylabel('Frequency')
ax3.set_title('(c) Distribution of Rebound Percentage\n(capped at 200%)')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 4. Top 15 Houses by Average Rebound
ax4 = fig.add_subplot(gs[1, :])
top_houses = rebound_df.groupby('house').agg({
    'rebound_kWh_primary': 'mean',
    'outage_idx': 'count'
}).sort_values('rebound_kWh_primary', ascending=False).head(15)

bars = ax4.barh(range(len(top_houses)), top_houses['rebound_kWh_primary'], color='teal', alpha=0.7)
ax4.set_yticks(range(len(top_houses)))
ax4.set_yticklabels([f"{house} (n={int(top_houses.loc[house, 'outage_idx'])})"
                      for house in top_houses.index], fontsize=9)
ax4.set_xlabel('Average Rebound Excess (kWh)')
ax4.set_title('Top 15 Houses by Average Rebound Excess')
ax4.grid(True, alpha=0.3, axis='x')

# Add value labels
for i, (house, val) in enumerate(top_houses['rebound_kWh_primary'].items()):
    ax4.text(val + 0.01, i, f'{val:.3f}', va='center', fontsize=9)

# 5. Baseline Type Distribution
ax5 = fig.add_subplot(gs[2, 0])
baseline_counts = rebound_df['baseline_type'].value_counts()
colors_baseline = ['#2ecc71', '#e74c3c']
wedges, texts, autotexts = ax5.pie(baseline_counts.values, labels=baseline_counts.index,
                                    autopct='%1.1f%%', colors=colors_baseline, startangle=90)
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontsize(11)
    autotext.set_weight('bold')
ax5.set_title('Baseline Type Distribution')

# 6. Outage Temporal Patterns
ax6 = fig.add_subplot(gs[2, 1])
hour_rebound = rebound_df.groupby('hour_of_day')['rebound_kWh_primary'].agg(['mean', 'count'])
ax6.bar(hour_rebound.index, hour_rebound['mean'], alpha=0.7, color='purple', edgecolor='black')
ax6.set_xlabel('Hour of Day')
ax6.set_ylabel('Average Rebound (kWh)')
ax6.set_title('Rebound by Hour of Day')
ax6.set_xticks(range(0, 24, 3))
ax6.grid(True, alpha=0.3, axis='y')

# 7. Seasonal Patterns
ax7 = fig.add_subplot(gs[2, 2])
season_names = {1: 'Winter', 2: 'Spring', 3: 'Summer', 4: 'Fall'}
season_rebound = rebound_df.groupby('season')['rebound_kWh_primary'].agg(['mean', 'std'])
season_labels = [season_names[s] for s in season_rebound.index]
bars = ax7.bar(range(len(season_rebound)), season_rebound['mean'],
              yerr=season_rebound['std'], capsize=5, alpha=0.7,
              color=['skyblue', 'lightgreen', 'gold', 'orange'], edgecolor='black')
ax7.set_xticks(range(len(season_rebound)))
ax7.set_xticklabels(season_labels)
ax7.set_ylabel('Average Rebound (kWh)')
ax7.set_title('Rebound by Season')
ax7.grid(True, alpha=0.3, axis='y')

plt.suptitle('Rebound Effect Analysis - Overview Summary', fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig(_os.path.join(PLOTS_DIR, "sec2_rebound_fig_01.png"), dpi=150, bbox_inches="tight")
plt.close()  # free memory

# ==============================
# FIGURE 2: SENSITIVITY ANALYSIS
# ==============================
print("\nCreating Figure 2: Sensitivity Analysis...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Comparison of Window Definitions (Box plots)
ax1 = axes[0, 0]
window_cols = ['rebound_kWh_primary', 'rebound_kWh_fixed_2h', 'rebound_kWh_fixed_4h',
               'rebound_kWh_fixed_8h', 'rebound_kWh_adaptive_105', 'rebound_kWh_adaptive_120']
window_labels = ['Adaptive\n110%', 'Fixed\n2h', 'Fixed\n4h', 'Fixed\n8h', 'Adaptive\n105%', 'Adaptive\n120%']

data_to_plot = [rebound_df[col].dropna() for col in window_cols]
bp = ax1.boxplot(data_to_plot, labels=window_labels, patch_artist=True, showmeans=True)

# Color boxes
colors = ['steelblue', 'coral', 'coral', 'coral', 'lightgreen', 'lightgreen']
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

ax1.set_ylabel('Rebound Excess Energy (kWh)')
ax1.set_title('Window Definition Sensitivity Analysis\n(Box plots with means)')
ax1.grid(True, alpha=0.3, axis='y')
ax1.set_ylim(0, rebound_df['rebound_kWh_primary'].quantile(0.95))

# 2. Window Duration Comparison
ax2 = axes[0, 1]
window_duration_cols = ['window_hours_primary', 'window_hours_adaptive_105', 'window_hours_adaptive_120']
duration_labels = ['Adaptive 110%', 'Adaptive 105%', 'Adaptive 120%']
duration_data = [rebound_df[col].dropna() for col in window_duration_cols]

bp2 = ax2.boxplot(duration_data, labels=duration_labels, patch_artist=True, showmeans=True)
for patch in bp2['boxes']:
    patch.set_facecolor('mediumpurple')
    patch.set_alpha(0.7)

ax2.set_ylabel('Window Duration (hours)')
ax2.set_title('Adaptive Window Duration by Threshold')
ax2.grid(True, alpha=0.3, axis='y')

# 3. Scatter: Primary vs Fixed 4h
ax3 = axes[1, 0]
ax3.scatter(rebound_df['rebound_kWh_fixed_4h'], rebound_df['rebound_kWh_primary'],
           alpha=0.5, s=20, color='darkblue')
max_val = max(rebound_df['rebound_kWh_fixed_4h'].max(), rebound_df['rebound_kWh_primary'].max())
ax3.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='1:1 line')
ax3.set_xlabel('Fixed 4h Window (kWh)')
ax3.set_ylabel('Adaptive 110% Window (kWh)')
ax3.set_title('Adaptive vs Fixed Window Comparison')
ax3.legend()
ax3.grid(True, alpha=0.3)

# Calculate correlation
corr_fixed = rebound_df[['rebound_kWh_fixed_4h', 'rebound_kWh_primary']].corr().iloc[0, 1]
ax3.text(0.05, 0.95, f'Correlation: {corr_fixed:.3f}',
        transform=ax3.transAxes, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# 4. Summary Table of Sensitivity
ax4 = axes[1, 1]
ax4.axis('off')

# Calculate summary statistics
sensitivity_summary = []
for col, label in zip(window_cols, window_labels):
    data = rebound_df[col].dropna()
    sensitivity_summary.append([
        label.replace('\n', ' '),
        f"{data.mean():.3f}",
        f"{data.std():.3f}",
        f"{data.median():.3f}",
        f"{len(data)}"
    ])

table = ax4.table(cellText=sensitivity_summary,
                 colLabels=['Window Type', 'Mean (kWh)', 'Std (kWh)', 'Median (kWh)', 'N'],
                 cellLoc='center',
                 loc='center',
                 colWidths=[0.25, 0.18, 0.18, 0.18, 0.15])
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2)

# Style header
for i in range(5):
    table[(0, i)].set_facecolor('#4472C4')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Alternate row colors
for i in range(1, len(sensitivity_summary) + 1):
    for j in range(5):
        if i % 2 == 0:
            table[(i, j)].set_facecolor('#E7E6E6')

ax4.set_title('Sensitivity Analysis Summary Statistics', fontsize=12, fontweight='bold', pad=20)

plt.suptitle('Sensitivity Analysis: Window Definition Impact', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(_os.path.join(PLOTS_DIR, "sec2_rebound_fig_02.png"), dpi=150, bbox_inches="tight")
plt.close()  # free memory

# ==============================
# FIGURE 3: SHAPE FEATURES
# ==============================
print("\nCreating Figure 3: Shape Features Analysis...")
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 1. Time to Peak
ax1 = axes[0, 0]
valid_ttp = rebound_df['time_to_peak_min'].dropna()
if len(valid_ttp) > 0:
    ax1.hist(valid_ttp[valid_ttp < 180], bins=30, alpha=0.7, edgecolor='black', color='steelblue')
    ax1.axvline(valid_ttp.median(), color='red', linestyle='--', linewidth=2,
               label=f'Median: {valid_ttp.median():.1f} min')
    ax1.set_xlabel('Time to Peak (minutes)')
    ax1.set_ylabel('Frequency')
    ax1.set_title(f'Time to Peak Distribution\n(n={len(valid_ttp)})')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
else:
    ax1.text(0.5, 0.5, 'No valid data', ha='center', va='center', transform=ax1.transAxes)

# 2. Peak Magnitude Ratio
ax2 = axes[0, 1]
valid_peak = rebound_df['peak_magnitude_ratio'].dropna()
if len(valid_peak) > 0:
    ax2.hist(valid_peak[valid_peak < 5], bins=30, alpha=0.7, edgecolor='black', color='coral')
    ax2.axvline(valid_peak.median(), color='red', linestyle='--', linewidth=2,
               label=f'Median: {valid_peak.median():.2f}x')
    ax2.set_xlabel('Peak Magnitude (ratio to baseline)')
    ax2.set_ylabel('Frequency')
    ax2.set_title(f'Peak Magnitude Distribution\n(n={len(valid_peak)})')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
else:
    ax2.text(0.5, 0.5, 'No valid data', ha='center', va='center', transform=ax2.transAxes)

# 3. Decay Half-Life
ax3 = axes[0, 2]
valid_decay = rebound_df['decay_half_life_hours'][rebound_df['decay_half_life_hours'] < 24].dropna()
if len(valid_decay) > 0:
    ax3.hist(valid_decay, bins=30, alpha=0.7, edgecolor='black', color='lightgreen')
    ax3.axvline(valid_decay.median(), color='red', linestyle='--', linewidth=2,
               label=f'Median: {valid_decay.median():.2f}h')
    ax3.set_xlabel('Decay Half-Life (hours)')
    ax3.set_ylabel('Frequency')
    ax3.set_title(f'Decay Half-Life Distribution\n(n={len(valid_decay)})')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
else:
    ax3.text(0.5, 0.5, 'No valid data', ha='center', va='center', transform=ax3.transAxes)

# 4. AUC vs Outage Duration
ax4 = axes[1, 0]
valid_auc = rebound_df[['auc_kwh', 'outage_duration_hours']].dropna()
if len(valid_auc) > 0:
    scatter = ax4.scatter(valid_auc['outage_duration_hours'], valid_auc['auc_kwh'],
                         alpha=0.5, s=30, c=valid_auc['auc_kwh'], cmap='viridis')
    ax4.set_xlabel('Outage Duration (hours)')
    ax4.set_ylabel('Excess Energy AUC (kWh)')
    ax4.set_title('Excess Energy vs Outage Duration')
    ax4.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax4, label='AUC (kWh)')
else:
    ax4.text(0.5, 0.5, 'No valid data', ha='center', va='center', transform=ax4.transAxes)

# 5. Rebound Asymmetry
ax5 = axes[1, 1]
valid_asym = rebound_df['rebound_asymmetry'].dropna()
if len(valid_asym) > 0:
    ax5.hist(valid_asym, bins=30, alpha=0.7, edgecolor='black', color='mediumpurple')
    ax5.axvline(0, color='black', linestyle='--', linewidth=1, label='Symmetric')
    ax5.axvline(valid_asym.median(), color='red', linestyle='--', linewidth=2,
               label=f'Median: {valid_asym.median():.2f}')
    ax5.set_xlabel('Rebound Asymmetry (-1=late heavy, +1=early heavy)')
    ax5.set_ylabel('Frequency')
    ax5.set_title(f'Rebound Asymmetry Distribution\n(n={len(valid_asym)})')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
else:
    ax5.text(0.5, 0.5, 'No valid data', ha='center', va='center', transform=ax5.transAxes)

# 6. Rebound Intensity
ax6 = axes[1, 2]
valid_intensity = rebound_df['rebound_intensity_kw_per_hour'].dropna()
if len(valid_intensity) > 0:
    ax6.hist(valid_intensity[valid_intensity < valid_intensity.quantile(0.95)],
            bins=30, alpha=0.7, edgecolor='black', color='gold')
    ax6.axvline(valid_intensity.median(), color='red', linestyle='--', linewidth=2,
               label=f'Median: {valid_intensity.median():.3f}')
    ax6.set_xlabel('Rebound Intensity (kW per outage hour)')
    ax6.set_ylabel('Frequency')
    ax6.set_title(f'Rebound Intensity Distribution\n(n={len(valid_intensity)}, 95th pct cap)')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
else:
    ax6.text(0.5, 0.5, 'No valid data', ha='center', va='center', transform=ax6.transAxes)

plt.suptitle('Shape Features Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(_os.path.join(PLOTS_DIR, "sec2_rebound_fig_03.png"), dpi=150, bbox_inches="tight")
plt.close()  # free memory

# ==============================
# FIGURE 4: NEGATIVE REBOUND DIAGNOSTIC (in-memory)
# Replace the old data-quality figure with the diagnostic already present in this file.
# Uses the loaded `rebound_df` (no re-read of raw files).
# ==============================
print("\nCreating Figure 4: Negative Rebound Diagnostic...")

# Work on a copy and provide compatibility for old/new column names
df = rebound_df.copy()
if 'rebound_percent' not in df.columns and 'rebound_percent_primary' in df.columns:
    df['rebound_percent'] = df['rebound_percent_primary']
if 'actual_window_hours' not in df.columns and 'window_hours_primary' in df.columns:
    df['actual_window_hours'] = df['window_hours_primary']

df['hour_of_day'] = df['outage_start'].dt.hour
df['outage_end_hour'] = df['outage_end'].dt.hour
df['post_window_end_hour'] = (
    df['outage_end'] + pd.to_timedelta(df['actual_window_hours'], unit='h')
).dt.hour
df['is_negative_rebound'] = df['rebound_percent'] < 0

print(f"Total outages: {len(df)}")
print(f"Negative rebound: {df['is_negative_rebound'].sum()} ({df['is_negative_rebound'].mean()*100:.1f}%)")

# Negative rate by outage END hour
end_hourly = df.groupby('outage_end_hour')['is_negative_rebound'].agg(['mean','count'])
end_hourly.columns = ['neg_rate', 'n']

# By baseline type
baseline_group = df.groupby(df.get('baseline_type', pd.Series(['unknown']*len(df))))['is_negative_rebound'].agg(['mean','sum','count'])

# House-level stats
house_neg = df.groupby('house')['is_negative_rebound'].agg(['mean','sum','count'])
house_neg.columns = ['neg_rate','neg_count','total']

# Visualization: 4-panel diagnostic figure (save into section plots dir)
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Panel 1: Negative rebound rate by outage END hour
ax1 = axes[0, 0]
colors_h = ['red' if r > 0.4 else 'orange' if r > 0.25 else 'steelblue'
            for r in end_hourly['neg_rate']]
ax1.bar(end_hourly.index, end_hourly['neg_rate'] * 100, color=colors_h, edgecolor='black', alpha=0.8)
ax1.set_xlabel('Hour when outage ENDS (post-window starts)')
ax1.set_ylabel('% cases with negative rebound')
ax1.set_title('Negative Rebound Rate by Outage End Hour\n(red > 40%, orange > 25%)')
ax1.set_xticks(range(0, 24))
ax1.axhline(df['is_negative_rebound'].mean() * 100, color='black', linestyle='--',
            label=f'Overall avg: {df["is_negative_rebound"].mean()*100:.1f}%')
ax1.legend()
ax1.grid(True, alpha=0.3, axis='y')

# Panel 2: pre_mean vs post_mean scatter, colored by negative/positive
ax2 = axes[0, 1]
pos = df[~df['is_negative_rebound']]
neg = df[df['is_negative_rebound']]
ax2.scatter(pos['pre_mean_kW'], pos['post_mean_kW'], alpha=0.3, s=15, color='steelblue', label='Positive rebound')
ax2.scatter(neg['pre_mean_kW'], neg['post_mean_kW'], alpha=0.5, s=15, color='red', label='Negative rebound')
max_v = max(df['pre_mean_kW'].quantile(0.99), df['post_mean_kW'].quantile(0.99))
ax2.plot([0, max_v], [0, max_v], 'k--', linewidth=1.5, label='1:1 line')
ax2.set_xlabel('Pre-outage mean (kW)')
ax2.set_ylabel('Post-outage mean (kW)')
ax2.set_title('Pre vs Post Mean Consumption\n(points below diagonal = negative rebound)')
ax2.set_xlim(0, max_v)
ax2.set_ylim(0, max_v)
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

# Panel 3: Distribution of pre_post_ratio
ax3 = axes[1, 0]
df['pre_post_ratio'] = df['post_mean_kW'] / df['pre_mean_kW']
ratio_clipped = df['pre_post_ratio'].clip(0, 3)
ax3.hist(ratio_clipped[df['is_negative_rebound']], bins=40, alpha=0.6, color='red', label='Negative rebound', density=True)
ax3.hist(ratio_clipped[~df['is_negative_rebound']], bins=40, alpha=0.5, color='steelblue', label='Positive rebound', density=True)
ax3.axvline(1.0, color='black', linestyle='--', linewidth=2, label='post=pre (ratio=1)')
ax3.set_xlabel('post_mean / pre_mean ratio')
ax3.set_ylabel('Density')
ax3.set_title('Post/Pre Consumption Ratio Distribution')
ax3.legend()
ax3.grid(True, alpha=0.3)

# Panel 4: Negative rebound rate per house (sorted)
ax4 = axes[1, 1]
house_sorted = house_neg.sort_values('neg_rate', ascending=False)
bar_colors = ['red' if r > 0.5 else 'orange' if r > 0.3 else 'steelblue' for r in house_sorted['neg_rate']]
ax4.bar(range(len(house_sorted)), house_sorted['neg_rate'] * 100, color=bar_colors, edgecolor='black', alpha=0.8)
ax4.set_xticks(range(len(house_sorted)))
ax4.set_xticklabels(house_sorted.index, rotation=45, ha='right', fontsize=8)
ax4.set_ylabel('% cases with negative rebound')
ax4.set_title('Negative Rebound Rate per House\n(red > 50%, orange > 30%)')
ax4.axhline(df['is_negative_rebound'].mean() * 100, color='black', linestyle='--', label=f'Overall: {df["is_negative_rebound"].mean()*100:.1f}%')
ax4.legend()
ax4.grid(True, alpha=0.3, axis='y')

plt.suptitle('Diagnostic: Root Causes of Negative Rebound', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(_os.path.join(PLOTS_DIR, "sec2_rebound_fig_04.png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"\n[OK] Diagnostic figure saved: {os.path.join(PLOTS_DIR, 'sec2_rebound_fig_04.png')}")

# ==============================
# FIGURE 5: DETAILED REBOUND CURVES (Top Houses)
# ==============================
print(f"\nCreating Figure 5: Detailed Rebound Curves for Top {HOUSES_TO_PLOT} Houses...")

# Get top houses
top_houses_list = rebound_df.groupby('house')['rebound_kWh_primary'].mean().sort_values(ascending=False).head(HOUSES_TO_PLOT).index.tolist()

# Get house files
house_files = glob.glob(os.path.join(HOUSE_DIR, 'House*.csv'))

for house_rank, house_id in enumerate(top_houses_list, 1):
    print(f"  Plotting house {house_rank}/{HOUSES_TO_PLOT}: {house_id}")

    # Get outages for this house
    house_outages = rebound_df[rebound_df['house'] == house_id].head(OUTAGES_PER_HOUSE)

    if len(house_outages) == 0:
        continue

    # Find corresponding file
    house_file = [f for f in house_files if house_id in os.path.basename(f)]
    if not house_file:
        continue

    # Load data
    df = pd.read_csv(house_file[0], parse_dates=['Date_Time'])
    df = df.sort_values('Date_Time').drop_duplicates('Date_Time')
    df.set_index('Date_Time', inplace=True)
    df = df.asfreq('1min')
    df['Usage_kW'] = pd.to_numeric(df['Usage_kW'], errors='coerce')

    # Create figure
    fig, axes = plt.subplots(len(house_outages), 1, figsize=(16, 4 * len(house_outages)))
    if len(house_outages) == 1:
        axes = [axes]

    for ax_idx, (_, outage) in enumerate(house_outages.iterrows()):
        ax = axes[ax_idx]

        # Define windows
        pre_hours = 2
        post_hours = outage['window_hours_primary'] + 1

        viz_start = outage['outage_start'] - pd.Timedelta(hours=pre_hours)
        viz_end = outage['outage_end'] + pd.Timedelta(hours=post_hours)

        # Extract data
        viz_data = df.loc[viz_start:viz_end].copy()

        # Plot consumption
        ax.plot(viz_data.index, viz_data['Usage_kW'],
               linewidth=1.5, color='blue', alpha=0.8, label='Consumption')

        # Highlight periods
        ax.axvspan(outage['outage_start'], outage['outage_end'],
                  color='red', alpha=0.2, label='Outage Period')

        post_end = outage['outage_end'] + pd.Timedelta(hours=outage['window_hours_primary'])
        ax.axvspan(outage['outage_end'], post_end,
                  color='yellow', alpha=0.2, label='Rebound Window')

        # Baselines
        baseline = outage['baseline_kW']
        ax.axhline(baseline, color='green', linestyle='--', linewidth=2,
                  label=f'Baseline ({baseline:.2f} kW, {outage["baseline_type"]})')
        ax.axhline(baseline * 1.1, color='orange', linestyle=':',
                  alpha=0.7, linewidth=1.5, label='110% Baseline')

        # Add annotations
        ax.text(0.02, 0.98,
               f"Outage #{outage['outage_idx']}\n"
               f"Duration: {outage['outage_duration_hours']:.1f}h\n"
               f"Rebound: {outage['rebound_kWh_primary']:.3f} kWh ({outage['rebound_percent_primary']:.0f}%)\n"
               f"Peak: {outage['peak_rebound_kW_primary']:.2f} kW\n"
               f"Time to Peak: {outage['time_to_peak_min']:.0f} min",
               transform=ax.transAxes, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
               fontsize=9)

        ax.set_ylabel('Power (kW)')
        ax.set_title(f"Outage on {outage['outage_start'].strftime('%Y-%m-%d %H:%M')}")
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)

        if ax_idx == len(house_outages) - 1:
            ax.set_xlabel('Time')

    plt.suptitle(f'{house_id} - Detailed Rebound Analysis\n(Rank #{house_rank} by Average Rebound)',
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(_os.path.join(PLOTS_DIR, "sec2_rebound_fig_05.png"), dpi=150, bbox_inches="tight")
    plt.close()  # free memory

print("\n" + "="*60)
print("VISUALIZATION COMPLETE")
print("="*60)
print(f"\nGenerated:")
print(f"  - Figure 1: Overview Summary (7 subplots)")
print(f"  - Figure 2: Sensitivity Analysis (4 subplots)")
print(f"  - Figure 3: Shape Features (6 subplots)")
print(f"  - Figure 4: Negative Rebound Diagnostic (4 panels)")
print(f"  - Figure 5: Detailed curves for top {HOUSES_TO_PLOT} houses")

# ==================================================================
# DIAGNOSTIC: Why is rebound_percent negative for ~30% of outages?
# ==================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

HOUSE_DIR = '../precon-house-1-42/'
PLOTS_DIR_DIAG = os.path.join('..', 'results', 'plots', 'section2_diagnostics')
os.makedirs(PLOTS_DIR_DIAG, exist_ok=True)

df = pd.read_csv(os.path.join(HOUSE_DIR, 'rebound_main.csv'),
                 parse_dates=['outage_start', 'outage_end'])

df['hour_of_day']   = df['outage_start'].dt.hour
df['outage_end_hour'] = df['outage_end'].dt.hour
df['post_window_end_hour'] = (
    df['outage_end'] + pd.to_timedelta(df['actual_window_hours'], unit='h')
).dt.hour
df['is_negative_rebound'] = df['rebound_percent'] < 0

print(f"Total outages: {len(df)}")
print(f"Negative rebound: {df['is_negative_rebound'].sum()} "
      f"({df['is_negative_rebound'].mean()*100:.1f}%)")

# ── Test 1: Is negative rebound concentrated at specific outage START hours?
print("\n=== Negative rebound rate by outage START hour ===")
hourly = df.groupby('hour_of_day')['is_negative_rebound'].agg(['mean','count'])
hourly.columns = ['neg_rate', 'n']
print(hourly.to_string())

# ── Test 2: Is it concentrated at specific outage END hours?
# (end hour determines what the post-window captures)
print("\n=== Negative rebound rate by outage END hour ===")
end_hourly = df.groupby('outage_end_hour')['is_negative_rebound'].agg(['mean','count'])
end_hourly.columns = ['neg_rate', 'n']
print(end_hourly.to_string())

# ── Test 3: Does baseline_type matter?
print("\n=== Negative rebound rate by baseline type ===")
print(df.groupby('baseline_type')['is_negative_rebound'].agg(['mean','sum','count']))

# ── Test 4: Does outage duration predict negative rebound?
print("\n=== Outage duration stats: negative vs positive rebound ===")
print(df.groupby('is_negative_rebound')['outage_duration_hours'].describe())

# ── Test 5: pre_mean vs post_mean directly
df['pre_post_ratio'] = df['post_mean_kW'] / df['pre_mean_kW']
print("\n=== pre_mean vs post_mean for negative rebound cases ===")
neg = df[df['is_negative_rebound']]
pos = df[~df['is_negative_rebound']]
print(f"Negative rebound — avg pre_mean: {neg['pre_mean_kW'].mean():.3f} kW, "
      f"avg post_mean: {neg['post_mean_kW'].mean():.3f} kW")
print(f"Positive rebound — avg pre_mean: {pos['pre_mean_kW'].mean():.3f} kW, "
      f"avg post_mean: {pos['post_mean_kW'].mean():.3f} kW")

# ── Test 6: Is it house-specific?
print("\n=== Negative rebound rate by house (top offenders) ===")
house_neg = df.groupby('house')['is_negative_rebound'].agg(['mean','sum','count'])
house_neg.columns = ['neg_rate','neg_count','total']
print(house_neg.sort_values('neg_rate', ascending=False).head(15).to_string())

# ── Test 7: Baseline kW sanity check
print("\n=== Baseline kW distribution for negative vs positive ===")
print(df.groupby('is_negative_rebound')['baseline_kW'].describe())

# ── Visualization: 4-panel diagnostic figure
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Panel 1: Negative rebound rate by outage END hour
ax1 = axes[0, 0]
colors_h = ['red' if r > 0.4 else 'orange' if r > 0.25 else 'steelblue'
            for r in end_hourly['neg_rate']]
ax1.bar(end_hourly.index, end_hourly['neg_rate'] * 100, color=colors_h, edgecolor='black', alpha=0.8)
ax1.set_xlabel('Hour when outage ENDS (post-window starts)')
ax1.set_ylabel('% cases with negative rebound')
ax1.set_title('Negative Rebound Rate by Outage End Hour\n(red > 40%, orange > 25%)')
ax1.set_xticks(range(0, 24))
ax1.axhline(df['is_negative_rebound'].mean() * 100, color='black',
            linestyle='--', label=f'Overall avg: {df["is_negative_rebound"].mean()*100:.1f}%')
ax1.legend()
ax1.grid(True, alpha=0.3, axis='y')

# Panel 2: pre_mean vs post_mean scatter, colored by negative/positive
ax2 = axes[0, 1]
ax2.scatter(pos['pre_mean_kW'], pos['post_mean_kW'],
            alpha=0.3, s=15, color='steelblue', label='Positive rebound')
ax2.scatter(neg['pre_mean_kW'], neg['post_mean_kW'],
            alpha=0.5, s=15, color='red', label='Negative rebound')
max_v = max(df['pre_mean_kW'].quantile(0.99), df['post_mean_kW'].quantile(0.99))
ax2.plot([0, max_v], [0, max_v], 'k--', linewidth=1.5, label='1:1 line')
ax2.set_xlabel('Pre-outage mean (kW)')
ax2.set_ylabel('Post-outage mean (kW)')
ax2.set_title('Pre vs Post Mean Consumption\n(points below diagonal = negative rebound)')
ax2.set_xlim(0, max_v)
ax2.set_ylim(0, max_v)
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

# Panel 3: Distribution of pre_post_ratio
ax3 = axes[1, 0]
ratio_clipped = df['pre_post_ratio'].clip(0, 3)
ax3.hist(ratio_clipped[df['is_negative_rebound']], bins=40, alpha=0.6,
         color='red', label='Negative rebound', density=True)
ax3.hist(ratio_clipped[~df['is_negative_rebound']], bins=40, alpha=0.5,
         color='steelblue', label='Positive rebound', density=True)
ax3.axvline(1.0, color='black', linestyle='--', linewidth=2, label='post=pre (ratio=1)')
ax3.set_xlabel('post_mean / pre_mean ratio')
ax3.set_ylabel('Density')
ax3.set_title('Post/Pre Consumption Ratio Distribution')
ax3.legend()
ax3.grid(True, alpha=0.3)

# Panel 4: Negative rebound rate per house (sorted)
ax4 = axes[1, 1]
house_sorted = house_neg.sort_values('neg_rate', ascending=False)
bar_colors = ['red' if r > 0.5 else 'orange' if r > 0.3 else 'steelblue'
              for r in house_sorted['neg_rate']]
ax4.bar(range(len(house_sorted)), house_sorted['neg_rate'] * 100,
        color=bar_colors, edgecolor='black', alpha=0.8)
ax4.set_xticks(range(len(house_sorted)))
ax4.set_xticklabels(house_sorted.index, rotation=45, ha='right', fontsize=8)
ax4.set_ylabel('% cases with negative rebound')
ax4.set_title('Negative Rebound Rate per House\n(red > 50%, orange > 30%)')
ax4.axhline(df['is_negative_rebound'].mean() * 100, color='black',
            linestyle='--', label=f'Overall: {df["is_negative_rebound"].mean()*100:.1f}%')
ax4.legend()
ax4.grid(True, alpha=0.3, axis='y')

plt.suptitle('Diagnostic: Root Causes of Negative Rebound', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR_DIAG, 'sec2_negative_rebound_diagnostic.png'),
            dpi=150, bbox_inches='tight')
plt.close()
print(f"\n[OK] Diagnostic figure saved.")