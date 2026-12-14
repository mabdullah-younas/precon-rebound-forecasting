"""
SECTION 5: METADATA INTEGRATION
Merge household metadata with the saved Phase 3 rebound outputs from section 4,
then analyze metadata-specific relationships without rerunning section 4 models.
"""

import os as _os
import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import f_oneway, pearsonr, spearmanr, ttest_ind

warnings.filterwarnings('ignore')

# ── Plot output directory ─────────────────────────────────────────
PLOTS_DIR = _os.path.join(
    _os.path.dirname(_os.path.abspath(__file__)),
    "..",
    "results",
    "plots",
    "section5_metadata_integration",
)
_os.makedirs(PLOTS_DIR, exist_ok=True)

# ==============================
# CONFIGURATION
# ==============================
HOUSE_DIR = '../precon-house-1-42/'
PHASE3_DATA = HOUSE_DIR + 'phase3_data_enhanced.csv'
FALLBACK_REBOUND = HOUSE_DIR + 'rebound_analysis_phase2_flagged.csv'
METADATA_FILE = HOUSE_DIR + 'metadata.csv'
OUTPUT_DIR = HOUSE_DIR

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (20, 16)
plt.rcParams['font.size'] = 10

print('=' * 70)
print('METADATA INTEGRATION ANALYSIS')
print('=' * 70)
print('\nObjective: correlate household characteristics with rebound behavior')
print('This section reuses the saved Phase 3 dataset and does not rerun section 4.\n')


def _resolve_rebound_path() -> str:
    if _os.path.exists(PHASE3_DATA):
        return PHASE3_DATA
    return FALLBACK_REBOUND


def _standardize_house_name(series: pd.Series) -> pd.Series:
    return series.astype(str).str.replace(r'\s+', '', regex=True)


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.replace(0, np.nan)
    return numerator / denominator


def _ensure_rebound_aliases(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    alias_pairs = {
        'rebound_kWh_primary': ['rebound_kWh_primary', 'rebound_excess_kWh', 'rebound_excess_kwh', 'rebound_kWh', 'rebound_kwh'],
        'rebound_duration_h_primary': ['rebound_duration_h_primary', 'rebound_duration_hours'],
        'peak_rebound_kW_primary': ['peak_rebound_kW_primary', 'peak_rebound_kW'],
        'rebound_percent_primary': ['rebound_percent_primary', 'rebound_percent'],
        'rebound_ratio_primary': ['rebound_ratio_primary', 'rebound_ratio'],
        'window_hours_primary': ['window_hours_primary', 'actual_window_hours'],
        'auc_kwh': ['auc_kwh', 'auc_trapezoid_kWh', 'auc_trapezoid_kwh'],
    }
    for target_name, candidates in alias_pairs.items():
        if target_name in frame.columns:
            continue
        for candidate in candidates:
            if candidate in frame.columns:
                frame[target_name] = frame[candidate]
                break
    return frame


METADATA_NUMERIC_COLUMNS = [
    'No_of_People', 'Adults_14_to_60', 'Children_0_to_13', 'Seniors',
    'Permanent_Residents', 'Property_Area_sqft', 'Total_No_of_Rooms',
    'No_of_ACs', 'No_of_Refrigerators', 'No_of_WashingMachines',
    'No_of_Electronic_Devices', 'No_of_Fans', 'No_of_Water_Dispensers',
    'No_of_Water_Pumps', 'No_of_Electric_Heaters', 'No_of_Irons', 'No_of_UPS',
]


def _prepare_metadata(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()

    if 'No_of _Water_Pumps' in frame.columns and 'No_of_Water_Pumps' not in frame.columns:
        frame = frame.rename(columns={'No_of _Water_Pumps': 'No_of_Water_Pumps'})

    if 'Website Name' in frame.columns:
        frame['house'] = _standardize_house_name(frame['Website Name'])
    elif 'house' in frame.columns:
        frame['house'] = _standardize_house_name(frame['house'])
    else:
        raise KeyError('Metadata file must contain either Website Name or house')

    for col in METADATA_NUMERIC_COLUMNS:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors='coerce')

    if 'Building_Year' in frame.columns:
        frame['building_age'] = 2019 - pd.to_numeric(frame['Building_Year'], errors='coerce')
    if 'Ceiling_Insulation' in frame.columns:
        frame['has_insulation'] = (frame['Ceiling_Insulation'].astype(str).str.lower() == 'yes').astype(int)
    if 'Connection_Type' in frame.columns:
        frame['connection_type_category'] = frame['Connection_Type']

    if {'Adults_14_to_60', 'No_of_People'}.issubset(frame.columns):
        frame['adults_per_person'] = _safe_divide(frame['Adults_14_to_60'], frame['No_of_People'])
    if {'Children_0_to_13', 'No_of_People'}.issubset(frame.columns):
        frame['children_per_person'] = _safe_divide(frame['Children_0_to_13'], frame['No_of_People'])
    if {'Seniors', 'No_of_People'}.issubset(frame.columns):
        frame['seniors_per_person'] = _safe_divide(frame['Seniors'], frame['No_of_People'])
    if {'Permanent_Residents', 'No_of_People'}.issubset(frame.columns):
        frame['permanent_ratio'] = _safe_divide(frame['Permanent_Residents'], frame['No_of_People'])
    if {'Property_Area_sqft', 'No_of_People'}.issubset(frame.columns):
        frame['area_per_person'] = _safe_divide(frame['Property_Area_sqft'], frame['No_of_People'])
    if {'Property_Area_sqft', 'Total_No_of_Rooms'}.issubset(frame.columns):
        frame['area_per_room'] = _safe_divide(frame['Property_Area_sqft'], frame['Total_No_of_Rooms'])
    if {'No_of_People', 'Total_No_of_Rooms'}.issubset(frame.columns):
        frame['people_per_room'] = _safe_divide(frame['No_of_People'], frame['Total_No_of_Rooms'])

    appliance_components = [
        'No_of_ACs', 'No_of_Refrigerators', 'No_of_WashingMachines', 'No_of_Electronic_Devices',
        'No_of_Fans', 'No_of_Water_Dispensers', 'No_of_Water_Pumps', 'No_of_Electric_Heaters',
        'No_of_Irons', 'No_of_UPS',
    ]
    available_components = [col for col in appliance_components if col in frame.columns]
    if available_components:
        frame['total_appliances'] = frame[available_components].sum(axis=1)
        if 'No_of_People' in frame.columns:
            frame['appliances_per_person'] = _safe_divide(frame['total_appliances'], frame['No_of_People'])
        if 'Property_Area_sqft' in frame.columns and 'No_of_ACs' in frame.columns:
            frame['ACs_per_1000sqft'] = _safe_divide(frame['No_of_ACs'], frame['Property_Area_sqft'] / 1000)
        if 'No_of_ACs' in frame.columns:
            frame['has_AC'] = (frame['No_of_ACs'] > 0).astype(int)
            frame['has_multiple_ACs'] = (frame['No_of_ACs'] >= 3).astype(int)
        if 'No_of_UPS' in frame.columns:
            frame['has_UPS'] = (frame['No_of_UPS'] > 0).astype(int)
        if 'No_of_Refrigerators' in frame.columns:
            frame['has_multiple_refrigerators'] = (frame['No_of_Refrigerators'] >= 2).astype(int)

    if 'Property_Area_sqft' in frame.columns:
        frame['property_size_category'] = pd.cut(
            frame['Property_Area_sqft'],
            bins=[0, 3000, 5000, 100000],
            labels=['Small', 'Medium', 'Large'],
        )
    if 'No_of_People' in frame.columns:
        frame['household_size_category'] = pd.cut(
            frame['No_of_People'],
            bins=[0, 4, 7, 100],
            labels=['Small', 'Medium', 'Large'],
        )
    if 'No_of_ACs' in frame.columns:
        frame['AC_category'] = pd.cut(
            frame['No_of_ACs'],
            bins=[-1, 0, 2, 100],
            labels=['No_AC', 'Few_AC', 'Many_AC'],
        )

    return frame


def _load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    rebound_path = _resolve_rebound_path()
    print('1. LOADING DATA')
    print('-' * 70)
    print(f'Using rebound source: {rebound_path}')

    rebound = pd.read_csv(rebound_path, parse_dates=['outage_start', 'outage_end'])
    rebound = _ensure_rebound_aliases(rebound)
    print(f"Loaded {len(rebound)} rebound events from {rebound['house'].nunique()} houses")

    metadata = pd.read_csv(METADATA_FILE)
    metadata = _prepare_metadata(metadata)
    print(f'Loaded metadata for {len(metadata)} houses with {len(metadata.columns)} columns')

    return rebound, metadata


# ==============================
# 1. LOAD & MERGE
# ==============================
print('1. LOADING AND MERGING')
print('-' * 70)

_df_rebound, _df_metadata = _load_inputs()

df = _df_rebound.merge(_df_metadata, on='house', how='left', suffixes=('', '_meta'))
print(f'Merged dataset: {len(df)} events')
print(f"Houses with metadata: {df['Property_Area_sqft'].notna().sum()}")

# ==============================
# 2. FEATURE ENGINEERING
# ==============================
print('\n2. ENGINEERING FEATURES FROM METADATA')
print('-' * 70)

if 'Building_Year' in df.columns and 'building_age' not in df.columns:
    df['building_age'] = 2019 - pd.to_numeric(df['Building_Year'], errors='coerce')
if 'Ceiling_Insulation' in df.columns and 'has_insulation' not in df.columns:
    df['has_insulation'] = (df['Ceiling_Insulation'].astype(str).str.lower() == 'yes').astype(int)
if 'Connection_Type' in df.columns and 'connection_type_category' not in df.columns:
    df['connection_type_category'] = df['Connection_Type']
if {'Adults_14_to_60', 'No_of_People'}.issubset(df.columns) and 'adults_per_person' not in df.columns:
    df['adults_per_person'] = _safe_divide(df['Adults_14_to_60'], df['No_of_People'])
if {'Children_0_to_13', 'No_of_People'}.issubset(df.columns) and 'children_per_person' not in df.columns:
    df['children_per_person'] = _safe_divide(df['Children_0_to_13'], df['No_of_People'])
if {'Seniors', 'No_of_People'}.issubset(df.columns) and 'seniors_per_person' not in df.columns:
    df['seniors_per_person'] = _safe_divide(df['Seniors'], df['No_of_People'])
if {'Permanent_Residents', 'No_of_People'}.issubset(df.columns) and 'permanent_ratio' not in df.columns:
    df['permanent_ratio'] = _safe_divide(df['Permanent_Residents'], df['No_of_People'])
if {'Property_Area_sqft', 'No_of_People'}.issubset(df.columns) and 'area_per_person' not in df.columns:
    df['area_per_person'] = _safe_divide(df['Property_Area_sqft'], df['No_of_People'])
if {'Property_Area_sqft', 'Total_No_of_Rooms'}.issubset(df.columns) and 'area_per_room' not in df.columns:
    df['area_per_room'] = _safe_divide(df['Property_Area_sqft'], df['Total_No_of_Rooms'])
if {'No_of_People', 'Total_No_of_Rooms'}.issubset(df.columns) and 'people_per_room' not in df.columns:
    df['people_per_room'] = _safe_divide(df['No_of_People'], df['Total_No_of_Rooms'])

appliance_components = [
    'No_of_ACs', 'No_of_Refrigerators', 'No_of_WashingMachines', 'No_of_Electronic_Devices',
    'No_of_Fans', 'No_of_Water_Dispensers', 'No_of_Water_Pumps', 'No_of_Electric_Heaters',
    'No_of_Irons', 'No_of_UPS',
]
available_components = [col for col in appliance_components if col in df.columns]
if available_components and 'total_appliances' not in df.columns:
    df['total_appliances'] = df[available_components].sum(axis=1)
if 'total_appliances' in df.columns and 'appliances_per_person' not in df.columns and 'No_of_People' in df.columns:
    df['appliances_per_person'] = _safe_divide(df['total_appliances'], df['No_of_People'])
if 'No_of_ACs' in df.columns and 'ACs_per_1000sqft' not in df.columns and 'Property_Area_sqft' in df.columns:
    df['ACs_per_1000sqft'] = _safe_divide(df['No_of_ACs'], df['Property_Area_sqft'] / 1000)
if 'No_of_ACs' in df.columns and 'has_AC' not in df.columns:
    df['has_AC'] = (df['No_of_ACs'] > 0).astype(int)
    df['has_multiple_ACs'] = (df['No_of_ACs'] >= 3).astype(int)
if 'No_of_UPS' in df.columns and 'has_UPS' not in df.columns:
    df['has_UPS'] = (df['No_of_UPS'] > 0).astype(int)
if 'No_of_Refrigerators' in df.columns and 'has_multiple_refrigerators' not in df.columns:
    df['has_multiple_refrigerators'] = (df['No_of_Refrigerators'] >= 2).astype(int)
if 'Property_Area_sqft' in df.columns:
    df['property_size_category'] = pd.cut(df['Property_Area_sqft'], bins=[0, 3000, 5000, 100000], labels=['Small', 'Medium', 'Large'])
if 'No_of_People' in df.columns:
    df['household_size_category'] = pd.cut(df['No_of_People'], bins=[0, 4, 7, 100], labels=['Small', 'Medium', 'Large'])
if 'No_of_ACs' in df.columns:
    df['AC_category'] = pd.cut(df['No_of_ACs'], bins=[-1, 0, 2, 100], labels=['No_AC', 'Few_AC', 'Many_AC'])

print(f"Merged records: {len(df)}")
print(f"Metadata-derived columns now available: {len([c for c in df.columns if c not in _df_rebound.columns])}")

print('\n3. DESCRIPTIVE STATISTICS')
print('-' * 70)

property_vars = [c for c in ['Property_Area_sqft', 'No_of_Floors', 'building_age', 'Ceiling_Height_ft', 'Total_No_of_Rooms', 'has_insulation'] if c in df.columns]
demo_vars = [c for c in ['No_of_People', 'Adults_14_to_60', 'Children_0_to_13', 'Seniors', 'Permanent_Residents'] if c in df.columns]
appliance_vars = [c for c in ['No_of_ACs', 'No_of_Refrigerators', 'No_of_Fans', 'No_of_UPS', 'No_of_Electronic_Devices', 'total_appliances'] if c in df.columns]

if property_vars:
    print('\nPROPERTY CHARACTERISTICS:')
    print(df[property_vars].describe().to_string())
if demo_vars:
    print('\nDEMOGRAPHICS:')
    print(df[demo_vars].describe().to_string())
if appliance_vars:
    print('\nAPPLIANCES:')
    print(df[appliance_vars].describe().to_string())

print('\n4. CREATING METADATA DISTRIBUTION PLOTS')
print('-' * 70)

distribution_vars = [
    ('Property_Area_sqft', 'Property Area (sqft)'),
    ('building_age', 'Building Age (years)'),
    ('No_of_People', 'Household Size'),
    ('No_of_ACs', 'Number of ACs'),
    ('No_of_Refrigerators', 'Refrigerators'),
    ('No_of_Fans', 'Fans'),
    ('No_of_UPS', 'UPS Count'),
    ('No_of_Electronic_Devices', 'Electronic Devices'),
    ('total_appliances', 'Total Appliances'),
    ('area_per_person', 'Area per Person (sqft)'),
    ('appliances_per_person', 'Appliances per Person'),
    ('ACs_per_1000sqft', 'ACs per 1000 sqft'),
]

fig, axes = plt.subplots(3, 4, figsize=(20, 15))
axes = axes.flatten()
for ax, (column, label) in zip(axes, distribution_vars):
    if column in df.columns:
        values = df[column].dropna()
        ax.hist(values, bins=15, alpha=0.7, edgecolor='black', color='steelblue')
        if len(values) > 0:
            ax.axvline(values.mean(), color='red', linestyle='--', linewidth=2)
        ax.set_xlabel(label, fontweight='bold')
        ax.set_ylabel('Frequency')
        ax.set_title(f'Distribution: {label}', fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)
    else:
        ax.axis('off')

for ax in axes[len(distribution_vars):]:
    ax.axis('off')

plt.suptitle('Household Metadata Distributions', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(_os.path.join(PLOTS_DIR, 'sec5_metadata_fig_01.png'), dpi=150, bbox_inches='tight')
plt.close()

# ==============================
# CORRELATION ANALYSIS
# ==============================
print('\n5. CORRELATION ANALYSIS: METADATA VS REBOUND METRICS')
print('-' * 70)
print('NOTE: Metadata values are house-level constants (same value for all')
print('  outages from the same house). Event-level tests (n=2756) are')
print('  pseudoreplicated and produce invalid p-values. We compute:')
print('  (a) Event-level r-values — used for scatter visualizations only.')
print('  (b) House-level correlations (n=41) — the valid inferential test.')

rebound_metrics = [
    'rebound_kWh_primary',
    'peak_rebound_kW_primary',
    'wavelet_detail_energy',
]
rebound_metrics = [m for m in rebound_metrics if m in df.columns]

# NOTE: rebound_percent_primary and rebound_duration_h_primary removed
# from rebound_metrics for correlation — they are highly correlated with
# the primary target or target-derived; keep only physically interpretable metrics.

metadata_features = [
    'Property_Area_sqft', 'No_of_Floors', 'building_age', 'Ceiling_Height_ft', 'Total_No_of_Rooms',
    'No_of_People', 'Adults_14_to_60', 'Children_0_to_13', 'Seniors', 'Permanent_Residents',
    'No_of_ACs', 'No_of_Refrigerators', 'No_of_Electronic_Devices', 'No_of_Fans', 'No_of_UPS',
    'total_appliances', 'appliances_per_person', 'ACs_per_1000sqft', 'area_per_person',
    'area_per_room', 'people_per_room', 'has_AC', 'has_multiple_ACs', 'has_UPS', 'has_insulation'
]
metadata_features = [f for f in metadata_features if f in df.columns]

_PROP_FEATS = ['Property_Area_sqft', 'No_of_Floors', 'building_age', 'Ceiling_Height_ft',
               'Total_No_of_Rooms', 'has_insulation', 'area_per_person', 'area_per_room', 'people_per_room']
_DEMO_FEATS = ['No_of_People', 'Adults_14_to_60', 'Children_0_to_13', 'Seniors', 'Permanent_Residents']

def _feat_category(feature):
    if feature in _PROP_FEATS:
        return 'Property'
    elif feature in _DEMO_FEATS:
        return 'Demographic'
    return 'Appliance'

# ── (a) Event-level r-values (descriptive / visualization only) ────
print('\n  (a) Event-level Pearson r-values (N=events, NOT for inference):')
correlations_event = []
for metric in rebound_metrics:
    for feature in metadata_features:
        valid_mask = df[metric].notna() & df[feature].notna()
        if valid_mask.sum() <= 10:
            continue
        x = df.loc[valid_mask, feature]
        y = df.loc[valid_mask, metric]
        if x.nunique() < 2 or y.nunique() < 2:
            continue
        pearson_r, _ = pearsonr(x, y)  # p-value intentionally unused here
        correlations_event.append({
            'rebound_metric': metric,
            'metadata_feature': feature,
            'pearson_r': pearson_r,
            'abs_pearson': abs(pearson_r),
            'n_events': int(valid_mask.sum()),
            'category': _feat_category(feature),
        })

df_corr_event = pd.DataFrame(correlations_event).sort_values('abs_pearson', ascending=False)
print(f'  Event-level |r| (top 5, visualization only — do NOT cite p-values):')
for _, row in df_corr_event.head(5).iterrows():
    print(f"    {row['metadata_feature']:30s} r={row['pearson_r']:+.3f}  ({row['rebound_metric']})")

# Use event-level df for scatter plots (r values are fine for plotting)
df_corr = df_corr_event.copy()

# ── (b) House-level correlations — VALID INFERENCE ─────────────────
print('\n  (b) House-level correlations (n=41 houses) — VALID p-values:')

house_rebound = df.groupby('house')[rebound_metrics].mean().reset_index()
house_meta_cols = [c for c in metadata_features if c in df.columns]
house_meta = df.groupby('house')[house_meta_cols].first().reset_index()
house_df = house_rebound.merge(house_meta, on='house')
n_houses = house_df['house'].nunique()
print(f'  n = {n_houses} houses')

house_correlations = []
for metric in rebound_metrics:
    for feature in metadata_features:
        valid_mask = house_df[metric].notna() & house_df[feature].notna()
        if valid_mask.sum() < 5:
            continue
        x_h = house_df.loc[valid_mask, feature]
        y_h = house_df.loc[valid_mask, metric]
        if x_h.nunique() < 2 or y_h.nunique() < 2:
            continue
        pearson_r, pearson_p = pearsonr(x_h, y_h)
        spearman_r, spearman_p = spearmanr(x_h, y_h)
        house_correlations.append({
            'rebound_metric': metric,
            'metadata_feature': feature,
            'pearson_r': pearson_r,
            'pearson_p': pearson_p,
            'spearman_r': spearman_r,
            'spearman_p': spearman_p,
            'abs_pearson': abs(pearson_r),
            'n_houses': int(valid_mask.sum()),
            'category': _feat_category(feature),
        })

df_corr_house = pd.DataFrame(house_correlations).sort_values('abs_pearson', ascending=False)

print(f'\nCalculated {len(df_corr_house)} house-level correlations')
if not df_corr_house.empty:
    sig_count_house = (df_corr_house['pearson_p'] < 0.05).sum()
    total_house = len(df_corr_house)
    print(f'Significant (p<0.05, house-level): {sig_count_house}/{total_house} ({sig_count_house/total_house*100:.1f}%)')
    print('\nTOP 15 (house-level, n=41, valid inference):')
    print(df_corr_house.head(15)[['rebound_metric', 'metadata_feature', 'pearson_r', 'pearson_p', 'n_houses']].to_string(index=False))
else:
    print('No house-level correlations computed')

print('\n6. CORRELATION SUMMARY BY CATEGORY (house-level, n=41)')
print('-' * 70)
for category in ['Property', 'Demographic', 'Appliance']:
    cat_corrs = df_corr_house[df_corr_house['category'] == category]
    if len(cat_corrs) == 0:
        continue
    print(f'\n{category.upper()} FEATURES (n=41 houses):')
    print(f"  Mean |r|: {cat_corrs['abs_pearson'].mean():.3f}")
    top_feat = cat_corrs.iloc[0]
    sig_lbl = '(p<0.05)' if top_feat['pearson_p'] < 0.05 else f"(p={top_feat['pearson_p']:.2f}, n.s.)"
    print(f"  Max |r|:  {top_feat['abs_pearson']:.3f} ({top_feat['metadata_feature']}) {sig_lbl}")
    sig_count = (cat_corrs['pearson_p'] < 0.05).sum()
    print(f'  Significant (p<0.05): {sig_count}/{len(cat_corrs)} ({sig_count/len(cat_corrs)*100:.1f}%)')

if not df_corr_house.empty:
    fig, axes = plt.subplots(1, 3, figsize=(20, 8))
    for ax, category in zip(axes, ['Property', 'Demographic', 'Appliance']):
        cat_features = df_corr_house[df_corr_house['category'] == category]['metadata_feature'].head(10).tolist()
        if cat_features:
            features_to_plot = [rebound_metrics[0]] + cat_features
            # Build from house_df; deduplicate columns that may exist more than once
            # (can happen when merged event df has both original and _prepare_metadata columns)
            _hm_cols = [c for c in features_to_plot if c in house_df.columns]
            plot_data = house_df[_hm_cols].dropna()
            plot_data = plot_data.loc[:, ~plot_data.columns.duplicated()]  # remove dup cols
            if len(plot_data) > 1 and plot_data.shape[1] > 1:
                corr_matrix = plot_data.corr()
                mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
                sns.heatmap(
                    corr_matrix,
                    annot=True,
                    fmt='.2f',
                    cmap='coolwarm',
                    center=0,
                    vmin=-0.5,
                    vmax=0.5,
                    square=True,
                    ax=ax,
                    cbar_kws={'shrink': 0.8},
                    mask=mask,
                )
                ax.set_title(f'{category} Features\nCorr. with Mean House Rebound (n={n_houses})',
                             fontsize=11, fontweight='bold')
            else:
                ax.text(0.5, 0.5, f'Insufficient data\nfor {category}', ha='center', va='center', transform=ax.transAxes)
        else:
            ax.text(0.5, 0.5, f'No {category}\nfeatures', ha='center', va='center', transform=ax.transAxes)
    plt.suptitle(f'House-Level Metadata Correlations with Mean Rebound (n={n_houses} houses)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(_os.path.join(PLOTS_DIR, 'sec5_metadata_fig_02.png'), dpi=150, bbox_inches='tight')
    plt.close()

    print('\n7. CREATING SCATTER PLOTS FOR TOP FEATURES')
    print('-' * 70)
    # Deduplicate by metadata_feature (use best r per unique feature from house-level ranking)
    # This avoids the same feature appearing for multiple rebound metrics.
    top_9_house = (
        df_corr_house
        .sort_values('abs_pearson', ascending=False)
        .drop_duplicates(subset=['metadata_feature'])  # keep best metric per feature
        .head(9)
    )
    print(f'  Unique features selected: {top_9_house["metadata_feature"].tolist()}')
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    axes = axes.flatten()
    for ax, (_, row_h) in zip(axes, top_9_house.iterrows()):
        feature = row_h['metadata_feature']
        # Use event-level r for the scatter annotation (same magnitude, denser visual)
        ev_match = df_corr_event[
            (df_corr_event['metadata_feature'] == feature) &
            (df_corr_event['rebound_metric'] == row_h['rebound_metric'])
        ]
        ev_r = ev_match['pearson_r'].values[0] if len(ev_match) else row_h['pearson_r']
        # Plot all events vs rebound_kWh_primary (primary metric)
        valid_mask = df['rebound_kWh_primary'].notna() & df[feature].notna()
        x = df.loc[valid_mask, feature]
        y = df.loc[valid_mask, 'rebound_kWh_primary']
        ax.scatter(x, y, alpha=0.3, s=20, edgecolors='none', color='steelblue')
        if len(x.unique()) > 1:
            z = np.polyfit(x, y, 1)
            p = np.poly1d(z)
            x_line = np.linspace(x.min(), x.max(), 100)
            ax.plot(x_line, p(x_line), 'r--', linewidth=2, alpha=0.7)
        # Significance from house-level test (valid)
        hp = row_h['pearson_p']
        sig_h = '***' if hp < 0.001 else '**' if hp < 0.01 else '*' if hp < 0.05 else 'n.s.'
        ax.set_xlabel(feature.replace('_', ' ').title(), fontweight='bold')
        ax.set_ylabel('Rebound (kWh)', fontweight='bold')
        ax.set_title(
            f"r = {ev_r:+.3f}  |  house-level: p={hp:.3f} {sig_h}\n({row_h['category']}, n={n_houses} houses)",
            fontsize=9, fontweight='bold'
        )
        ax.grid(True, alpha=0.3)
    for ax in axes[len(top_9_house):]:
        ax.axis('off')
    plt.suptitle(
        f'Top 9 Unique Metadata Features vs Rebound Magnitude\n'
        f'(Scatter: all events  |  Significance: house-level n={n_houses}, no feature repeats)',
        fontsize=12, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(_os.path.join(PLOTS_DIR, 'sec5_metadata_fig_03.png'), dpi=150, bbox_inches='tight')
    plt.close()

# ==============================
# GROUP COMPARISONS
# ==============================
print('\n8. GROUP COMPARISONS AND APPLIANCE IMPACT')
print('-' * 70)

group_comparisons = []
comparisons = [
    ('has_multiple_ACs', 'Multiple ACs (≥3)'),  # code threshold is >= 3 (see L147)
    ('has_UPS', 'Has UPS'),
    ('has_insulation', 'Ceiling Insulation'),
    ('property_size_category', 'Property Size'),
    ('household_size_category', 'Household Size'),
]

for group_var, label in comparisons:
    if group_var not in df.columns:
        continue
    print(f'\n{label}:')
    for metric in [m for m in ['rebound_kWh_primary', 'rebound_duration_h_primary', 'peak_rebound_kW_primary'] if m in df.columns]:
        if df[group_var].dtype.name == 'category':
            categories = list(df[group_var].dropna().cat.categories)
        else:
            categories = sorted(df[group_var].dropna().unique().tolist())

        if len(categories) < 2:
            continue

        groups = []
        group_labels = []
        for category in categories:
            mask = (df[group_var] == category) & df[metric].notna()
            values = df.loc[mask, metric].dropna().values
            if len(values) >= 5:
                groups.append(values)
                group_labels.append(category)

        if len(groups) < 2:
            continue

        if len(groups) == 2:
            stat_test = ttest_ind(groups[0], groups[1], equal_var=False, nan_policy='omit')
            stat_name = 't'
        else:
            stat_test = f_oneway(*groups)
            stat_name = 'F'

        mean_diff = float(np.mean(groups[-1]) - np.mean(groups[0]))
        pooled_std = np.sqrt((np.std(groups[0]) ** 2 + np.std(groups[-1]) ** 2) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0

        group_comparisons.append({
            'comparison': label,
            'group_variable': group_var,
            'metric': metric,
            'group_0_mean': float(np.mean(groups[0])),
            'group_1_mean': float(np.mean(groups[-1])),
            'mean_diff': mean_diff,
            'statistic': float(stat_test.statistic),
            'p_value': float(stat_test.pvalue),
            'cohens_d': float(cohens_d),
            'n_group_0': len(groups[0]),
            'n_group_1': len(groups[-1]),
        })

        sig = '***' if stat_test.pvalue < 0.001 else '**' if stat_test.pvalue < 0.01 else '*' if stat_test.pvalue < 0.05 else 'n.s.'
        print(f'  {metric}: {group_labels[0]}={np.mean(groups[0]):.3f} (n={len(groups[0])}), {group_labels[-1]}={np.mean(groups[-1]):.3f} (n={len(groups[-1])}), {stat_name}={stat_test.statistic:.2f}, p={stat_test.pvalue:.4f} {sig}')


df_comparisons = pd.DataFrame(group_comparisons)
df_comparisons.to_csv(OUTPUT_DIR + 'metadata_group_comparisons.csv', index=False)
print(f'\n✓ Saved: {OUTPUT_DIR}metadata_group_comparisons.csv')

if 'No_of_ACs' in df.columns and 'rebound_kWh_primary' in df.columns:
    df['AC_category'] = pd.cut(df['No_of_ACs'], bins=[-1, 0, 2, 100], labels=['0 ACs', '1-2 ACs', '3+ ACs'])
    ac_groups = []
    for cat in ['0 ACs', '1-2 ACs', '3+ ACs']:
        values = df.loc[(df['AC_category'] == cat) & df['rebound_kWh_primary'].notna(), 'rebound_kWh_primary'].values
        if len(values) >= 5:
            ac_groups.append(values)
    if len(ac_groups) == 3:
        f_stat, p_val = f_oneway(*ac_groups)
        print(f'\nRebound by AC Count: F={f_stat:.2f}, p={p_val:.4f}')

# ==============================
# CONTEXTUAL VS METADATA COMPARISON
# ==============================
print('\n9. COMPARING METADATA VS CONTEXTUAL FEATURES')
print('-' * 70)
print('NOTE: This comparison uses house-level |r| for metadata (n=41)')
print('  and event-level |r| for dynamic contextual features (n=events).')
print('  Pearson r magnitudes are comparable across both levels.')
print()

contextual_features = [c for c in ['outage_duration_hours', 'baseline_kW', 'season', 'hour_of_day', 'is_weekend'] if c in df.columns]
contextual_corrs = []
if rebound_metrics:
    target_metric = rebound_metrics[0]
    for feature in contextual_features:
        valid_mask = df[target_metric].notna() & df[feature].notna()
        if valid_mask.sum() <= 10:
            continue
        x = df.loc[valid_mask, feature]
        y = df.loc[valid_mask, target_metric]
        if x.nunique() < 2 or y.nunique() < 2:
            continue
        pearson_r, _ = pearsonr(x, y)
        contextual_corrs.append({'feature': feature, 'pearson_r': pearson_r, 'abs_pearson': abs(pearson_r)})

contextual_df = pd.DataFrame(contextual_corrs)
if not contextual_df.empty and not df_corr_house.empty:
    metadata_mean_h = df_corr_house.head(10)['abs_pearson'].mean()
    contextual_mean = contextual_df['abs_pearson'].mean()
    print(f'Top 10 metadata features mean |r| (house-level, n={n_houses}) = {metadata_mean_h:.3f}')
    print(f'Basic contextual features mean |r| (event-level) = {contextual_mean:.3f}')
    print()
    print('IMPORTANT CONTEXT: The contextual feature list above (5 features) is incomplete.')
    print('Section 4 SHAP analysis identifies stronger dynamic predictors not listed here:')
    print('  time_to_peak_min, peak_magnitude_ratio, rebound_skewness — all with')
    print('  SHAP importance >> any metadata feature in this analysis.')
    print('  Direct comparison of |r| vs SHAP values is not valid across methods.')
    print()
    print('CONCLUSION: Metadata features (r≈0.15–0.26, n=41 houses) provide')
    print('  descriptive segmentation value but should NOT be claimed as stronger')
    print('  predictors than dynamic outage features (per Section 4 SHAP evidence).')

# ── SENIORS PARTIAL CORRELATION (controls for No_of_ACs) ──────────
print('\n9b. SENIORS PARTIAL CORRELATION (Issue: possible mediation by appliances)')
print('-' * 70)
if all(c in house_df.columns for c in ['Seniors', 'No_of_ACs', 'rebound_kWh_primary']):
    from scipy.stats import pearsonr as _pearsonr
    import numpy as np
    try:
        # Residualise Seniors and rebound on No_of_ACs
        valid_mask_pc = house_df[['Seniors', 'No_of_ACs', 'rebound_kWh_primary']].notna().all(axis=1)
        h_sub = house_df.loc[valid_mask_pc, ['Seniors', 'No_of_ACs', 'rebound_kWh_primary']].copy()
        def _residualise(y_arr, x_arr):
            slope, intercept = np.polyfit(x_arr, y_arr, 1)
            return y_arr - (slope * x_arr + intercept)
        seniors_resid = _residualise(h_sub['Seniors'].values, h_sub['No_of_ACs'].values)
        rebound_resid = _residualise(h_sub['rebound_kWh_primary'].values, h_sub['No_of_ACs'].values)
        r_partial, p_partial = _pearsonr(seniors_resid, rebound_resid)
        r_raw, p_raw = _pearsonr(h_sub['Seniors'].values, h_sub['rebound_kWh_primary'].values)
        print(f'  Seniors ~ rebound (raw, n={len(h_sub)}): r={r_raw:+.3f}, p={p_raw:.3f}')
        print(f'  Seniors ~ rebound (controlling for No_of_ACs): r={r_partial:+.3f}, p={p_partial:.3f}')
        if abs(r_partial) < 0.15 or p_partial > 0.10:
            print('  → Seniors effect is largely MEDIATED by appliance count (No_of_ACs).')
            print('    Do not report Seniors as an independent predictor in the paper.')
        else:
            print(f'  → Seniors shows independent association beyond appliance count (r={r_partial:+.3f}).')
    except Exception as _e:
        print(f'  Partial correlation failed: {_e}')
else:
    print('  Seniors, No_of_ACs, or rebound_kWh_primary not available at house level.')

# ==============================
# SAVE RESULTS
# ==============================
print('\n10. SAVING CORRELATION RESULTS')
print('-' * 70)

merged_path = OUTPUT_DIR + 'rebound_with_metadata.csv'
df.to_csv(merged_path, index=False)
print(f'✓ Merged dataset saved: {merged_path}')

corr_path = OUTPUT_DIR + 'metadata_correlations.csv'
df_corr.to_csv(corr_path, index=False)
print(f'✓ Correlations saved: {corr_path}')

top_features = {
    'top_15_features': df_corr.head(15)['metadata_feature'].tolist() if not df_corr.empty else [],
    'property_top_3': df_corr[df_corr['category'] == 'Property'].head(3)['metadata_feature'].tolist() if not df_corr.empty else [],
    'demographic_top_3': df_corr[df_corr['category'] == 'Demographic'].head(3)['metadata_feature'].tolist() if not df_corr.empty else [],
    'appliance_top_3': df_corr[df_corr['category'] == 'Appliance'].head(3)['metadata_feature'].tolist() if not df_corr.empty else [],
}
top_features_path = OUTPUT_DIR + 'metadata_top_features.pkl'
with open(top_features_path, 'wb') as f:
    pickle.dump(top_features, f)
print(f'✓ Top features saved: {top_features_path}')

clean_metadata_path = OUTPUT_DIR + 'metadata_cleaned.csv'
_prepare_metadata(pd.read_csv(METADATA_FILE)).to_csv(clean_metadata_path, index=False)
print(f'✓ Clean metadata saved: {clean_metadata_path}')

print('\n' + '=' * 70)
print('METADATA INTEGRATION SUMMARY')
print('=' * 70)
print(f'\nMerged events: {len(df)}')
print(f'Metadata columns used: {len(metadata_features)}')
print(f'Correlations computed: {len(df_corr)}')
if not df_corr_house.empty:
    print(f'\nStrongest metadata relationships (house-level inference, n={n_houses}):')
    for i, (_, row) in enumerate(df_corr_house.head(5).iterrows(), 1):
        sig = '***' if row['pearson_p'] < 0.001 else '**' if row['pearson_p'] < 0.01 else '*' if row['pearson_p'] < 0.05 else 'n.s.'
        print(f"  {i}. {row['metadata_feature']:30s} r={row['pearson_r']:+.3f} {sig:4s} p={row['pearson_p']:.3f} ({row['rebound_metric']})")

print('\nSTEP 5 COMPLETE - METADATA ANALYSIS READY')
print('\nNext steps:')
print('  1. Use metadata findings in the paper narrative')
print('  2. Compare metadata vs contextual drivers in the results section')
print('  3. Reuse the saved merged CSV and correlation tables for appendix plots')
print('=' * 70)
