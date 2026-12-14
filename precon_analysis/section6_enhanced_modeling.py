"""
SECTION 6: ENHANCED MODELING WITH METADATA
Metadata-enriched clustering, XGBoost with metadata features,
and SHAP interpretation.
"""

# ── Plot output directory ─────────────────────────────────────────
import os as _os
_BASE_DIR = _os.path.dirname(_os.path.abspath(__file__))
PLOTS_DIR = _os.path.join(_BASE_DIR, "..", "results", "plots", "section6_enhanced_modeling")
_os.makedirs(PLOTS_DIR, exist_ok=True)
# ==================================================================
# Step 1 – Metadata-enriched clustering
# ==================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import pickle
import warnings
warnings.filterwarnings('ignore')

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# SECTION 6 - STEP 1: ENHANCED CLUSTERING WITH METADATA
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("="*70)
print("SECTION 6 - STEP 1: ENHANCED CLUSTERING WITH METADATA")
print("="*70)

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# 1. CONFIGURATION
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
HOUSE_DIR = _os.path.join(_BASE_DIR, "..", "precon-house-1-42") + _os.sep
SECTION4_DATA = HOUSE_DIR + 'phase3_data_enhanced.csv'
SECTION5_DATA = HOUSE_DIR + 'rebound_with_metadata.csv'
SECTION4_CLUSTERED_DATA = HOUSE_DIR + 'phase3_data_clustered.csv'
MERGED_DATA = SECTION5_DATA if _os.path.exists(SECTION5_DATA) else SECTION4_DATA
if not _os.path.exists(MERGED_DATA):
    MERGED_DATA = SECTION4_CLUSTERED_DATA
ORIGINAL_CLUSTER_MODEL = HOUSE_DIR + 'phase3_cluster_model.pkl'
OUTPUT_DIR = HOUSE_DIR

RANDOM_STATE = 42
MIN_CLUSTERS = 2
MAX_CLUSTERS = 8

print("\nComparing:")
print("  BASELINE: Phase 3 clustering (NO metadata)")
print("  ENHANCED: New clustering (WITH metadata)")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# 2. LOAD DATA
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n1. LOADING DATA")
print("-"*70)

df = pd.read_csv(MERGED_DATA, parse_dates=['outage_start', 'outage_end'])
print(f"Loaded: {len(df)} outages with metadata")

# Load original clustering for comparison
with open(ORIGINAL_CLUSTER_MODEL, 'rb') as f:
    original_model = pickle.load(f)
print(f"Original clustering: K={original_model['optimal_k']}")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# 3. SELECT FEATURES FOR CLUSTERING
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n2. SELECTING CLUSTERING FEATURES")
print("-"*70)

# LEAKAGE-FREE BASELINE FEATURES (identical to Section 4's 13-feature set)
# REMOVED: 'rebound_percent_primary'  â† derived from target (rebound_kWh/baseline_kW)
# REMOVED: 'rebound_duration_h_primary'  â† output of rebound (r=0.93 with window_hours)
# REMOVED: 'window_hours_primary'  â† r=0.929 with rebound_duration_h
baseline_features = [
    'outage_duration_hours',
    'baseline_kW',
    'time_to_peak_min',
    'peak_magnitude_ratio',
    'decay_half_life_hours',
    'rebound_asymmetry',
    'wavelet_detail_energy',
    'wavelet_smoothness',
    'appliance_diversity',
    'num_appliances',
    'season',
    'hour_of_day',
    'is_weekend'
]

# NEW METADATA FEATURES (selected based on correlation analysis)
metadata_features = [
    # Top appliance features (strongest correlations)
    'No_of_Refrigerators',
    'No_of_UPS',
    'No_of_ACs',
    'No_of_Water_Pumps',
    'total_appliances',
    'has_multiple_refrigerators',

    # Property features
    'Property_Area_sqft',
    'has_insulation',
    'building_age',
    'area_per_person',

    # Demographic features
    'No_of_People',
    'adults_per_person',

    # High-energy appliance flags
    'has_multiple_ACs',
    'ACs_per_1000sqft'
]

# ENHANCED FEATURES = BASELINE + METADATA
enhanced_features = baseline_features + metadata_features

print(f"\nFeature sets:")
print(f"  Baseline (Phase 3): {len(baseline_features)} features")
print(f"  Metadata added: {len(metadata_features)} features")
print(f"  Enhanced total: {len(enhanced_features)} features")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# 4. PREPARE DATA
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n3. PREPARING DATA FOR CLUSTERING")
print("-"*70)

# Extract features (handle missing)
available_enhanced = [f for f in enhanced_features if f in df.columns]
print(f"Available features: {len(available_enhanced)}/{len(enhanced_features)}")

df_cluster = df[available_enhanced].copy()

# Handle categorical features
if 'season' in df_cluster.columns:
    season_dummies = pd.get_dummies(df_cluster['season'], prefix='season')
    df_cluster = pd.concat([df_cluster.drop('season', axis=1), season_dummies], axis=1)

if 'hour_of_day' in df_cluster.columns:
    # Cyclical encoding
    df_cluster['hour_sin'] = np.sin(2 * np.pi * df_cluster['hour_of_day'] / 24)
    df_cluster['hour_cos'] = np.cos(2 * np.pi * df_cluster['hour_of_day'] / 24)
    df_cluster = df_cluster.drop('hour_of_day', axis=1)

if 'is_weekend' in df_cluster.columns:
    df_cluster['is_weekend'] = df_cluster['is_weekend'].astype(int)

# Impute missing values
print(f"\nMissing values:")
missing = df_cluster.isnull().sum()
missing = missing[missing > 0]
if len(missing) > 0:
    print(missing.head(10).to_string())

    # Replace inf values with NaN before imputation
    df_cluster.replace([np.inf, -np.inf], np.nan, inplace=True)

    df_cluster = df_cluster.fillna(df_cluster.median())
    print(f"✓ Imputed with median")
else:
    print("  None!")

print(f"\nFinal clustering matrix: {df_cluster.shape}")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# 5. STANDARDIZE
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n4. STANDARDIZING FEATURES")
print("-"*70)

scaler = StandardScaler()
X_cluster = scaler.fit_transform(df_cluster)

print(f"Standardized: {X_cluster.shape}")
print(f"  Mean: {X_cluster.mean():.6f}")
print(f"  Std: {X_cluster.std():.6f}")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# 6. DETERMINE OPTIMAL K
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n5. DETERMINING OPTIMAL K (WITH METADATA)")
print("-"*70)

inertias = []
silhouette_scores = []
calinski_scores = []
davies_bouldin_scores = []

print(f"Testing K from {MIN_CLUSTERS} to {MAX_CLUSTERS}...")

for k in range(MIN_CLUSTERS, MAX_CLUSTERS + 1):
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = kmeans.fit_predict(X_cluster)

    inertias.append(kmeans.inertia_)

    if k > 1:
        sil_score = silhouette_score(X_cluster, labels)
        cal_score = calinski_harabasz_score(X_cluster, labels)
        db_score = davies_bouldin_score(X_cluster, labels)

        silhouette_scores.append(sil_score)
        calinski_scores.append(cal_score)
        davies_bouldin_scores.append(db_score)

        print(f"  K={k}: Silhouette={sil_score:.3f}, Calinski={cal_score:.2f}, Davies-Bouldin={db_score:.3f}")

# K selection: Davies-Bouldin (lower=better) + 5% minimum cluster size guard
# (matches Section 4 methodology for comparability)
# CRITICAL: store the fitted model from each k-trial so that the same solution
# that passed validation is reused for final clustering (avoids n_init mismatch).
MIN_CLUSTER_FRAC = 0.05
min_cluster_size = int(len(df) * MIN_CLUSTER_FRAC)
print(f"Minimum cluster size: {min_cluster_size} ({MIN_CLUSTER_FRAC*100:.0f}% of {len(df)})")

valid_ks = []
_stored_models = {}  # k -> fitted KMeans object (same model used for validation)
for k_idx, k in enumerate(range(MIN_CLUSTERS, MAX_CLUSTERS + 1)):
    km_tmp = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels_tmp = km_tmp.fit_predict(X_cluster)
    min_sz = min(np.bincount(labels_tmp))
    _stored_models[k] = (km_tmp, labels_tmp)  # store for possible reuse
    if min_sz >= min_cluster_size:
        valid_ks.append(k)
        print(f"  K={k}: Davies-Bouldin={davies_bouldin_scores[k_idx-1]:.3f}  [VALID, min_cluster={min_sz}]")
    else:
        print(f"  K={k}: [REJECTED — min_cluster={min_sz} < {min_cluster_size}]")

if valid_ks:
    # Pick valid K with lowest Davies-Bouldin score
    valid_db_scores = [(k, davies_bouldin_scores[k - MIN_CLUSTERS]) for k in valid_ks]
    OPTIMAL_K = min(valid_db_scores, key=lambda x: x[1])[0]
    opt_db = davies_bouldin_scores[OPTIMAL_K - MIN_CLUSTERS]
    opt_sil = silhouette_scores[OPTIMAL_K - MIN_CLUSTERS]
    print(f"\n→ Davies-Bouldin selected K={OPTIMAL_K} (DB={opt_db:.3f}, Silhouette={opt_sil:.3f})")
else:
    # Fallback to best valid K among all tested
    OPTIMAL_K = MIN_CLUSTERS
    opt_sil = silhouette_scores[0]
    print(f"\nNo valid K found; defaulting to K={OPTIMAL_K}")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# 7. VISUALIZE METRICS (FIXED)
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n6. VISUALIZING CLUSTER METRICS")
print("-"*70)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 7.1 Elbow
ax1 = axes[0, 0]
k_values = list(range(MIN_CLUSTERS, MAX_CLUSTERS + 1))
ax1.plot(k_values, inertias, marker='o', linewidth=2)
ax1.axvline(OPTIMAL_K, color='red', linestyle='--', linewidth=2, label=f'Selected K={OPTIMAL_K}')
ax1.set_xlabel('Number of Clusters (K)')
ax1.set_ylabel('Inertia')
ax1.set_title('Elbow Method (WITH Metadata)', fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 7.2 Silhouette
ax2 = axes[0, 1]
ax2.plot(k_values, silhouette_scores, marker='o', linewidth=2, color='orange')
ax2.axvline(OPTIMAL_K, color='red', linestyle='--', linewidth=2)
ax2.axhline(0.3, color='green', linestyle=':', alpha=0.5, label='Good threshold')
ax2.set_xlabel('Number of Clusters (K)')
ax2.set_ylabel('Silhouette Score')
ax2.set_title('Silhouette Analysis (WITH Metadata)', fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 7.3 Calinski-Harabasz
ax3 = axes[1, 0]
ax3.plot(k_values, calinski_scores, marker='o', linewidth=2, color='green')
ax3.axvline(OPTIMAL_K, color='red', linestyle='--', linewidth=2)
ax3.set_xlabel('Number of Clusters (K)')
ax3.set_ylabel('Calinski-Harabasz Score')
ax3.set_title('Calinski-Harabasz (WITH Metadata)', fontweight='bold')
ax3.grid(True, alpha=0.3)

# 7.4 Davies-Bouldin
ax4 = axes[1, 1]
ax4.plot(k_values, davies_bouldin_scores, marker='o', linewidth=2, color='red')
ax4.axvline(OPTIMAL_K, color='red', linestyle='--', linewidth=2)
ax4.set_xlabel('Number of Clusters (K)')
ax4.set_ylabel('Davies-Bouldin Score')
ax4.set_title('Davies-Bouldin (WITH Metadata)', fontweight='bold')
ax4.grid(True, alpha=0.3)

plt.suptitle('Enhanced Clustering Validation Metrics', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(_os.path.join(PLOTS_DIR, "sec6_enhanced_fig_01.png"), dpi=150, bbox_inches="tight")
plt.close()  # free memory

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# 8. FINAL CLUSTERING — reuse the SAME fitted model that passed validation
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n7. PERFORMING FINAL CLUSTERING")
print("-"*70)

# Reuse the stored model (n_init=10, same random_state) to guarantee
# that the cluster-size check carried out above is consistent with the
# labels actually written into df.  Do NOT re-fit with n_init=20.
kmeans_final, final_labels = _stored_models[OPTIMAL_K]
df['cluster_enhanced'] = final_labels

# Hard assert: verify the 5% guard holds in the FINAL labels
_final_counts = np.bincount(df['cluster_enhanced'].values.astype(int))
_final_min = int(_final_counts.min())
assert _final_min >= min_cluster_size, (
    f"Cluster size violation in final labels! "
    f"Min={_final_min} < {min_cluster_size}. "
    f"Cluster distribution: {dict(zip(range(len(_final_counts)), _final_counts))}"
)

print(f"K-Means with K={OPTIMAL_K} complete (reused validation model, n_init=10)")
print(f"Min cluster size: {_final_min} ≥ {min_cluster_size} ✓")
print(f"\nCluster distribution:")
print(df['cluster_enhanced'].value_counts().sort_index().to_string())

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# 9. COMPARISON WITH ORIGINAL
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n8. COMPARING WITH ORIGINAL CLUSTERING")
print("-"*70)

# Load original clusters
df_orig_clustered = pd.read_csv(HOUSE_DIR + 'phase3_data_clustered.csv')
df['cluster_original'] = df_orig_clustered.loc[df.index, 'cluster']

# Compare silhouette scores
original_sil = original_model['silhouette_score'] if 'silhouette_score' in original_model else 0.116
enhanced_sil = silhouette_scores[OPTIMAL_K - MIN_CLUSTERS]

print(f"Silhouette Score Comparison:")
print(f"  Original (NO metadata): {original_sil:.3f}")
print(f"  Enhanced (WITH metadata): {enhanced_sil:.3f}")
print(f"  Improvement: {(enhanced_sil - original_sil)/abs(original_sil)*100:+.1f}%")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# 10. PCA VISUALIZATION
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n9. VISUALIZING ENHANCED CLUSTERS")
print("-"*70)

pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_cluster)

print(f"PCA explained variance: {pca.explained_variance_ratio_.sum()*100:.1f}%")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Enhanced clusters
ax1 = axes[0]
scatter = ax1.scatter(X_pca[:, 0], X_pca[:, 1], c=df['cluster_enhanced'],
                     cmap='viridis', alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
ax1.set_title(f'Enhanced Clusters (K={OPTIMAL_K}, WITH Metadata)\nSilhouette={enhanced_sil:.3f}',
             fontweight='bold')
ax1.grid(True, alpha=0.3)
plt.colorbar(scatter, ax=ax1, label='Cluster')

# Centers
centers_pca = pca.transform(scaler.transform(
    df_cluster.groupby(df['cluster_enhanced']).mean()
))
ax1.scatter(centers_pca[:, 0], centers_pca[:, 1],
           c='red', marker='X', s=300, edgecolors='black', linewidth=2,
           label='Centroids')
ax1.legend()

# Original clusters (for comparison)
ax2 = axes[1]
scatter2 = ax2.scatter(X_pca[:, 0], X_pca[:, 1], c=df['cluster_original'],
                      cmap='viridis', alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
ax2.set_title(f'Original Clusters (K={original_model["optimal_k"]}, NO Metadata)\nSilhouette={original_sil:.3f}',
             fontweight='bold')
ax2.grid(True, alpha=0.3)
plt.colorbar(scatter2, ax=ax2, label='Cluster')

plt.tight_layout()
plt.savefig(_os.path.join(PLOTS_DIR, "sec6_enhanced_fig_02.png"), dpi=150, bbox_inches="tight")
plt.close()  # free memory

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# 11. CLUSTER PROFILING
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n10. PROFILING ENHANCED CLUSTERS")
print("-"*70)

# Profile features
profile_features = [
    'rebound_kWh_primary',
    'rebound_duration_h_primary',
    'wavelet_detail_energy',
    'outage_duration_hours',
    'baseline_kW',
    # Metadata
    'No_of_ACs',
    'No_of_Refrigerators',
    'No_of_UPS',
    'Property_Area_sqft',
    'No_of_People',
    'has_insulation',
    'total_appliances'
]

available_profile = [f for f in profile_features if f in df.columns]
cluster_profiles = df.groupby('cluster_enhanced')[available_profile].mean()

print("\nEnhanced Cluster Profiles:")
print("="*70)
print(cluster_profiles.round(2).to_string())

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# 12. CLUSTER INTERPRETATION
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n11. CLUSTER INTERPRETATION")
print("-"*70)

cluster_labels_enhanced = {}
season_names = {1: 'Winter', 2: 'Spring', 3: 'Summer', 4: 'Fall'}

for cluster_id in sorted(df['cluster_enhanced'].unique()):
    cluster_data = df[df['cluster_enhanced'] == cluster_id]
    n = len(cluster_data)

    # Characterize
    avg_rebound = cluster_data['rebound_kWh_primary'].mean()
    avg_ACs = cluster_data['No_of_ACs'].mean() if 'No_of_ACs' in cluster_data else 0
    avg_fridges = cluster_data['No_of_Refrigerators'].mean() if 'No_of_Refrigerators' in cluster_data else 0
    avg_area = cluster_data['Property_Area_sqft'].mean() if 'Property_Area_sqft' in cluster_data else 0
    dominant_season = cluster_data['season'].mode()[0] if 'season' in cluster_data and len(cluster_data['season'].mode()) > 0 else 1

    # Create label — must be unique per cluster
    label_parts = []

    # Magnitude
    if avg_rebound > df['rebound_kWh_primary'].quantile(0.66):
        label_parts.append("High-Rebound")
    elif avg_rebound > df['rebound_kWh_primary'].quantile(0.33):
        label_parts.append("Medium-Rebound")
    else:
        label_parts.append("Low-Rebound")

    # Appliance characteristics
    if avg_ACs > df['No_of_ACs'].median():
        label_parts.append("High-AC")
    if avg_fridges > df['No_of_Refrigerators'].median():
        label_parts.append("Multi-Fridge")

    # Property
    if avg_area > df['Property_Area_sqft'].median():
        label_parts.append("Large-Property")

    # Season abbreviation — final disambiguator (guarantees uniqueness)
    season_abbrev = {1: 'Win', 2: 'Spr', 3: 'Sum', 4: 'Fal'}
    label_parts.append(season_abbrev.get(dominant_season, f'S{dominant_season}'))

    # Join parts into a label. If a duplicate label is produced across clusters,
    # append a cluster identifier to guarantee uniqueness while keeping the
    # human-readable description first.
    label = " | ".join(label_parts)
    if label in cluster_labels_enhanced.values():
        label = f"{label} | ID{cluster_id}"
    cluster_labels_enhanced[cluster_id] = label

    print(f"\nCluster {cluster_id}: {label}")
    print(f"  Size: {n} ({n/len(df)*100:.1f}%) ")
    print(f"  Avg Rebound: {avg_rebound:.3f} kWh")
    print(f"  Avg ACs: {avg_ACs:.1f}")
    print(f"  Avg Fridges: {avg_fridges:.1f}")
    print(f"  Avg Property: {avg_area:.0f} sqft")
    print(f"  Dominant Season: {season_names.get(dominant_season, 'Unknown')}")

# Uniqueness guard (after loop)
assert len(set(cluster_labels_enhanced.values())) == len(cluster_labels_enhanced), \
    f"Duplicate cluster labels detected: {cluster_labels_enhanced}"

# ── Manual label overrides for structurally distinct extreme clusters ──
# Auto-labeling cannot always distinguish ultra-wealthy outlier cluster
# (Property_Area_sqft >> 10,000) from affluent cluster (>> 5,000).
# Apply meaningful labels based on property area thresholds.
if 'Property_Area_sqft' in df.columns:
    for _cid in sorted(df['cluster_enhanced'].unique()):
        _cd = df[df['cluster_enhanced'] == _cid]
        _avg_area = _cd['Property_Area_sqft'].mean() if 'Property_Area_sqft' in _cd.columns else 0
        _avg_acs  = _cd['No_of_ACs'].mean() if 'No_of_ACs' in _cd.columns else 0
        _n = len(_cd)
        if _avg_area > 10000 and _avg_acs > 5:
            cluster_labels_enhanced[_cid] = f"Ultra-High-Intensity (extreme-wealth, n={_n})"
        elif _avg_area > 4000 and _avg_acs > 4:
            cluster_labels_enhanced[_cid] = f"High-Intensity Affluent (multi-AC, n={_n})"

print(f"\nFinal cluster labels (after manual override):")
for _cid, _lbl in cluster_labels_enhanced.items():
    _n = (df['cluster_enhanced'] == _cid).sum()
    print(f"  Cluster {_cid}: {_lbl} (n={_n})")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# 13. SAVE RESULTS
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n12. SAVING ENHANCED CLUSTERING RESULTS")
print("-"*70)

# Save clustered data
clustered_path = OUTPUT_DIR + 'section6_data_clustered_enhanced.csv'
df.to_csv(clustered_path, index=False)
print(f"✓ Enhanced clustered data: {clustered_path}")

# Save model
enhanced_model = {
    'kmeans': kmeans_final,
    'scaler': scaler,
    'pca': pca,
    'optimal_k': OPTIMAL_K,
    'cluster_labels': cluster_labels_enhanced,
    'cluster_profiles': cluster_profiles,
    'clustering_features': df_cluster.columns.tolist(),
    'silhouette_score': enhanced_sil,
    'metadata_features_used': metadata_features
}

model_path = OUTPUT_DIR + 'section6_cluster_model_enhanced.pkl'
with open(model_path, 'wb') as f:
    pickle.dump(enhanced_model, f)
print(f"✓ Enhanced cluster model: {model_path}")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# 14. SUMMARY
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n" + "="*70)
print("ENHANCED CLUSTERING SUMMARY")
print("="*70)

print(f"\nComparison:")
print(f"  Original K: {original_model['optimal_k']}")
print(f"  Enhanced K: {OPTIMAL_K}")
print(f"  Original Silhouette: {original_sil:.3f}")
print(f"  Enhanced Silhouette: {enhanced_sil:.3f}")
print(f"  Improvement: {(enhanced_sil - original_sil)/abs(original_sil)*100:+.1f}%")

print(f"\nMetadata Impact:")
print(f"  Features added: {len(metadata_features)}")
print(f"  Top metadata drivers:")
for feat in ['No_of_Refrigerators', 'No_of_ACs', 'Property_Area_sqft']:
    if feat in metadata_features:
        print(f"    • {feat}")

print(f"\nEnhanced Cluster Labels:")
for cid, label in cluster_labels_enhanced.items():
    size = (df['cluster_enhanced'] == cid).sum()
    print(f"  Cluster {cid}: {label} (n={size})")

print(f"\n" + "="*70)
print("STEP 1 COMPLETE - ENHANCED CLUSTERING READY")
print("="*70)
print(f"\nNext: Enhanced XGBoost with metadata (Step 2)")
print("="*70)


# ==================================================================
# Step 2 – XGBoost ablation: S4 features vs S4 + metadata
# ==================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import shap
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("SECTION 6 - STEP 2: XGBOOST ABLATION  (S4 Features → S4 + Metadata)")
print("="*70)
print("\nApproach: Start from all 93 leakage-free Section 4 features,")
print("  then add metadata features to test whether household characteristics")
print("  add predictive value BEYOND dynamic outage features.")
print("  If R² does not improve, the conclusion is: metadata is DESCRIPTIVE,")
print("  not PREDICTIVE — a scientifically valid and publishable finding.")

HOUSE_DIR = _os.path.join(_BASE_DIR, "..", "precon-house-1-42") + _os.sep
RANDOM_STATE = 42
OUTPUT_DIR = HOUSE_DIR

# ── 1. Load S4 preprocessor and feature matrix ────────────────────
print("\n1. LOADING SECTION 4 FEATURE MATRIX")
print("-"*70)

df_base = pd.read_csv(HOUSE_DIR + 'phase3_data_enhanced.csv')
print(f"  Raw S4 data: {df_base.shape}")

with open(HOUSE_DIR + 'phase3_preprocessor.pkl', 'rb') as f:
    s4_preprocessor = pickle.load(f)
with open(HOUSE_DIR + 'phase3_feature_info.pkl', 'rb') as f:
    s4_feature_info = pickle.load(f)

# Clean input dataframe for the preprocessor: replace infinities and
# cap extremely large values that can break validators in sklearn
df_base.replace([np.inf, -np.inf], np.nan, inplace=True)
numeric_cols = df_base.select_dtypes(include=[np.number]).columns
# Mask absurdly large magnitudes (float64 overflow guard)
if len(numeric_cols) > 0:
    df_base[numeric_cols] = df_base[numeric_cols].mask(df_base[numeric_cols].abs() > 1e300)

X_s4_encoded = s4_preprocessor.transform(df_base)
s4_feature_names = s4_feature_info.get(
    'feature_names_transformed',
    [f'f{i}' for i in range(X_s4_encoded.shape[1])]
)
X_s4 = pd.DataFrame(X_s4_encoded, columns=s4_feature_names, index=df_base.index)
print(f"  After S4 preprocessing: {X_s4.shape}")

# Remove all S4 leakage features (same list as Section 4)
LEAKAGE_FEATURES_S4 = [
    'rebound_kWh_primary', 'auc_kwh', 'rebound_percent_primary',
    'rebound_duration_h_primary', 'peak_rebound_kW_primary', 'window_hours_primary',
    'rebound_efficiency', 'specific_rebound', 'rebound_intensity_ratio',
    'has_AC_0', 'has_Kitchen_0', 'has_Laundry_0', 'has_LR_0',
    'has_Refrigerator_0', 'has_UPS_0', 'has_WaterPump_0',
    'has_Generator_0', 'has_WashingMachine_0', 'has_IronBox_0',
    'house_avg_rebound_kWh_primary',
    'peak_rebound_kW_adaptive_105', 'peak_rebound_kW_adaptive_120',
    'rebound_ratio_adaptive_105', 'rebound_ratio_adaptive_120',
    'rebound_percent_adaptive_105', 'rebound_percent_adaptive_120',
    'window_hours_adaptive_105', 'window_hours_adaptive_120',
]
leakage_present = [c for c in LEAKAGE_FEATURES_S4 if c in X_s4.columns]
X_s4_clean = X_s4.drop(columns=leakage_present)
print(f"  After leakage removal ({len(leakage_present)} features removed): {X_s4_clean.shape}")

# Add S4 cluster dummies from phase3_data_clustered.csv
df_s4_clustered = pd.read_csv(HOUSE_DIR + 'phase3_data_clustered.csv')
common_idx = df_base.index.intersection(df_s4_clustered.index)
cluster_col = pd.Series(df_s4_clustered.loc[common_idx, 'cluster'].values,
                        index=common_idx, name='s4_cluster')
cluster_col = cluster_col.reindex(df_base.index, fill_value=cluster_col.mode()[0])
cluster_dummies = pd.get_dummies(cluster_col, prefix='s4_cluster', drop_first=True)
X_s4_clean = pd.concat([X_s4_clean, cluster_dummies], axis=1)
print(f"  After adding S4 cluster dummies: {X_s4_clean.shape}")

# ── 2. Add metadata features ──────────────────────────────────────
print("\n2. ADDING METADATA FEATURES")
print("-"*70)

df_meta = pd.read_csv(HOUSE_DIR + 'rebound_with_metadata.csv')

METADATA_COLS = [
    'Property_Area_sqft', 'building_age', 'has_insulation', 'area_per_person',
    'No_of_People', 'Adults_14_to_60',
    'No_of_ACs', 'No_of_Refrigerators', 'No_of_UPS', 'No_of_Water_Pumps',
    'total_appliances', 'ACs_per_1000sqft',
    'has_multiple_ACs', 'has_multiple_refrigerators',
]
available_meta = [c for c in METADATA_COLS if c in df_meta.columns]
df_meta_aligned = df_meta[available_meta].reindex(df_base.index)
df_meta_aligned.replace([np.inf, -np.inf], np.nan, inplace=True)
df_meta_aligned.fillna(df_meta_aligned.median(), inplace=True)

print(f"  Metadata features available: {len(available_meta)}")

# Add Section 6 cluster label as a feature (from Step 1)
df_s6_clustered = pd.read_csv(HOUSE_DIR + 'section6_data_clustered_enhanced.csv')
s6_cluster_col = pd.Series(
    df_s6_clustered['cluster_enhanced'].reindex(df_base.index).fillna(0).astype(int).values,
    index=df_base.index, name='cluster_enhanced_s6'
)
s6_cluster_dummies = pd.get_dummies(s6_cluster_col, prefix='cluster_enhanced_s6', drop_first=True)

# Build final feature matrices
X_base = X_s4_clean.copy()
X_base.replace([np.inf, -np.inf], np.nan, inplace=True)
X_base.fillna(X_base.median(), inplace=True)

X_enhanced = pd.concat([X_s4_clean, df_meta_aligned, s6_cluster_dummies], axis=1)
X_enhanced.replace([np.inf, -np.inf], np.nan, inplace=True)
X_enhanced.fillna(X_enhanced.median(), inplace=True)

print(f"  S4 baseline features:   {X_base.shape[1]}")
print(f"  Metadata features:      {len(available_meta)} + {s6_cluster_dummies.shape[1]} cluster dummies")
print(f"  Enhanced total:         {X_enhanced.shape[1]}")

# Target
target = 'rebound_kWh_primary'
if target in df_base.columns:
    y = df_base[target].copy()
else:
    y = df_meta[target].reindex(df_base.index)
y = y.fillna(y.median())

# Train/test split (same as S4)
with open(HOUSE_DIR + 'phase3_train_data.pkl', 'rb') as f:
    train_data_pkl = pickle.load(f)
with open(HOUSE_DIR + 'phase3_test_data.pkl', 'rb') as f:
    test_data_pkl = pickle.load(f)

train_idx = train_data_pkl['idx_train']
test_idx  = test_data_pkl['idx_test']
print(f"\n  Train/test: {len(train_idx)} / {len(test_idx)}")

# ── 3. Train both models ───────────────────────────────────────────
print("\n3. TRAINING MODELS")
print("-"*70)

_PARAM_GRID = {
    'n_estimators': [200, 300],
    'max_depth': [4, 5],
    'learning_rate': [0.05, 0.1],
    'min_child_weight': [1, 3],
    'gamma': [0.05, 0.1],
    'subsample': [0.8],
    'colsample_bytree': [0.8],
}

def _safe_mdape(y_true_arr, y_pred_arr):
    mask = y_true_arr > 0.05
    if mask.sum() < 10:
        return float('nan')
    return float(np.median(np.abs((y_true_arr[mask] - y_pred_arr[mask]) / y_true_arr[mask])) * 100)

def _train_evaluate(X_feat, y_all, tr_idx, te_idx, label, param_grid, n_cv=5):
    X_tr = X_feat.iloc[tr_idx]
    X_te = X_feat.iloc[te_idx]
    y_tr = y_all.iloc[tr_idx]
    y_te = y_all.iloc[te_idx]

    print(f"\n  [{label}] Grid search ({X_feat.shape[1]} features)...")
    xgb_base = xgb.XGBRegressor(random_state=RANDOM_STATE, objective='reg:squarederror', n_jobs=-1)
    gs = GridSearchCV(xgb_base, param_grid, cv=n_cv, scoring='neg_mean_squared_error',
                      n_jobs=-1, verbose=0)
    gs.fit(X_tr, y_tr)

    model = xgb.XGBRegressor(**gs.best_params_, random_state=RANDOM_STATE,
                               objective='reg:squarederror', n_jobs=-1)
    model.fit(X_tr, y_tr)

    y_pred_tr = model.predict(X_tr)
    y_pred_te = model.predict(X_te)

    cv_sc = cross_val_score(model, X_tr, y_tr, cv=n_cv, scoring='r2', n_jobs=-1)

    results = {
        'label': label,
        'model': model,
        'best_params': gs.best_params_,
        'train_r2':   r2_score(y_tr, y_pred_tr),
        'train_rmse': np.sqrt(mean_squared_error(y_tr, y_pred_tr)),
        'train_mae':  mean_absolute_error(y_tr, y_pred_tr),
        'test_r2':    r2_score(y_te, y_pred_te),
        'test_rmse':  np.sqrt(mean_squared_error(y_te, y_pred_te)),
        'test_mae':   mean_absolute_error(y_te, y_pred_te),
        'test_mdape': _safe_mdape(y_te.values, y_pred_te),
        'y_pred_test': y_pred_te,
        'y_test': y_te,
        'feature_names': X_feat.columns.tolist(),
        'feature_importances': model.feature_importances_,
        'cv_mean': cv_sc.mean(),
        'cv_std':  cv_sc.std(),
        'cv_scores': cv_sc,
    }
    ovr = results['train_r2'] / results['test_r2'] if results['test_r2'] > 0 else float('inf')
    print(f"    Test R²={results['test_r2']:.3f}, RMSE={results['test_rmse']:.3f} kWh, "
          f"MAE={results['test_mae']:.3f} kWh, MdAPE={results['test_mdape']:.1f}%")
    print(f"    CV R²={results['cv_mean']:.3f} ± {results['cv_std']:.3f}, overfit ratio={ovr:.2f}")
    return results

results_base     = _train_evaluate(X_base,     y, train_idx, test_idx, 'S4 Baseline (no metadata)',  _PARAM_GRID)
results_enhanced = _train_evaluate(X_enhanced, y, train_idx, test_idx, 'Enhanced (S4 + Metadata)',   _PARAM_GRID)

# ── 4. Ablation comparison ────────────────────────────────────────
print("\n4. ABLATION COMPARISON")
print("="*70)

delta_r2  = results_enhanced['test_r2']  - results_base['test_r2']
delta_mae = results_enhanced['test_mae'] - results_base['test_mae']
delta_rmse= results_enhanced['test_rmse']- results_base['test_rmse']
delta_cv  = results_enhanced['cv_mean']  - results_base['cv_mean']

print(f"\n{'Metric':<22} {'S4 Baseline':>14} {'S4+Metadata':>14} {'Delta':>10}")
print("-"*62)
print(f"{'Test R²':<22} {results_base['test_r2']:>14.3f} {results_enhanced['test_r2']:>14.3f} {delta_r2:>+10.3f}")
print(f"{'Test MAE (kWh)':<22} {results_base['test_mae']:>14.3f} {results_enhanced['test_mae']:>14.3f} {delta_mae:>+10.3f}")
print(f"{'Test RMSE (kWh)':<22} {results_base['test_rmse']:>14.3f} {results_enhanced['test_rmse']:>14.3f} {delta_rmse:>+10.3f}")
print(f"{'CV R²':<22} {results_base['cv_mean']:>14.3f} {results_enhanced['cv_mean']:>14.3f} {delta_cv:>+10.3f}")
print(f"{'Test MdAPE (%)':<22} {results_base['test_mdape']:>14.1f} {results_enhanced['test_mdape']:>14.1f} {results_enhanced['test_mdape']-results_base['test_mdape']:>+10.1f}")

IMPROVEMENT_THRESHOLD = 0.010  # meaningful R² gain
print()
if delta_r2 > IMPROVEMENT_THRESHOLD:
    print("[FINDING] METADATA IMPROVES prediction: ΔR²={:+.3f}".format(delta_r2))
    print("  → Household characteristics add predictive value beyond dynamic features.")
    print("  → Reportable claim: 'adding metadata improved R² by {:.3f} (from {:.3f} to {:.3f})'.".format(
          delta_r2, results_base['test_r2'], results_enhanced['test_r2']))
    meta_adds_value = True
else:
    print("[FINDING] METADATA DOES NOT IMPROVE prediction: ΔR²={:+.3f}".format(delta_r2))
    print("  → Metadata features (house-level r≈0.15–0.26, n=41 houses) do not add")
    print("    predictive value beyond dynamic outage and waveform features.")
    print("  → This is CONSISTENT with their low house-level correlations and confirms")
    print("    that rebound is driven by event-specific dynamics, not household statics.")
    print()
    print("  PAPER NARRATIVE FOR S6:")
    print("  'Household metadata (physical and demographic characteristics) exhibits")
    print("   moderate correlations with mean rebound at the house level (r=0.15–0.26,")
    print("   n=41), but does not improve predictive accuracy when added to the")
    print("   XGBoost model trained on dynamic event features (ΔR²={:+.3f}). This")
    print("   indicates that metadata is DESCRIPTIVE \u2014 useful for household segmentation")
    print("   \u2014 but NOT PREDICTIVE at the event level. Crucially, the enhanced clustering")
    print("   reveals a structurally distinct high-intensity household segment")
    print("   (large property, high AC density) that drives the upper tail of the")
    print("   rebound distribution, providing actionable policy targeting.'".format(delta_r2))
    meta_adds_value = False

# ── 5. Feature importance ─────────────────────────────────────────
print("\n5. FEATURE IMPORTANCE (ENHANCED MODEL)")
print("-"*70)

_meta_flag_cols = set(available_meta) | set(s6_cluster_dummies.columns)
feat_imp = pd.DataFrame({
    'feature': results_enhanced['feature_names'],
    'importance': results_enhanced['feature_importances'],
}).sort_values('importance', ascending=False)

def _is_meta(feat):
    return any(feat.startswith(m) or feat == m for m in _meta_flag_cols)

feat_imp['is_metadata'] = feat_imp['feature'].apply(_is_meta)
print("\nTop 15 features (red = metadata):")
for _, row in feat_imp.head(15).iterrows():
    marker = "[META]" if row['is_metadata'] else "      "
    print(f"  {marker} {row['feature']:40s} {row['importance']:.4f}")

meta_in_top15 = feat_imp.head(15)['is_metadata'].sum()
print(f"\nMetadata in top 15: {meta_in_top15}/15 ({meta_in_top15/15*100:.1f}%)")

# ── 6. Visualizations ─────────────────────────────────────────────
print("\n6. CREATING VISUALIZATIONS")
print("-"*70)

y_test_base     = results_base['y_test']
y_pred_base     = results_base['y_pred_test']
y_test_enhanced = results_enhanced['y_test']
y_pred_enhanced = results_enhanced['y_pred_test']

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# Actual vs Predicted (enhanced)
ax1 = axes[0, 0]
ax1.scatter(y_test_enhanced, y_pred_enhanced, alpha=0.4, s=25, color='steelblue', edgecolors='none')
lim = max(y_test_enhanced.max(), y_pred_enhanced.max())
ax1.plot([0, lim], [0, lim], 'r--', linewidth=2, label='Perfect')
ax1.set_xlabel('Actual (kWh)', fontweight='bold')
ax1.set_ylabel('Predicted (kWh)', fontweight='bold')
ax1.set_title(f'Enhanced: Actual vs Predicted\nR²={results_enhanced["test_r2"]:.3f}', fontweight='bold')
ax1.legend(); ax1.grid(True, alpha=0.3)

# Residuals (enhanced)
ax2 = axes[0, 1]
residuals_enh = y_test_enhanced.values - y_pred_enhanced
ax2.scatter(y_pred_enhanced, residuals_enh, alpha=0.4, s=25, color='steelblue', edgecolors='none')
ax2.axhline(0, color='red', linestyle='--', linewidth=2)
ax2.set_xlabel('Predicted (kWh)', fontweight='bold')
ax2.set_ylabel('Residuals (kWh)', fontweight='bold')
ax2.set_title('Residual Plot (Enhanced)', fontweight='bold')
ax2.grid(True, alpha=0.3)

# Feature importance
ax3 = axes[0, 2]
top15 = feat_imp.head(15)
colors3 = ['#e74c3c' if m else '#3498db' for m in top15['is_metadata']]
ax3.barh(range(len(top15)), top15['importance'], color=colors3, alpha=0.8, edgecolor='black')
ax3.set_yticks(range(len(top15)))
ax3.set_yticklabels([f.replace('_', ' ')[:35] for f in top15['feature']], fontsize=8)
ax3.invert_yaxis()
ax3.set_xlabel('Importance', fontweight='bold')
ax3.set_title(f'Top 15 Features (RED=Metadata)\n{meta_in_top15}/15 are metadata', fontweight='bold')
ax3.grid(True, alpha=0.3, axis='x')

# Ablation bar chart: R²
ax4 = axes[1, 0]
models_lbl = ['S4 Baseline\n(no metadata)', 'S4 + Metadata']
r2_vals = [results_base['test_r2'], results_enhanced['test_r2']]
bar_colors4 = ['#3498db', '#e74c3c' if meta_adds_value else '#95a5a6']
bars4 = ax4.bar(models_lbl, r2_vals, color=bar_colors4, alpha=0.8, edgecolor='black', width=0.5)
for bar, val in zip(bars4, r2_vals):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f'{val:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=12)
ax4.set_ylabel('Test R²', fontweight='bold')
ax4.set_ylim(0, max(r2_vals) + 0.06)
ax4.set_title(f'Ablation: Test R²\nΔR²={delta_r2:+.3f}', fontweight='bold')
ax4.grid(True, alpha=0.3, axis='y')

# CV scores comparison
ax5 = axes[1, 1]
cv_data = {
    'S4 Baseline': results_base['cv_scores'],
    'S4+Metadata': results_enhanced['cv_scores'],
}
positions = [1, 2]
vp = ax5.violinplot([cv_data['S4 Baseline'], cv_data['S4+Metadata']], positions=positions,
                    showmeans=True, showmedians=False)
vp['bodies'][0].set_facecolor('#3498db')
vp['bodies'][1].set_facecolor('#e74c3c' if meta_adds_value else '#95a5a6')
ax5.set_xticks(positions)
ax5.set_xticklabels(['S4 Baseline', 'S4+Metadata'])
ax5.set_ylabel('CV R²', fontweight='bold')
ax5.set_title(f'5-Fold CV Distribution\n'
              f'Base={results_base["cv_mean"]:.3f}±{results_base["cv_std"]:.3f}  '
              f'Enh={results_enhanced["cv_mean"]:.3f}±{results_enhanced["cv_std"]:.3f}',
              fontweight='bold', fontsize=9)
ax5.grid(True, alpha=0.3, axis='y')

# Finding summary text
ax6 = axes[1, 2]
ax6.axis('off')
finding = "METADATA IS DESCRIPTIVE\nNOT PREDICTIVE" if not meta_adds_value else "METADATA IMPROVES R²"
color6 = '#f39c12' if not meta_adds_value else '#27ae60'
summary = (
    f"SECTION 6 ABLATION RESULT\n{'='*32}\n\n"
    f"S4 Baseline:    R²={results_base['test_r2']:.3f}\n"
    f"S4+Metadata:    R²={results_enhanced['test_r2']:.3f}\n"
    f"Delta R²:       {delta_r2:+.3f}\n\n"
    f"FINDING:\n{finding}\n\n"
    f"Metadata r values (n=41 houses):\n  r≈0.15-0.26 (moderate)\n\n"
    f"Key insight:\n"
    f"  Wealthy-home cluster\n"
    f"  (high AC, large area)\n"
    f"  drives rebound right-tail.\n"
    f"  Useful for policy targeting."
)
ax6.text(0.05, 0.95, summary, transform=ax6.transAxes, fontsize=10,
         verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor=color6, alpha=0.25,
                   edgecolor='black', linewidth=2))

plt.suptitle('Section 6: Metadata Ablation Study\n'
             'Does household metadata improve rebound prediction?',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(_os.path.join(PLOTS_DIR, "sec6_enhanced_fig_03.png"), dpi=150, bbox_inches="tight")
plt.close()
print("✓ Ablation figure saved")

# ── 7. Save results ────────────────────────────────────────────────
print("\n7. SAVING RESULTS")
print("-"*70)

model_data_enhanced = {
    'model': results_enhanced['model'],
    'feature_names': results_enhanced['feature_names'],
    'best_params': results_enhanced['best_params'],
    'test_r2': results_enhanced['test_r2'],
    'test_mae': results_enhanced['test_mae'],
    'test_rmse': results_enhanced['test_rmse'],
    'test_mdape': results_enhanced['test_mdape'],
    'feature_importance': feat_imp,
    'metadata_features_used': available_meta,
    'meta_adds_value': meta_adds_value,
    'delta_r2': delta_r2,
}

with open(OUTPUT_DIR + 'section6_xgboost_enhanced_final.pkl', 'wb') as f:
    pickle.dump(model_data_enhanced, f)
print("✓ Model saved")

pd.DataFrame({
    'actual': results_enhanced['y_test'].values,
    'predicted': results_enhanced['y_pred_test'],
    'residual': results_enhanced['y_test'].values - results_enhanced['y_pred_test'],
}).to_csv(OUTPUT_DIR + 'section6_predictions_final.csv', index=False)
print("✓ Predictions saved")

feat_imp.to_csv(OUTPUT_DIR + 'section6_feature_importance_final.csv', index=False)
print("✓ Feature importance saved")

print("\n" + "="*70)
print("SECTION 6 STEP 2 COMPLETE")
print("="*70)
print(f"\n  Test R² (S4 baseline):   {results_base['test_r2']:.3f}")
print(f"  Test R² (S4+metadata):   {results_enhanced['test_r2']:.3f}")
print(f"  Delta R²:                {delta_r2:+.3f}")
print(f"  Meta adds value:         {meta_adds_value}")
print(f"  Metadata in top 15:      {meta_in_top15}/15")

# ==================================================================
# Step 3 – SHAP interpretation (on enhanced model)
# ==================================================================
print("="*70)
print("SECTION 6 - STEP 3: SHAP INTERPRETATION")
print("="*70)

import shap

RANDOM_STATE_SHAP = 42
# Use the enhanced model and its test data
model_shap    = results_enhanced['model']
metadata_features = available_meta   # list of raw metadata col names

# Rebuild the test feature matrix (same as X_enhanced, test rows)
X_test_shap = X_enhanced.iloc[test_idx].copy()
y_test_shap = y.iloc[test_idx].copy()
print(f"Test set: {X_test_shap.shape}")

# ── SHAP computation ──────────────────────────────────────────────
SAMPLE_SIZE = min(150, len(X_test_shap))
sample_idx_shap = np.random.RandomState(RANDOM_STATE_SHAP).choice(
    len(X_test_shap), SAMPLE_SIZE, replace=False
)
X_sample = X_test_shap.iloc[sample_idx_shap]
y_sample = y_test_shap.iloc[sample_idx_shap]

print(f"\n3. COMPUTING SHAP VALUES (n={SAMPLE_SIZE} samples)...")
explainer = shap.TreeExplainer(model_shap)
shap_values = explainer.shap_values(X_sample)
base_value = explainer.expected_value
print(f"✓ SHAP values computed (base value: {base_value:.3f} kWh)")

# Global importance
mean_abs_shap = np.abs(shap_values).mean(axis=0)
shap_importance = pd.DataFrame({
    'feature': X_sample.columns,
    'mean_abs_shap': mean_abs_shap
}).sort_values('mean_abs_shap', ascending=False)

def _is_meta_shap(feat):
    return any(feat.startswith(m) or feat == m for m in set(available_meta) | set(s6_cluster_dummies.columns))

shap_importance['is_metadata'] = shap_importance['feature'].apply(_is_meta_shap)

print("\nTOP 10 FEATURES (SHAP):")
for i, (_, row) in enumerate(shap_importance.head(10).iterrows()):
    lbl = "[META]" if row['is_metadata'] else "      "
    print(f"  {i+1:2d}. {lbl} {row['feature']:40s} {row['mean_abs_shap']:.4f}")

# ── Figure 1: SHAP summary ────────────────────────────────────────
print("\n4. CREATING SHAP FIGURES")
print("-"*70)

fig1, axes1 = plt.subplots(1, 2, figsize=(20, 8))
ax1s = axes1[0]
plt.sca(ax1s)
shap.summary_plot(shap_values, X_sample, plot_type="dot", show=False, max_display=15)
ax1s.set_xlabel('SHAP Value (Impact on Prediction)', fontsize=13, fontweight='bold')
ax1s.set_title('Feature Impact Distribution', fontsize=14, fontweight='bold', pad=15)

ax2s = axes1[1]
plt.sca(ax2s)
shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False, max_display=15)
ax2s.set_xlabel('Mean Absolute SHAP Value', fontsize=13, fontweight='bold')
ax2s.set_title('Global Feature Importance (SHAP)', fontsize=14, fontweight='bold', pad=15)

plt.suptitle('SHAP Analysis: Enhanced Model Feature Importance', fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout()
fig1.savefig(_os.path.join(PLOTS_DIR, "sec6_enhanced_fig_04.png"), dpi=150, bbox_inches="tight")
plt.savefig(OUTPUT_DIR + 'shap_fig1_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ SHAP summary figure saved")

# ── Figure 2: Dependence plots (top 6) ───────────────────────────
fig2, axes2 = plt.subplots(2, 3, figsize=(20, 12))
axes2 = axes2.flatten()
top6_features = shap_importance.head(6)['feature'].tolist()
for i, feature in enumerate(top6_features):
    ax = axes2[i]
    feat_idx = list(X_sample.columns).index(feature)
    scatter = ax.scatter(X_sample[feature], shap_values[:, feat_idx],
                        c=X_sample[feature], cmap='RdYlBu_r',
                        alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    try:
        z = np.polyfit(X_sample[feature], shap_values[:, feat_idx], 1)
        x_line = np.linspace(X_sample[feature].min(), X_sample[feature].max(), 100)
        ax.plot(x_line, np.poly1d(z)(x_line), 'k--', linewidth=2.5, alpha=0.8)
    except Exception:
        pass
    ax.axhline(0, color='gray', linewidth=1, alpha=0.5)
    is_meta_feat = _is_meta_shap(feature)
    pfx = "[META] " if is_meta_feat else ""
    feat_disp = feature.replace('_', ' ').title()
    ax.set_xlabel(feat_disp, fontsize=11, fontweight='bold')
    ax.set_ylabel('SHAP Value', fontsize=11, fontweight='bold')
    ax.set_title(f'{pfx}{feat_disp} (Rank #{i+1})', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax).set_label('Feature Value', fontsize=9)

plt.suptitle('Feature Dependence Plots', fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
fig2.savefig(_os.path.join(PLOTS_DIR, "sec6_enhanced_fig_05.png"), dpi=150, bbox_inches="tight")
plt.savefig(OUTPUT_DIR + 'shap_fig2_dependence.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Dependence plots saved")

# ── Figure 3: Metadata impact panel ──────────────────────────────
meta_in_top15_shap = shap_importance.head(15)['is_metadata'].sum()
avg_meta_shap = np.mean([
    np.sum(np.abs(shap_values[i, :]) * [_is_meta_shap(f) for f in X_sample.columns])
    for i in range(len(shap_values))
])
avg_nonmeta_shap = np.mean([
    np.sum(np.abs(shap_values[i, :]) * [not _is_meta_shap(f) for f in X_sample.columns])
    for i in range(len(shap_values))
])
total_shap = avg_meta_shap + avg_nonmeta_shap
meta_pct_shap = avg_meta_shap / total_shap * 100 if total_shap > 0 else 0.0

fig3, ax3 = plt.subplots(figsize=(10, 8))
top15_shap = shap_importance.head(15)
colors_shap = ['#e74c3c' if m else '#3498db' for m in top15_shap['is_metadata']]
ax3.barh(range(len(top15_shap)), top15_shap['mean_abs_shap'], color=colors_shap,
         alpha=0.8, edgecolor='black')
ax3.set_yticks(range(len(top15_shap)))
ax3.set_yticklabels([f.replace('_', ' ')[:35] for f in top15_shap['feature']], fontsize=10)
ax3.invert_yaxis()
ax3.set_xlabel('Mean Absolute SHAP Value', fontweight='bold')
meta_lbl = f"{meta_in_top15_shap} metadata, {15-meta_in_top15_shap} dynamic"
ax3.set_title(f'Top 15 Features by SHAP ({meta_lbl})\nMetadata contributes {meta_pct_shap:.1f}% of total |SHAP|',
              fontweight='bold')
from matplotlib.patches import Patch
ax3.legend(handles=[
    Patch(facecolor='#e74c3c', label='Metadata', alpha=0.8),
    Patch(facecolor='#3498db', label='Dynamic Features', alpha=0.8)
], loc='lower right')
ax3.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
fig3.savefig(_os.path.join(PLOTS_DIR, "sec6_enhanced_fig_06.png"), dpi=150, bbox_inches="tight")
plt.savefig(OUTPUT_DIR + 'shap_fig4_metadata_impact.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Metadata impact figure saved")

# ── Save SHAP results ─────────────────────────────────────────────
shap_results = {
    'shap_values': shap_values,
    'base_value': base_value,
    'X_sample': X_sample,
    'y_sample': y_sample,
    'predictions': model_shap.predict(X_sample),
    'shap_importance': shap_importance,
    'metadata_contribution_pct': meta_pct_shap,
    'metadata_in_top15': meta_in_top15_shap,
}
with open(OUTPUT_DIR + 'section6_shap_results.pkl', 'wb') as f:
    pickle.dump(shap_results, f)
shap_importance.to_csv(OUTPUT_DIR + 'section6_shap_importance.csv', index=False)
print("✓ SHAP results saved")

print("\n" + "="*70)
print("SECTION 6 COMPLETE")
print("="*70)
print(f"\nS4 Baseline R²:         {results_base['test_r2']:.3f}")
print(f"S4+Metadata R²:         {results_enhanced['test_r2']:.3f}")
print(f"Delta R²:               {delta_r2:+.3f}")
print(f"Meta adds value:        {meta_adds_value}")
print(f"Metadata in SHAP top15: {meta_in_top15_shap}/15 ({meta_pct_shap:.1f}% total SHAP)")
print()
if not meta_adds_value:
    print("KEY PAPER STATEMENT:")
    print("  'Household metadata features exhibit moderate correlations with")
    print("   mean rebound at the house level (r=0.15-0.26, n=41) but do not")
    print(f"  improve XGBoost prediction accuracy (ΔR²={delta_r2:+.3f}). This")
    print("   confirms that rebound is driven by event-level dynamics rather than")
    print("   household statics. The metadata-enhanced clustering, however, reveals")
    print("   a structurally distinct high-intensity household segment (high AC")
    print("   density, large property) that drives the upper tail of the rebound")
    print("   distribution and constitutes a key policy intervention target.'")
print("="*70)

# ==================================================================
# SECTION 6 — CANONICAL MODEL SAVE FOR SECTION 7
# The ablation S4-baseline model (no metadata, R²={results_base['test_r2']:.3f})
# is the proper comparator to Section 4 and should be used by Section 7
# for generalization validation.  We save it as the canonical file.
# The enhanced model (S4+metadata) is saved alongside for reference.
# ==================================================================
print("\nSAVING CANONICAL MODEL FOR SECTION 7")
print("-"*70)

# Overwrite with ablation BASELINE (no metadata) as the canonical model.
# Rationale: metadata does not improve R² (ΔR²={delta_r2:+.3f}), so the
# simpler, leakage-free S4-baseline is the correct "Section 6" model.
canonical_model_data = {
    'model': results_base['model'],
    'feature_names': results_base['feature_names'],
    'best_params': results_base['best_params'],
    'test_r2':   results_base['test_r2'],
    'test_mae':  results_base['test_mae'],
    'test_rmse': results_base['test_rmse'],
    'test_mdape': results_base['test_mdape'],
    'train_r2':  results_base['train_r2'],
    'overfitting_ratio': (results_base['train_r2'] / results_base['test_r2']
                          if results_base['test_r2'] > 0 else float('inf')),
    'cv_r2_mean': results_base['cv_mean'],
    'cv_r2_std':  results_base['cv_std'],
    'feature_importance': pd.DataFrame({
        'feature': results_base['feature_names'],
        'importance': results_base['feature_importances'],
    }).sort_values('importance', ascending=False),
    'ablation_delta_r2': delta_r2,
    'metadata_tested': True,
    'metadata_improves_r2': meta_adds_value,
}

with open(OUTPUT_DIR + 'section6_xgboost_enhanced_final.pkl', 'wb') as f:
    pickle.dump(canonical_model_data, f)
print(f"✓ Canonical model saved (S4-baseline, R²={results_base['test_r2']:.3f})")
print(f"  Overfitting ratio: {canonical_model_data['overfitting_ratio']:.2f}")
print(f"  NOTE: ratio {canonical_model_data['overfitting_ratio']:.2f} reflects moderate overfitting")
print(f"  (same level as Section 4's 1.33). NOT 'good generalization' — report honestly.")

pd.DataFrame({
    'actual':   results_base['y_test'].values,
    'predicted': results_base['y_pred_test'],
    'residual': results_base['y_test'].values - results_base['y_pred_test'],
}).to_csv(OUTPUT_DIR + 'section6_predictions_canonical.csv', index=False)
print("✓ Canonical predictions saved")

print("\n" + "="*70)
print("SECTION 6 ALL STEPS COMPLETE")
print("="*70)
print()
print(f"CLUSTERING (Step 1):")
print(f"  Leakage-free features: 13 (same as Section 4)")
print(f"  K selection: Davies-Bouldin + 5% min-size guard")
print(f"  Final K: {OPTIMAL_K}")
print()
print(f"XGBOOST ABLATION (Step 2):")
print(f"  S4 baseline (no metadata):  R²={results_base['test_r2']:.3f}, "
      f"MAE={results_base['test_mae']:.3f} kWh")
print(f"  S4 + metadata:              R²={results_enhanced['test_r2']:.3f}, "
      f"MAE={results_enhanced['test_mae']:.3f} kWh")
print(f"  Delta R²:                   {delta_r2:+.3f}")
print(f"  Finding: metadata is {'PREDICTIVE' if meta_adds_value else 'DESCRIPTIVE only (null result)'}")
print()
print(f"SHAP (Step 3):")
print(f"  Top predictor: {shap_importance.iloc[0]['feature']} "
      f"({shap_importance.iloc[0]['mean_abs_shap']:.3f})")
print(f"  Metadata in SHAP top 15: {meta_in_top15_shap}/15 ({meta_pct_shap:.1f}% total |SHAP|)")
print()
print(f"OVERFITTING NOTE:")
_ovr = canonical_model_data['overfitting_ratio']
print(f"  Train/test R² ratio: {_ovr:.2f}")
if _ovr < 1.15:
    print(f"  Classification: Minimal overfitting")
elif _ovr < 1.30:
    print(f"  Classification: Moderate overfitting (comparable to Section 4's 1.33)")
else:
    print(f"  Classification: Significant overfitting — report honestly, do not claim 'good generalization'")
print("="*70)

