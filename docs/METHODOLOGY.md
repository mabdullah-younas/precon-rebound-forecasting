# Methodology & Technical Deep Dive

This document details the analytical, statistical, machine learning, and policy simulation methodology implemented in `precon_analysis/`.

---

## 1. Household-Specific Outage Detection (`section1_data_loading.py`, `utils.py`)

Smart-meter readings in residential grids exhibit heterogeneous standby loads (refrigerators, UPS inverters, networking gear). Fixed wattage thresholds either miss outages in homes with backup power or falsely trigger during low-load nighttime periods.

We compute an **adaptive household-specific threshold** for each house:
- Take the 1st percentile of strictly positive readings (`Usage_kW > 0`), subject to a hard minimum floor of **20 W** (`0.02 kW`), falling back to `0.05 kW` if fewer than 100 non-zero samples exist.
- Contiguous intervals below threshold are segmented into discrete outage events with `outage_start`, `outage_end`, and `outage_duration_hours`.
- Across the 42-house PRECON cohort, **41 houses** exhibit valid outage events, yielding **2,756 analyzed outage events** (mean outage duration: **2.44 hours**).

---

## 2. Counterfactual Baseline & Adaptive Rebound Quantification (`section2_rebound_analysis.py`, `utils.py`)

To isolate post-outage rebound excess energy from normal diurnal load variation, we avoid relying solely on raw pre-outage averages:

1. **Counterfactual Historical Matching**:
   - For each outage at timestamp $t_0$, search up to 7–30 preceding days for reference windows matching the same **hour of day** and **day of week** with $> 80\%$ valid meter coverage.
   - Rank candidates by similarity score, coverage, and recency.
   - If no high-similarity match is found or the counterfactual diverges implausibly from local pre-outage conditions, fall back cleanly to the pre-outage baseline (`simple_cf_rejected` or `simple`).
   - Breakdown across 2,756 events: **1,756 counterfactual (63.7%)**, **961 counterfactual-rejected fallback (34.9%)**, **39 simple fallback (1.4%)**.

2. **Adaptive Rebound Window Detection**:
   - Post-outage consumption is smoothed and tracked until load returns below **$1.10\times$ baseline** (bounded between 1 and 24 hours).
   - **Rebound Excess Energy** ($\text{kWh}$) is integrated via the trapezoidal rule over the positive excess above baseline within the adaptive window.
   - **Negative Rebound Diagnostics**: **23.0%** (633 / 2,756) of events exhibit post-outage consumption below baseline (primarily late-evening/nighttime restorations when occupants turn off appliances or sleep). These are explicitly preserved and analyzed rather than discarded.

3. **Waveform Shape & Wavelet Dynamics**:
   - **Shape metrics**: `time_to_peak_min`, `peak_magnitude_ratio`, `decay_rate_per_hour`, `decay_half_life_hours`, `rebound_skewness`, `rebound_asymmetry`, `rebound_intensity_kw_per_hour`.
   - **Discrete Wavelet Transform (DWT)**: Daubechies-4 (`db4`) multi-level decomposition extracts `wavelet_detail_energy`, `wavelet_smoothness`, and `wavelet_max_detail_level`, capturing high-frequency switching transients (e.g., compressor restarts) vs. smooth thermal recovery.

---

## 3. Sub-Metering Audit & NILM Feasibility (`section3_appliance_insights.py`)

PRECON provides partial circuit-level sub-metering (AC, Kitchen, Refrigerator, UPS, Water Pump, Living/Bedroom circuits). Section 3 performs:
- **Appliance column normalization** across inconsistent raw naming schemes.
- **Sub-metering completeness & reconciliation** against whole-home `Usage_kW`.
- **Signature-based NILM validation**: Evaluates edge-event appliance disaggregation on held-out houses (e.g., `House23`, `House32`, `House37`). Results show negative $R^2$ (`-0.11` to `-2.63`) and 75–89% energy under-estimation due to large unmeasured whole-home background loads and overlapping compressor/UPS cycles — motivating our **whole-home waveform + metadata forecasting approach** rather than relying on fragile NILM disaggregation.

---

## 4. Unsupervised Regime Discovery, Baseline ML & Causal DiD (`section4_advanced_modeling.py`)

1. **Leak-Free Feature Engineering**:
   - Explicitly removes target-derived columns (16 leakage features audited and excluded) before fitting preprocessors inside training splits.
   - 97 engineered features spanning temporal/seasonal context, baseline load statistics, wavelet energy, waveform dynamics, and appliance diversity.
2. **Baseline XGBoost Regressor (No Metadata)**:
   - Train/test split: 1,929 train / 827 test events.
   - Tuned hyperparameters: `max_depth=5`, `learning_rate=0.05`, `n_estimators=300`, `subsample=0.8`, `colsample_bytree=0.8`, `gamma=0.1`.
   - Achieves **Test $R^2 = 0.7455$**, **MAE = 0.549 kWh**, **RMSE = 1.394 kWh** (vs. naive mean predictor $R^2 = -0.0025$, MAE = 1.590 kWh).
3. **Causal Difference-in-Differences (DiD) & Event Study**:
   - Quantifies post-restoration consumption uplift relative to matched non-outage control windows across pre- and post-event lags.

---

## 5. Household Metadata Integration (`section5_metadata_integration.py`)

Merges cleaned household survey metadata (appliance counts, building area, ceiling height, thermal insulation, occupant demographics) with all 2,756 outage events:

| Rebound Metric | Metadata Feature | Category | Pearson $r$ |
| :--- | :--- | :--- | :---: |
| `peak_rebound_kW_primary` | `No_of_ACs` | Appliance | **+0.257** |
| `peak_rebound_kW_primary` | `has_AC` | Appliance | **+0.255** |
| `peak_rebound_kW_primary` | `Seniors` | Demographic | **+0.248** |
| `peak_rebound_kW_primary` | `No_of_Fans` | Appliance | **+0.242** |
| `peak_rebound_kW_primary` | `Total_No_of_Rooms` | Property | **+0.198** |
| `peak_rebound_kW_primary` | `No_of_Refrigerators` | Appliance | **+0.198** |
| `peak_rebound_kW_primary` | `No_of_UPS` | Appliance | **+0.184** |

Key finding: **Cooling and backup-power ownership (ACs, Refrigerators, UPS, Fans)** and **thermal envelope properties** correlate far more strongly with peak rebound demand than household headcount alone.

---

## 6. Enhanced Modeling & SHAP Interpretability (`section6_enhanced_modeling.py`)

1. **Enhanced Clustering ($K = 3$, Silhouette = 0.134)**:
   - Segments outage events into three distinct operational regimes:
     - **Mainstream Low-Intensity** ($n = 2,029$, median rebound `0.45 kWh`)
     - **High-AC Moderate-Peak / Affluent** ($n = 480$, median rebound `0.93 kWh`)
     - **Ultra-High-Intensity Affluent** ($n = 247$, median rebound `0.87 kWh`, heavy upper tail up to `32.8 kWh`)
2. **Enhanced XGBoost Regressor**:
   - **5-Fold Cross-Validation $R^2$**: **$0.7737 \pm 0.0297$**
   - **Held-Out Test $R^2$**: **$0.7600$** | **MAE**: **$0.544$ kWh** | **RMSE**: **$1.353$ kWh** | **MdAPE**: **$32.55\%$**
3. **SHAP Global & Dependence Analysis**:
   - Top global predictors by mean $|\text{SHAP}|$:
     1. `peak_magnitude_ratio` (`0.913`)
     2. `time_to_peak_min` (`0.498`)
     3. `baseline_kW` (`0.453`)
     4. `rebound_skewness` (`0.430`)
     5. `decay_half_life_hours` (`0.330`)
   - Early post-restoration waveform signatures dominate magnitude prediction, while static metadata (`building_age`, `No_of_ACs`) provides complementary household-level calibration.

---

## 7. Multi-Dimensional Validation & Robustness (`section7_validation.py`)

To prove real-world utility deployment readiness, Section 7 evaluates generalization along three orthogonal axes:

1. **Leave-One-House-Out Cross-Validation (LOHO-CV, 41 folds)**:
   - Withholds each household entirely during training to test zero-shot transfer to unseen customers.
   - **Median $R^2 = 0.653$**, **Mean MAE = 0.738 kWh**, **Max $R^2 = 0.921$** (`House23`).
   - **82.9% of houses** (34 / 41) achieve Good or Excellent performance ($R^2 \ge 0.50$), with 17 / 41 achieving $R^2 \ge 0.70$.
   - **Failure Mode Transparency**: The 5 lower-$R^2$ houses (`House9`, `House14`, `House42`, `House36`, `House2`) fall into two interpretable regimes: ultra-low baseline consumption ($< 0.35\text{ kW}$, where denominator variance collapses $R^2$ despite low MAE of `0.41 kWh` on `House9`) or highly erratic occupancy/long outages.

2. **Stratified Chronological Temporal Validation (60% Early / 40% Late per Season)**:
   - Train: 1,652 early outages | Test: 1,104 future outages.
   - **Test $R^2 = 0.721$**, **MAE = 0.688 kWh** — only **$-0.0116$ $R^2$ difference** vs. random splitting, confirming temporal stability across the year.
   - Seasonal $R^2$: **Summer `0.768`** | **Winter `0.681`** | **Spring `0.626`** | **Fall `0.402`**.

3. **Feature Group Ablation & Hyperparameter Sensitivity**:
   - Removing waveform shape features causes the steepest drop ($\Delta R^2 = -0.331$), followed by wavelets ($-0.079$), metadata ($-0.030$), and temporal features ($-0.019$).
   - Across 13 hyperparameter sweeps (`max_depth`, `n_estimators`, `learning_rate`, `min_child_weight`), $R^2$ stays tightly bounded (total range `0.080`).

---

## 8. Demand-Side Management (DSM) Policy Simulation (`section8_policy_analysis.py`)

We simulate a representative Pakistani urban low-voltage distribution feeder (**20 households** per 11 kV / 415 V transformer, midpoint of PEPCO/DISCO planning guidelines) parameterized directly by empirical PRECON rebound curves (median peak `1.229 kW`, empirical time-to-peak `34 min`, data-driven AC peak share `28.2%`):

| Strategy | Configuration | Aggregate Feeder Peak | Peak Reduction |
| :--- | :--- | :---: | :---: |
| **Baseline** | Simultaneous restoration | 24.50 kW | — |
| **Smart AC Sequencing** | 17-min AC restart delay ($\frac{1}{2}\times$ TTP) | 21.09 kW | **-13.93%** |
| **Staggered Restoration** | 3 feeder waves, 12-min spacing ($\frac{1}{3}\times$ TTP) | 17.63 kW | **-28.03%** |
| **Combined DSM** | Staggered restoration + AC sequencing | **16.71 kW** | **-31.78%** |

A **25-point sensitivity grid** varying stagger intervals (`6–18 min`) and AC delays (`8–27 min`) confirms consistent peak shaving of **21.5% to 40.9%** across all operating points, with percentage reductions invariant to feeder size.
