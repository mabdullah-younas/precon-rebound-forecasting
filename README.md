# Post-Outage Electricity Rebound Forecasting & DSM Policy Analysis (PRECON)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost%20%2B%20SHAP-orange.svg)](https://xgboost.readthedocs.io/)
[![Dataset: PRECON](https://img.shields.io/badge/Dataset-PRECON%20(42%20Houses)-green.svg)](https://web.lums.edu.pk/~eig/precon.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

An end-to-end, reproducible data science and grid-analytics pipeline for **quantifying, forecasting, explaining, and mitigating post-outage residential electricity rebound surges** using 1-minute smart-meter data from the **PRECON** (Pakistan Residential Electricity Consumption) dataset.

When power is restored after load-shedding or unplanned grid outages, thermostatic loads (air conditioners, refrigerators), backup power inverters (UPS), and water pumps restart simultaneously—creating severe **cold-load pickup (rebound) spikes** that stress distribution transformers and trigger cascading trips. This repository implements a complete 8-stage research framework from raw meter ingestion to actionable Demand-Side Management (DSM) feeder simulations.

---

## Key Highlights & Verified Results

| Dimension | Finding |
| :--- | :--- |
| **Scale of Analysis** | **2,756 outage events** across **41 active households** (42-house PRECON cohort, 1-minute resolution, 2018–2019) |
| **Rebound Quantification** | Mean rebound excess **1.564 kWh** (median **0.572 kWh**, max **32.77 kWh**); mean outage duration **2.44 hours**; **23.0%** negative-rebound rate explicitly diagnosed |
| **Baseline Forecasting (No Metadata)** | Leak-free XGBoost achieves **Test $R^2 = 0.7455$**, **MAE = 0.549 kWh** (vs. naive baseline $R^2 = -0.0025$, MAE = 1.590 kWh) |
| **Enhanced Forecasting (+ Metadata)** | **5-Fold CV $R^2 = 0.7737 \pm 0.0297$**, **Test $R^2 = 0.7600$**, **MAE = 0.544 kWh**, **RMSE = 1.353 kWh** |
| **Zero-Shot Generalization (LOHO-CV)** | Leave-One-House-Out across all 41 houses: **Median $R^2 = 0.653$**, **82.9% of houses $\ge 0.50$ $R^2$**, max **$0.921$** (`House23`) |
| **Temporal & Seasonal Stability** | Chronological 60/40 split: **Test $R^2 = 0.721$** ($\Delta R^2 = -0.012$ vs. random); Summer **$R^2 = 0.768$**, Winter **$0.681$** |
| **DSM Peak-Shaving Impact** | On a 20-house LV feeder (24.5 kW peak): Staggered restoration **-28.0%**, Smart AC sequencing **-13.9%**, Combined DSM **-31.8%** (up to **-40.9%** across sensitivity grid) |

---

## End-to-End Pipeline Architecture

```mermaid
flowchart LR
    A["Raw 1-min Smart Meters<br/>(House1-42.csv + metadata.csv)"] --> B["Sec 1-2: Outage Detection,<br/>Counterfactual Baseline &<br/>Adaptive Rebound Window"]
    B --> C["Sec 3: Sub-Metering Audit,<br/>db4 Wavelets & NILM Check"]
    C --> D["Sec 4: Leak-Free XGBoost,<br/>K-Means & Causal DiD"]
    D --> E["Sec 5: Household Metadata<br/>Integration & Correlations"]
    E --> F["Sec 6: Metadata-Enriched<br/>XGBoost + SHAP Explainability"]
    F --> G["Sec 7: 41-Fold LOHO-CV,<br/>Temporal & Ablation Tests"]
    G --> H["Sec 8: 20-House LV Feeder<br/>DSM Policy Simulations"]
```

For full mathematical formulations, leakage safeguards, NILM findings, and sensitivity tables, see:
- **[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md)** — Deep technical breakdown of all 8 analytical stages.
- **[`docs/DATASET_AND_REPRODUCIBILITY.md`](docs/DATASET_AND_REPRODUCIBILITY.md)** — Step-by-step dataset acquisition, schema, execution guide, and artifact map.

---

## Visual Showcase of Findings

### 1. Core Rebound Characteristics & Diurnal/Seasonal Patterns
Dynamic household-specific outage detection paired with counterfactual historical matching (`63.7%` counterfactual matched, `34.9%` counterfactual-rejected fallback, `1.4%` simple fallback) reveals a strongly right-skewed rebound energy distribution peaking during hot summer afternoons and late evenings.

![Rebound Effect Analysis Overview](docs/figures/01_rebound_overview.png)

### 2. Model Interpretability via SHAP
Global SHAP analysis of the enhanced XGBoost model (`Test R² = 0.760`) demonstrates that early post-restoration waveform dynamics—`peak_magnitude_ratio`, `time_to_peak_min`, `baseline_kW`, `rebound_skewness`, and `decay_half_life_hours`—are the dominant predictors of total rebound energy, while static household metadata (`building_age`, `No_of_ACs`) provides complementary calibration.

![SHAP Feature Importance](docs/figures/02_shap_feature_importance.png)

<details>
<summary><b>View SHAP Feature Dependence Plots (Top 6 Drivers)</b></summary>

![SHAP Dependence Plots](docs/figures/03_shap_dependence_plots.png)

</details>

### 3. Generalization Across Unseen Households & Future Time Periods
To validate real-world utility deployment, the model is evaluated with both **41-fold Leave-One-House-Out Cross-Validation (LOHO-CV)** and **stratified chronological temporal splitting**.
- **Cross-House Transfer**: `Median R² = 0.653`, `Mean MAE = 0.738 kWh`, with **34 of 41 unseen houses** achieving Good or Excellent performance (`R² ≥ 0.50`). Outlier failure modes (ultra-low-baseline homes such as `House9`) are explicitly diagnosed.
- **Temporal Stability**: Chronological future prediction achieves `R² = 0.721` (only `-0.012` below random splitting), peaking at `R² = 0.768` in Summer when grid stress is highest.

![Cross-House LOHO-CV Validation](docs/figures/04_cross_house_loho_validation.png)

![Stratified Temporal and Seasonal Validation](docs/figures/05_temporal_seasonal_validation.png)

### 4. Demand-Side Management (DSM) Feeder Peak-Shaving Simulations
Using empirical PRECON rebound waveforms (median time-to-peak `34 min`, data-driven AC peak fraction `28.2%`) on a representative 20-house urban low-voltage feeder:
- **Staggered Restoration** (3 waves, 12-min spacing): **-28.0%** peak reduction (`24.5 kW → 17.6 kW`)
- **Smart AC Sequencing** (17-min AC delay): **-13.9%** peak reduction (`24.5 kW → 21.1 kW`)
- **Combined DSM Strategy**: **-31.8%** peak reduction (`24.5 kW → 16.7 kW`), ranging from **21.5% to 40.9%** across the 25-point parameter sensitivity grid.

![DSM Feeder Peak-Shaving Simulation](docs/figures/06_dsm_feeder_simulation.png)

<details>
<summary><b>View Rebound Energy Distribution Across Household Intensity Tiers</b></summary>

![Rebound Energy by Household Intensity Tier](docs/figures/07_rebound_by_intensity_tier.png)

</details>

---

## Quick Start & Reproducibility

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/mabdullah-younas/Precon_Rebound_Forecasting.git
cd Precon_Rebound_Forecasting

python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Place the PRECON Dataset
Download the PRECON dataset from the [LUMS Energy Informatics Group](https://web.lums.edu.pk/~eig/precon.html) and place `House1.csv`–`House42.csv` plus `metadata.csv` inside `precon-house-1-42/` at the repository root. See [`docs/DATASET_AND_REPRODUCIBILITY.md`](docs/DATASET_AND_REPRODUCIBILITY.md) for schema details.

### 3. Run the Pipeline
```bash
# Run all 9 stages end-to-end
python precon_analysis/run_pipeline.py

# Or run a specific section (1-9)
python precon_analysis/run_pipeline.py --section 7

# Or run a contiguous range of sections
python precon_analysis/run_pipeline.py --from 5 --to 8
```

---

## Repository Structure

```text
Precon_Rebound_Forecasting/
├── README.md                              # Project overview, visual showcase & quick start
├── LICENSE                                # MIT License
├── requirements.txt                       # Python dependencies
├── docs/
│   ├── METHODOLOGY.md                     # Deep technical methodology across Sections 1-8
│   ├── DATASET_AND_REPRODUCIBILITY.md     # Dataset setup, schemas, runtimes & troubleshooting
│   └── figures/                           # Curated publication-grade charts embedded in docs
└── precon_analysis/
    ├── __init__.py                        # Package metadata
    ├── config.py                          # Central path & sampling-rate configuration
    ├── utils.py                           # Dynamic thresholds, counterfactual matching, wavelets
    ├── run_pipeline.py                    # CLI orchestrator (--section, --from, --to)
    ├── section1_data_loading.py           # Outage detection & baseline extraction
    ├── section2_rebound_analysis.py       # Rebound quantification & negative-rebound diagnostics
    ├── section3_appliance_insights.py     # Sub-metering audit, wavelets & NILM validation
    ├── section4_advanced_modeling.py      # Baseline XGBoost, clustering & Causal DiD
    ├── section5_metadata_integration.py   # Metadata cleaning, merge & statistical tests
    ├── section6_enhanced_modeling.py      # Enhanced XGBoost, clustering & SHAP analysis
    ├── section7_validation.py             # 41-fold LOHO-CV, temporal & ablation validation
    ├── section8_policy_analysis.py        # 20-house LV feeder DSM simulations & sensitivity grid
    └── summary.py                         # Dynamic pipeline metrics summary generator
```

---

## Dataset Citation

If you use the PRECON dataset in your work, please cite the original dataset paper:

```bibtex
@inproceedings{nadeem2019precon,
  title     = {PRECON: Pakistan Residential Electricity Consumption Dataset},
  author    = {Nadeem, Ahmad and Arshad, Naveed},
  booktitle = {Proceedings of the Tenth ACM International Conference on Future Energy Systems (e-Energy '19)},
  pages     = {52--57},
  year      = {2019},
  publisher = {ACM}
}
```

## License

This codebase is released under the [MIT License](LICENSE).
