# Dataset Setup & Full Reproducibility Guide

This guide explains how to obtain the **PRECON** dataset, set up the Python environment, and reproduce every table, model, and figure in the pipeline from scratch.

---

## 1. Acquiring the PRECON Dataset

The raw smart-meter data (~1 GB) is not bundled in this repository due to file-size limits and third-party dataset licensing.

1. Download the **PRECON: Pakistan Residential Electricity Consumption Dataset** (42 households in Lahore, Pakistan, 1-minute resolution, June 2018 – May 2019):
   - Official LUMS Energy Informatics Group portal: <https://web.lums.edu.pk/~eig/precon.html>
   - Reference paper: Nadeem, A., & Arshad, N. (2019). *PRECON: Pakistan Residential Electricity Consumption Dataset*. Proceedings of the Tenth ACM International Conference on Future Energy Systems (ACM e-Energy '19), pp. 52–57.
2. Create a folder named `precon-house-1-42/` in the **repository root** and place the 42 household CSV files and `metadata.csv` inside it:

```text
Precon_Rebound_Forecasting/
├── precon-house-1-42/
│   ├── House1.csv
│   ├── House2.csv
│   ├── ...
│   ├── House42.csv
│   └── metadata.csv
├── precon_analysis/
├── docs/
└── requirements.txt
```

### Expected Input Schema
- **`House1.csv` – `House42.csv`**: 1-minute timestamped smart-meter readings containing `Date_Time`, whole-home active power `Usage_kW`, and optional sub-metered appliance columns (e.g., `AC_*_kW`, `Kitchen_kW`, `Refrigerator_kW`, `UPS_kW`, `WaterPump_kW`).
- **`metadata.csv`**: Household survey table containing building attributes (`Property_Area_sqft`, `Total_No_of_Rooms`, `Ceiling_Height_ft`, insulation, building age), demographics (`No_of_People`, `Permanent_Residents`, `Seniors`, `Adults_14_to_60`), and appliance ownership counts (`No_of_ACs`, `No_of_Refrigerators`, `No_of_UPS`, `No_of_Fans`, `No_of_Water_Pumps`).

---

## 2. Environment Setup

Python **3.10+** is recommended. Create and activate a virtual environment, then install dependencies:

```bash
# Clone the repository
git clone https://github.com/mabdullah-younas/Precon_Rebound_Forecasting.git
cd Precon_Rebound_Forecasting

# Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

---

## 3. Running the Pipeline

Use `precon_analysis/run_pipeline.py` from the repository root (or inside `precon_analysis/`). It automatically sets headless plotting (`MPLBACKEND=Agg`) and UTF-8 console encoding.

```bash
# Run the complete 9-section pipeline end-to-end
python precon_analysis/run_pipeline.py

# Run a single section (e.g., Section 7: Validation & Robustness)
python precon_analysis/run_pipeline.py --section 7

# Run a contiguous range of sections (e.g., Sections 5 through 8)
python precon_analysis/run_pipeline.py --from 5 --to 8
```

### Section-by-Section Execution Map & Approximate Runtimes

| Section | Script | Purpose | Key Outputs | Approx. Runtime |
| :---: | :--- | :--- | :--- | :---: |
| **1** | `section1_data_loading.py` | Outage detection, dynamic thresholds, baseline extraction | `rebound_main.csv`, `rebound_analysis_report.txt`, per-outage plots | ~3–5 min |
| **2** | `section2_rebound_analysis.py` | Core rebound metrics, shape/wavelet enrichment, negative rebound diagnostics | `rebound_enriched.csv`, `sec2_rebound_fig_01..05.png` | ~35 s |
| **3** | `section3_appliance_insights.py` | Sub-metering inventory, wavelet features, NILM signature validation | `appliance_inventory.csv`, `nilm_validation_results.csv`, `sec3_appliance_fig_01..04.png` | ~2–3 min |
| **4** | `section4_advanced_modeling.py` | Leak-free baseline XGBoost, K-Means clustering, Causal DiD & Event Study | `phase3_xgboost_model_fixed.pkl`, `phase3_did_results.pkl`, `sec4_modeling_fig_01..08.png` | ~1–2 min |
| **5** | `section5_metadata_integration.py` | Metadata cleaning, merge, Pearson/Spearman correlations, ANOVA/group tests | `rebound_with_metadata.csv`, `metadata_correlations.csv`, `sec5_metadata_fig_01..03.png` | ~20 s |
| **6** | `section6_enhanced_modeling.py` | Enhanced clustering, metadata-enriched XGBoost, SHAP summary & dependence | `section6_xgboost_enhanced_final.pkl`, `section6_shap_importance.csv`, `sec6_enhanced_fig_01..07.png` | ~1–2 min |
| **7** | `section7_validation.py` | 41-fold LOHO-CV, stratified temporal split, seasonal & sensitivity analysis | `section7_cross_house_results.csv`, `section7_season_results.csv`, `sec7_validation_fig_01..03.png` | ~45 s |
| **8** | `section8_policy_analysis.py` | 20-house LV feeder DSM simulations + 25-point parameter sensitivity grid | `section8_dsm_results.pkl`, `section8_dsm_sensitivity.csv`, `sec8_policy_fig_01..02.png` | ~10 s |
| **9** | `summary.py` | Dynamically aggregates and prints verified metrics across Sections 1–8 | Console summary report | ~5 s |

> **Note on Output Locations**: Intermediate tabular datasets (`.csv`) and serialized models (`.pkl`) are written to `precon-house-1-42/`, while all generated figures are organized by section under `results/plots/<section_name>/`. Both directories are listed in `.gitignore` so re-running the pipeline never pollutes your Git working tree.

---

## 4. Troubleshooting

- **Missing input files in Sections 2–8**: Sections are sequential; ensure earlier sections have been executed at least once so intermediate CSV/PKL files exist in `precon-house-1-42/`.
- **Matplotlib GUI backend errors on headless servers**: `run_pipeline.py` sets `MPLBACKEND=Agg` automatically. If invoking an individual `.py` script directly, set `MPLBACKEND=Agg` first.
- **Memory usage**: Peak RAM during Section 1 and Section 3 (processing 525,600-row 1-minute files across 42 houses) is ~2–4 GB.
