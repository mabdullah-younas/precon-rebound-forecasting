# `precon_analysis` Package

Modular Python implementation of the 9-stage **PRECON Post-Outage Rebound Forecasting & DSM Policy Analysis** pipeline.

See the root [`README.md`](../README.md), [`docs/METHODOLOGY.md`](../docs/METHODOLOGY.md), and [`docs/DATASET_AND_REPRODUCIBILITY.md`](../docs/DATASET_AND_REPRODUCIBILITY.md) for full documentation, verified results, and dataset setup instructions.

## Quick Usage

```bash
# From the repository root:
python precon_analysis/run_pipeline.py                 # run all 9 sections
python precon_analysis/run_pipeline.py --section 7     # run Section 7 only
python precon_analysis/run_pipeline.py --from 5 --to 8 # run Sections 5-8
```

## Modules

| Module | Role |
| :--- | :--- |
| `config.py` | Shared paths (`HOUSE_DIR`, `RESULTS_DIR`) and constants |
| `utils.py` | Canonical utilities: dynamic outage thresholds, counterfactual matching, adaptive rebound windows, shape & wavelet extractors |
| `run_pipeline.py` | CLI pipeline orchestrator with isolated subprocess execution |
| `section1_data_loading.py` | Smart-meter ingestion, dynamic outage detection, baseline computation |
| `section2_rebound_analysis.py` | Core rebound metrics, shape/wavelet enrichment, negative-rebound diagnostics |
| `section3_appliance_insights.py` | Sub-metering audit, wavelet features, NILM signature validation |
| `section4_advanced_modeling.py` | Leak-free baseline XGBoost, K-Means clustering, Causal DiD & Event Study |
| `section5_metadata_integration.py` | Metadata cleaning, merge, Pearson/Spearman correlations, group tests |
| `section6_enhanced_modeling.py` | Metadata-enriched XGBoost, enhanced clustering, SHAP interpretability |
| `section7_validation.py` | 41-fold LOHO-CV, stratified temporal validation, seasonal & sensitivity analysis |
| `section8_policy_analysis.py` | 20-house LV feeder DSM simulations & 25-point sensitivity grid |
| `summary.py` | Dynamic summary report aggregating verified metrics from Sections 1–8 |
