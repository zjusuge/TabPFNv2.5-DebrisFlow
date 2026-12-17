# Manuscript evidence map

| Manuscript item | Source files under revision |
|---|---|
| Fig. 1 | Study setting in `figures/Fig01.jpg` |
| Fig. 2 | [Source values and ranks](round2/rank_check.csv), [full-sample fit checks](round2/verify_table_s12.py) |
| Figs. 3 to 5 | [Paired validation](paired_validation/), [study workflow](figures/Fig04.jpg), [TabPFN architecture](figures/Fig05.jpg) |
| Table 1 and Table S11 | `data/debris_flow_longmenshan.xlsx`, `source_audit/Table_S11_60_catchments.csv` |
| Tables 2 and 3, Figures 6 and 8 | `archived/FSA_all_folds.csv`, `archived/FSB_all_folds.csv`, `results/paired_statistics_audit.json` |
| Table 4 and Figure 9 | `archived/comparison_A_vs_B.csv`, matched primary folds and `results/paired_statistics_audit.json` |
| Figure 7 | `archived/predictions_setA_cv5fold.csv` |
| Figure 10 | `archived/FS{A,B}_learning_curve_raw.csv` and corresponding summaries |
| Figure 11 | `archived/UQ_XConf_samples_FSA.csv` |
| Figure 12 | `archived/Korea_all_folds.csv` |
| Figures 13 and 14 and Table S10 | `archived/all_results_tabpfn_exact_shap.npz`, `results/SHAP_sample_attributions.csv`, `results/SHAP_region_mean_absolute.csv` |
| Tables S2 and S3 | Fixed-configuration rows in `archived/FS{A,B}_all_folds.csv` |
| Table S4 and Figure S1 | `results/transform_summary_folds.csv`, `results/transform_summary.csv`, `results/TabPFN_*_predictions.csv` |
| Table S5 | `results/budget_summary_folds.csv`, `results/budget_summary.csv`, trial and prediction CSVs |
| Tables S6 and S7 and Figure S2 | `results/Grouped_*_predictions.csv`, `results/foundation_summary.csv`, `results/results_summary.json` |
| Table S8 and Figure S3 | `results/TabPFN_*_split_conformal.csv`, `results/*_split_conformal_original_units.csv` |
| Table S9 | `results/longmenshan_with_source_region.csv` |
| Figure S4 | `results/SHAP_region_mean_absolute.csv` |
| Table S12 | [Single and multiple regression checks](round2/verify_table_s12.py), [regional scores](round2/region_scores.csv) |
| Tables S13 to S15 | [Scale, collinearity and rainfall checks](round2/verify_tables_s13_s15.py), [prediction data](round2/predictions.csv), [VIFs](round2/vif.json) |
| Model configuration | `results/runtime.json`, `source_audit/TabPFN_regression_architecture_audit.json` |

`idx` is the zero-based input row position; `No` is the original one-based source number. Historical `zero-shot` labels identify TabPFN in-context inference.

Run `python revision/verify_results.py` to recompute added prediction metrics, coverage and principal claims. This verifies consistency of saved outputs. It does not regenerate training histories or establish causal conclusions.
