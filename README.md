# Small-sample prediction of debris-flow volume using a pretrained tabular foundation model

This repository contains the benchmark code, processed inventories, saved predictions and figures for a study of debris-flow volume in 60 Longmen Shan catchments and a separate analysis of 63 Korean events. The Chinese response is the total volume discharged at the catchment outlet during one reported event, including all surges. Each catchment contributes one volume. The Korean models were trained and tested within Korea.

## Verify the results

[Download ESM_2.zip](https://raw.githubusercontent.com/zjusuge/TabPFNv2.5-DebrisFlow/main/ESM_2.zip) for Tables S12 to S15. The archive contains the held-out predictions, validation splits, model settings and verification scripts. All 25 data, configuration and code files are identical to those in [revision/round2](revision/round2/). The accompanying README explains how to run the checks after extraction.

**SHA-256** `469a567cfd4c0b94cbf152387ffa3df369dd0ba3f41ac34abdc27ce82ade7fa3`

The [evidence map](revision/EVIDENCE_MAP.md) connects the figures and tables to their data. Run the following commands from the repository root to check the supplementary results against the saved predictions. They use Python 3.9 or later and its standard library. No GPU, model download or retraining is required.

    python revision/round2/verify_scores.py
    python revision/round2/verify_table_s12.py
    python revision/round2/verify_tables_s13_s15.py

- [Data and definitions for Tables S12 to S15](revision/round2/README.md)
- [Model settings, checkpoints and reproduction instructions](revision/README.md)
- [Fourteen main figures and four supplementary figures](revision/figures/)
- [Paired validation workflow](revision/figures/Fig03.jpg) and [study design](revision/figures/Fig04.jpg)

## What does the inventory contribute?

The primary comparison used six untransformed predictors and log₁₀ event volume. All eleven models shared the same training and test catchments in ten repetitions of fivefold cross-validation. TabPFN-2.5 used 48 training catchments per fold with fixed pretrained weights and no local hyperparameter tuning. Its mean test-fold R² was 0.9190. Removing coseismic landslide-deposit volume reduced this value to 0.6692. Including the measurement improved mean test-fold R² for every model, by 0.2582 on average.

![Mean test-fold R squared for each model with and without deposit volume](revision/figures/Fig09.jpg)

## How do the validation designs differ?

| Question | Comparison | Evidence |
|---|---|---|
| Does a simple regression suffice? | In six regional holdouts, TabPFN reduced pooled log-scale RMSE relative to ordinary least squares by 57.6% with measured deposit volume alone and 63.2% with all six untransformed predictors. Both methods used the same response and training regions. | Table S12 |
| Does the gain from deposit mapping persist in cubic metres? | Adding deposit volume reduced the regional mean absolute error of TabPFN by 38.4% to 42.5% across four combinations of predictor and response scales. | Table S13 |
| How does channel geometry affect interpretation? | Channel length and catchment area share information. Four representations of channel geometry test the sensitivity of prediction to these dependencies. | Table S14 |
| How well do the models predict in Korea? | Across three held-out districts, pooled RMSE in cubic metres for TabPFN was 39.9% lower than for log–log linear regression with terrain and rainfall inputs. Model rankings depend on validation design and error metric. | Table S15 |
| How often did 90% split-conformal intervals cover the observed volume? | 55 of 60 Longmen Shan catchments and 61 of 63 Korean events. The separate residual analysis covered 553 of 600 repeated test instances from the same 60 Chinese catchments. | Table S8 and Fig. 11 |

The fitted curves in Fig. 2d describe the full sample. The prediction comparisons in Table S12 use held-out catchments. Mean fold R² and R² computed after pooling predictions have different denominators. The regional comparisons with ordinary least squares apply to the stated input scales. The data support post-earthquake catchment screening. Forecasts for a particular storm would additionally need event-specific rainfall and an updated inventory of channel-connected material.

## Running the models

Install the dependencies in [requirements.txt](requirements.txt) and follow the [workflow guide](revision/README.md). Run the broader verification suite with `python revision/verify_results.py`. The original primary workflow is in `main.py`. Set `TABPFN_MODEL_PATH` to a locally obtained checkpoint. FAST_MODE selects a diagnostic run. Use the full design to reproduce the primary benchmark. The package version and model checkpoint version are separate identifiers. The saved results document the reported analyses. Reruns can vary by software, device and numerical precision.

## Data and attribution

The processed Chinese records follow [Huang et al. (2020)](https://doi.org/10.1016/j.geomorph.2020.107333), Table 2. Volumes are in 10⁴ m³. The Korean data follow [Lee et al. (2021)](https://doi.org/10.1016/j.enggeo.2020.105979), with volumes in m³. The regional identifiers preserve the original grouping. The Longmen Shan table lacks individual storm identifiers and verified catchment boundaries.

For TabPFN, cite [Hollmann et al. (2025)](https://doi.org/10.1038/s41586-024-08328-6) and [Grinsztajn et al. (2025)](https://doi.org/10.48550/arXiv.2511.08667).

## Licence

The MIT licence applies to the authors' repository code. It grants no additional rights to third-party datasets, model weights or provider software. See [LICENSE](LICENSE) and the cited sources.
