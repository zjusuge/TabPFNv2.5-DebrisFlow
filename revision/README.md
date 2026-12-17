# Revision analyses and saved evidence

This directory preserves the additional analyses and archived results underlying the revised manuscript, separately from rerun outputs.

## Contents

- `data` contains the processed modelling workbooks.
- `archived` contains historical primary folds, learning curves, auxiliary predictions, residual intervals and SHAP outputs. Some historical summary tables contain superseded statistics. Revised inference uses underlying folds and `results/paired_statistics_audit.json`.
- `results` contains additional predictions, trial histories, selected configurations, warnings and derived summaries.
- `source_audit` contains the complete source table and attribute checks.
- `figures` contains delivered Fig01 to Fig14 and FigS1 to FigS4 in 900 dpi JPEG format.
- `plotting` contains adapted original plotting cells and an earlier design of the overview and architecture diagrams.
- `run_revision.py` runs the additional model analyses.
- `plot_figures.py` preserves the earlier numbering for historical comparisons.
- `verify_results.py` recomputes numerical summaries without model fitting.
- `SHA256.json` records evidence and figure checksums.

- [round2](round2/) contains the predictions, data partitions and checks for Tables S12 to S15. TabPFN uses 128 members for the additional linear regression, geometry and rainfall comparisons. The archived split-conformal reference uses eight.
- [paired_validation](paired_validation/) contains the numerical catchment illustration and the validation diagram for Fig. 3.

## Model reproduction

Install `requirements.txt` from the repository root. The experiments run by the following three commands use seed 20260915, CPU inference and eight ensemble members. The recorded checkpoint is `tabpfn-v2.5-regressor-v2.5_default.ckpt`, SHA256 `6e0308b7e5f3a8325b798b96d986b2b282c3608b1cda6e2991425a2a261d40b8`.

```bash
python revision/run_revision.py --part transform
python revision/run_revision.py --part budget
python revision/run_revision.py --part foundation --model-path /path/to/tabpfn-v2.5-regressor-v2.5_default.ckpt
```

`TABPFN_MODEL_PATH` can supply the checkpoint instead of the command-line argument. `--output-dir` chooses a separate rerun directory; writing into delivered `results` is rejected.

Raw/log predictor comparisons use training-fold scaling and 30-trial inner searches. Both MLP arms use L-BFGS, one or two layers and 8 to 64 units per layer. This MLP configuration differs from the primary protocol. Budget comparisons evaluate the best first-30 and full-100 trial configurations on matched outer tests, with separate inner R² and RMSE selection.

The foundation analysis includes a random fivefold reference, split conformal and region holdouts. Split conformal reserves 15 calibration cases within each outer training pool; the nominal 90% threshold is the largest calibration residual. Its marginal-coverage interpretation requires exchangeability. Region holdouts train within each country's own data system.

Completed job JSON files support resumption. Changed seeds, checkpoints or configurations require a **new output directory**. The resume mechanism does not validate changed settings against completed jobs. Resume interrupted runs with exactly the same settings.

## Figure reproduction

Run the following commands from the repository root. Figure outputs go to the separate directory revision/rerun_current_figures. Use the archived JPEG files in [figures](figures/) for the manuscript layout.

    python revision/plot_current_figures.py all
    python revision/paired_validation/terrain.py 3840
    python revision/paired_validation/draw.py release

The first command redraws Figs. 2 and 6 to 14 and Figs. S1 to S4. Add --preview for smaller previews. The adapted cells use historical figure identifiers internally. The runner assigns the current numbers at export. Figure 2d includes two full-sample least-squares fits of log event volume, one using measured deposit volume and the other using log deposit volume.

The two Fig. 3 commands require NumPy, SciPy, Matplotlib, Pillow and Numba. The original terrain render used Numba 0.61.0 and NumPy 2.1.3. It creates a dimensionless schematic landscape with a fixed seed. The mesh illustrates the processes and does not represent a surveyed catchment. The validation diagram uses an illustrative split of 48 and 12 catchments. Figs. 1, 4 and 5 are provided directly. The presentation in plotting is a historical design reference. The older plot_figures.py uses the numbering from that earlier revision.

## Interpretation and provenance

Primary point comparisons use 128 ensemble members; primary residual intervals and additional sensitivities use eight. Result tracks have distinct seeds and designs. Fold-average and pooled R² also use different reference means. Compare values within the specified protocol.

All 420 Longmen Shan source attributes matched both the modelling workbook and input CSV. Original numbers and six source regions are retained. No coordinates were inferred from map symbols.

The historical primary interval method pools internal cross-validation residuals and uses an interpolated quantile. Its coverage is empirical. Added split-conformal results are identified separately. Original-unit interval files use a 10⁴ m³ multiplier for China and 1 m³ for Korea.
