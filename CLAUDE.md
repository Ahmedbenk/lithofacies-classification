# CLAUDE.md

Research code for the paper *A Diagnostic Framework for Minority-Class Lithofacies Classification: Three-Dataset Benchmark*. Lithofacies are predicted from well logs with class-weighted XGBoost on three public datasets: SEG (Hugoton-Panoma), FORCE 2020 and Geolink. See `README.md` for the script-to-paper map.

## Layout

- `code/` holds one script per analysis. The scripts are not an installable package and have no shared imports.
- `code/force_unified_kaggle.py` and `code/geolink_unified_kaggle.py` produce every FORCE and Geolink number reported in the paper. The other per-analysis scripts are kept for history. Where they disagree with the unified runs, the unified runs win.
- `results/` holds the run logs and CSV tables. Treat them as the record of what the paper reports, and don't overwrite them unless you are deliberately re-running.
- `revalidation/` covers the hybrid tests (HMM/Viterbi, cascade, depth windows) with XGBoost.
- `geolink/` holds dated Markdown notes from the Geolink survey and its diagnosis.

## Where scripts run

- The SEG, FORCE and stacking scripts are Google Colab notebooks exported as `# %% CELL n` blocks. They call `drive.mount(...)` and use `/content/drive/...` paths at the top of the first cell.
- The `*_kaggle.py` scripts run as Kaggle kernels with internet on. They `pip install` `gdown` and `lasio` at runtime and download the Geolink archive from a public Google Drive link, which can be rate-limited.
- The data is not in the repo and must not be committed (see the README for sources and licenses). Nothing runs end-to-end locally without first downloading the data and editing the paths.
- Dependencies are Python 3.10+, `numpy`, `pandas`, `scikit-learn`, `xgboost`, `matplotlib`, `openpyxl` and `lasio`. The stacking pipeline also needs `tensorflow`/`keras`.

## Conventions to preserve

Results must stay reproducible against the paper, so keep these unchanged unless the task is explicitly to change them:

- **Seed:** `RS = 42` everywhere, including fold shuffling and bootstrap resampling.
- **Cross-validation:** `StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)` grouped by well. Never let samples from one well land in both train and test. SEG uses leave-one-well-out CV plus the blind wells STUART and CRAWFORD.
- **Model:** `XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, eval_metric='mlogloss', tree_method='hist')`.
- **Class weighting:** `sample_weight = sqrt(compute_sample_weight('balanced', y))`, the square root of the balanced weights.
- **Imputation:** FORCE fits a median `SimpleImputer` inside each fold, never on the full data.
- **Features:**
  - FORCE: `GR, RDEP, RMED, RHOB, DRHO, DTC, CALI, PEF`. PEF is included and NPHI is excluded.
  - Geolink: `GR, RDEP_log10, RHOB, NPHI, DTC`, with PEF tested separately.
  - SEG (stacking): `GR, ILD_log10, DeltaPHI, PHIND, PE, NM_M, RELPOS`.
- **Uncertainty:** use 95% well-level bootstrap intervals (resample wells, not samples), 1000 resamples, with paired resampling for with/without comparisons.
- **Metrics:** report accuracy, macro-F1 and balanced accuracy over classes present in the evaluated data, plus per-class precision, recall and F1.

## Working notes

- Small differences in the third decimal place across XGBoost versions or hardware are expected and are not bugs.
- The `mutual` column printed by `*_rules_kaggle.py` uses the fraction-based criterion, while the paper judges symmetry from counts (README note). Don't "fix" one to match the other without asking.
- When adding an analysis, follow the existing pattern: a standalone script in `code/`, its log saved to `results/`, and a row added to the README table.
- If a task would benefit from a plugin or MCP server that isn't enabled (for example Jupyter MCP for notebook work), say which one and why before continuing. Don't install or enable it without asking.
