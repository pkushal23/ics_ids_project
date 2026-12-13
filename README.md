# Gray-Box Adversarial Attacks on ICS Intrusion Detectors

This project evaluates adversarial evasion attacks against reconstruction-based intrusion detectors using the SWaT industrial control system dataset. The notebooks implement the preprocessing, target-model training, surrogate-model training, and attack evaluation pipeline.

## Current experimental scope

- **Dataset:** SWaT normal-operation and attack recordings.
- **Detectors:** LSTM encoder-decoder (LSTM-ED), 1D convolutional autoencoder (CNN1D-AE), and Transformer autoencoder.
- **Attacker knowledge:** K0 (the target model is known) and K1 (the architecture and target-training data are known, but the weights are not). K1 results use three surrogate seeds per target.
- **Perturbations:** only continuous sensors are modified; actuators are not modified. The sensor budget is `k ∈ {1, 2, 4, 8}`.
- **K2/K3:** configurations are present in notebook 03 but are not part of the current saved experiment; they must be explicitly enabled and run.

## Repository layout

| Path | Purpose |
|---|---|
| `01_preprocessing.ipynb` | Load, clean, partition, scale, and window the SWaT data |
| `02_baseline_models.ipynb` | Train and evaluate the three target detectors |
| `03_surrogate_model.ipynb` | Train K1 surrogates and compare their scores and gradients with the targets |
| `04_adversarial_attacks.ipynb` | Run attacks, validity screening, metrics, confidence intervals, and plots |
| `ics_models.py` | Shared detector architectures and model-training/scoring helpers |
| `Datasets/` | Input SWaT Excel files |
| `artifacts/` | Preprocessed windows, scaler, and feature metadata |
| `models/` | Trained target and surrogate weights |
| `results/` | Metrics, per-window results, and figures |
| `data/cache/` | Parquet cache of the source Excel files |

Generated folders and results are created or overwritten by the notebooks. Keep copies of any run outputs that need to be preserved.

## Setup

Run the notebooks from the project root. Notebook 01 expects these files by default:

```text
Datasets\SWaT_Dataset_Normal_v1.xlsx
Datasets\SWaT_Dataset_Attack_v0.xlsx
```

Change `NORMAL_FILE` and `ATTACK_FILE` in the configuration cell at the start of notebook 01 if your files are elsewhere.

Install the required packages in the Python environment used by Jupyter:

```text
pip install pandas numpy scikit-learn openpyxl pyarrow joblib torch matplotlib scipy
```

Notebook 04 uses XGBoost for one of its support classifiers when available. It falls back to scikit-learn's `HistGradientBoostingClassifier` if XGBoost is not installed:

```text
pip install xgboost
```

## Run order

Run each notebook from top to bottom, using a fresh kernel when starting a new complete run.

1. **`01_preprocessing.ipynb` — prepare SWaT windows**
   - Drops the first 21,600 rows of the normal recording as a stabilization period.
   - Drops constant features and, by default, five drifting analyser features.
   - Splits normal data into target-training, surrogate-training, and calibration partitions. Attack-file normal rows are held out for normal testing. Attack episodes are separated into validity-filter and evaluation sets.
   - Fits the MinMax scaler on normal training/calibration partitions only; scaled values are not clipped.
   - Saves `artifacts/swat_windows.npz`, `artifacts/scaler.joblib`, and `artifacts/feature_meta.joblib`. Excel inputs are cached under `data/cache/`.

2. **`02_baseline_models.ipynb` — train target detectors**
   - Trains the three autoencoders on normal target-training windows.
   - Sets each detection threshold to the 99th percentile of its calibration scores.
   - Saves model weights to `models/` and scores, metrics, confusion matrices, and per-episode detection results to `results/`.

3. **`03_surrogate_model.ipynb` — train K1 surrogates**
   - By default, trains three K1 surrogates per target using the target's architecture and training windows, with different seeds.
   - Checks target/surrogate score agreement and gradient agreement.
   - Saves surrogate weights under `models/surrogates/`, a `manifest.json`, and `results/surrogate_agreement.csv`.
   - K2 and K3 can be enabled in `LEVELS_TO_TRAIN`; doing so requires rerunning this notebook and the dependent attack evaluation.

4. **`04_adversarial_attacks.ipynb` — evaluate attacks**
   - Runs PGD at K0 and K1, random noise, replay, stale-data, and magnitude-limited replay (`Replay-eps`).
   - Default PGD settings are `EPS = 0.1`, 50 steps, and step size `EPS / 10`. The epsilon sweep uses `k = 4`.
   - By default, range-aware sensor selection chooses only sensors that can remain in `[0, 1]` within the perturbation budget (`RANGE_AWARE = True`).
   - A perturbed window counts as filter-valid only if its modified values are in range and both support classifiers still label it as an attack. `SUPPORT_NORMAL_SOURCE` selects the normal windows used to train those classifiers.
   - Saves per-window results, VER/RER tables, transfer and validity-gap metrics, margin and episode breakdowns, confidence intervals, sensitivity analyses, and figures under `results/`.

## Metrics and interpretation

- **RER (raw evasion rate):** the share of initially detected attack windows pushed below the target's detection threshold.
- **VER (valid evasion rate):** the share of initially detected attack windows pushed below threshold that also pass the range and support-classifier checks.
- **Transfer ratio:** K1 VER divided by K0 VER.
- The main attack view is `near`: initially detected attack windows whose clean score is at most 10 times the threshold. The notebooks also produce `non_dominant` and `all` views.
- K1 attack results average over three surrogate seeds. Confidence intervals are episode-level because windows from the same attack episode are correlated.

The support classifiers are a proxy for whether a perturbed window still represents an attack; they do not establish physical impact or process-level plausibility. In the current run they also label many held-out normal windows as attacks. The held-out normal false-positive rate is high, and results are from one dataset. Treat these as research results, not evidence that the detectors are deployment-ready.

## Reproducibility notes

- Notebook 01 controls the data partitions, windowing, feature set, and scaler. Changes there affect every downstream result; rerun notebooks 01–04 after changing it.
- Do not use evaluation or held-out test windows for model training, calibration thresholds, or support-classifier fitting.
- Keep the attack budgets, seeds, split settings, and validity-filter configuration with any reported results.
- See `CLAUDE.md` for the detailed threat model, current result summary, and project-specific research decisions.
