# CLAUDE.md — Gray-Box Adversarial Attacks on ICS-IDS (PID 61)

Project context for Claude. Read this first, then the notebooks. Keep this file updated when the status changes.

## 1. What this project is

A gray-box robustness evaluation framework for **reconstruction-based intrusion detectors** on Industrial Control System (ICS) data. Primary dataset: **SWaT**. Secondary dataset (not started): **Tennessee Eastman Process (TEP)**.

The attacker's knowledge of the target detector is reduced one component at a time. Attacks are crafted on a surrogate and transferred to the target. They are compared with model-free attacks, and an evasion only counts if the perturbed window still represents an attack.

**Three research gaps the experiments must answer**

| Gap | Question | Answered by |
|---|---|---|
| G1 | How much attacker knowledge is needed to evade a detector? | Knowledge ladder K0–K3, transfer ratio |
| G2 | Does model knowledge beat simple model-free attacks? | PGD vs replay and stale-data at equal sensor budget k |
| G3 | How much is vulnerability overstated if validity is ignored? | Validity filter, gap RER − VER |

There is a survey paper (with this framework as its proposal) and a Part-1 project report. Any new experimental paper must be clearly distinct from the survey and cite it.

## 2. Threat model and knowledge levels

The attacker perturbs only **continuous sensors**, never actuators. At most **k ∈ {1, 2, 4, 8}** sensors are changed per window, and values must stay in the normal operating range.

| Level | Surrogate architecture | Surrogate training data | Attacker does not know |
|---|---|---|---|
| K0 | the target itself | — | nothing (white-box ceiling) |
| K1 | same as target | target-training windows | weights |
| K2 | different from target | target-training windows | weights, architecture |
| K3 | different from target | disjoint surrogate-training windows | weights, architecture, training data |

K2/K3 "different architecture" is assigned in a cycle: LSTM-ED→CNN1D-AE, CNN1D-AE→Transformer-AE, Transformer-AE→LSTM-ED. This is our own design choice; the paper does not specify one.

## 3. Pipeline (run in order)

| Notebook | Purpose | Main outputs |
|---|---|---|
| `01_preprocessing.ipynb` | Load SWaT, clean, split, scale, window | `artifacts/swat_windows.npz`, `scaler.joblib`, `feature_meta.joblib` |
| `02_baseline_models.ipynb` | Train 3 target detectors, set thresholds, clean metrics | `models/*.pt`, `results/scores_*.npz`, `results/baseline_detectors.csv`, `confusion_matrices.png` |
| `03_surrogate_model.ipynb` | Train K1 surrogates (3 seeds × 3 targets; K2/K3 via `LEVELS_TO_TRAIN`), surrogate–target agreement check | `models/surrogates/*.pt`, `manifest.json`, `results/surrogate_agreement.csv` |
| `04_adversarial_attacks.ipynb` | PGD K0/K1, noise, replay, stale, validity filter, metrics, ε sweep | `results/attack_per_window.parquet` (one row per window), `VER_RER_table.csv`, `transfer_ratio.csv`, `validity_gap.csv`, `VER_by_margin.csv`, `VER_per_episode_k8.csv`, `cross_transfer_VER.csv`, `eps_sweep.csv`, `VER_vs_k_*.png`, `score_before_after.png`, `eps_sweep.png` |

Shared helper module: `ics_models.py` (architectures `ARCHS`, `build`, `make_and_train`, `load_model`, `scores`, `score_tensor`, `input_grad`). It is the only copy of the architectures; notebooks 02, 03 and 04 all import it.

Run order: restart kernel → delete `artifacts/`, `models/`, `results/` (keep `data/cache`) → run 01 → 02 → 03 → 04 top to bottom.

Install: `pip install pandas numpy scikit-learn openpyxl pyarrow joblib torch matplotlib xgboost scipy` (xgboost 3.2.0 is installed in `.venv`; 04 falls back to HistGradientBoosting only if it is missing).

## 4. Data and splits (notebook 01)

- Files (Windows paths in the CONFIG cell): `Datasets\SWaT_Dataset_Normal_v1.xlsx` (495,000 rows) and `Datasets\SWaT_Dataset_Attack_v0.xlsx` (449,919 rows). Excel is cached as parquet in `data/cache`.
- First 21,600 rows (~6 h) of the Normal file are dropped as stabilisation.
- 6 constant columns dropped (P202, P401, P404, P502, P601, P603) and 5 drifting analysers dropped (AIT201, AIT402, AIT504, AIT501, AIT502; `DROP_DRIFTING`). Result: **40 features = 20 continuous sensors + 20 discrete actuators**. No duplicate removal. Limitation: attacks on analyser sensors cannot be evaluated.
- Window length **T = 10**, training stride 5 (also for filter windows), evaluation stride 10. Window label = label of its last row. Windows never cross partition, gap or episode boundaries.
- Partitions:
  - Normal file, contiguous blocks: **target-train 50% / surrogate-train 25% / calibration 25%**.
  - Attack-file normal rows: **held-out normal test set** (for a real FPR).
  - Attack rows, whole episodes (`ATTACK_SPLIT_MODE='episodes'`, design change of 2026-11-15): any episode with > 25% of all attack rows (only episode 22, 35,900 rows) always goes to evaluation; the other 34 are sorted by length, grouped by ten, and 30% of each group goes to the validity filter. Result: filter 10 episodes, evaluation 25. Seed 42. The old 30%-of-rows rule (`'rows'`) gave 31 filter / 4 eval episodes.
- MinMaxScaler fit on the three Normal-file partitions only. **Values are deliberately not clipped**, so the validity filter can see out-of-range values.
- Window counts: target 47,339; surrogate 23,669; calibration 11,835; held-out normal 39,513; filter attacks 975; evaluation attacks 4,959 (3,590 from episode 22).
- Also saved: `pre_ids`/`pre_rows` (row before each eval episode, for stale), `dominant_ids`, `R_eval`, `since_att_test_normal`.

## 5. Models and attack settings

- **Targets** (autoencoders trained on normal windows only; score S(X) = MSE over T and D): LSTM-ED (hidden 64), 1D-CNN AE, Transformer AE (d_model 16, 2 layers). Adam, lr 1e-3, batch 256, 15 epochs, seed 42.
- **Threshold τ** = 99th percentile of calibration scores.
- **Surrogates:** same training code, 15 epochs. K1 seeds 101, 102, 103 (current scope); K2=202, K3=303 when enabled.
- **PGD (04):** ε = 0.1 (scaled units), 50 steps, step ε/10, minimises the surrogate's reconstruction error. The k sensors are chosen per window by surrogate gradient magnitude **among sensors that can be kept in [0,1] within ε** (`RANGE_AWARE = True`, design choice of 2026-11-15; plain-selection results kept in `results/ablation_plain_selection/`). ε takes precedence over the [0,1] range clip.
- **Noise baseline:** ±ε random sign on the same sensors as PGD-K0, projected like PGD. Note: for a sensor already more than ε outside [0,1] the projection moves it ε toward the range whatever the sign, so noise is not fully random there.
- **Replay-eps:** magnitude-matched replay: each value moves toward the replayed value by at most ε and stays in range; most-deviating sensors among those fixable within ε.
- **Baselines:** replay (substitute a random normal window from the surrogate split) and stale data (hold sensors at their last pre-attack value). Both modify the k sensors that deviate most from the pre-attack value.
- **Validity filter:** the window is valid if the modified values are in [0,1] AND both RandomForest and XGBoost support classifiers still call it an attack. The classifiers train on flattened filter-attack windows vs normal windows; the normal source is `SUPPORT_NORMAL_SOURCE` (default `calib`).
- **Metrics:** VER (valid evasion rate), RER (raw), transfer ratio VER(Kj)/VER(K0), gap RER − VER. A_f is the set of evaluation attack windows that target f already detects.
- **Views:** `near` = A_f with clean margin S/τ ≤ 10 (main result), `non_dominant` = A_f without episode 22, `all`. K1 numbers are mean ± std over 3 seeds.

## 6. Current status (as of 2026-11-15)

**Scope: K0 and K1 only.** Notebooks 01–04 were run top to bottom on 2026-11-15 (fresh kernels, outputs saved in the notebooks). Old 45-feature run backed up outside the repo.

Clean results (`baseline_detectors.csv`, SWaT, seed 42, 39,513 held-out normal and 4,959 eval windows from 25 episodes):

| Detector | τ | Precision | Recall | F1 | FPR held-out | ROC-AUC |
|---|---|---|---|---|---|---|
| LSTM-ED | 0.0124 | 0.375 | 0.823 | 0.516 | 0.172 | 0.900 |
| CNN1D-AE | 0.0165 | 0.327 | 0.866 | 0.475 | 0.224 | 0.913 |
| Transformer-AE | 0.0196 | 0.362 | 0.839 | 0.506 | 0.185 | 0.902 |

On the old-style eval set (episodes 8, 15, 22) the new detectors still get detection ≈ 0.93 and AUC ≈ 0.96, so the drop is the harder eval set, not worse models. Without episode 22: detection 0.53–0.65, AUC 0.72–0.76. FPR excluding the 30 min after attacks is almost unchanged (0.17–0.20), so the remaining FPR is mild drift (LIT401, FIT401), not recovery.

Surrogates (`surrogate_agreement.csv`): K1 score Spearman ρ 0.95–0.98 with the target; gradient cosine on near-threshold windows 0.46–0.60 (CNN1D-AE) and 0.69–0.78 (others).

Attack results (`VER_RER_table.csv`, run 2026-11-15 with XGBoost and range-aware selection; ε = 0.1, near view, n = 691/855/767 windows, 17–19 episodes; LSTM-ED / CNN1D-AE / Transformer-AE at k = 8):
- PGD-K0 VER 0.017 / 0.082 / 0.091; PGD-K1 0.008 / 0.027 / 0.043 (± ≤ 0.008 over 3 seeds); noise ≤ 0.005.
- **G2:** magnitude-matched Replay-eps 0.009 / 0.018 / 0.020, so at equal budget model knowledge helps (PGD-K0 4–5× Replay-eps on CNN/Transformer; K1 ≈ 1.5–2×; LSTM ≈ tie). Unbounded replay (0.16–0.25) and stale (0.07–0.28) still beat every ε-bounded attack.
- **G1:** transfer ratio K1/K0 = 0.33–0.52 (CNN1D-AE), 0.47–0.74 (Transformer-AE), 0.47–0.82 (LSTM-ED; k = 4 value 1.43 is noise). Losing only the weights costs roughly 30–65% of white-box success. LSTM-ED is the most robust target.
- **G3:** with range-aware selection no PGD evasion fails the range check; 33–69% of PGD raw evasions stay valid, the rest are rejected by the support classifiers. Gap RER − VER up to 0.12 (PGD) and 0.17 (replay/stale at k = 1).
- Evasion only where clean margin ≤ 2 for ε-bounded attacks (PGD-K0 VER 0.18–0.21 in that bin) and ≤ 10 for unbounded replay. Shutdown episodes (8, 22, 31, 33, 34): VER ≈ 0 for every method.
- ε sweep (k = 4): PGD-K0 saturates around ε = 0.1–0.2.
- Cross-detector transfer VER ≤ 0.043 (CNN1D-AE → Transformer-AE highest).
- Plain gradient selection (ablation): PGD-K0 VER ≤ 0.034, 78–90% of raw evasions failed the range check.

Confidence intervals (notebook 04 §10; episode-level bootstrap, B = 2000, near view; `VER_CI_near.csv`, `VER_diff_CI_near.csv`, `transfer_ratio_CI.csv`). Claims that hold (paired 95% CI excludes 0):
- PGD-K0 > Replay-eps for CNN1D-AE and Transformer-AE at every k; not for LSTM-ED.
- PGD-K1 > Replay-eps for Transformer-AE at every k, CNN1D-AE at k ≤ 2; LSTM-ED borderline.
- K0 > K1 (weights matter) for CNN1D-AE at every k, Transformer-AE at k ≤ 2; not for LSTM-ED. Transfer ratio CI: CNN1D-AE upper bound ≤ 0.72; LSTM-ED intervals include 1.
- Unbounded replay > PGD-K0 at k = 1 (all targets) and k = 2 for LSTM-ED and CNN1D-AE (Transformer k = 2 CI includes 0); k = 4 only LSTM-ED; **at k = 8 not significant**. Stale > PGD-K0 only at k = 1.
- Cut-off sensitivity (notebook 04 §11, `cutoff_sensitivity.csv`): at S/τ ≤ 5 and ≤ 20, bounded-attack VER changes ≤ 2 points, unbounded ≤ 4; attack order unchanged (LSTM-ED: PGD-K1 and Replay-eps tied).
- Valid evasions come from only 3–9 of 17–19 episodes, so intervals are wide (e.g. CNN1D-AE PGD-K0 k = 8: 0.082 [0.016, 0.191]).

### Known issues (in priority order)

1. **Validity filter is lenient and confounded by drift.** The support classifiers call 55.8% of held-out normal windows attacks (trained on Normal-file normal vs Attack-file attacks, so they partly learn the recording period). Ceiling on clean A_f: 0.68–0.74 (near). Report the filter as a proxy.
2. **Small counts.** VERs of 0.01–0.09 on 700–850 windows are tens of windows; give counts or confidence intervals in the paper, and treat transfer ratios as indicative.
3. **Held-out FPR 17–22%** is still high; state as limitation.
4. **Open decision:** `SUPPORT_NORMAL_SOURCE` (supervisor).

### Planned additions (not yet built)

- K2/K3 (code ready in 03, `LEVELS_TO_TRAIN`).
- TEP as a secondary dataset.
- Defences are out of scope this phase (future work).

## 7. Working conventions

- Do not change splits, seeds, T, k budgets or the K0–K3 definitions without saying so and updating this file; results across notebooks depend on them.
- Keep scaling unclipped; never fit the scaler on attack or held-out data.
- Never use evaluation or held-out windows for training, thresholds or classifier fitting.
- Actuators are never perturbed. Report every deviation from the paper as a design choice.
- Use precision/recall/F1/AUC and FPR, not accuracy. Use "gray-box" (not "grey-box") everywhere.
- Edit notebooks as scripts of small, re-runnable cells. After any change in 01, re-run 01 → 04 (feature count and windows change).
- When reporting numbers, state the dataset period, the seed, the number of evaluation windows and episodes.

## 8. Paper guidance (preliminary results)

Report only what has been run and validated. A defensible minimum: clean-performance table (with a sane held-out FPR), VER and RER for PGD vs replay, stale and noise at K0 and K1 (K2–K3 if done) at a fixed k, VER vs k curve, one before/after anomaly-score figure, and the validity gap. State limitations: validity filter is a proxy, one dataset, drift handling, one dominant attack episode if not rebalanced. Check the venue's page limit and whether preliminary work is accepted.

## 9. Related files

Preliminary-results paper draft: `paper/main.tex` (IEEEtran, figures in `paper/figures/`). Placeholders are `\fillin{...}`; bib entries marked `% VERIFY` need checking.


Part-1 report (`Project_Part-1_Report.docx`), survey paper (IEEEtran `.tex`/PDF), project slides (`Gray-Box Adversarial Attacks on ICS-IDS.pptx`), weekly progress form. Results of earlier runs are in `results/`; `scores_*.npz` hold `calib`, `test_normal`, `eval`, `threshold`, `detected_eval` per detector.
