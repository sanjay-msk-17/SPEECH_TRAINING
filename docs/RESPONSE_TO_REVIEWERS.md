# Point-by-Point Response to Reviewers — SCOPES-2027 (Paper ID 606)

**Manuscript Title:** *A Semi-Supervised Hybrid Gaussian HMM–SVM Framework for Automatic Stuttering Sub-Type Detection from Speech*  
**Submission ID:** SCOPES-2027 Paper ID 606  

> **Transparency Note on Repository State & Pending Resources:**  
> During this revision cycle, the raw audio dataset (`data/`), cached acoustic feature files (`feature_cache/`), original manuscript source file, and verbatim reviewer text were not present in the code repository (`/home/mk/SPEECH_TRAINING`). Accordingly, **no experimental metrics have been fabricated**, and this response distinguishes strictly between:  
> 1. **Implemented & unit-tested code/methodology upgrades** (verified via 14 `pytest` tests in the current repository),  
> 2. **Forensic findings verified directly from committed model checkpoints (`models/*.pkl`) and result plots (`output/*.png`)**, and  
> 3. **Pending experimental runs & clinical validations** that require the raw audio dataset, original manuscript source, and SLP annotations before numerical results can be reported.

---

## Reviewer 1

### R1.1 — Validate Pseudo-Labels
- **Reviewer Concern:** Questioned whether Z-score acoustic heuristics can reliably identify five stuttering subtypes from file-level labels without independent expert validation.
- **Our Response:** We agree with Reviewer 1. Our audit of `pseudo_labeling.py` confirmed that no independent expert Speech-Language Pathologist (SLP) annotations currently exist in the repository. Furthermore, the original pipeline mapped folder names (`fluent` vs. `stutter`) directly to `Fluent Speech` vs. stuttered segments and assigned the five stutter subtypes (`Block`, `Prolongation`, `Sound Repetition`, `Word Repetition`, `Interjection` — note there is no `Revisions` class in the codebase) using unweighted Z-score linear combinations of 8 scalar features (`energy_mean`, `energy_std`, `pitch_std`, `zcr_std`, `bw_std`, `flat_std`, `rolloff_std`, `mean(|delta_mfcc|)`). Crucially, `hmm_model.predict()` state sequences were discarded rather than used to derive pseudo-labels.
- **Changes Implemented:**
  - Documented the exact heuristic rules, feature indices, and equations in `docs/PROJECT_AUDIT.md` and `src/pseudo_labeling/heuristics.py`.
  - Fixed test-set Z-score leakage via `TrainOnlyHeuristicPseudoLabeler` (`src/pseudo_labeling/heuristics.py`), fitting Z-score statistics strictly on training stutter segments and adding margin-based abstention (`'Ambiguous'`).
  - Created a formal blind SLP annotation protocol (`docs/ANNOTATION_PROTOCOL.md`) and implemented `src/evaluation/label_validation.py` (`export_annotation_template`, `load_expert_annotations`, `compare_pseudo_vs_expert_labels`) to compute overall agreement, label noise rate, per-class P/R/F1, and Cohen's $\kappa$ when expert annotations are supplied.
- **Relevant Manuscript Section:** Section III-D (Pseudo-Label Generation & Validation Protocol), Section VI (Limitations).
- **Page/Line References:** Pending original manuscript source for exact original-vs-revised diff lines; highlighted in yellow in `SCOPES_2027_Paper_ID_606_Revised.pdf`.
- **Evidence / Status:** **Partially addressed (Implementation & protocol complete; expert SLP validation remains a pending requirement until SLP annotations and raw audio are supplied).** Verified by `tests/test_pseudo_labeling.py` and `tests/test_evaluation_and_calibration.py`.

### R1.2 — Dataset and Speaker Independence
- **Reviewer Concern:** Requested complete dataset statistics (speakers, recordings, duration, segments, per-class counts, recording conditions, language/accent) and strict speaker-independent evaluation without recording leakage.
- **Our Response:** Our audit confirmed that the original `svm_classifier.py` performed a random **segment-level** 80/20 `train_test_split` on 50%-overlapping `3.0s` windows (`1.5s` hop). Inspecting `output/segment_predictions.png`, `output/class_distribution.png`, and `models/svm_model.pkl` revealed `5,060` total segments (`Fluent Speech`: 3,030; `Block`: 606; `Interjection`: 464; `Word Repetition`: 344; `Prolongation`: 322; `Sound Repetition`: 294) across ~41 heterogeneous files: 10 UCLASS `.wav` files (including longitudinal recordings of the same speaker IDs `M_0121` and `M_0553`), 2 podcast `.mp3` files (`Split_male-episode-10-with-landon_1.mp3` alone contributing >1,000 segments), split WhatsApp `.mp3` chunks, YouTube English-fluency clips, and personal `.m4a` recordings.
- **Changes Implemented:**
  - Implemented `src/data/manifest.py` (`build_corpus_manifest`, `infer_speaker_and_condition`, `summarize_manifest`, `save_manifest`) to parse speaker IDs, group split chunks of the same recording (`recording_group`), tag recording conditions, and support explicit `metadata.csv` overrides (speaker, condition, language, accent).
  - Implemented `src/data/splits.py` (`create_speaker_independent_split`, `create_speaker_cv_folds`, `verify_no_leakage`, `save_split_manifest`) using `StratifiedGroupKFold` / `GroupShuffleSplit` grouped by `speaker_id` with explicit runtime assertions blocking any speaker, recording-group, or file overlap.
- **Relevant Manuscript Section:** Section III-A (Corpus Composition & Domain Confounding), Section IV-A (Speaker-Independent Partitioning).
- **Evidence / Status:** **Code implemented and unit-tested (`tests/test_manifest_and_splits.py`); dataset-wide re-splitting blocked by missing `data/` directory.** We also explicitly note the speaker-diversity and domain-confounding limitations observed in `output/segment_predictions.png`.

### R1.3 — Gaussian HMM Explanation and Implementation
- **Reviewer Concern:** Requested complete specification and leakage-free implementation of the 6-state Gaussian HMM (initialization, covariance type, EM convergence, scaling, sequence boundaries).
- **Our Response:** Our audit of `hmm_training.py` and `models/hmm_model.pkl` confirmed a 6-state diagonal-covariance `GaussianHMM` (`init_params='stmc'`, `n_iter=150`, `tol=1e-4`, stopped at 35 EM iterations) that was fitted on **unscaled** 53-D features across **100% of the dataset** (all train + test segments combined).
- **Changes Implemented:**
  - Implemented `LeakageFreeGaussianHMM` (`src/hmm/model.py`) which fits a `StandardScaler` (configurable) and `GaussianHMM(n_components=K, covariance_type='diag', min_covar=1e-3)` **strictly on training speakers/sequences**, preserves exact recording boundaries via `compute_subset_lengths()`, transforms held-out sequences without parameter mutation, and records `HMMDiagnostics` (iterations, convergence status, train/test log-likelihood per frame, state occupancy).
- **Relevant Manuscript Section:** Section III-C (Leakage-Free Gaussian HMM Temporal Modeling).
- **Evidence / Status:** **Implementation complete and verified across $K \in \{2,4,6,8\}$ in `tests/test_hmm_and_leakage.py`; corpus re-fitting pending `data/`.**

### R1.4 — Comprehensive Evaluation
- **Reviewer Concern:** Requested class-wise precision, recall, F1, support, Macro/Weighted F1, confusion matrix for all 6 classes, confidence intervals (accounting for intra-speaker correlation), and publication-quality figures/tables.
- **Our Response:** We audited the original confusion matrix (`output/confusion_matrix.png`, $N_{\text{test}}=1,012$) and found that weighted F1 (`0.893`) masked weak minority-class performance (notably `Word Repetition` F1 = `0.449`, P = `0.423`, R = `0.478`; macro F1 ≈ `0.777`).
- **Changes Implemented:**
  - Implemented `src/evaluation/metrics.py` computing all 6 per-class P/R/F1/support values, balanced accuracy, Macro F1, Weighted F1, and confusion matrices.
  - Implemented `speaker_bootstrap_confidence_intervals()` using cluster bootstrap resampling over **speakers** (rather than correlated overlapping segments) for 95% CIs.
  - Implemented `src/evaluation/reporting.py` to export raw/normalized confusion matrix heatmaps, reliability diagrams, CSV tables, and JSON reports.
- **Relevant Manuscript Section:** Section IV-B (Evaluation Metrics & Cluster Bootstrap), Section V (Results).
- **Evidence / Status:** **Evaluation suite implemented and tested (`tests/test_evaluation_and_calibration.py`); new experimental tables/figures pending `data/`.**

### R1.5 — Verify the 89.1% Accuracy
- **Reviewer Concern:** Asked for verification of dataset, labels, split independence, leakage, and ground-truth validity behind the reported 89.1% accuracy.
- **Our Response:** Forensic verification of `output/confusion_matrix.png`, `output/performance_metrics.png`, `output/class_distribution.png`, `models/svm_model.pkl`, and `svm_classifier.py` established the exact origin of `89.1%`:
  - `902 / 1012 = 0.8913` on a random 20% **segment-level** split of `5,060` 50%-overlapping segments.
  - The target labels were **heuristic pseudo-labels** derived from features inside the SVM's own input space (and folder names), not clinical SLP annotations.
  - Both the HMM and Z-score statistics were fitted on the full dataset prior to splitting.
  - **Conclusion:** We explicitly reclassify the previously reported `89.1%` as **in-corpus pseudo-label agreement under overlapping segment splitting**, and do **not** present it as verified clinical stuttering subtype detection accuracy.
- **Changes Implemented:** Added explicit `label_type` tagging (`pseudo_label_agreement` vs. `expert_ground_truth`) in `src/evaluation/metrics.py`, documented the full forensic breakdown in `docs/PROJECT_AUDIT.md`, and revised the manuscript accordingly.
- **Evidence / Status:** **Forensic audit complete; recalculation on speaker-independent splits and SLP ground truth pending `data/` and expert annotations.**

---

## Reviewer 2

### R2.1 — Ablation Studies
- **Reviewer Concern:** Requested controlled comparisons of acoustic-only, HMM-posterior-only, combined 59-D features, and alternative HMM state counts ($K \in \{2, 4, 6, 8\}$) under identical partitions.
- **Changes Implemented:** Built `experiments/ablation/run_ablation.py` evaluating `acoustic_only` (53-D), `hmm_posteriors_k6` (6-D), `hybrid_k6_unscaled_hmm`, and `hybrid_k{2,4,6,8}_scaled_hmm` on the exact same `SpeakerSplit` with uniform CV and cluster bootstrap CIs.
- **Evidence / Status:** **Code complete; execution pending `data/` or `feature_cache/`.**

### R2.2 — Robust Evaluation
- **Reviewer Concern:** Requested speaker-independent evaluation, multiple random seeds, cross-validation, per-speaker and per-recording-condition performance, and honesty regarding single-corpus vs. cross-corpus claims.
- **Changes Implemented:** Built `experiments/cross_validation/run_speaker_cv.py` iterating over 5 seeds (`[42, 123, 456, 789, 2027]`) and speaker-grouped CV folds (`create_speaker_cv_folds`), exporting per-fold, per-speaker, and per-recording-condition CSV tables (`compute_subgroup_metrics`). Removed any cross-corpus generalization claims.
- **Evidence / Status:** **Code complete; execution pending `data/` or `feature_cache/`.**

### R2.3 — Baseline Comparisons
- **Reviewer Concern:** Requested fair same-partition comparisons against Acoustic SVM, HMM-posterior SVM, Hybrid HMM–SVM, and a contemporary pretrained speech-embedding baseline.
- **Changes Implemented:** Built `experiments/baselines/run_baselines.py` comparing all three SVM feature modes plus an optional frozen `facebook/wav2vec2-base` pooled mean+std embedding baseline (`src/features/pretrained.py`). Hardware check confirmed an RTX 4050 (6 GB VRAM) can run `wav2vec2-base` inference, subject to raw audio and local/cached HuggingFace weights.
- **Evidence / Status:** **Code complete; execution pending `data/` and model weights.**

### R2.4 — Pseudo-Label Sensitivity
- **Reviewer Concern:** Requested full documentation of the Z-score heuristic, sensitivity experiments with alternative thresholds, ambiguous segment handling, and label-noise quantification.
- **Changes Implemented:** Documented all 8 heuristic features and 5 subtype equations in `docs/PROJECT_AUDIT.md` and `src/pseudo_labeling/heuristics.py`; implemented `margin_threshold` abstention (`'Ambiguous'`) and `experiments/sensitivity/run_pseudolabel_sensitivity.py` testing $\pm 50\%$ feature-weight perturbations and margin thresholds `[0.25, 0.5, 1.0]`, outputting flip rates and SLP noise hooks.
- **Evidence / Status:** **Code complete and unit-tested (`tests/test_pseudo_labeling.py`); corpus sensitivity sweep and SLP noise measurement pending `data/` and SLP annotations.**

### R2.5 — Robustness and Deployment Evaluation
- **Reviewer Concern:** Requested robustness analysis across language/accent/microphone/noise/boundary shifts, latency (mean, median, p95), memory usage, probability calibration (ECE), and moderation of clinical claims.
- **Changes Implemented:**
  - Implemented `src/robustness/perturbations.py` (`add_gaussian_noise_snr`, `shift_segment_boundary`) and `experiments/robustness/run_robustness.py` (SNR `20, 10, 5 dB`, boundary shifts `±0.25s, ±0.5s`).
  - Implemented `src/evaluation/calibration.py` (`compute_ece_and_brier`) and `src/evaluation/profiling.py` (`profile_inference` measuring mean/median/p95 ms latency, `tracemalloc` peak MB, and max RSS MB).
  - Moderated all clinical claims in the manuscript and README, explicitly stating the system is a research prototype not validated for clinical diagnosis or tele-therapy.
- **Evidence / Status:** **Code complete and unit-tested (`tests/test_evaluation_and_calibration.py`, `tests/test_preprocessing_and_features.py`); corpus execution pending raw `data/`.**

---

## Reviewer 3
- **Reviewer Concern:** No comments.
- **Our Response:** We thank Reviewer 3 for reviewing our submission.
