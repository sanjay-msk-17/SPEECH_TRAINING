# Reviewer Comment Mapping & Implementation Plan (SCOPES-2027, Paper ID 606)

This document maps every reviewer comment (R1.1–R1.5, R2.1–R2.5) to the exact findings in the existing codebase, the required technical/methodological changes, current readiness status, and resource blockers.

---

## Summary Status Matrix

| ID | Reviewer Theme | Current Status in Repo | Implementation Feasibility Now | Execution Blocker(s) |
| :--- | :--- | :--- | :--- | :--- |
| **R1.1** | Validate Pseudo-Labels | Heuristic-only; no SLP labels; HMM states unused for labeling | Ready to implement SLP annotation export/scoring pipeline + exact rule audit | Raw audio segments (`data/`) + qualified SLP annotations missing |
| **R1.2** | Dataset & Speaker Independence | Segment-level 80/20 split with 50% overlap leakage; no speaker manifest | Ready to implement speaker-ID parser, `GroupShuffleSplit`/`GroupKFold`, manifest generator | Raw audio (`data/`) or `feature_cache/` metadata missing; limited unique stutter speakers (~8 UCLASS + podcasts) |
| **R1.3** | Gaussian HMM Explanation & Implementation | Unscaled 6-state `diag` HMM trained on 100% of data | Ready to implement train-only `StandardScaler` + HMM pipeline and full technical spec | Raw data / features needed to re-fit and measure convergence |
| **R1.4** | Comprehensive Evaluation | Weighted metrics + confusion matrix on leaked segment test split; no CIs or Macro F1 in plots | Ready to implement per-class P/R/F1, Macro/Weighted F1, speaker-level bootstrap 95% CIs, publication plots | Needs trained predictions from speaker-independent splits |
| **R1.5** | Verify 89.1% Accuracy | **Verified from artifacts:** `902/1012 = 0.8913` is pseudo-label agreement on leaked 20% segment split | Audit complete; code will explicitly tag pseudo-label agreement vs. clinical ground truth | Recalculation on expert ground truth blocked by missing SLP annotations & data |
| **R2.1** | Ablation Studies | Only 59-D run exists (+ hardcoded Phase 1 constants in `run_phase3.py`) | Ready to implement controlled ablation runner (Acoustic-only, HMM-only, Hybrid, `K={2,4,6,8}`) | Requires dataset/features to execute runs |
| **R2.2** | Robust Evaluation | Single seed (`42`), segment-level split, no per-speaker/condition breakdown | Ready to implement multi-seed, speaker-level GroupKFold CV, per-speaker & per-source-condition reporting | Requires dataset/features; single corpus limits corpus-independent claims |
| **R2.3** | Baseline Comparisons | No controlled same-split comparison script; no pretrained speech baseline | Ready to implement SVM baselines + lightweight Wav2Vec2/HuBERT feature baseline (RTX 4050 6GB feasible) | Requires raw audio for pretrained speech model + network/local cache for model weights |
| **R2.4** | Pseudo-Label Sensitivity | Fixed Z-score weights (`+/-1`), global Z-scoring across all data | Ready to implement train-only Z-scoring, threshold/weight perturbation sensitivity harness, noise metric hooks | Requires dataset/features to run sensitivity sweep; SLP subset needed for label noise rate |
| **R2.5** | Robustness & Deployment Evaluation | No noise/boundary tests, no latency/memory profiling, no calibration/ECE | Ready to implement synthetic SNR noise, boundary-shift tests, p50/p95 latency, RSS memory, ECE | Requires audio/features for perturbation & calibration experiments |

*(Note: Reviewer 3 had no comments.)*

---

## Detailed Mapping

### R1.1 — Validate Pseudo-Labels
- **Gap in Current Code:** `pseudo_labeling.py` labels `'fluent'` folder segments as `'Fluent Speech'` and classifies `'stutter'` folder segments via `argmax` over 5 unweighted Z-score rules on 8 features (`energy_mean`, `energy_std`, `pitch_std`, `zcr_std`, `bw_std`, `flat_std`, `rolloff_std`, `mean(|delta_mfcc|)`). No SLP ground-truth labels exist.
- **Required Code/Docs:**
  1. Document exact mathematical equations and feature indices for all 6 classes (`docs/PROJECT_AUDIT.md`, `src/pseudo_labeling/`).
  2. Build `docs/ANNOTATION_PROTOCOL.md` defining a reproducible SLP annotation workflow (3.0s audio clip export, blind multi-rater protocol, disfluency taxonomy alignment, adjudication).
  3. Implement `src/evaluation/label_validation.py` to compute pseudo-label vs. SLP agreement (accuracy, per-class P/R/F1, Cohen's kappa $\kappa$) when annotation CSVs are supplied.
  4. Explicitly label this as an unresolved validation requirement in the manuscript and reviewer response if SLP annotations are not yet collected.

### R1.2 — Dataset & Speaker Independence
- **Gap in Current Code:** `svm_classifier.py` uses `train_test_split(..., stratify=y_all)` on 50%-overlapping segments. From `output/segment_predictions.png`, speakers like `M_0121` and `M_0553` have multiple files, and `Split_male-episode-10-with-landon_1.mp3` (~1,040 segments) dominates the stutter class.
- **Required Code/Docs:**
  1. Implement `src/data/manifest.py` to extract speaker IDs (e.g., regex parsing `M_0121`, `M_0553`, podcast episode IDs, WhatsApp/YouTube recording IDs), recording condition tags (`UCLASS`, `Podcast`, `WhatsApp`, `YouTube`, `Personal`), and audio durations.
  2. Implement `src/data/splits.py` using `StratifiedGroupKFold` / `GroupShuffleSplit` grouped by `speaker_id` (or `recording_group` where speaker IDs are unavailable) and save deterministic JSON/CSV manifests under `data/splits/`.
  3. Document speaker-count limitations transparently if speaker diversity (especially within fluent vs. stutter domains) limits generalization.

### R1.3 — Gaussian HMM Explanation & Implementation
- **Gap in Current Code:** `hmm_training.py` fits `GaussianHMM(n_components=6, covariance_type='diag', n_iter=150, tol=1e-4)` on **unscaled** features across the **entire** dataset (`train + test`).
- **Required Code/Docs:**
  1. Fit an HMM-specific `StandardScaler` on **training speakers/recordings only** before `GaussianHMM.fit(X_train_scaled, lengths=train_lengths)`.
  2. Enforce strict boundary handling: transform validation/test sequences per recording (`lengths=val_lengths`, `lengths=test_lengths`) without refitting HMM or scaler.
  3. Log initialization (`init_params='stmc'`), `min_covar`, convergence monitor history, final log-likelihood per frame, and state occupancy entropy.

### R1.4 — Comprehensive Evaluation
- **Gap in Current Code:** `svm_classifier.py` reports overall accuracy and weighted P/R/F1 on a single leaked split without confidence intervals, Macro F1 in charts, or per-class summary tables.
- **Required Code/Docs:**
  1. Implement `src/evaluation/metrics.py` computing per-class Precision, Recall, F1, Support, Macro F1, Weighted F1, Balanced Accuracy, and normalized/raw confusion matrices for all 6 classes.
  2. Implement speaker-level cluster bootstrap (`n_bootstrap >= 1000`, resampling speakers with replacement) to produce 95% confidence intervals that account for intra-speaker segment correlation.
  3. Generate publication-ready tables (CSV/LaTeX/Markdown) and figures in `results/`.

### R1.5 — Verify the 89.1% Accuracy
- **Finding:** Verified from `output/confusion_matrix.png` (`902/1012 = 0.8913`) and `output/performance_metrics.png` (`0.891`). It measures **agreement with heuristic pseudo-labels on a segment-level leaked 80/20 split**, NOT clinical subtype ground-truth accuracy.
- **Required Code/Docs:** Report this exact provenance transparently in the paper and response; never present 89.1% as clinical detection accuracy.

### R2.1 — Ablation Studies
- **Required Code:** `experiments/ablation/run_ablation.py` comparing on identical speaker-independent splits:
  1. Acoustic-only (53-D)
  2. HMM-posterior-only ($K$-D)
  3. Hybrid Combined (`53 + K`-D)
  4. HMM state counts $K \in \{2, 4, 6, 8\}$ (and scaled vs. unscaled HMM ablation).

### R2.2 — Robust Evaluation
- **Required Code:** `experiments/cross_validation/run_speaker_cv.py` evaluating across multiple random seeds (`[42, 123, 456, 789, 2027]`), speaker-grouped $k$-fold CV, per-speaker metric tables, and per-recording-condition (`UCLASS` vs. `Podcast` vs. `WhatsApp` vs. `YouTube` vs. `Personal`) breakdowns. Explicitly avoid claiming cross-corpus generalization unless multiple distinct corpora are added.

### R2.3 — Baseline Comparisons
- **Required Code:** `experiments/baselines/run_baselines.py` on identical speaker-independent splits:
  1. Acoustic-only SVM (53-D)
  2. HMM-posterior-only SVM (6-D)
  3. Hybrid HMM–SVM (59-D)
  4. Contemporary pretrained speech-embedding baseline (e.g., frozen `wav2vec2-base` or `HuBERT-base` mean+std pooled embeddings + linear/RBF SVM or logistic probe), contingent on raw audio availability and local/cached HuggingFace weights (RTX 4050 6GB VRAM supports `wav2vec2-base` comfortably).

### R2.4 — Pseudo-Label Sensitivity
- **Required Code:**
  1. Fit Z-score mean/std on **training stutter segments only** (eliminating test leakage in `_classify_stutter_segments`).
  2. Implement `experiments/sensitivity/run_pseudolabel_sensitivity.py` testing threshold/weight perturbations (e.g., weighted rules, margin-based abstention for ambiguous segments near ties, class-balanced vs. unbalanced thresholds) and measuring label flip rate + downstream classifier stability.

### R2.5 — Robustness & Deployment Evaluation
- **Required Code:**
  1. `src/robustness/perturbations.py`: controlled additive noise (e.g., white/pink noise at SNR 20, 10, 5 dB) and segment boundary shift perturbations ($\pm 0.25\text{s}, \pm 0.5\text{s}$) on raw audio before feature extraction.
  2. `src/evaluation/calibration_and_profiling.py`: Expected Calibration Error (ECE), reliability diagrams, Brier score, per-segment inference latency (mean, median, p95), and peak memory footprint (`tracemalloc` / `psutil`).
  3. Moderate all clinical claims in manuscript/README.

---

## Recommended Execution Plan (Pending User Confirmation & Missing Resources)

1. **Immediate (No Raw Data Required):**
   - Refactor pipeline cleanly into modular `src/` + `experiments/` + `tests/` with YAML config, speaker-independent splitters, train-only scalers/HMM/pseudo-labeler, bootstrap CI evaluation, calibration/latency profiling, ablation/baseline runners, and `docs/ANNOTATION_PROTOCOL.md`.
   - Validate all code paths via comprehensive `pytest` unit and integration tests using synthetic multi-speaker fixtures (strictly marked as unit tests, NEVER reported as experimental results).
2. **Once User Supplies Missing Resources:**
   - **Resource 1:** Raw audio dataset (`data/`) or cached features + metadata (`feature_cache/`), plus confirmation of any additional corpora or SLP annotations.
   - **Resource 2:** Original SCOPES-2027 Paper ID 606 manuscript (`.tex` / `.docx` / `.pdf`) and conference template.
   - **Resource 3:** Verbatim text of Reviewer 1 and Reviewer 2 comments (if available beyond the prompt summary).
   - **Resource 4:** Permission/environment setup (`uv venv` + ML packages + `texlive` or `pandoc`/`libreoffice`) if outside-sandbox installation is needed.
   - Then execute full experiments on the real dataset, generate real tables/figures, revise the manuscript with yellow highlights, and finalize both PDFs (`SCOPES_2027_Paper_ID_606_Revised.pdf` and `SCOPES_2027_Paper_ID_606_Response_to_Reviewers.pdf`).
