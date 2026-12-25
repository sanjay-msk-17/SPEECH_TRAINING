# Project Audit: Semi-Supervised Hybrid Gaussian HMM–SVM Stuttering Sub-Type Detection (`SPEECH_TRAINING`)

**Audit Date:** 2026-12-25  
**Target Venue:** SCOPES-2027 (Paper ID 606)  
**Repository State:** Branch `updates` (identical to `main`, commit `3f6fd94c2ef0d6434992ceb8f6236d61130bf22c`)

---

## 1. Executive Summary & Resource Availability

A complete inspection of `/home/mk/SPEECH_TRAINING` establishes the exact implemented pipeline, the provenance of the previously reported **89.1% accuracy**, and critical scientific and resource blockers that must be resolved before revised experiments and manuscript updates can be finalized.

### What Exists in the Repository
- **11 Python source modules** implementing preprocessing, VAD/segmentation, 53-D acoustic feature extraction, caching, 6-state Gaussian HMM training, Z-score heuristic pseudo-labeling, 59-D SVM classification with resumable GridSearch, single-file inference, and visualization.
- **4 serialized model artifacts** (`models/hmm_model.pkl`, `models/label_encoder.pkl`, `models/scaler.pkl`, `models/svm_model.pkl`), trained with `scikit-learn 1.3.0`.
- **5 generated visualization figures** (`output/class_distribution.png`, `output/confusion_matrix.png`, `output/cv_metrics.png`, `output/mfcc_features.png`, `output/performance_metrics.png`, `output/segment_predictions.png` — 6 PNGs total).

### Critical Missing Resources (Blockers)
1. **Raw Audio Dataset (`data/`) & Feature Cache (`feature_cache/`)**: Both directories are listed in `.gitignore` and are **absent** from `/home/mk/SPEECH_TRAINING` and `/home/mk/`. Without raw audio or cached features/metadata, no new training, speaker-independent evaluation, ablation, baseline, or robustness experiments can be executed on the actual corpus.
2. **Original Research Manuscript & Template**: No `.tex`, `.docx`, or `.pdf` manuscript file (nor conference template) is present in the workspace.
3. **Verbatim Reviewer Comments**: Only the structured requirement summary (R1.1–R1.5, R2.1–R2.5, R3: No comments) was provided in the prompt; verbatim reviewer text and page/line references are not on disk.
4. **Expert Clinical Annotations**: No segment-level ground-truth annotations from speech-language pathologists (SLPs) exist in the repository.
5. **Runtime Dependencies**: System Python (`python3`) currently has `numpy`, `matplotlib`, and `pillow`, but lacks `librosa`, `pydub`, `scikit-learn`, `hmmlearn`, `joblib`, `seaborn`, `tqdm`, and LaTeX/PDF tools (`pdflatex`, `xelatex`, `libreoffice`, `pandoc`). `uv` and `pipx` are installed, and an NVIDIA GeForce RTX 4050 (6 GB VRAM), 16 CPU cores, 23 GiB RAM, and 316 GiB free disk space are available.

---

## 2. Existing Architecture & File Inventory

| File | Lines / Size | Role in Current Pipeline |
| :--- | :--- | :--- |
| `main.py` | 163 lines | Orchestrates Steps 1–11 end-to-end using hardcoded `DATA_DIR = "<repo>/data"`. |
| `data_preprocessing.py` | 115 lines | Loads `.wav`, `.mp3`, `.m4a` via `pydub`; resamples to mono 16 kHz `float32`, peak-normalizes to `[-1, 1]`; maps folder names containing `'fluent'` or `'stutter'` to binary folder category. |
| `segmentation.py` | 129 lines | Removes silence via `librosa.effects.split(audio, top_db=25)` and concatenates speech regions; slices into `3.0s` windows with `50%` overlap (`1.5s` hop); zero-pads trailing chunks `> 0.9s`. |
| `feature_extraction.py` | 133 lines | Extracts **53** acoustic features per segment (docstring erroneously states 47-D in `extract_features`). |
| `feature_cache_manager.py` | 165 lines | Saves per-segment `.pkl` dicts (`feature_vector`, `metadata`) to `feature_cache/` and computes contiguous `source_file` sequence `lengths`. |
| `hmm_training.py` | 79 lines | Fits `hmmlearn.hmm.GaussianHMM(n_components=6, covariance_type='diag', n_iter=150, tol=1e-4, random_state=42)` on the **entire** unscaled 53-D feature matrix. |
| `pseudo_labeling.py` | 197 lines | Maps `'fluent'` folder segments to `'Fluent Speech'` and assigns `'stutter'` folder segments to 5 subtypes via Z-score linear heuristics; extracts `state_posteriors = hmm_model.predict_proba(...)`. |
| `svm_classifier.py` | 286 lines | Encodes 6 classes; performs **80/20 segment-level stratified split**; fits `StandardScaler` on train; runs 5-fold CV `SVC` grid search (`f1_weighted`); evaluates on 20% test set; retrains final `SVC` on 100% of data. |
| `run_phase3.py` | 129 lines | Standalone Phase 3 runner loading cached features, training HMM, building 59-D features (`53 + 6`), calling `train_svm()`, and comparing against hardcoded Phase 1 baseline constants (`Acc=0.9140`, `Macro F1=0.8200`). |
| `predict.py` | 270 lines | CLI single-file inference (`python predict.py <audio_file>`) enforcing 53+6=59 feature check and applying majority-count rule (>=2 stutter segments, or >=1 if `<=3` segments). |
| `visualization.py` | 323 lines | Generates confusion matrix, class distribution, MFCC heatmap, performance metrics, and per-file segment prediction plots. |

---

## 3. Observed Dataset & Artifact Reconstruction

Although `data/` and `feature_cache/` are absent, exact metadata about the previously run dataset is preserved in `models/*.pkl` and `output/*.png`:

### 3.1 Class Taxonomy Discrepancy
- **Prompt overview description:** Fluent Speech, Repetitions, Prolongations, Blocks, Interjections, Revisions.
- **Actual codebase & `models/label_encoder.pkl` (`sklearn 1.3.0`):**
  1. `Block`
  2. `Fluent Speech`
  3. `Interjection`
  4. `Prolongation`
  5. `Sound Repetition`
  6. `Word Repetition`
  *(Note: `Revisions` is NOT present in the codebase; `Repetitions` is split into `Sound Repetition` and `Word Repetition`.)*

### 3.2 Segment Counts & Class Distribution (`output/class_distribution.png` & `models/svm_model.pkl`)
Total segments = **5,060** (verified via `svm_model.pkl` `shape_fit_ = (5060, 59)` and bar chart totals):
- `Fluent Speech`: **3,030** (59.9%)
- `Block`: **606** (12.0%)
- `Interjection`: **464** (9.2%)
- `Word Repetition`: **344** (6.8%)
- `Prolongation`: **322** (6.4%)
- `Sound Repetition`: **294** (5.8%)
- Total stutter-folder segments = **2,030** (40.1%)

### 3.3 Source File & Speaker Composition (`output/segment_predictions.png`)
Inspecting the y-axis of `output/segment_predictions.png` reveals ~41 source files across heterogeneous domains and codecs:
- **Stutter Folder Sources:**
  - **UCLASS-style clinical recordings (10 files, 8 apparent speaker IDs):** `M_0061_16y9m_1.wav`, `M_0078_16y5m_1.wav`, `M_0107_07y7m_1.wav`, `M_0121_11y1m_1.wav`, `M_0121_15y1m_1.wav` *(same speaker `M_0121` at two ages)*, `M_0553_10y0m_1.wav`, `M_0553_11y0m_1.wav` *(same speaker `M_0553` at two ages)*, `M_1022_11y3m_1.wav`, `M_1023_11y3m_1.wav`, `M_1064_47y0m_1.wav`.
  - **Podcast episodes (2 files):** `Split_male-episode-10-with-landon_1.mp3` (~1,040+ segments in one file — over half of all stutter segments!) and `Split_male-episode-21-with-dylan_1.mp3` (~280 segments). These appear to be multi-speaker conversational recordings (host + guest).
  - **WhatsApp voice clips (17 split chunks + 1 file):** `Split_AUD-20260201-WA0002_1.mp3` and `Split_Split_AUD-20260201-WA0002_2_1.mp3` through `2_18.mp3`.
- **Fluent Folder Sources:**
  - **YouTube English-fluency instructional videos:** `HOW TO BECOME FLUENT IN ENGLISH_ Complet...`, `Split_English Speaking Fluency in 45 Min...` (~820 segments), `YTDown.com_YouTube_Rating-the-BEST-_-WOR...` (~580 segments), `Split_Speak English Fluently - 5 Steps t...` (~320 segments), `Split_Do These 6 Things Every Day to Bec...` (~270 segments), `Split_How Good Is Your English Take This...` (~210 segments), plus 5 chunks of `Split_Improve your Speaking and Conversa...`.
  - **Personal recordings:** `New recording 1.m4a`, `New recording 8.m4a`, `New recording 11.m4a` (~300 segments).

### 3.4 Trained Checkpoint Hyperparameters (`models/*.pkl`)
- `hmm_model.pkl`: `GaussianHMM(n_components=6, covariance_type='diag', n_iter=150, tol=1e-4, random_state=42)`, `n_features=53`, stopped at `iter=35`.
- `scaler.pkl`: `StandardScaler`, `n_features_in_=59`.
- `svm_model.pkl`: `SVC(kernel='linear', C=10, gamma='scale', class_weight='balanced', probability=True, random_state=42)`, `shape_fit_=(5060, 59)`.

---

## 4. Existing Model Workflow & Feature Details

### 4.1 53-D Acoustic Feature Vector (`feature_extraction.py`)
1. `0–12`: MFCC mean (13 coefficients, across frames of 3s window)
2. `13–25`: Delta MFCC mean (13)
3. `26–38`: Delta-Delta MFCC mean (13)
4. `39–40`: F0 Pitch (`librosa.pyin`, C2–C7) mean, std (2)
5. `41–42`: RMS Energy mean, std (2)
6. `43–44`: Zero Crossing Rate mean, std (2)
7. `45–46`: Spectral Centroid mean, std (2)
8. `47–48`: Spectral Bandwidth mean, std (2)
9. `49–50`: Spectral Flatness mean, std (2)
10. `51–52`: Spectral Rolloff mean, std (2)

### 4.2 Pseudo-Labeling Heuristic (`pseudo_labeling.py`)
- Segments from `'fluent'` folders are unconditionally labeled `'Fluent Speech'`.
- Segments from `'stutter'` folders (`2,030` segments) are Z-score normalized **across all stutter segments jointly** on 8 features, and assigned via `argmax` over 5 unweighted linear combinations:
  - **Block:** `-energy_mean_z - energy_std_z`
  - **Prolongation:** `-pitch_std_z + energy_mean_z`
  - **Sound Repetition:** `+zcr_std_z + energy_std_z`
  - **Word Repetition:** `+mean(|delta_mfcc|)_z + rolloff_std_z`
  - **Interjection:** `-bw_std_z - flat_std_z`
- **Critical observation:** Although `hmm_model.predict()` is called, the HMM state sequence is **discarded** and does not determine pseudo-labels. The HMM only contributes 6 posterior probability columns (`state_posteriors`) concatenated to the 53 acoustic features to form the 59-D input to the SVM.

---

## 5. Provenance of the Reported 89.1% Accuracy (R1.5)

From `output/confusion_matrix.png` and `output/performance_metrics.png`:
- Held-out test split size: `1,012` segments (`20%` of `5,060`).
- Diagonal sum in `output/confusion_matrix.png`: `98 + 593 + 88 + 47 + 43 + 33 = 902`.
- `902 / 1012 = 0.891304` -> **89.1% accuracy** (`output/performance_metrics.png`: Accuracy `0.891`, Weighted Precision `0.897`, Weighted Recall `0.891`, Weighted F1 `0.893`, 5-fold CV `0.895`).
- Per-class performance derived from `output/confusion_matrix.png`:
  - `Fluent Speech` (n=606): P=0.992, R=0.979, F1=0.985
  - `Block` (n=121): P=0.875, R=0.810, F1=0.841
  - `Interjection` (n=93): P=0.793, R=0.946, F1=0.863
  - `Prolongation` (n=64): P=0.810, R=0.734, F1=0.771
  - `Sound Repetition` (n=59): P=0.782, R=0.729, F1=0.754
  - `Word Repetition` (n=69): P=0.423, R=0.478, F1=0.449
  - Macro-averaged F1 across the 6 classes is **0.777**, substantially lower than the weighted F1 (0.893) dominated by `Fluent Speech` (59.9% of test set).

**Why 89.1% is NOT valid clinical stuttering subtype accuracy:**
1. **Circular Pseudo-Label Agreement:** The SVM is trained and evaluated against heuristic pseudo-labels derived directly from 8 features inside/derived from its own 53-D input vector, with no SLP ground-truth labels.
2. **Overlapping Segment-Level Split Leakage:** `train_test_split` splits 50%-overlapping 3.0s windows randomly across train and test, so adjacent segments sharing 1.5s of identical audio from the same speaker and recording appear in both train and test.
3. **Full-Dataset HMM & Z-Score Leakage:** Both `GaussianHMM` and stutter-class Z-score statistics were computed on the entire dataset prior to the 80/20 split.
4. **Folder-Level Fluent/Stutter Assumption & Domain Confounding:** Every segment inside a stutter recording (including fluent stretches in long podcast episodes) is labeled stuttered, and fluent vs. stutter recordings come from distinct media sources (YouTube/`.m4a` vs. UCLASS/podcasts/WhatsApp `.mp3`), confounding stuttering detection with channel/microphone acoustics.

---

## 6. Additional Codebase Limitations & Bugs Identified

1. **Unscaled HMM Input:** `GaussianHMM` fits diagonal Gaussians on raw 53-D features where MFCCs (`~ -250 to +160`), spectral centroid/rolloff (`hundreds–thousands Hz`), and ZCR/flatness (`0–1`) differ by 4+ orders of magnitude, causing high-magnitude features to dominate Gaussian likelihoods.
2. **HMM Sequence Granularity:** `compute_sequence_lengths` treats an entire concatenated VAD-stripped podcast (1,040+ segments) as a single continuous HMM sequence, while `predict.py` evaluates single recordings as one sequence.
3. **Broken `__main__` in `visualization.py`:** Lines 234 and 238 unpack 2 values from `load_all_cached_features()` and `generate_pseudo_labels()`, whereas both return 3-tuples.
4. **Docstring Mismatch in `feature_extraction.py`:** `extract_features()` docstring reports `47` dimensions while returning `53` dimensions.
5. **Hardcoded Paths & Global State:** `DATA_DIR`, `CACHE_DIR`, `MODELS_DIR`, `OUTPUT_DIR` are hardcoded relative/script-dir strings; `random_state` is not uniformly seeded across modules; no YAML/JSON experiment config or manifest tracking exists.
6. **Inference Aggregation Threshold (`predict.py`):** Requires `>= 2` stutter segments (`>= 1` if `<= 3` segments) and selects only the plurality stutter subtype, silently discarding secondary subtypes and relying on uncalibrated `SVC(probability=True)` Platt scaling.

---

## 7. Files Requiring Creation or Modification

- **New modular architecture under `src/`:**
  - `src/config.py` (reproducible seeds, configurable paths/hyperparameters, dataset/model versioning)
  - `src/data/manifest.py` & `src/data/splits.py` (speaker/recording metadata extraction, speaker-independent & stratified GroupKFold / GroupShuffleSplit, saved reproducible manifests in `data/splits/`)
  - `src/preprocessing/` (audio loading, VAD, segmentation with segment-to-recording/speaker provenance)
  - `src/features/` (53-D acoustic extraction + optional pretrained speech embeddings such as Wav2Vec2/HuBERT if hardware/data permit)
  - `src/hmm/` (train-only feature scaling + GaussianHMM fitting, state count ablation `K in {2,4,6,8}`, convergence & log-likelihood tracking)
  - `src/pseudo_labeling/` (train-only Z-score statistics, explicit rule documentation, threshold sensitivity perturbation, SLP annotation export/evaluation schema)
  - `src/models/` (SVM training with train-only scaler/HMM/pseudo-labeler, baselines: Acoustic-only SVM, HMM-posterior-only SVM, Hybrid 59-D SVM, pretrained embedding baseline)
  - `src/evaluation/` (per-class P/R/F1, Macro/Weighted F1, confusion matrices, speaker-level bootstrap 95% CIs, ECE probability calibration, latency/memory profiling)
  - `src/robustness/` (SNR/noise injection, boundary shift perturbation, per-speaker and per-condition breakdown)
- **Experiment runners (`experiments/`) & unit tests (`tests/`)**
- **Documentation & Submission Deliverables:**
  - `docs/REVIEWER_COMMENT_MAPPING.md`
  - `docs/ANNOTATION_PROTOCOL.md` (SLP segment-level annotation guideline & Kappa/F1 validation pipeline)
  - `docs/RESPONSE_TO_REVIEWERS.md` -> `SCOPES_2027_Paper_ID_606_Response_to_Reviewers.pdf`
  - Revised manuscript -> `SCOPES_2027_Paper_ID_606_Revised.pdf` (once original manuscript & template are provided)
  - Updated `README.md`
- **Legacy compatibility:** Preserve existing top-level scripts (`main.py`, `predict.py`, etc.) or wrap them cleanly around `src/` without deleting existing checkpoints/outputs prematurely.
