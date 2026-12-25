# Stuttering Sub-Type Detection (Hybrid Gaussian HMM–SVM)

Research codebase for **SCOPES-2027 (Paper ID 606)**: *A Semi-Supervised Hybrid Gaussian HMM–SVM Framework for Automatic Stuttering Sub-Type Detection from Speech*.

> **Research Integrity & Prototype Notice:** This software is a research prototype and is **not** validated for clinical diagnosis, tele-therapy, or autonomous clinical monitoring. Evaluation metrics computed without expert SLP labels represent agreement with heuristic pseudo-labels rather than clinical ground truth.

## Repository Structure

```text
SPEECH_TRAINING/
├── configs/
│   └── default.yaml                   # Hyperparameters, seeds, paths, evaluation settings
├── docs/
│   ├── PROJECT_AUDIT.md               # Phase 1 technical audit & 89.1% provenance analysis
│   ├── REVIEWER_COMMENT_MAPPING.md    # R1.1–R2.5 traceability matrix
│   ├── ANNOTATION_PROTOCOL.md         # Blind SLP validation protocol & Cohen's kappa workflow
│   └── RESPONSE_TO_REVIEWERS.md       # Point-by-point reviewer response
├── experiments/
│   ├── common.py                      # Leakage-free split execution & dataset loader
│   ├── run_full_pipeline.py           # Primary speaker-independent pipeline
│   ├── ablation/run_ablation.py       # Feature & HMM state count (K=2,4,6,8) ablations
│   ├── baselines/run_baselines.py     # Acoustic, HMM-only, Hybrid, & optional Wav2Vec2 baselines
│   ├── cross_validation/run_speaker_cv.py # Multi-seed speaker-grouped CV & subgroup tables
│   ├── sensitivity/run_pseudolabel_sensitivity.py # Heuristic weight & margin abstention sweeps
│   └── robustness/run_robustness.py   # SNR noise, boundary shifts, ECE, latency & memory
├── paper/
│   ├── SCOPES_2027_Paper_ID_606_Revised.tex
│   └── build_pdfs.py                  # Builds revised manuscript & response PDFs
├── src/
│   ├── config.py
│   ├── data/                          # Speaker-ID manifest & leakage-verified splits
│   ├── preprocessing/                 # Audio loading, VAD, overlapping segmentation
│   ├── features/                      # 53-D acoustic features & optional pretrained embeddings
│   ├── hmm/                           # Train-only scaled GaussianHMM wrapper
│   ├── pseudo_labeling/               # Train-only Z-score heuristic & sensitivity tools
│   ├── models/                        # Speaker-CV SVM training & feature fusion
│   ├── evaluation/                    # Per-class P/R/F1, speaker bootstrap CIs, ECE, profiling, SLP kappa
│   └── robustness/                    # SNR noise & boundary shift perturbations
├── tests/                             # Unit & integration test suite (pytest)
├── models/                            # Legacy committed checkpoints (5060-segment baseline)
├── output/                            # Legacy committed plots
├── SCOPES_2027_Paper_ID_606_Revised.pdf
└── SCOPES_2027_Paper_ID_606_Response_to_Reviewers.pdf
```

## Setup & Verification

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/pytest -v
```

## Running Revised Experiments (Requires Dataset)

Place raw recordings in `data/fluent/` and `data/stutter/` (optionally with `data/metadata.csv` for explicit speaker/condition/language/accent columns and `data/expert_annotations.csv` for SLP ground truth), then run:

```bash
.venv/bin/python -m experiments.run_full_pipeline
.venv/bin/python -m experiments.ablation.run_ablation
.venv/bin/python -m experiments.baselines.run_baselines
.venv/bin/python -m experiments.cross_validation.run_speaker_cv
.venv/bin/python -m experiments.sensitivity.run_pseudolabel_sensitivity
.venv/bin/python -m experiments.robustness.run_robustness
```

All outputs are saved reproducibly under `data/splits/` and `results/{metrics,tables,figures}/`.
