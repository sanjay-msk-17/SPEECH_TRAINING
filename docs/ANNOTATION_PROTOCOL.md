# Expert SLP Annotation Protocol for Pseudo-Label Validation (R1.1 / R2.4)

This protocol defines the clinical annotation workflow required to validate segment-level heuristic pseudo-labels and quantify pseudo-label noise using qualified Speech-Language Pathologists (SLPs).

---

## 1. Annotator Qualifications & Blinding
- **Annotators:** Minimum two (2) licensed or certified SLPs experienced in developmental stuttering assessment.
- **Blinding:** Annotators receive 3.0-second audio segments (`16 kHz` mono WAV) paired with the blind manifest exported by `src/evaluation/label_validation.py::export_annotation_template()` (`results/tables/slp_annotation_template.csv`). Heuristic pseudo-labels and source folder names (`fluent` vs. `stutter`) are **omitted** from the annotation sheet to prevent anchoring bias.
- **Stratified Sampling:** Sample segments proportionally across speakers, recording conditions (`uclass_clinical`, `podcast_mp3`, `whatsapp_mobile`, `youtube_or_web`, `personal_m4a`), and heuristic-predicted subtypes (minimum 50 segments per subtype + 100 fluent-folder segments, or >= 400 segments total across all available speakers).

---

## 2. Six-Class Operational Definitions
*(Aligned with `models/label_encoder.pkl` and `src/pseudo_labeling/heuristics.py`)*

1. **`Fluent Speech`**: Typical speech without audible core stuttering behaviors or atypical disfluencies; normal prosodic pauses are acceptable.
2. **`Block`**: Audible or silent inappropriate stoppage/fixation of airflow or voicing prior to or within a word/syllable, often accompanied by abrupt onset release or tense silence.
3. **`Prolongation`**: Inappropriate lengthening of a continuant phoneme (fricative, nasal, vowel, liquid) beyond normal prosodic duration (typically >= 250 ms) with relatively steady pitch/voicing or spectral continuity.
4. **`Sound Repetition`**: Audible repetition of an isolated phoneme, sub-syllabic sound, or part-word syllable (e.g., `/b-b-ball/`).
5. **`Word Repetition`**: Whole monosyllabic or polysyllabic word repeated without intervening lexical revision (e.g., `I-I-I want`).
6. **`Interjection`**: Filler sounds/words (`um`, `uh`, `like`, `you know`) inserted into speech flow without lexical repair.

*(Note: If a segment contains multiple disfluency types, record the primary/most prominent behavior in `expert_label` and note secondary behaviors in `secondary_label_if_mixed`.)*

---

## 3. Inter-Annotator Agreement & Adjudication
1. Both SLPs independently annotate an overlapping calibration subset (minimum 20% of sampled segments, >= 100 segments).
2. Compute inter-rater agreement using unweighted **Cohen's kappa** ($\kappa$) and per-class F1.
   - Acceptance criterion: $\kappa \ge 0.75$ (substantial agreement). If $\kappa < 0.75$, hold a consensus calibration session to refine boundary cases before annotating the remainder.
3. Disagreements on the calibration/validation set are resolved by consensus or a third senior SLP adjudicator to produce the gold-standard `data/expert_annotations.csv` (`segment_id,expert_label`).

---

## 4. Quantitative Pseudo-Label Validation Command
Once `data/expert_annotations.csv` is populated, `experiments/run_full_pipeline.py` and `experiments/sensitivity/run_pseudolabel_sensitivity.py` automatically invoke `compare_pseudo_vs_expert_labels()` to compute:
- Overall heuristic-vs-SLP agreement and label noise rate (`1 - agreement`),
- Unweighted Cohen's $\kappa$ between Z-score pseudo-labels and SLP ground truth,
- Per-class precision, recall, F1, and confusion matrix across all 6 classes,
- Downstream SVM performance evaluated strictly against SLP ground-truth labels on held-out test speakers.
