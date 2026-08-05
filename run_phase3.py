"""
run_phase3.py
Phase 3 training runner: Hybrid HMM-SVM feature fusion (59-D).
Trains SVM on augmented_feature_matrix = np.hstack([feature_matrix, state_posteriors])
"""

import time
import numpy as np
import joblib
import os

from feature_cache_manager import load_all_cached_features
from hmm_training import train_hmm
from pseudo_labeling import generate_pseudo_labels
from svm_classifier import train_svm
from visualization import generate_all_visualizations

t0 = time.time()

# ---- Load cached features ----
fm, ml, lengths = load_all_cached_features()

# ---- Train HMM ----
hmm_model = train_hmm(fm, lengths=lengths)

# ---- Generate pseudo labels + extract posteriors ----
pseudo_labels, state_seq, state_posteriors = generate_pseudo_labels(
    hmm_model, fm, ml, lengths=lengths
)

# ---- Build 59-D augmented feature matrix ----
aug_fm = np.hstack([fm, state_posteriors])
print(f"\nfeature_matrix.shape:           {fm.shape}")
print(f"state_posteriors.shape:         {state_posteriors.shape}")
print(f"augmented_feature_matrix.shape: {aug_fm.shape}")
print(f"59 == 53 + 6:                   {aug_fm.shape[1] == 59}")

# ---- Train SVM on 59-D features ----
svm_model, scaler, le, results = train_svm(aug_fm, pseudo_labels)

# ---- Visualizations ----
generate_all_visualizations(aug_fm, pseudo_labels, ml, results)

elapsed = time.time() - t0

# ---- Post-training verification ----
scaler_reload = joblib.load('models/scaler.pkl')
svm_reload    = joblib.load('models/svm_model.pkl')
scaler_nf     = scaler_reload.n_features_in_
svm_nf        = svm_reload.n_features_in_

from sklearn.metrics import precision_score, recall_score, f1_score
y_true = results["y_true"]
y_pred = results["y_pred"]
prec_macro  = precision_score(y_true, y_pred, average="macro",  zero_division=0)
rec_macro   = recall_score(   y_true, y_pred, average="macro",  zero_division=0)
f1_macro    = f1_score(       y_true, y_pred, average="macro",  zero_division=0)

# Baseline Phase 1 values
BASELINE_ACC   = 0.9140
BASELINE_MICRO_F1 = 0.9142
BASELINE_MACRO_F1 = 0.8200
BASELINE_PREC  = 0.9151
BASELINE_REC   = 0.9140

print()
print("=========================================")
print("PHASE 3 RESULTS")
print("=========================================")
print()
print("Dataset Summary")
print(f"  feature_matrix.shape:            {fm.shape}")
print(f"  state_posteriors.shape:          {state_posteriors.shape}")
print(f"  augmented_feature_matrix.shape:  {aug_fm.shape}")
print()
print("HMM")
hmm_ll = hmm_model.score(fm, lengths=lengths)
print(f"  Final log-likelihood: {hmm_ll:.2f}")
print(f"  Converged:            {hmm_model.monitor_.converged}")
print()
print("SVM")
bp = results.get("best_params", {})
print(f"  Best kernel: {bp.get('kernel', 'N/A')}")
print(f"  Best C:      {bp.get('C', 'N/A')}")
print(f"  Best gamma:  {bp.get('gamma', 'N/A')}")
print()
print("Evaluation")
print(f"  Accuracy:           {results['accuracy']:.4f}")
print(f"  Precision (Micro):  {results['precision']:.4f}")
print(f"  Recall (Micro):     {results['recall']:.4f}")
print(f"  F1 Score (Micro):   {results['f1']:.4f}")
print(f"  Precision (Macro):  {prec_macro:.4f}")
print(f"  Recall (Macro):     {rec_macro:.4f}")
print(f"  F1 Score (Macro):   {f1_macro:.4f}")
print(f"  Hamming Loss:       Not computed by current codebase")
print(f"  CV Accuracy:        {results['cv_accuracy']:.4f} (+/- {results['cv_std']*2:.4f})")
print()
print("Classification Report:")
print(results["classification_report"])
print()
print("Comparison with Phase 1 Baseline")
print(f"  {'Metric':<22} {'Phase1 Baseline':>16} {'Phase3 Current':>15} {'Delta':>10}")
print(f"  {'-'*65}")
print(f"  {'Accuracy':<22} {BASELINE_ACC:>16.4f} {results['accuracy']:>15.4f} {results['accuracy']-BASELINE_ACC:>+10.4f}")
print(f"  {'Precision (Micro)':<22} {BASELINE_PREC:>16.4f} {results['precision']:>15.4f} {results['precision']-BASELINE_PREC:>+10.4f}")
print(f"  {'Recall (Micro)':<22} {BASELINE_REC:>16.4f} {results['recall']:>15.4f} {results['recall']-BASELINE_REC:>+10.4f}")
print(f"  {'F1 (Micro)':<22} {BASELINE_MICRO_F1:>16.4f} {results['f1']:>15.4f} {results['f1']-BASELINE_MICRO_F1:>+10.4f}")
print(f"  {'F1 (Macro)':<22} {BASELINE_MACRO_F1:>16.4f} {f1_macro:>15.4f} {f1_macro-BASELINE_MACRO_F1:>+10.4f}")
print()
print("Model Files")
for fname in ['models/scaler.pkl', 'models/svm_model.pkl', 'models/label_encoder.pkl']:
    if os.path.exists(fname):
        import datetime
        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(fname)).strftime("%Y-%m-%d %H:%M:%S")
        print(f"  {fname}: EXISTS  (modified {mtime})")
    else:
        print(f"  {fname}: MISSING")
print()
print("Verification")
print(f"  scaler trained on 59 features: {'PASS' if scaler_nf == 59 else 'FAIL - got ' + str(scaler_nf)}")
print(f"  svm trained on 59 features:    {'PASS' if svm_nf   == 59 else 'FAIL - got ' + str(svm_nf)}")
print(f"  augmented_feature_matrix 59-D: {'PASS' if aug_fm.shape[1] == 59 else 'FAIL'}")
print()
print(f"  Total elapsed time: {elapsed:.1f}s")
print()
print("Git Commit Message:")
print("  feat: hybrid HMM-SVM feature fusion — SVM now trains on 59-D (53 acoustic + 6 HMM posteriors) (Phase 3)")
print()
print("PHASE_3_COMPLETE")
