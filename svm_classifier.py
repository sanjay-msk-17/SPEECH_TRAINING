"""
svm_classifier.py
Trains a supervised SVM classifier on pseudo-labelled feature vectors.

Evaluation strategy (no impact on final saved model accuracy):
  1. 80/20 stratified split -> train_set / test_set  (for metrics only)
  2. Resumable Grid Search on train_set (5-fold) using ParameterGrid & cross_val_score -> best hyperparams
  3. cross_val_score on train_set -> real CV accuracy (replaces hardcoded 1.0)
  4. Evaluate on test_set -> honest accuracy / precision / recall / F1
  5. Re-train FINAL SVM on FULL dataset -> saved to disk
  Visualisation receives test-set metrics, so the chart is truthful.
"""

import os
import time
import json
import datetime
import numpy as np
import joblib

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import (
    ParameterGrid, StratifiedKFold, train_test_split, cross_val_score
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)

MODELS_DIR      = "models"
TEST_SIZE       = 0.20    # 20 % held-out for honest evaluation
RANDOM_SEED     = 42
CHECKPOINT_FILE = os.path.join(MODELS_DIR, "gridsearch_checkpoint.pkl")
BEST_FILE       = os.path.join(MODELS_DIR, "gridsearch_best.pkl")

PARAM_GRID = {
    "C":      [0.01, 0.1, 1, 10, 100],
    "gamma":  ["scale", "auto", 0.01, 0.1],
    "kernel": ["rbf", "linear"],
}


def _atomic_dump(obj, filepath):
    """Safely write data to disk using an atomic replace operation."""
    tmp_path = filepath + ".tmp"
    joblib.dump(obj, tmp_path)
    os.replace(tmp_path, filepath)


def train_svm(feature_matrix, pseudo_labels):
    """
    Train an SVM classifier and return honest performance metrics.

    Parameters
    ----------
    feature_matrix : np.ndarray, shape (N, 59)
        Augmented feature vectors (53 acoustic + 6 HMM state posteriors) for all segments.
    pseudo_labels : list of str
        Pseudo-label strings for every segment (e.g. 'Prolongation').

    Returns
    -------
    final_svm     : SVC trained on the FULL dataset (saved to disk)
    scaler_full   : StandardScaler fitted on full dataset
    label_encoder : fitted LabelEncoder
    results       : dict with honest test-set metrics + real CV accuracy
    """
    gridsearch_t0 = time.time()
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("\n" + "=" * 60)
    print("STEP 8: SVM Classifier Training")
    print("=" * 60)

    # --- Encode labels ---------------------------------------------------
    le = LabelEncoder()
    y_all = le.fit_transform(pseudo_labels)
    X_all = np.array(feature_matrix)
    print(f"  Classes : {list(le.classes_)}")
    print(f"  Samples : {len(X_all)}")

    # --- 80 / 20 stratified split (evaluation only) ----------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y_all,
    )
    print(f"  Train : {len(X_train)} samples  |  Test (held-out) : {len(X_test)} samples")

    # --- Scale on train only (prevent data leakage) ----------------------
    scaler_eval = StandardScaler()
    X_train_sc  = scaler_eval.fit_transform(X_train)
    X_test_sc   = scaler_eval.transform(X_test)

    # --- Resumable Hyperparameter Search on train set (5-fold) -----------
    print("\n  Running resumable Grid Search (5-fold) on training set ...")
    cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    param_grid_list = list(ParameterGrid(PARAM_GRID))
    total_combinations = len(param_grid_list)

    def _param_key(p_dict):
        return json.dumps(p_dict, sort_keys=True)

    checkpoint_data = {}
    if os.path.exists(CHECKPOINT_FILE):
        print("  Resuming from checkpoint...")
        print("  Skipping completed parameter set...")
        try:
            checkpoint_data = joblib.load(CHECKPOINT_FILE)
        except Exception as e:
            print(f"  Warning: Failed to load checkpoint ({e}). Starting fresh.")
            checkpoint_data = {}

    resumed_count = sum(
        1 for p in param_grid_list
        if _param_key(p) in checkpoint_data and checkpoint_data[_param_key(p)].get("completed", False)
    )
    newly_evaluated_count = 0

    if resumed_count == total_combinations:
        print(f"  All {total_combinations}/{total_combinations} parameter combinations already evaluated in checkpoint.")
    else:
        for p in param_grid_list:
            pkey = _param_key(p)
            if pkey in checkpoint_data and checkpoint_data[pkey].get("completed", False):
                continue

            t_combo_start = time.time()
            scores = cross_val_score(
                SVC(**p, class_weight="balanced", probability=True, random_state=RANDOM_SEED),
                X_train_sc, y_train,
                cv=cv_strat,
                scoring="f1_weighted",
                n_jobs=1,
            )
            t_combo_elapsed = time.time() - t_combo_start

            mean_cv = float(scores.mean())
            std_cv  = float(scores.std())
            completed_at = datetime.datetime.now().isoformat()

            checkpoint_data[pkey] = {
                "params": p,
                "cv_scores": scores.tolist(),
                "mean_cv_score": mean_cv,
                "std_cv_score": std_cv,
                "rank": 0,
                "elapsed_seconds": t_combo_elapsed,
                "completed_at": completed_at,
                "completed": True,
                }
            newly_evaluated_count += 1

            # Recalculate ranks for all finished combinations
            sorted_keys = sorted(
                checkpoint_data.keys(),
                key=lambda k: (-checkpoint_data[k]["mean_cv_score"], checkpoint_data[k]["std_cv_score"])
            )
            for rank_idx, k in enumerate(sorted_keys, start=1):
                checkpoint_data[k]["rank"] = rank_idx

            # Atomic dump checkpoint
            _atomic_dump(checkpoint_data, CHECKPOINT_FILE)

            # Update models/gridsearch_best.pkl
            current_best_entry = checkpoint_data[sorted_keys[0]]
            best_info = {
                "best_params": current_best_entry["params"],
                "best_score": current_best_entry["mean_cv_score"],
                "cv_scores": current_best_entry["cv_scores"],
                "updated_at": completed_at,
            }
            _atomic_dump(best_info, BEST_FILE)

            completed_count = resumed_count + newly_evaluated_count
            print(f"Completed {completed_count}/{total_combinations} parameter combinations")

    # Retrieve best parameter set from checkpoint / best file
    if os.path.exists(BEST_FILE):
        best_info = joblib.load(BEST_FILE)
        best_params = best_info["best_params"]
        best_cv_score = best_info["best_score"]
    else:
        sorted_keys = sorted(
            checkpoint_data.keys(),
            key=lambda k: (-checkpoint_data[k]["mean_cv_score"], checkpoint_data[k]["std_cv_score"])
        )
        best_entry = checkpoint_data[sorted_keys[0]]
        best_params = best_entry["params"]
        best_cv_score = best_entry["mean_cv_score"]

    gridsearch_runtime = time.time() - gridsearch_t0

    print(f"\n  Best params : {best_params}")

    # --- Print Summary (Requirement 11) ----------------------------------
    print("\n" + "=" * 60)
    print("GRID SEARCH SUMMARY")
    print("=" * 60)
    print(f"  Resumed parameter combinations : {resumed_count}")
    print(f"  Newly evaluated combinations   : {newly_evaluated_count}")
    print(f"  Total combinations             : {total_combinations}")
    print(f"  Best parameters                : {best_params}")
    print(f"  Best CV score                  : {best_cv_score:.4f}")
    print(f"  Checkpoint location            : {CHECKPOINT_FILE}")
    print(f"  Total runtime                  : {gridsearch_runtime:.2f} seconds")
    print("=" * 60 + "\n")

    # --- Real CV accuracy on train set (not hardcoded) -------------------
    if os.path.exists(BEST_FILE):
        best_info = joblib.load(BEST_FILE)
        cv_scores = np.array(best_info["cv_scores"])
        cv_accuracy = float(cv_scores.mean())
        cv_std = float(cv_scores.std())
    else:
        cv_scores = cross_val_score(
            SVC(**best_params,
            class_weight="balanced",
            probability=True,
            random_state=RANDOM_SEED),
            X_train_sc,
            y_train,
            cv=cv_strat,
            scoring="accuracy",
            n_jobs=1,
        )
        cv_accuracy = float(cv_scores.mean())
        cv_std = float(cv_scores.std())

    print(f"  CV Accuracy : {cv_accuracy:.4f} (+/- {cv_std * 2:.4f})")

    # --- Evaluate on unseen test set -------------------------------------
    eval_svm = SVC(**best_params, class_weight="balanced",
                   probability=True, random_state=RANDOM_SEED)
    eval_svm.fit(X_train_sc, y_train)
    y_pred = eval_svm.predict(X_test_sc)

    test_acc  = accuracy_score(y_test, y_pred)
    test_prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    test_rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    test_f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    conf_mat  = confusion_matrix(y_test, y_pred)
    cls_rep   = classification_report(
        y_test, y_pred, target_names=le.classes_, zero_division=0
    )

    print(f"\n  -- Test-Set Metrics (unseen 20 %) --")
    print(f"  Accuracy  : {test_acc:.4f}")
    print(f"  Precision : {test_prec:.4f}")
    print(f"  Recall    : {test_rec:.4f}")
    print(f"  F1 Score  : {test_f1:.4f}")

    # --- Re-train FINAL model on FULL dataset ----------------------------
    print("\n  Re-training final SVM on full dataset ...")
    scaler_full  = StandardScaler()
    X_all_sc     = scaler_full.fit_transform(X_all)
    final_svm    = SVC(**best_params, class_weight="balanced",
                       probability=True, random_state=RANDOM_SEED)
    final_svm.fit(X_all_sc, y_all)

    # --- Persist models --------------------------------------------------
    joblib.dump(final_svm,   os.path.join(MODELS_DIR, "svm_model.pkl"))
    joblib.dump(scaler_full, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(le,          os.path.join(MODELS_DIR, "label_encoder.pkl"))
    print(f"  Saved to  : {MODELS_DIR}/")

    results = {
        # Honest test-set metrics (used in performance_metrics.png)
        "accuracy":              test_acc,
        "precision":             test_prec,
        "recall":                test_rec,
        "f1":                    test_f1,
        # Real CV accuracy (replaces hardcoded 1.0)
        "cv_accuracy":           cv_accuracy,
        "cv_std":                cv_std,
        # Confusion matrix on test set
        "confusion_matrix":      conf_mat,
        "label_encoder":         le,
        "classification_report": cls_rep,
        "y_true":                y_test,
        "y_pred":                y_pred,
        "best_params":           best_params,
    }
    return final_svm, scaler_full, le, results
