"""Leakage-free SVM training and speaker-grouped hyperparameter tuning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC


@dataclass
class TrainedSVMResult:
    """Container for fitted SVM artifacts and evaluation predictions."""

    model: SVC
    scaler: StandardScaler
    label_encoder: LabelEncoder
    best_params: Dict[str, Any]
    best_cv_score: float
    y_test_true: np.ndarray
    y_test_pred: np.ndarray
    y_test_proba: np.ndarray
    feature_mode: str


def build_feature_representation(
    acoustic_features: np.ndarray,
    hmm_posteriors: Optional[np.ndarray],
    mode: str = "hybrid",
) -> np.ndarray:
    """Construct feature matrix for ablation & baseline experiments.

    Modes:
        - 'acoustic': 53-D acoustic features only
        - 'hmm_only': K-D HMM state posteriors only
        - 'hybrid':   (53 + K)-D concatenated representation
    """
    if mode == "acoustic":
        return np.asarray(acoustic_features, dtype=np.float32)
    if mode == "hmm_only":
        if hmm_posteriors is None:
            raise ValueError("hmm_posteriors required for 'hmm_only' mode.")
        return np.asarray(hmm_posteriors, dtype=np.float32)
    if mode == "hybrid":
        if hmm_posteriors is None:
            raise ValueError("hmm_posteriors required for 'hybrid' mode.")
        return np.hstack([acoustic_features, hmm_posteriors]).astype(np.float32)
    raise ValueError(f"Unknown feature mode '{mode}'. Expected 'acoustic', 'hmm_only', or 'hybrid'.")


def train_and_evaluate_svm(
    X_train: np.ndarray,
    y_train_labels: Sequence[str],
    train_speakers: Sequence[str],
    X_test: np.ndarray,
    y_test_labels: Sequence[str],
    param_grid: Dict[str, List[Any]],
    cv_folds: int = 5,
    scoring: str = "f1_macro",
    seed: int = 42,
    feature_mode: str = "hybrid",
) -> TrainedSVMResult:
    """Fit StandardScaler, GridSearch SVC with speaker-grouped CV on train, evaluate on test."""
    le = LabelEncoder()
    le.fit(list(y_train_labels) + list(y_test_labels))
    y_train = le.transform(y_train_labels)
    y_test = le.transform(y_test_labels)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    unique_train_speakers = len(set(train_speakers))
    effective_folds = min(cv_folds, unique_train_speakers)
    best_params: Dict[str, Any] = {"C": 1.0, "gamma": "scale", "kernel": "rbf"}
    best_score = -1.0

    grid = list(ParameterGrid(param_grid))
    if effective_folds >= 2 and len(np.unique(y_train)) >= 2:
        cv = StratifiedGroupKFold(n_splits=effective_folds, shuffle=True, random_state=seed)
        splits = list(cv.split(X_train_sc, y_train, np.asarray(train_speakers)))
        for params in grid:
            clf = SVC(
                **params,
                class_weight="balanced",
                probability=True,
                random_state=seed,
            )
            scores = cross_val_score(clf, X_train_sc, y_train, cv=splits, scoring=scoring, n_jobs=1)
            mean_score = float(np.nanmean(scores))
            if mean_score > best_score:
                best_score = mean_score
                best_params = dict(params)
    else:
        best_params = dict(grid[0]) if grid else best_params
        best_score = float("nan")

    final_clf = SVC(
        **best_params,
        class_weight="balanced",
        probability=True,
        random_state=seed,
    )
    final_clf.fit(X_train_sc, y_train)
    y_pred = final_clf.predict(X_test_sc)
    y_proba = final_clf.predict_proba(X_test_sc)

    return TrainedSVMResult(
        model=final_clf,
        scaler=scaler,
        label_encoder=le,
        best_params=best_params,
        best_cv_score=best_score,
        y_test_true=y_test,
        y_test_pred=y_pred,
        y_test_proba=y_proba,
        feature_mode=feature_mode,
    )
