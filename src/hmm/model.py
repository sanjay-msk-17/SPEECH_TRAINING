"""Leakage-free Gaussian HMM wrapper with optional train-only feature scaling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler


@dataclass
class HMMDiagnostics:
    """Training diagnostics for R1.3 transparency."""

    n_components: int
    covariance_type: str
    scale_features: bool
    n_iter_max: int
    n_iter_completed: int
    converged: bool
    tol: float
    train_log_likelihood: float
    train_log_likelihood_per_frame: float
    n_train_sequences: int
    n_train_frames: int
    state_occupancy_train: Dict[int, float]


class LeakageFreeGaussianHMM:
    """Gaussian HMM fitted exclusively on training sequences with optional StandardScaler."""

    def __init__(
        self,
        n_components: int = 6,
        covariance_type: str = "diag",
        n_iter: int = 150,
        tol: float = 1e-4,
        random_state: int = 42,
        scale_features: bool = True,
        min_covar: float = 1e-3,
    ) -> None:
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.tol = tol
        self.random_state = random_state
        self.scale_features = scale_features
        self.min_covar = min_covar

        self.scaler: Optional[StandardScaler] = StandardScaler() if scale_features else None
        self.model = hmm.GaussianHMM(
            n_components=n_components,
            covariance_type=covariance_type,
            n_iter=n_iter,
            tol=tol,
            random_state=random_state,
            min_covar=min_covar,
            init_params="stmc",
            params="stmc",
            verbose=False,
        )
        self.diagnostics_: Optional[HMMDiagnostics] = None

    @staticmethod
    def _clean(X: np.ndarray) -> np.ndarray:
        return np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    def fit(self, X_train: np.ndarray, lengths_train: Optional[Sequence[int]] = None) -> "LeakageFreeGaussianHMM":
        """Fit scaler (if enabled) and GaussianHMM strictly on training data."""
        X = self._clean(X_train)
        if self.scaler is not None:
            X = self.scaler.fit_transform(X)

        lens = list(lengths_train) if lengths_train is not None else [len(X)]
        if sum(lens) != len(X):
            raise ValueError(f"Sum of sequence lengths ({sum(lens)}) != n_samples ({len(X)}).")

        self.model.fit(X, lengths=lens)
        ll = float(self.model.score(X, lengths=lens))
        states = self.model.predict(X, lengths=lens)
        counts = np.bincount(states, minlength=self.n_components)
        occupancy = {int(k): float(counts[k] / len(states)) for k in range(self.n_components)}

        self.diagnostics_ = HMMDiagnostics(
            n_components=self.n_components,
            covariance_type=self.covariance_type,
            scale_features=self.scale_features,
            n_iter_max=self.n_iter,
            n_iter_completed=int(self.model.monitor_.iter),
            converged=bool(self.model.monitor_.converged),
            tol=self.tol,
            train_log_likelihood=ll,
            train_log_likelihood_per_frame=ll / max(1, len(X)),
            n_train_sequences=len(lens),
            n_train_frames=len(X),
            state_occupancy_train=occupancy,
        )
        return self

    def _prepare(self, X: np.ndarray, lengths: Optional[Sequence[int]]) -> tuple[np.ndarray, List[int]]:
        Xc = self._clean(X)
        if self.scaler is not None:
            Xc = self.scaler.transform(Xc)
        lens = list(lengths) if lengths is not None else [len(Xc)]
        if sum(lens) != len(Xc):
            raise ValueError(f"Sum of sequence lengths ({sum(lens)}) != n_samples ({len(Xc)}).")
        return Xc, lens

    def predict_posteriors(self, X: np.ndarray, lengths: Optional[Sequence[int]] = None) -> np.ndarray:
        """Compute Forward-Backward state posterior probabilities P(z_t = k | X_seq)."""
        Xc, lens = self._prepare(X, lengths)
        return self.model.predict_proba(Xc, lengths=lens).astype(np.float32)

    def predict_states(self, X: np.ndarray, lengths: Optional[Sequence[int]] = None) -> np.ndarray:
        """Decode Viterbi most-likely state sequence."""
        Xc, lens = self._prepare(X, lengths)
        return self.model.predict(Xc, lengths=lens)

    def score_sequences(self, X: np.ndarray, lengths: Optional[Sequence[int]] = None) -> float:
        """Compute log-likelihood on held-out sequences using train-fitted HMM."""
        Xc, lens = self._prepare(X, lengths)
        return float(self.model.score(Xc, lengths=lens))
