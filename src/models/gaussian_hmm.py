"""Small diagonal-Gaussian HMM used when ``hmmlearn`` is unavailable.

The project runs on Python 3.14 during development, while hmmlearn 0.3.3 does
not publish a compatible Windows wheel.  This module implements the subset of
the hmmlearn API needed by Track B: EM fitting, Viterbi prediction, and
posterior probabilities for one or more independent sequences.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans


class DiagonalGaussianHMM:
    """Baum-Welch HMM with diagonal Gaussian emissions."""

    def __init__(
        self,
        n_components: int = 3,
        *,
        covariance_type: str = "diag",
        n_iter: int = 100,
        tol: float = 1e-2,
        random_state: int | None = None,
        min_covar: float = 1e-6,
    ) -> None:
        if n_components < 1:
            raise ValueError("n_components must be positive")
        if covariance_type != "diag":
            raise ValueError("only diagonal covariance is supported")
        if n_iter < 1:
            raise ValueError("n_iter must be positive")
        self.n_components = int(n_components)
        self.covariance_type = covariance_type
        self.n_iter = int(n_iter)
        self.tol = float(tol)
        self.random_state = random_state
        self.min_covar = float(min_covar)
        self.converged_ = False
        self.n_iter_ = 0
        self.score_ = -np.inf
        self.history_: list[float] = []

    @staticmethod
    def _validate_observations(X: np.ndarray) -> np.ndarray:
        observations = np.asarray(X, dtype=np.float64)
        if observations.ndim != 2 or len(observations) == 0:
            raise ValueError("X must be a non-empty two-dimensional array")
        if not np.isfinite(observations).all():
            raise ValueError("X must contain only finite values")
        return observations

    @staticmethod
    def _sequence_slices(
        n_samples: int,
        lengths: Sequence[int] | None,
    ) -> list[slice]:
        if lengths is None:
            return [slice(0, n_samples)]
        normalized = [int(length) for length in lengths]
        if not normalized or any(length < 1 for length in normalized):
            raise ValueError("lengths must contain positive integers")
        if sum(normalized) != n_samples:
            raise ValueError("lengths must sum to the number of observations")
        slices: list[slice] = []
        start = 0
        for length in normalized:
            slices.append(slice(start, start + length))
            start += length
        return slices

    @staticmethod
    def _normalize(vector: np.ndarray) -> np.ndarray:
        total = float(vector.sum())
        if total <= 0.0 or not np.isfinite(total):
            return np.full_like(vector, 1.0 / len(vector), dtype=np.float64)
        return vector / total

    def _initialize(self, X: np.ndarray) -> None:
        if len(X) < self.n_components:
            raise ValueError("number of observations must be >= n_components")
        kmeans = KMeans(
            n_clusters=self.n_components,
            n_init=10,
            random_state=self.random_state,
        ).fit(X)
        self.means_ = kmeans.cluster_centers_.astype(np.float64, copy=True)
        global_variance = np.var(X, axis=0) + self.min_covar
        self.covars_ = np.empty_like(self.means_)
        for state in range(self.n_components):
            members = X[kmeans.labels_ == state]
            self.covars_[state] = (
                np.var(members, axis=0) + self.min_covar
                if len(members) >= 2
                else global_variance
            )
        self.startprob_ = np.full(self.n_components, 1.0 / self.n_components)
        if self.n_components == 1:
            self.transmat_ = np.ones((1, 1), dtype=np.float64)
        else:
            off_diagonal = 0.08 / (self.n_components - 1)
            self.transmat_ = np.full(
                (self.n_components, self.n_components), off_diagonal
            )
            np.fill_diagonal(self.transmat_, 0.92)

    def _log_emissions(self, X: np.ndarray) -> np.ndarray:
        variance = np.maximum(self.covars_, self.min_covar)
        difference = X[:, None, :] - self.means_[None, :, :]
        return -0.5 * (
            np.sum(np.log(2.0 * np.pi * variance), axis=1)[None, :]
            + np.sum(difference**2 / variance[None, :, :], axis=2)
        )

    def _forward_backward(
        self,
        log_emissions: np.ndarray,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        n_samples = len(log_emissions)
        log_start = np.log(np.maximum(self.startprob_, 1e-300))
        log_transition = np.log(np.maximum(self.transmat_, 1e-300))
        alpha = np.empty((n_samples, self.n_components), dtype=np.float64)
        alpha[0] = log_start + log_emissions[0]
        for index in range(1, n_samples):
            alpha[index] = log_emissions[index] + logsumexp(
                alpha[index - 1, :, None] + log_transition,
                axis=0,
            )
        log_probability = float(logsumexp(alpha[-1]))

        beta = np.zeros_like(alpha)
        for index in range(n_samples - 2, -1, -1):
            beta[index] = logsumexp(
                log_transition
                + log_emissions[index + 1][None, :]
                + beta[index + 1][None, :],
                axis=1,
            )
        gamma = np.exp(alpha + beta - log_probability)
        gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)

        if n_samples > 1:
            log_xi = (
                alpha[:-1, :, None]
                + log_transition[None, :, :]
                + log_emissions[1:, None, :]
                + beta[1:, None, :]
                - log_probability
            )
            transition_counts = np.exp(log_xi).sum(axis=0)
        else:
            transition_counts = np.zeros_like(self.transmat_)
        return log_probability, gamma, transition_counts

    def fit(
        self,
        X: np.ndarray,
        lengths: Sequence[int] | None = None,
    ) -> "DiagonalGaussianHMM":
        observations = self._validate_observations(X)
        sequences = self._sequence_slices(len(observations), lengths)
        self._initialize(observations)
        previous_score = -np.inf
        self.history_ = []

        for iteration in range(1, self.n_iter + 1):
            log_emissions = self._log_emissions(observations)
            start_counts = np.full(self.n_components, 1e-6)
            transition_counts = np.full_like(self.transmat_, 1e-6)
            state_weight = np.zeros(self.n_components, dtype=np.float64)
            weighted_sum = np.zeros_like(self.means_)
            weighted_square_sum = np.zeros_like(self.means_)
            total_score = 0.0

            for sequence in sequences:
                values = observations[sequence]
                score, gamma, xi = self._forward_backward(
                    log_emissions[sequence]
                )
                total_score += score
                start_counts += gamma[0]
                transition_counts += xi
                state_weight += gamma.sum(axis=0)
                weighted_sum += gamma.T @ values
                weighted_square_sum += gamma.T @ (values**2)

            self.startprob_ = self._normalize(start_counts)
            self.transmat_ = np.vstack(
                [self._normalize(row) for row in transition_counts]
            )
            safe_weight = np.maximum(state_weight[:, None], 1e-12)
            means = weighted_sum / safe_weight
            variances = weighted_square_sum / safe_weight - means**2
            active = state_weight > 1e-10
            self.means_[active] = means[active]
            self.covars_[active] = np.maximum(
                variances[active], self.min_covar
            )

            self.n_iter_ = iteration
            self.score_ = total_score
            self.history_.append(total_score)
            if np.isfinite(previous_score) and abs(total_score - previous_score) < self.tol:
                self.converged_ = True
                break
            previous_score = total_score
        else:
            self.converged_ = False
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "means_"):
            raise RuntimeError("fit the HMM before prediction")

    def filter_step(
        self,
        observation: np.ndarray,
        previous_posterior: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return ``P(state_t | x_1:t)`` without backward information."""
        self._check_fitted()
        value = np.asarray(observation, dtype=np.float64).reshape(1, -1)
        value = self._validate_observations(value)
        emission = self._log_emissions(value)[0]
        if previous_posterior is None:
            prior = self.startprob_.copy()
        else:
            previous = np.asarray(previous_posterior, dtype=np.float64).reshape(-1)
            if previous.shape != (self.n_components,) or not np.isfinite(previous).all():
                raise ValueError(
                    "previous_posterior must contain one finite value per state"
                )
            previous = self._normalize(np.clip(previous, 0.0, None))
            prior = previous @ self.transmat_
        shifted = emission - float(np.max(emission))
        posterior = prior * np.exp(shifted)
        return self._normalize(posterior)

    def filter_proba(
        self,
        X: np.ndarray,
        lengths: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Forward-filter state probabilities, resetting at every sequence."""
        self._check_fitted()
        observations = self._validate_observations(X)
        sequences = self._sequence_slices(len(observations), lengths)
        posterior = np.empty((len(observations), self.n_components), dtype=np.float64)
        for sequence in sequences:
            previous: np.ndarray | None = None
            for index in range(sequence.start, sequence.stop):
                previous = self.filter_step(observations[index], previous)
                posterior[index] = previous
        return posterior

    def filter_states(
        self,
        X: np.ndarray,
        lengths: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Return causal maximum-filter-posterior state labels."""
        return np.argmax(self.filter_proba(X, lengths=lengths), axis=1).astype(
            np.int64
        )

    def predict(
        self,
        X: np.ndarray,
        lengths: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Offline Viterbi decoding; this method uses future sequence values."""
        self._check_fitted()
        observations = self._validate_observations(X)
        sequences = self._sequence_slices(len(observations), lengths)
        log_emissions = self._log_emissions(observations)
        log_start = np.log(np.maximum(self.startprob_, 1e-300))
        log_transition = np.log(np.maximum(self.transmat_, 1e-300))
        states = np.empty(len(observations), dtype=np.int64)

        for sequence in sequences:
            emission = log_emissions[sequence]
            scores = np.empty_like(emission)
            backpointer = np.zeros_like(emission, dtype=np.int64)
            scores[0] = log_start + emission[0]
            for index in range(1, len(emission)):
                candidates = scores[index - 1, :, None] + log_transition
                backpointer[index] = np.argmax(candidates, axis=0)
                scores[index] = emission[index] + np.max(candidates, axis=0)
            local_states = np.empty(len(emission), dtype=np.int64)
            local_states[-1] = int(np.argmax(scores[-1]))
            for index in range(len(emission) - 2, -1, -1):
                local_states[index] = backpointer[
                    index + 1, local_states[index + 1]
                ]
            states[sequence] = local_states
        return states

    def predict_proba(
        self,
        X: np.ndarray,
        lengths: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Offline forward-backward smoothing; not valid for live inference."""
        self._check_fitted()
        observations = self._validate_observations(X)
        sequences = self._sequence_slices(len(observations), lengths)
        log_emissions = self._log_emissions(observations)
        posterior = np.empty((len(observations), self.n_components))
        for sequence in sequences:
            _, gamma, _ = self._forward_backward(log_emissions[sequence])
            posterior[sequence] = gamma
        return posterior
