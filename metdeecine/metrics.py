"""Accuracy of predicted fold changes, computed on measured entries only (missing targets are NaN)."""
from __future__ import annotations

import numpy as np


def r2_per_metabolite(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Coefficient of determination of each metabolite (column); NaN with fewer than two measured pairs."""
    scores = np.full(target.shape[1], np.nan)
    for column in range(target.shape[1]):
        measured = ~np.isnan(target[:, column])
        if measured.sum() > 1:
            true, predicted = target[measured, column], prediction[measured, column]
            residual = np.sum((true - predicted) ** 2)
            total = np.sum((true - true.mean()) ** 2)
            scores[column] = 1 - residual / total if total > 0 else float(residual == 0)
    return scores


def mean_pcc_per_pair(prediction: np.ndarray, target: np.ndarray) -> float:
    """Pearson correlation across the measured metabolites of each sample pair (row), averaged over pairs.

    Pairs with fewer than two measured metabolites are skipped; an undefined correlation counts as 0.
    """
    correlations = []
    for predicted, true in zip(prediction, target):
        measured = ~np.isnan(true)
        if measured.sum() > 1:
            a, b = predicted[measured] - predicted[measured].mean(), true[measured] - true[measured].mean()
            norm = np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))
            correlations.append(np.sum(a * b) / norm if norm > 0 else 0.0)
    return float(np.mean(correlations)) if correlations else 0.0


def mean_squared_error(prediction: np.ndarray, target: np.ndarray) -> float:
    """Mean squared error over all measured entries."""
    return float(np.nanmean((prediction - target) ** 2))


def summary(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """R2 (mean over metabolites), PCC (mean over pairs) and MSE (over entries)."""
    prediction, target = np.asarray(prediction, dtype=float), np.asarray(target, dtype=float)
    return {"r2": float(np.nanmean(r2_per_metabolite(prediction, target))),
            "pcc": mean_pcc_per_pair(prediction, target),
            "mse": mean_squared_error(prediction, target)}
