"""Concentration control coefficients (CCCs) from a trained model, and statistics over repeated runs."""
from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
import pandas as pd

from .data import Standardizer


def infer_ccc(predict: Callable[[np.ndarray], np.ndarray], probes: np.ndarray,
              standardizer: Standardizer | None) -> np.ndarray:
    """Estimate the CCC matrix (enzymes x metabolites) by perturbing one enzyme at a time.

    ``probes`` holds, for each condition pair, the log change of every enzyme
    between the two condition means. For each pair and enzyme, the model
    receives an input in which only that enzyme is changed. The output for
    the all-zero input is subtracted, and the difference is divided by the
    log change of the enzyme. The standardisation used in training is applied
    to the perturbed and to the zero input; the divisor is the unstandardised
    log change. The result is the mean over condition pairs; a pair in which
    the enzyme does not change is left out for that enzyme.
    """
    transform = standardizer.transform if standardizer else np.asarray
    baseline = predict(transform(np.zeros((1, probes.shape[1]))))
    per_pair = []
    for change in probes:
        inputs = transform(np.diag(change))
        response = np.concatenate([predict(row[None]) for row in inputs]) - baseline
        with np.errstate(divide="ignore", invalid="ignore"):
            ccc = (response / change.astype(response.dtype)[:, None]).astype(float)
        ccc[(change == 0) | ~np.isfinite(change)] = np.nan
        per_pair.append(ccc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(per_pair, axis=0)


class CCCEnsemble:
    """CCC matrices of repeated runs (replicates x enzymes x metabolites).

    A CCC that is undefined in a replicate (NaN) is left out of every statistic of its element.
    """

    def __init__(self, ccc: np.ndarray, enzymes: list[str], metabolites: list[str]):
        self.ccc = np.asarray(ccc, dtype=float)
        self.enzymes, self.metabolites = list(enzymes), list(metabolites)

    def _frame(self, values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=self.enzymes, columns=self.metabolites)

    def _statistic(self, function, **options) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return function(self.ccc, axis=0, **options)

    def mean(self) -> pd.DataFrame:
        """Mean over the replicates with a defined CCC; NaN if there is none."""
        return self._frame(self._statistic(np.nanmean))

    def sd(self) -> pd.DataFrame:
        """Unbiased standard deviation over the replicates with a defined CCC; NaN with fewer than two."""
        return self._frame(self._statistic(np.nanstd, ddof=1))

    def sign_agreement(self) -> pd.DataFrame:
        """Fraction of the replicates with a defined CCC whose CCC has the sign of the mean.

        NaN where the mean is exactly zero or no replicate has a defined CCC.
        """
        mean = self._statistic(np.nanmean)
        defined = ~np.isnan(self.ccc)
        agreeing = (np.sign(self.ccc) == np.sign(mean)) & defined
        with np.errstate(invalid="ignore"):
            rate = agreeing.sum(axis=0) / defined.sum(axis=0)
        return self._frame(np.where(mean == 0, np.nan, rate))
