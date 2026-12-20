"""CCC inference: probe units, zero-input baseline, and statistics over replicates."""
import warnings

import numpy as np
import pytest

from metdeecine import CCCEnsemble, Standardizer, infer_ccc


@pytest.mark.parametrize("scale", [1e-3, 1.0, 250.0])
def test_linear_response_is_recovered_for_any_input_scale(scale):
    rng = np.random.default_rng(0)
    coefficients = rng.normal(size=(5, 7))
    standardizer = Standardizer(mean=rng.normal(size=5), scale=scale * rng.uniform(0.5, 2.0, size=5))

    def predict(standardized):
        """A model that was trained on standardised inputs and is linear in the unstandardised ones."""
        return (standardized * standardizer.scale + standardizer.mean) @ coefficients

    probes = rng.normal(size=(6, 5)) * rng.choice([1e-3, 1.0, 30.0], size=(6, 1))
    np.testing.assert_allclose(infer_ccc(predict, probes, standardizer), coefficients, rtol=1e-7, atol=1e-9)


def test_baseline_is_subtracted_without_standardisation():
    rng = np.random.default_rng(1)
    coefficients, offset = rng.normal(size=(4, 3)), rng.normal(size=3)
    ccc = infer_ccc(lambda x: x @ coefficients + offset, rng.normal(size=(2, 4)), None)
    np.testing.assert_allclose(ccc, coefficients, rtol=1e-9, atol=1e-12)


def test_unchanged_enzyme_is_left_out_of_the_mean():
    coefficients = np.arange(6.0).reshape(2, 3)
    probes = np.array([[0.5, 0.0], [2.0, 0.0], [0.0, 0.0]])
    ccc = infer_ccc(lambda x: x @ coefficients, probes, None)
    np.testing.assert_allclose(ccc[0], coefficients[0])
    assert np.isnan(ccc[1]).all()


def test_ensemble_statistics():
    ccc = np.array([[[1.0, -1.0, 0.0]], [[3.0, 1.0, 0.0]], [[2.0, 3.0, 0.0]], [[-2.0, 1.0, 0.0]]])
    ensemble = CCCEnsemble(ccc, ["E"], ["A", "B", "C"])
    np.testing.assert_allclose(ensemble.mean().to_numpy(), [[1.0, 1.0, 0.0]])
    np.testing.assert_allclose(ensemble.sd().to_numpy(), ccc.std(axis=0, ddof=1))
    np.testing.assert_allclose(ensemble.sign_agreement().to_numpy(), [[0.75, 0.75, np.nan]])


def test_ensemble_statistics_with_negative_means_and_undefined_values():
    nan = np.nan
    ccc = np.array([[[-1.0, 1.0, nan, nan]], [[-3.0, nan, nan, 0.0]], [[2.0, 2.0, nan, 0.0]], [[-2.0, -1.0, nan, 0.0]]])
    ensemble = CCCEnsemble(ccc, ["E"], ["A", "B", "C", "D"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mean, sd, rate = ensemble.mean().to_numpy(), ensemble.sd().to_numpy(), ensemble.sign_agreement().to_numpy()
    np.testing.assert_allclose(mean, [[-1.0, 2 / 3, nan, 0.0]])
    np.testing.assert_allclose(sd, [[np.std([-1, -3, 2, -2], ddof=1), np.std([1, 2, -1], ddof=1), nan, 0.0]])
    # A: three of four replicates are negative like the mean; B: two of the three defined replicates are positive
    np.testing.assert_allclose(rate, [[0.75, 2 / 3, nan, nan]])
