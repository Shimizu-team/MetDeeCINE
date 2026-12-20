"""Regularisation terms, standardisation within folds, the number of epochs of the final model, and loss errors."""
import numpy as np
import pytest
import torch

from metdeecine import Config, MetDeeCINE, MiGNN, Standardizer, masked_loss
from metdeecine.training import FoldResult


def test_penalty_is_the_weighted_sum_of_the_three_terms():
    rng = np.random.default_rng(0)
    mask = np.array([[1, 0, 1], [0, 1, 0]], dtype=np.float32)
    adjacency = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 0]], dtype=np.float32)
    model = MiGNN(mask, adjacency, n_layers=1, activation="tanh")
    w_em, w_mm = rng.normal(size=(2, 3)), rng.normal(size=(3, 3))
    with torch.no_grad():
        model.w_em.copy_(torch.as_tensor(w_em))
        model.w_mm.copy_(torch.as_tensor(w_mm))
    terms = [np.sum((mask * w_em) ** 2),                    # squared L2, masked enzyme-to-metabolite weights
             np.sum((adjacency * w_mm) ** 2),               # squared L2, reaction-sharing pairs
             np.sum(np.abs((1 - adjacency) * w_mm))]        # L1, all other pairs
    for weights in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [0.3, 0.02, 5.0]):
        assert model.penalty(*weights).item() == pytest.approx(np.dot(weights, terms), rel=1e-6)


def test_standardisation_is_fitted_on_the_training_pairs_of_each_fold(patients, monkeypatch):
    config = Config.from_yaml(patients)
    config.preprocessing.standardization = "training_pairs"
    workflow = MetDeeCINE(config)
    data = workflow.dataset()
    folds = workflow.folds(data)
    fitted, inputs = [], []
    fit, run_fold = Standardizer.fit.__func__, workflow.trainer.run_fold
    monkeypatch.setattr(Standardizer, "fit", classmethod(lambda cls, x: fitted.append(np.array(x)) or fit(cls, x)))
    monkeypatch.setattr(workflow.trainer, "run_fold", lambda model, train, validation, *rest: (
        inputs.append((train[0], validation[0])) or run_fold(model, train, validation, *rest)))
    trained = workflow.train()

    x = data.enzyme_change
    assert len(fitted) == len(folds) + 1
    for fold, statistics_from, (train, validation) in zip(folds, fitted, inputs):
        assert np.array_equal(statistics_from, x[fold.train])
        mean, sd = x[fold.train].mean(axis=0), x[fold.train].std(axis=0)
        np.testing.assert_allclose(train, (x[fold.train] - mean) / sd)
        np.testing.assert_allclose(validation, (x[fold.validation] - mean) / sd)
    assert np.array_equal(fitted[-1], x)                    # final model: all pairs
    np.testing.assert_allclose(trained.standardizer.mean, x.mean(axis=0))


def test_final_model_is_trained_for_floor_of_mean_stopping_epoch_minus_patience(patients, monkeypatch):
    workflow = MetDeeCINE(Config.from_yaml(patients))       # two folds, patience 3
    values = np.random.default_rng(0).normal(size=(5, 4))
    stops, epochs = [], []
    monkeypatch.setattr(workflow.trainer, "run_fold", lambda *args: FoldResult(stops.pop(0), 0.5, values, values))
    monkeypatch.setattr(workflow.trainer, "fit", lambda model, x, y, n_epochs: epochs.append(n_epochs))
    stops[:] = [8, 11]
    assert workflow.train().final_epochs == 6 and epochs == [6]         # floor((8 + 11) / 2 - 3) = floor(6.5)
    stops[:] = [3, 4]
    with pytest.raises(ValueError, match="stopped too early"):
        workflow.train()


def test_undefined_and_non_finite_losses_are_errors(patients):
    with pytest.raises(ValueError, match="no measured target"):
        masked_loss(torch.zeros(2, 3), torch.full((2, 3), float("nan")), "mae")
    workflow = MetDeeCINE(Config.from_yaml(patients))
    data = workflow.dataset()
    with pytest.raises(RuntimeError, match="training loss is not finite"):
        workflow.trainer.fit(workflow.new_model(), data.enzyme_change * 1e38, data.metabolite_change, 1)
