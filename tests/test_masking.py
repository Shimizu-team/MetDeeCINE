"""Missing targets are excluded from the loss, its gradients and all scores, and are never overwritten."""
import numpy as np
import pytest
import torch

from metdeecine import Config, MetDeeCINE, masked_loss, metrics


@pytest.fixture
def batch():
    torch.manual_seed(0)
    target = torch.randn(6, 5)
    target[0, 1] = target[3, 4] = float("nan")
    target[:, 2] = float("nan")
    return torch.randn(6, 5), target


@pytest.mark.parametrize("kind", ["mae", "mse"])
def test_loss_is_the_mean_over_measured_entries(batch, kind):
    prediction, target = batch
    original = target.clone()
    measured = ~torch.isnan(original)
    error = (prediction - original)[measured]
    expected = error.abs().mean() if kind == "mae" else error.pow(2).mean()
    assert torch.allclose(masked_loss(prediction, target, kind), expected)
    assert torch.equal(torch.isnan(target), ~measured)
    assert torch.equal(target[measured], original[measured])


@pytest.mark.parametrize("kind", ["mae", "mse"])
def test_values_at_missing_positions_change_neither_loss_nor_gradients(batch, kind):
    prediction, target = batch
    missing = torch.isnan(target)
    altered = prediction.clone()
    altered[missing] += 100.0
    gradients = []
    for values in (prediction, altered):
        values = values.clone().requires_grad_(True)
        loss = masked_loss(values, target, kind)
        gradients.append(torch.autograd.grad(loss, values)[0])
        assert loss == masked_loss(prediction, target, kind)
    assert torch.equal(gradients[0], gradients[1])
    assert torch.all(gradients[0][missing] == 0)


def test_scores_use_measured_entries_only(batch):
    prediction, target = (tensor.numpy().astype(float) for tensor in batch)
    missing = np.isnan(target)
    altered = np.where(missing, prediction + 100.0, prediction)
    assert metrics.summary(prediction, target) == metrics.summary(altered, target)
    assert np.isnan(metrics.r2_per_metabolite(prediction, target)[2])

    measured_columns = [0, 1, 3, 4]
    r2 = metrics.r2_per_metabolite(prediction, target)[measured_columns]
    for value, column in zip(r2, measured_columns):
        keep = ~missing[:, column]
        true, predicted = target[keep, column], prediction[keep, column]
        assert value == pytest.approx(1 - np.sum((true - predicted) ** 2) / np.sum((true - true.mean()) ** 2))
    assert metrics.mean_squared_error(prediction, target) == pytest.approx(
        np.mean((prediction - target)[~missing] ** 2))
    rows = [np.corrcoef(prediction[i, ~missing[i]], target[i, ~missing[i]])[0, 1] for i in range(len(target))]
    assert metrics.mean_pcc_per_pair(prediction, target) == pytest.approx(np.mean(rows))


def test_validation_targets_keep_their_missing_values(patients):
    workflow = MetDeeCINE(Config.from_yaml(patients))
    data = workflow.dataset()
    torch.manual_seed(0)
    folds = workflow.folds(data)
    results = workflow.cross_validate(workflow.new_model(), data, folds)
    for fold, result in zip(folds, results):
        expected = data.metabolite_change[fold.validation]
        assert np.isnan(expected).any()
        assert np.array_equal(np.isnan(result.target), np.isnan(expected))
        assert np.isfinite(result.validation_loss)
