"""Mini-batch training with early stopping."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import ModelConfig, TrainingConfig
from .model import MiGNN, masked_loss


@dataclass
class FoldResult:
    """Outcome of one cross-validation fold.

    ``prediction`` and ``target`` are the validation pairs at the epoch with
    the lowest validation loss; missing targets are NaN.
    """
    stop_epoch: int
    validation_loss: float
    prediction: np.ndarray
    target: np.ndarray


class Trainer:
    """Trains a MiGNN with AdamW. The loss is the masked error plus the regularisation terms."""

    def __init__(self, model_config: ModelConfig, training_config: TrainingConfig, device: str = "cpu"):
        self.model_config = model_config
        self.config = training_config
        self.device = torch.device(device)

    def loss(self, model: MiGNN, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        c = self.model_config
        return masked_loss(prediction, target, c.loss) + model.penalty(
            c.lambda_enzyme_metabolite, c.lambda_reaction_sharing, c.lambda_other_pairs)

    def run_fold(self, model: MiGNN, train: tuple[np.ndarray, np.ndarray],
                 validation: tuple[np.ndarray, np.ndarray], max_epochs: int | None = None) -> FoldResult:
        """Train from a new initialisation until the validation loss has not improved for ``patience`` epochs."""
        train_loader = self._loader(*train, shuffle=True)
        validation_loader = self._loader(*validation, shuffle=False)
        optimizer = self._start(model)
        lowest, best, waited, epoch = float("inf"), None, 0, 0
        for epoch in range(1, (max_epochs or self.config.max_epochs) + 1):
            self._train_epoch(model, train_loader, optimizer)
            loss, prediction, target = self._validate(model, validation_loader)
            if not np.isfinite(loss):
                raise RuntimeError(f"validation loss is not finite at epoch {epoch}")
            if loss > lowest:
                waited += 1
                if waited >= self.config.patience:
                    break
            else:
                waited = 0
                if loss < lowest:
                    lowest, best = loss, (prediction, target)
        return FoldResult(epoch, lowest, *best)

    def fit(self, model: MiGNN, x: np.ndarray, y: np.ndarray, n_epochs: int) -> None:
        """Train from a new initialisation for a fixed number of epochs."""
        loader = self._loader(x, y, shuffle=True)
        optimizer = self._start(model)
        for _ in range(n_epochs):
            self._train_epoch(model, loader, optimizer)

    def predict(self, model: MiGNN, x: np.ndarray) -> np.ndarray:
        """Model output for inputs that are already in the units used for training."""
        model.eval()
        with torch.no_grad():
            inputs = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)
            return model.to(self.device)(inputs).cpu().numpy()

    def _start(self, model: MiGNN) -> torch.optim.Optimizer:
        model.to(self.device)
        model.reset_parameters()
        # The code used for the analyses reported in the paper drew two further vectors at this point,
        # for a normalisation layer that was never applied. They are drawn and discarded so that the
        # random number stream, and therefore every trained model, is the same as with that code.
        # Removing these two lines changes only the random number stream, not the method.
        for _ in range(2):
            torch.empty(model.w_mm.shape[0]).uniform_(-0.1, 0.1)
        return torch.optim.AdamW(model.parameters(), lr=self.config.learning_rate,
                                 weight_decay=self.config.weight_decay)

    def _loader(self, x: np.ndarray, y: np.ndarray, shuffle: bool) -> DataLoader:
        """Batches of pairs; training batches are shuffled and an incomplete last batch is dropped."""
        dataset = TensorDataset(torch.from_numpy(np.asarray(x)).to(torch.float32),
                                torch.from_numpy(np.asarray(y)).to(torch.float32))
        if len(dataset) < (self.config.batch_size if shuffle else 1):
            raise ValueError(f"{len(dataset)} sample pairs: too few for training with batch size "
                             f"{self.config.batch_size}, or an empty validation set")
        return DataLoader(dataset, batch_size=self.config.batch_size, shuffle=shuffle, drop_last=shuffle)

    def _train_epoch(self, model: MiGNN, loader: DataLoader, optimizer: torch.optim.Optimizer) -> None:
        model.train()
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            loss = self.loss(model, model(x), y)
            if not torch.isfinite(loss):
                raise RuntimeError("the training loss is not finite; check the input values and the settings "
                                   "of the model and the optimiser")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    def _validate(self, model: MiGNN, loader: DataLoader) -> tuple[float, np.ndarray, np.ndarray]:
        """Mean loss over the validation pairs, with predictions and targets."""
        model.eval()
        total, predictions, targets = 0.0, [], []
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                prediction = model(x)
                total += self.loss(model, prediction, y).item() * x.size(0)
                predictions.append(prediction)
                targets.append(y)
        return (total / len(loader.dataset), torch.cat(predictions).cpu().numpy(),
                torch.cat(targets).cpu().numpy())
