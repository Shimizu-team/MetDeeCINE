"""Workflow for one configuration: data, cross-validation, final model and CCC inference."""
from __future__ import annotations

import logging
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import metrics
from .ccc import infer_ccc
from .config import Config, ModelConfig
from .data import Fold, FoldChangeData, Nodes, OmicsTables, SampleSelection, Standardizer
from .model import MiGNN
from .network import ReactionNetwork
from .resampling import SampleLabels, assign_group_folds
from .training import FoldResult, Trainer

logger = logging.getLogger(__name__)


@dataclass
class TrainedModel:
    """Final model with the statistics of its input standardisation and its cross-validation record."""
    model: MiGNN
    standardizer: Standardizer | None
    enzymes: list[str]
    metabolites: list[str]
    seed: int | None = None
    final_epochs: int | None = None
    folds: pd.DataFrame | None = None
    ccc: pd.DataFrame | None = None
    holdout: pd.DataFrame | None = None

    def save(self, path: str | Path) -> None:
        """Write weights, architecture, node names and standardisation statistics to one file."""
        scaler = self.standardizer
        torch.save({
            "state_dict": {name: value.cpu() for name, value in self.model.state_dict().items()},
            "n_layers": self.model.n_layers,
            "activation": self.model.activation_name,
            "enzymes": self.enzymes,
            "metabolites": self.metabolites,
            "input_mean": None if scaler is None else torch.from_numpy(scaler.mean),
            "input_scale": None if scaler is None else torch.from_numpy(scaler.scale),
        }, path)


class MetDeeCINE:
    """Reads the inputs of a configuration and runs training and CCC inference on them."""

    def __init__(self, config: Config):
        self.config = config
        torch.set_num_threads(config.runtime.threads)
        data = config.data
        self.tables = OmicsTables.read({c.name: config.data_path(c.table) for c in data.conditions})
        self.network = ReactionNetwork.read(config.data_path(data.reactions))
        self.nodes = Nodes.define(self.tables, self.network, data.ghost_nodes, data.ghost_exclude)
        self.enzyme_mask = self.network.enzyme_mask(self.nodes.enzymes, self.nodes.metabolites)
        self.adjacency = self.network.metabolite_adjacency(self.nodes.metabolites)
        self.groups = (SampleLabels.read(config.data_path(data.groups), self.tables, "group")
                       if data.groups else None)
        fold_file = config.cross_validation.fold_file
        self.fold_labels = (SampleLabels.read(config.path(fold_file), self.tables, "fold", self.groups)
                            if fold_file else None)
        self.selection, self.holdout = SampleSelection.all(self.tables), None
        if config.holdout:
            self.selection, self.holdout = self.groups.split(config.holdout.groups)
        self.trainer = Trainer(config.model, config.training, config.runtime.device)

    def new_model(self, model_config: ModelConfig | None = None) -> MiGNN:
        """A newly initialised MiGNN for the nodes of this dataset."""
        c = model_config or self.config.model
        return MiGNN(self.enzyme_mask, self.adjacency, c.n_layers, c.activation)

    def dataset(self, selection: SampleSelection | None = None) -> FoldChangeData:
        """Fold changes between the pairs of the selected samples (default: all samples that are not held out)."""
        p = self.config.preprocessing
        return FoldChangeData(self.tables, self.nodes, selection or self.selection,
                              p.transform, p.within_condition_pairs)

    def folds(self, data: FoldChangeData, seed: int | None = None) -> list[Fold]:
        """Cross-validation folds of ``data``; ``seed`` overrides ``cross_validation.seed``."""
        cv = self.config.cross_validation
        if cv.unit == "condition":
            return data.condition_folds()
        if self.fold_labels is not None:
            return data.group_folds(self.fold_labels.of(data.selection))
        labels = assign_group_folds(self.groups.of(data.selection), data.condition, cv.n_folds,
                                    cv.seed if seed is None else seed, cv.stratify_paired)
        return data.group_folds(labels)

    def cross_validate(self, model: MiGNN, data: FoldChangeData, folds: list[Fold],
                       trainer: Trainer | None = None, max_epochs: int | None = None) -> list[FoldResult]:
        """Train and validate ``model`` on every fold, each time from a new initialisation."""
        trainer = trainer or self.trainer
        mode = self.config.preprocessing.standardization
        x, y = data.enzyme_change, data.metabolite_change
        if mode == "all_pairs":
            x = Standardizer.fit(x).transform(x)
        results = []
        for number, fold in enumerate(folds, start=1):
            x_train, x_validation = x[fold.train], x[fold.validation]
            if mode == "training_pairs":
                scaler = Standardizer.fit(x_train)
                x_train, x_validation = scaler.transform(x_train), scaler.transform(x_validation)
            result = trainer.run_fold(model, (x_train, y[fold.train]), (x_validation, y[fold.validation]),
                                      max_epochs)
            logger.info("fold %d/%d: stopped at epoch %d, validation loss %.4g",
                        number, len(folds), result.stop_epoch, result.validation_loss)
            results.append(result)
        return results

    def train(self, seed: int | None = None, selection: SampleSelection | None = None) -> TrainedModel:
        """Cross-validate, train the final model on all pairs and infer its CCC matrix.

        The final model is trained for floor(mean stopping epoch of the folds - patience) epochs.
        Groups listed in ``holdout.groups`` take no part in any of these steps; the fold changes
        between their samples are predicted by the final model.
        """
        seed = self.config.training.seed if seed is None else seed
        torch.manual_seed(seed)
        model = self.new_model()
        data = self.dataset(selection)
        folds = self.folds(data)
        results = self.cross_validate(model, data, folds)
        final_epochs = math.floor(np.mean([r.stop_epoch for r in results]) - self.config.training.patience)
        if final_epochs < 1:
            raise ValueError("the folds stopped too early to train a final model; increase training.max_epochs")

        x, y = data.enzyme_change, data.metabolite_change
        standardizer = None
        if self.config.preprocessing.standardization != "none":
            standardizer = Standardizer.fit(x)
            x = standardizer.transform(x)
        self.trainer.fit(model, x, y, final_epochs)
        logger.info("final model: %d epochs on %d pairs", final_epochs, data.n_pairs)

        trained = TrainedModel(model, standardizer, self.nodes.enzymes, self.nodes.metabolites, seed,
                               final_epochs, self._fold_table(folds, results))
        trained.ccc = self.infer(trained, data)
        if self.holdout is not None:
            trained.holdout = self.predict_holdout(trained, data)
        return trained

    def predict_holdout(self, trained: TrainedModel, training: FoldChangeData) -> pd.DataFrame:
        """Measured and predicted metabolite changes for every pair of held-out samples.

        Missing enzyme values of the held-out samples are replaced by the condition means of the
        training samples, and the inputs are standardised with the statistics of the final model.
        One row per pair and measured metabolite.
        """
        p = self.config.preprocessing
        data = FoldChangeData(self.tables, self.nodes, self.holdout, p.transform, p.within_condition_pairs,
                              reference=training)
        x = data.enzyme_change
        if trained.standardizer is not None:
            x = trained.standardizer.transform(x)
        predicted = self.trainer.predict(trained.model, x)
        names = np.concatenate(self.tables.sample_names())[data.sample]
        pair, metabolite = np.nonzero(~np.isnan(data.metabolite_change))
        return pd.DataFrame({"first": names[data.first[pair]], "second": names[data.second[pair]],
                             "metabolite": np.asarray(trained.metabolites, dtype=object)[metabolite],
                             "measured": data.metabolite_change[pair, metabolite],
                             "predicted": predicted[pair, metabolite]})

    def infer(self, trained: TrainedModel, data: FoldChangeData | None = None) -> pd.DataFrame:
        """CCC matrix (enzymes x metabolites) of a trained model, probed with the condition means of ``data``."""
        data = data or self.dataset()
        probes = data.probes(self.config.ccc.condition_pairs)
        ccc = infer_ccc(lambda x: self.trainer.predict(trained.model, x), probes, trained.standardizer)
        return pd.DataFrame(ccc, index=trained.enzymes, columns=trained.metabolites)

    def load(self, path: str | Path) -> TrainedModel:
        """Read a file written by ``TrainedModel.save`` and check it against this configuration."""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="TypedStorage is deprecated")
            saved = torch.load(path, map_location="cpu", weights_only=True)
        expected = {"state_dict", "n_layers", "activation", "enzymes", "metabolites", "input_mean", "input_scale"}
        if not isinstance(saved, dict) or not expected <= set(saved):
            raise ValueError(f"{path} is not a model file of this version of MetDeeCINE (as written by 'train'); "
                             "weight files of earlier versions do not hold the node names and the "
                             "standardisation statistics and cannot be loaded")
        c = self.config.model
        if (saved["enzymes"], saved["metabolites"]) != (self.nodes.enzymes, self.nodes.metabolites):
            raise ValueError("the nodes of the saved model differ from those of the configured data")
        if (saved["n_layers"], saved["activation"]) != (c.n_layers, c.activation):
            raise ValueError(f"the saved model has {saved['n_layers']} layer(s) and activation "
                             f"{saved['activation']!r}; the configuration states {c.n_layers} and {c.activation!r}")
        model = self.new_model()
        model.load_state_dict(saved["state_dict"])
        standardizer = None
        if saved["input_mean"] is not None:
            standardizer = Standardizer(saved["input_mean"].numpy(), saved["input_scale"].numpy())
        return TrainedModel(model, standardizer, self.nodes.enzymes, self.nodes.metabolites)

    @staticmethod
    def _fold_table(folds: list[Fold], results: list[FoldResult]) -> pd.DataFrame:
        rows = []
        for number, (fold, result) in enumerate(zip(folds, results), start=1):
            rows.append({"fold": number, "n_training_pairs": int(fold.train.sum()),
                         "n_validation_pairs": int(fold.validation.sum()), "stop_epoch": result.stop_epoch,
                         "validation_loss": result.validation_loss,
                         **metrics.summary(result.prediction, result.target)})
        return pd.DataFrame(rows)
