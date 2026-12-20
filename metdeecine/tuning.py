"""Hyperparameter optimisation with Optuna."""
from __future__ import annotations

from pathlib import Path

import optuna
import pandas as pd
import torch
import yaml

from . import metrics
from .config import ModelConfig
from .pipeline import MetDeeCINE
from .training import Trainer

PARAMETERS = ("loss", "activation", "n_layers", "lambda_enzyme_metabolite", "lambda_other_pairs",
              "lambda_reaction_sharing")


class Tuner:
    """Searches loss, activation, number of layers and the three regularisation weights.

    A trial is scored by cross-validation: in every fold, R2 (mean over
    metabolites), PCC (mean over sample pairs) and MSE are computed on the
    validation pairs at the epoch with the lowest validation loss, using
    measured entries only, and averaged over folds. With several
    ``model_seeds`` or ``fold_seeds`` the cross-validation is repeated for
    every combination and the scores are averaged. ``tuning.metric`` is maximised.
    """

    def __init__(self, workflow: MetDeeCINE):
        self.workflow = workflow
        self.config = workflow.config.tuning
        if self.config is None:
            raise ValueError("the configuration has no 'tuning' section")
        self.data = workflow.dataset()
        self.fold_sets = [workflow.folds(self.data, seed=seed) for seed in self.config.fold_seeds or [None]]
        self.model_seeds = self.config.model_seeds or [workflow.config.training.seed]

    def suggest(self, trial: optuna.Trial) -> ModelConfig:
        space = self.config.search_space
        low, high = space.lambda_range
        values = {"loss": trial.suggest_categorical("loss", space.loss),
                  "activation": trial.suggest_categorical("activation", space.activation),
                  "n_layers": trial.suggest_categorical("n_layers", space.n_layers)}
        for name in PARAMETERS[3:]:
            values[name] = trial.suggest_float(name, low, high, log=True)
        return ModelConfig(**values)

    def objective(self, trial: optuna.Trial) -> float:
        model_config = self.suggest(trial)
        base = self.workflow.config
        trainer = Trainer(model_config, base.training, base.runtime.device)
        model = self.workflow.new_model(model_config)
        scores = []
        for folds in self.fold_sets:
            for seed in self.model_seeds:
                torch.manual_seed(seed)
                results = self.workflow.cross_validate(model, self.data, folds, trainer, self.config.max_epochs)
                scores.append(pd.DataFrame([metrics.summary(r.prediction, r.target) for r in results]).mean())
        mean = pd.DataFrame(scores).mean()
        for name, value in mean.items():
            trial.set_user_attr(name, float(value))
        return float(mean[self.config.metric])

    def run(self, output_dir: str | Path) -> optuna.Study:
        """Run the study and write ``trials.csv`` and ``best_model.yaml`` (a ``model`` section)."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        sampler = optuna.samplers.TPESampler(seed=self.config.sampler_seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        if self.config.first_trial:
            study.enqueue_trial(self.config.first_trial)
        study.optimize(self.objective, n_trials=self.config.n_trials)
        study.trials_dataframe().to_csv(output_dir / "trials.csv", index=False)
        best = {name: study.best_params[name] for name in PARAMETERS}
        with open(output_dir / "best_model.yaml", "w", encoding="utf-8") as handle:
            yaml.safe_dump({"model": best}, handle, sort_keys=False)
        return study
