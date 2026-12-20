"""Repeated training on resampled samples (bootstrap) or with different seeds only."""
from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .ccc import CCCEnsemble
from .data import SampleSelection
from .pipeline import MetDeeCINE, TrainedModel
from .resampling import Resampler

logger = logging.getLogger(__name__)


class Bootstrap:
    """Runs the replicates of ``config.bootstrap`` and summarises their CCC matrices.

    Replicate k resamples with seed ``resample_seed + k`` and trains with seed
    ``model_seed + k`` (``model_seed`` if ``vary_model_seed`` is false).
    Resampling precedes the formation of fold changes, and imputation, sample
    pairs, standardisation, cross-validation, final training and CCC inference
    are all repeated on the resampled samples.

    The settings that determine a replicate are stored with the replicates
    (``replicates/settings.json``); stored replicates are reused only if these
    settings are those of the current configuration.
    """

    def __init__(self, workflow: MetDeeCINE):
        self.workflow = workflow
        self.config = workflow.config.bootstrap
        if self.config is None:
            raise ValueError("the configuration has no 'bootstrap' section")
        self.resampler = Resampler(workflow.tables, self.config.unit, workflow.groups,
                                   self.config.condition_order)

    def seeds(self, replicate: int) -> tuple[int, int]:
        """Resampling seed and model seed of a replicate."""
        c = self.config
        return c.resample_seed + replicate, c.model_seed + (replicate if c.vary_model_seed else 0)

    def selection(self, replicate: int) -> SampleSelection:
        return self.resampler.draw(self.seeds(replicate)[0])

    def run_replicate(self, replicate: int) -> tuple[SampleSelection, TrainedModel]:
        selection = self.selection(replicate)
        return selection, self.workflow.train(seed=self.seeds(replicate)[1], selection=selection)

    def settings(self) -> dict:
        """The settings that determine replicate k: the configuration without the keys that do not affect it."""
        settings = dataclasses.asdict(self.workflow.config)
        for key in ("output", "base_dir", "tuning", "holdout"):
            settings.pop(key)
        settings["training"].pop("seed")
        settings["bootstrap"].pop("n_replicates")
        return json.loads(json.dumps(settings))

    def check_store(self, output_dir: str | Path) -> None:
        """Raise an error if ``output_dir`` holds replicates that were produced with other settings."""
        store = Path(output_dir) / "replicates"
        record = store / "settings.json"
        current = self.settings()
        if record.exists():
            with open(record, encoding="utf-8") as handle:
                stored = json.load(handle)
            differing = sorted(f"{section}.{key}" for section in current for key in current[section]
                               if stored.get(section, {}).get(key) != current[section][key])
            reason = f"with other settings ({', '.join(differing)})" if stored != current else None
        else:
            reason = "without a record of their settings" if any(store.glob("*.json")) else None
        if reason:
            raise ValueError(f"{store} holds replicates that were produced {reason}; "
                             "use another output directory or remove these replicates")

    def run(self, output_dir: str | Path, replicates: range | None = None) -> CCCEnsemble | None:
        """Run the given replicates (default: all), skipping those already stored in ``output_dir``.

        Returns the ensemble once every replicate of the configuration is present, otherwise None.
        """
        numbers = range(self.config.n_replicates) if replicates is None else replicates
        if len(numbers) and not (0 <= numbers[0] and numbers[-1] < self.config.n_replicates):
            raise ValueError(f"replicates must lie between 0 and {self.config.n_replicates - 1}")
        self.check_store(output_dir)
        store = Path(output_dir) / "replicates"
        store.mkdir(parents=True, exist_ok=True)
        with open(store / "settings.json", "w", encoding="utf-8") as handle:
            json.dump(self.settings(), handle, indent=1)
        names = self.workflow.tables.sample_names()
        for replicate in numbers:
            if (store / f"{replicate:04d}.json").exists():
                continue
            selection, trained = self.run_replicate(replicate)
            resample_seed, model_seed = self.seeds(replicate)
            record = {
                "replicate": replicate, "resample_seed": resample_seed, "model_seed": model_seed,
                "final_epochs": trained.final_epochs, "stop_epochs": trained.folds["stop_epoch"].tolist(),
                **{f"validation_{key}": float(trained.folds[key].mean()) for key in ("r2", "pcc", "mse")},
                "samples": {condition: [names[i][row] for row in rows]
                            for i, (condition, rows) in enumerate(zip(self.workflow.tables.conditions,
                                                                      selection.rows))},
            }
            np.save(store / f"{replicate:04d}.npy", trained.ccc.to_numpy())
            with open(store / f"{replicate:04d}.json", "w", encoding="utf-8") as handle:
                json.dump(record, handle, indent=1)
            logger.info("replicate %d: final model %d epochs", replicate, trained.final_epochs)
        return self.summarise(output_dir)

    def summarise(self, output_dir: str | Path) -> CCCEnsemble | None:
        """Write mean, SD and sign agreement rate of the CCCs, and a table of the replicates."""
        output_dir = Path(output_dir)
        store = output_dir / "replicates"
        numbers = range(self.config.n_replicates)
        if not all((store / f"{k:04d}.json").exists() for k in numbers):
            return None
        self.check_store(output_dir)
        nodes = self.workflow.nodes
        ensemble = CCCEnsemble(np.stack([np.load(store / f"{k:04d}.npy") for k in numbers]),
                               nodes.enzymes, nodes.metabolites)
        ensemble.mean().to_csv(output_dir / "ccc_mean.csv")
        ensemble.sd().to_csv(output_dir / "ccc_sd.csv")
        ensemble.sign_agreement().to_csv(output_dir / "ccc_sign_agreement.csv")
        records = []
        for k in numbers:
            with open(store / f"{k:04d}.json", encoding="utf-8") as handle:
                record = json.load(handle)
            record.pop("samples")
            record["stop_epochs"] = " ".join(str(epoch) for epoch in record["stop_epochs"])
            records.append(record)
        pd.DataFrame(records).to_csv(output_dir / "replicates.csv", index=False)
        return ensemble
