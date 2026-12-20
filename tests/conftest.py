"""Shared fixtures: the bundled example and a small synthetic dataset."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from metdeecine import Config, MetDeeCINE

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="session")
def example() -> MetDeeCINE:
    """Workflow for the bundled obese mouse liver dataset."""
    return MetDeeCINE(Config.from_yaml(ROOT / "configs" / "uematsu2022.yaml"))


def write_dataset(directory: Path, tables: dict[str, pd.DataFrame], reactions: list[str],
                  groups: dict[str, str] | None = None, **sections) -> Path:
    """Write tables (identifiers x samples), a reaction file and a configuration; return the configuration path."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(directory / f"tbl_{name}.csv", index_label="ID")
    (directory / "reactions.txt").write_text("\n".join(reactions) + "\n")
    config = {
        "data": {"directory": ".", "reactions": "reactions.txt",
                 "conditions": [{"name": name, "table": f"tbl_{name}.csv"} for name in tables]},
        "preprocessing": {"transform": "log", "within_condition_pairs": False, "standardization": "all_pairs"},
        "model": {"n_layers": 1, "activation": "tanh", "loss": "mae", "lambda_enzyme_metabolite": 1e-3,
                  "lambda_reaction_sharing": 1e-3, "lambda_other_pairs": 1e-3},
        "training": {"batch_size": 4, "max_epochs": 12, "patience": 3, "seed": 0},
        "cross_validation": {"unit": "condition"},
        "runtime": {"threads": 1},
        "output": "out",
    }
    if groups is not None:
        pd.DataFrame({"sample": list(groups), "group": list(groups.values())}).to_csv(
            directory / "groups.csv", index=False)
        config["data"]["groups"] = "groups.csv"
    for section, values in sections.items():
        if isinstance(values, dict) and section in config:
            config[section].update(values)
        else:
            config[section] = values
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


@pytest.fixture
def patients(tmp_path) -> Path:
    """Two conditions (T: 8 patients, N: 4 of the same patients), 3 enzymes, 4 metabolites, some values missing.

    Configured like a paired-tissue cohort: pairs within a condition are formed and folds hold out patients.
    """
    rng = np.random.default_rng(0)
    identifiers = ["E1", "E2", "E3", "M1", "M2", "M3", "M4"]
    tumour = pd.DataFrame(rng.lognormal(size=(7, 8)), index=identifiers, columns=[f"P{i}_T" for i in range(1, 9)])
    normal = pd.DataFrame(rng.lognormal(size=(7, 4)), index=identifiers, columns=[f"P{i}_N" for i in range(1, 5)])
    tumour.loc["E2", "P3_T"] = np.nan
    tumour.loc["M1", ["P1_T", "P2_T"]] = np.nan
    normal.loc["M3"] = np.nan
    groups = {sample: sample.split("_")[0] for sample in list(tumour.columns) + list(normal.columns)}
    return write_dataset(tmp_path, {"T": tumour, "N": normal}, ["E1:M1 M2", "E2:M2 = M3 M9", "E3:M4"], groups,
                         preprocessing={"within_condition_pairs": True},
                         cross_validation={"unit": "group", "n_folds": 2, "seed": 0})
