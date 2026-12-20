"""Held-out groups: excluded from every training step and predicted by the final model."""
import numpy as np
import pandas as pd
import pytest
import yaml

from metdeecine import Config, MetDeeCINE, Standardizer
from metdeecine.cli import main
from metdeecine.config import ConfigError

HELD_OUT = ["P1", "P3"]


def with_sections(path, **sections):
    path.write_text(path.read_text() + yaml.safe_dump(sections))
    return path


@pytest.fixture
def workflow(patients) -> MetDeeCINE:
    return MetDeeCINE(Config.from_yaml(with_sections(patients, holdout={"groups": HELD_OUT})))


def test_held_out_groups_take_no_part_in_training(workflow, patients, tmp_path):
    data = workflow.dataset()
    groups = workflow.groups.of(data.selection)
    assert set(groups) == {"P2", "P4", "P5", "P6", "P7", "P8"}
    assert data.n_pairs == 8 * 7
    trained = workflow.train()
    np.testing.assert_array_equal(trained.standardizer.mean, Standardizer.fit(data.enzyme_change).mean)

    directory = tmp_path / "without_held_out"
    directory.mkdir()
    for name in ("T", "N"):
        table = pd.read_csv(patients.parent / f"tbl_{name}.csv", index_col=0)
        table.drop(columns=[c for c in table.columns if c.split("_")[0] in HELD_OUT]).to_csv(
            directory / f"tbl_{name}.csv")
    labels = pd.read_csv(patients.parent / "groups.csv")
    labels[~labels["group"].isin(HELD_OUT)].to_csv(directory / "groups.csv", index=False)
    (directory / "reactions.txt").write_text((patients.parent / "reactions.txt").read_text())
    values = yaml.safe_load(patients.read_text())
    del values["holdout"]
    (directory / "config.yaml").write_text(yaml.safe_dump(values))
    reduced = MetDeeCINE(Config.from_yaml(directory / "config.yaml")).train()
    np.testing.assert_array_equal(trained.ccc.to_numpy(), reduced.ccc.to_numpy())
    assert reduced.holdout is None


def test_pairs_of_held_out_samples_are_predicted_with_training_statistics(workflow, patients):
    training = workflow.dataset()
    trained = workflow.train()
    table = trained.holdout
    samples = ["P1_T", "P3_T", "P1_N", "P3_N"]
    assert set(table["first"]) == set(samples) == set(table["second"])

    levels = pd.concat([pd.read_csv(patients.parent / f"tbl_{name}.csv", index_col=0) for name in ("T", "N")],
                       axis=1)
    assert np.isnan(levels.loc["E2", "P3_T"])
    tumour_training = [f"P{i}_T" for i in (2, 4, 5, 6, 7, 8)]
    levels.loc["E2", "P3_T"] = levels.loc["E2", tumour_training].mean()
    np.testing.assert_allclose(training.enzyme_level_means.loc[0, "E2"], levels.loc["E2", "P3_T"])
    log_levels = np.log(levels)
    enzymes, n_rows = ["E1", "E2", "E3"], 0
    for first in samples:
        for second in samples:
            if first == second:
                continue
            x = (log_levels.loc[enzymes, first] - log_levels.loc[enzymes, second]).to_numpy()[None]
            expected = workflow.trainer.predict(trained.model, trained.standardizer.transform(x))[0]
            rows = table[(table["first"] == first) & (table["second"] == second)].set_index("metabolite")
            measured = (log_levels[first] - log_levels[second]).reindex(trained.metabolites)
            assert list(rows.index) == list(measured.dropna().index)
            np.testing.assert_allclose(rows["measured"], measured.dropna())
            np.testing.assert_allclose(rows["predicted"], pd.Series(expected, trained.metabolites)[rows.index],
                                       rtol=1e-6)
            n_rows += len(rows)
    assert n_rows == len(table) > 0


def test_train_command_writes_the_predictions(patients):
    text = patients.read_text()
    main(["train", "--config", str(with_sections(patients, holdout={"groups": HELD_OUT}))])
    path = patients.parent / "out" / "holdout_predictions.csv"
    table = pd.read_csv(path)
    assert list(table.columns) == ["first", "second", "metabolite", "measured", "predicted"]
    assert table.notna().all().all()

    path.unlink()
    patients.write_text(text)
    main(["train", "--config", str(with_sections(patients, holdout={"groups": ["P5"]}))])
    assert not path.exists()


def test_holdout_is_validated(patients):
    text = patients.read_text()
    with pytest.raises(ValueError, match="unknown group"):
        MetDeeCINE(Config.from_yaml(with_sections(patients, holdout={"groups": ["P1", "P99"]})))
    patients.write_text(text)
    bootstrap = {"n_replicates": 2, "unit": "group", "resample_seed": 0, "model_seed": 0}
    with pytest.raises(ConfigError, match="cannot be combined"):
        Config.from_yaml(with_sections(patients, holdout={"groups": ["P1"]}, bootstrap=bootstrap))
    patients.write_text(text.replace("  groups: groups.csv\n", "").replace(
        "  unit: group\n  n_folds: 2\n  seed: 0\n", "  unit: condition\n"))
    with pytest.raises(ConfigError, match="data.groups is required"):
        Config.from_yaml(with_sections(patients, holdout={"groups": ["P1"]}))
