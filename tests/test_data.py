"""Tables, imputation, sample pairs, cross-validation folds and probes."""
import numpy as np
import pandas as pd
import pytest
import yaml

from metdeecine import Config, MetDeeCINE, SampleSelection, Standardizer
from metdeecine.config import ConfigError

from conftest import write_dataset


def test_nodes_follow_the_reaction_file_and_table_order(patients):
    workflow = MetDeeCINE(Config.from_yaml(patients))
    assert workflow.tables.conditions == ["T", "N"]
    assert workflow.nodes.enzymes == ["E1", "E2", "E3"]
    assert workflow.nodes.metabolites == ["M1", "M2", "M3", "M4"]
    assert workflow.enzyme_mask.tolist() == [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1]]


def test_identifiers_are_stripped_and_must_be_unique(tmp_path):
    a = pd.DataFrame([[1.0, 3.0], [1.0, 2.0]], index=["E1", " M1  "], columns=["a1", "a2"])
    b = pd.DataFrame([[2.0, 5.0], [4.0, 8.0]], index=["E1", " M1  "], columns=["b1", "b2"])
    workflow = MetDeeCINE(Config.from_yaml(write_dataset(tmp_path / "stripped", {"A": a, "B": b}, ["E1:M1"])))
    assert workflow.nodes.metabolites == ["M1"] and workflow.enzyme_mask.tolist() == [[1]]
    a.index = b.index = ["M1", "M1 "]
    with pytest.raises(ValueError, match="unique"):
        MetDeeCINE(Config.from_yaml(write_dataset(tmp_path / "repeated", {"A": a, "B": b}, ["E1:M1"])))


def test_enzymes_are_imputed_and_metabolites_are_not(patients):
    workflow = MetDeeCINE(Config.from_yaml(patients))
    data = workflow.dataset()
    tumour = workflow.tables.frames[0]
    expected = np.log(tumour["E2"].mean()) - np.log(tumour.loc["P1_T", "E2"])
    pair = np.flatnonzero((data.first == 2) & (data.second == 0))[0]
    assert data.enzyme_change[pair, 1] == pytest.approx(expected)
    assert not np.isnan(data.enzyme_change).any()
    assert np.isnan(data.metabolite_change[pair, 0])
    with_normal = (data.condition[data.first] == 1) | (data.condition[data.second] == 1)
    assert np.isnan(data.metabolite_change[with_normal, 2]).all()
    assert not np.isnan(data.metabolite_change[~with_normal, 2]).any()


def test_enzyme_missing_in_a_whole_condition_gets_the_overall_mean(tmp_path):
    a = pd.DataFrame([[1.0, 3.0], [1.0, 2.0]], index=["E1", "M1"], columns=["a1", "a2"])
    b = pd.DataFrame([[np.nan, np.nan], [4.0, 8.0]], index=["E1", "M1"], columns=["b1", "b2"])
    workflow = MetDeeCINE(Config.from_yaml(write_dataset(tmp_path, {"A": a, "B": b}, ["E1:M1"])))
    data = workflow.dataset()
    pair = np.flatnonzero((data.first == 2) & (data.second == 0))[0]
    assert data.enzyme_change[pair, 0] == pytest.approx(np.log(2.0) - np.log(1.0))


def test_pairs_are_ordered_and_exclude_the_same_condition(patients):
    config = Config.from_yaml(patients)
    config.preprocessing.within_condition_pairs = False
    data = MetDeeCINE(config).dataset()
    assert data.n_pairs == 2 * 8 * 4
    assert (data.condition[data.first] != data.condition[data.second]).all()
    forward = set(zip(data.first.tolist(), data.second.tolist()))
    assert forward == {(j, i) for i, j in forward}
    np.testing.assert_allclose(data.enzyme_change[0], -data.enzyme_change[np.flatnonzero(
        (data.first == data.second[0]) & (data.second == data.first[0]))[0]])


def test_within_condition_pairs_and_copies_of_a_sample(patients):
    workflow = MetDeeCINE(Config.from_yaml(patients))
    assert workflow.dataset().n_pairs == 12 * 11
    selection = SampleSelection([np.array([0, 0, 1, 5]), np.array([2, 2])])
    data = workflow.dataset(selection)
    assert (data.sample[data.first] != data.sample[data.second]).all()
    assert data.n_pairs == 6 * 5 - 2 - 2


def test_condition_folds_hold_out_every_pair_of_the_condition(tmp_path):
    rng = np.random.default_rng(0)
    tables = {name: pd.DataFrame(rng.lognormal(size=(2, 3)), index=["E1", "M1"],
                                 columns=[f"{name}{i}" for i in range(3)]) for name in "ABC"}
    data = MetDeeCINE(Config.from_yaml(write_dataset(tmp_path, tables, ["E1:M1"]))).dataset()
    folds = data.condition_folds()
    assert len(folds) == 3
    first, second = data.condition[data.first], data.condition[data.second]
    for index, fold in enumerate(folds):
        assert np.array_equal(fold.validation, (first == index) | (second == index))
        assert np.array_equal(fold.train, ~fold.validation)


def test_probes_are_differences_of_condition_means(patients):
    workflow = MetDeeCINE(Config.from_yaml(patients))
    data = workflow.dataset()
    tumour, normal = (frame[["E1", "E2", "E3"]] for frame in workflow.tables.frames)
    expected = np.log(tumour.fillna(tumour.mean()).mean()) - np.log(normal.mean())
    probes = data.probes("all")
    np.testing.assert_allclose(probes[0], expected)
    np.testing.assert_allclose(probes[1], -expected)
    np.testing.assert_allclose(data.probes([["N", "T"]]), [-expected])


def test_standardisation_statistics():
    x = np.random.default_rng(0).normal(3.0, 2.0, size=(50, 4))
    standardizer = Standardizer.fit(x)
    np.testing.assert_allclose(standardizer.mean, x.mean(axis=0))
    np.testing.assert_allclose(standardizer.scale, x.std(axis=0))
    np.testing.assert_allclose(standardizer.transform(x).std(axis=0), 1.0)


def test_final_epochs_follow_the_stopping_epochs(patients):
    workflow = MetDeeCINE(Config.from_yaml(patients))
    trained = workflow.train()
    stops = trained.folds["stop_epoch"]
    assert trained.final_epochs == int(np.floor(stops.mean() - workflow.config.training.patience))
    assert trained.ccc.shape == (3, 4)


def test_configuration_is_checked(patients):
    text = patients.read_text()
    patients.write_text(text.replace("batch_size: 4", "batch_size: 4\n  optimizer: sgd"))
    with pytest.raises(ConfigError, match="unknown key"):
        Config.from_yaml(patients)
    patients.write_text(text.replace("  seed: 0\n", ""))
    with pytest.raises(ConfigError, match="training.seed is required"):
        Config.from_yaml(patients)
    patients.write_text(text.replace("  groups: groups.csv\n", ""))
    with pytest.raises(ConfigError, match="data.groups"):
        Config.from_yaml(patients)


def edit(path, changes):
    """Set ``{"section.key": value}`` or ``{"section": mapping}`` in a configuration file."""
    values = yaml.safe_load(path.read_text())
    for key, value in changes.items():
        section, _, name = key.partition(".")
        if name:
            values.setdefault(section, {})[name] = value
        else:
            values[section] = value
    path.write_text(yaml.safe_dump(values, sort_keys=False))
    return path


def test_numbers_written_as_text_are_converted_and_wrong_types_are_rejected(patients):
    text = patients.read_text()
    patients.write_text(text.replace("lambda_other_pairs: 0.001", "lambda_other_pairs: 1e-3"))
    assert yaml.safe_load(patients.read_text())["model"]["lambda_other_pairs"] == "1e-3"
    assert Config.from_yaml(patients).model.lambda_other_pairs == 0.001
    for changes, message in [({"model.n_layers": "two"}, "model.n_layers must be an integer"),
                             ({"training.batch_size": 4.5}, "training.batch_size must be an integer"),
                             ({"model.lambda_other_pairs": "small"}, "model.lambda_other_pairs must be a number"),
                             ({"preprocessing.within_condition_pairs": "yes"}, "must be of type bool"),
                             ({"data.ghost_exclude": "M9"}, "data.ghost_exclude must be a list")]:
        patients.write_text(text)
        with pytest.raises(ConfigError, match=message):
            Config.from_yaml(edit(patients, changes))


def test_settings_that_would_be_ignored_are_rejected(patients):
    text = patients.read_text()
    bootstrap = {"n_replicates": 2, "unit": "group", "resample_seed": 0, "model_seed": 0, "condition_order": ["T", "N"]}
    tuning = {"n_trials": 1, "metric": "r2", "max_epochs": 5, "sampler_seed": 0, "fold_seeds": [1, 2],
              "search_space": {"n_layers": [1], "activation": ["tanh"], "loss": ["mae"], "lambda_range": [1e-6, 1e-2]}}
    fold_file = {"unit": "group", "fold_file": "folds.csv"}
    for changes, message in [({"data.ghost_exclude": ["M9"]}, "ghost_exclude"),
                             ({"cross_validation.fold_file": "folds.csv"}, "cannot be combined with fold_file"),
                             ({"cross_validation.unit": "condition"}, "unit 'group' only"),
                             ({"bootstrap": bootstrap}, "condition_order"),
                             ({"cross_validation": fold_file, "tuning": tuning}, "tuning.fold_seeds")]:
        patients.write_text(text)
        with pytest.raises(ConfigError, match=message):
            Config.from_yaml(edit(patients, changes))
    patients.write_text(text)
    workflow = MetDeeCINE(Config.from_yaml(edit(patients, {"cross_validation.n_folds": 9})))
    with pytest.raises(ValueError, match="9 folds were requested for 8 group"):
        workflow.folds(workflow.dataset())
