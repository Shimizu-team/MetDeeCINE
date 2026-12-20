"""Bootstrap resampling, group-wise folds and the bootstrap workflow."""
import numpy as np
import pandas as pd
import pytest

from metdeecine import Bootstrap, Config, MetDeeCINE, Resampler, SampleLabels, Standardizer, assign_group_folds

BOOTSTRAP = "bootstrap:\n  n_replicates: 3\n  unit: group\n  resample_seed: 1000\n  model_seed: 5\n"


@pytest.fixture
def workflow(patients) -> MetDeeCINE:
    return MetDeeCINE(Config.from_yaml(patients))


def test_sample_resampling_is_deterministic_and_keeps_condition_sizes(workflow):
    resampler = Resampler(workflow.tables, "sample")
    first, again, other = resampler.draw(7), resampler.draw(7), resampler.draw(8)
    for a, b in zip(first.rows, again.rows):
        assert np.array_equal(a, b)
    assert any(not np.array_equal(a, b) for a, b in zip(first.rows, other.rows))
    assert [len(rows) for rows in first.rows] == [8, 4]
    assert first.rows[0].max() < 8 and first.rows[1].max() < 4
    assert len(set(first.rows[0])) < 8


def test_condition_order_only_changes_which_numbers_a_condition_receives(workflow):
    default = Resampler(workflow.tables, "sample").draw(3)
    reordered = Resampler(workflow.tables, "sample", condition_order=["N", "T"]).draw(3)
    assert [len(rows) for rows in reordered.rows] == [8, 4]
    assert not all(np.array_equal(a, b) for a, b in zip(default.rows, reordered.rows))
    rng = np.random.default_rng(3)
    normal = np.sort(rng.choice(np.arange(4), size=4, replace=True))
    tumour = np.sort(rng.choice(np.arange(8), size=8, replace=True))
    assert np.array_equal(reordered.rows[0], tumour) and np.array_equal(reordered.rows[1], normal)


def test_group_resampling_draws_whole_groups(workflow):
    resampler = Resampler(workflow.tables, "group", workflow.groups)
    selection = resampler.draw(11)
    for a, b in zip(selection.rows, resampler.draw(11).rows):
        assert np.array_equal(a, b)
    tumour = pd.Series(workflow.groups.labels[0][selection.rows[0]]).value_counts()
    normal = pd.Series(workflow.groups.labels[1][selection.rows[1]]).value_counts()
    assert tumour.sum() == 8
    for patient, count in normal.items():
        assert tumour[patient] == count
    assert set(normal.index) == set(tumour.index) & {"P1", "P2", "P3", "P4"}


def test_groups_are_resampled_with_replacement(workflow):
    resampler = Resampler(workflow.tables, "group", workflow.groups)
    for seed in range(5):
        drawn = pd.Series(workflow.groups.labels[0][resampler.draw(seed).rows[0]]).value_counts()
        assert drawn.sum() == 8                 # as many patients as exist are drawn ...
        assert drawn.max() > 1 and len(drawn) < 8   # ... some of them more than once, others not at all


def test_unit_none_keeps_every_sample(workflow):
    selection = Resampler(workflow.tables, "none").draw(0)
    assert [rows.tolist() for rows in selection.rows] == [list(range(8)), list(range(4))]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_folds_never_split_a_group(workflow, seed):
    selection = Resampler(workflow.tables, "group", workflow.groups).draw(seed)
    data = workflow.dataset(selection)
    groups = workflow.groups.of(selection)
    folds = workflow.folds(data)
    assert len(folds) == 2
    for fold in folds:
        training = set(groups[data.first[fold.train]]) | set(groups[data.second[fold.train]])
        validation = set(groups[data.first[fold.validation]]) | set(groups[data.second[fold.validation]])
        assert training and validation and not training & validation
        assert not (fold.train & fold.validation).any()
    assert (data.sample[data.first] != data.sample[data.second]).all()


def test_group_fold_assignment_is_balanced_and_deterministic():
    groups = np.array(["a", "a", "b", "b", "c", "d", "e", "f", "g", "h"], dtype=object)
    conditions = np.array([0, 1, 0, 1, 0, 0, 0, 0, 0, 0])
    folds = assign_group_folds(groups, conditions, n_folds=2, seed=5)
    assert np.array_equal(folds, assign_group_folds(groups, conditions, n_folds=2, seed=5))
    fold_of = dict(zip(groups, folds))
    assert fold_of["a"] != fold_of["b"]
    assert sorted(np.bincount([fold_of[g] for g in "cdefgh"]).tolist()) == [3, 3]
    assert all(folds[i] == fold_of[group] for i, group in enumerate(groups))


def test_fold_file_is_used_as_given(patients):
    folds = pd.DataFrame({"group": [f"P{i}" for i in range(1, 9)], "fold": [1, 1, 1, 2, 2, 2, 2, 1]})
    folds.to_csv(patients.parent / "folds.csv", index=False)
    patients.write_text(patients.read_text().replace("  n_folds: 2\n  seed: 0\n", "  fold_file: folds.csv\n"))
    workflow = MetDeeCINE(Config.from_yaml(patients))
    assert workflow.fold_labels.labels[0].tolist() == [1, 1, 1, 2, 2, 2, 2, 1]
    assert workflow.fold_labels.labels[1].tolist() == [1, 1, 1, 2]
    data = workflow.dataset()
    first_fold = workflow.folds(data)[0]
    labels = np.concatenate(workflow.fold_labels.labels)
    assert np.array_equal(first_fold.validation, (labels[data.first] == 1) & (labels[data.second] == 1))
    assert np.array_equal(first_fold.train, (labels[data.first] == 2) & (labels[data.second] == 2))


def test_sample_labels_require_every_sample(patients):
    workflow = MetDeeCINE(Config.from_yaml(patients))
    path = patients.parent / "groups.csv"
    path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError, match="no entry"):
        SampleLabels.read(path, workflow.tables, "group")


def test_bootstrap_replicates_are_reproducible_and_summarised(patients):
    patients.write_text(patients.read_text() + BOOTSTRAP)
    workflow = MetDeeCINE(Config.from_yaml(patients))
    bootstrap = Bootstrap(workflow)
    assert [bootstrap.seeds(k) for k in range(3)] == [(1000, 5), (1001, 6), (1002, 7)]
    output = patients.parent / "out"
    assert bootstrap.run(output, range(0, 2)) is None
    ensemble = bootstrap.run(output)
    assert ensemble.ccc.shape == (3, 3, 4)
    _, repeated = bootstrap.run_replicate(1)
    assert np.array_equal(repeated.ccc.to_numpy(), ensemble.ccc[1], equal_nan=True)
    mean = pd.read_csv(output / "ccc_mean.csv", index_col=0)
    np.testing.assert_allclose(mean.to_numpy(), np.nanmean(ensemble.ccc, axis=0))
    sd = pd.read_csv(output / "ccc_sd.csv", index_col=0)
    np.testing.assert_allclose(sd.to_numpy(), np.nanstd(ensemble.ccc, axis=0, ddof=1))
    table = pd.read_csv(output / "replicates.csv")
    assert table["model_seed"].tolist() == [5, 6, 7]
    assert (output / "ccc_sign_agreement.csv").exists()


def test_bootstrap_replicate_is_imputed_trained_and_probed_on_the_resampled_samples(patients, monkeypatch):
    patients.write_text(patients.read_text() + BOOTSTRAP)
    workflow = MetDeeCINE(Config.from_yaml(patients))
    bootstrap = Bootstrap(workflow)
    replicate = 2                               # a replicate that draws P3
    selection = bootstrap.selection(replicate)
    data = workflow.dataset(selection)

    # imputation: E2 is missing in P3_T (row 2) and is replaced by the mean of the drawn tumour samples
    enzyme = workflow.tables.frames[0]["E2"]
    drawn = enzyme.iloc[selection.rows[0]]
    assert drawn.isna().any() and drawn.mean() != enzyme.mean()
    missing, other = np.flatnonzero(data.sample == 2)[0], np.flatnonzero(data.sample != 2)[0]
    pair = np.flatnonzero((data.first == missing) & (data.second == other))[0]
    assert data.condition[other] == 0
    assert data.enzyme_change[pair, 1] == pytest.approx(np.log(drawn.mean()) - np.log(enzyme.iloc[data.sample[other]]))

    # training: the final model is fitted to the pairs of the drawn samples, with the seed of the replicate
    fitted, fit = [], workflow.trainer.fit
    monkeypatch.setattr(workflow.trainer, "fit", lambda model, x, y, n: fitted.append((x, y)) or fit(model, x, y, n))
    _, trained = bootstrap.run_replicate(replicate)
    (x, y), = fitted
    np.testing.assert_array_equal(x, Standardizer.fit(data.enzyme_change).transform(data.enzyme_change))
    np.testing.assert_array_equal(y, data.metabolite_change)
    assert trained.seed == bootstrap.seeds(replicate)[1] == 5 + replicate

    # CCC inference: the probes are the condition means of the drawn samples
    assert np.array_equal(trained.ccc.to_numpy(), workflow.infer(trained, data).to_numpy(), equal_nan=True)
    assert not np.array_equal(trained.ccc.to_numpy(), workflow.infer(trained).to_numpy(), equal_nan=True)


def test_stored_replicates_are_reused_only_with_the_same_settings(patients):
    patients.write_text(patients.read_text() + BOOTSTRAP)
    config = Config.from_yaml(patients)
    bootstrap, output = Bootstrap(MetDeeCINE(config)), patients.parent / "out"
    assert bootstrap.run(output, range(1, 1)) is None           # an empty range runs nothing
    assert not list((output / "replicates").glob("0*"))
    bootstrap.run(output, range(0, 1))
    with pytest.raises(ValueError, match="between 0 and 2"):
        bootstrap.run(output, range(2, 4))
    config.bootstrap.n_replicates = 5                           # more replicates may be added
    Bootstrap(MetDeeCINE(config)).check_store(output)
    config.model.n_layers = 2
    with pytest.raises(ValueError, match="other settings .model.n_layers."):
        Bootstrap(MetDeeCINE(config)).run(output)
