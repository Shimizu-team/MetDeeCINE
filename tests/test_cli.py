"""Command-line entry points on the synthetic dataset."""
import numpy as np
import pandas as pd
import pytest
import yaml

from metdeecine.cli import main


def test_train_then_infer_from_saved_weights(patients):
    output = patients.parent / "out"
    main(["train", "--config", str(patients)])
    trained = pd.read_csv(output / "ccc.csv", index_col=0)
    folds = pd.read_csv(output / "cross_validation.csv")
    assert list(folds.columns) == ["fold", "n_training_pairs", "n_validation_pairs", "stop_epoch",
                                   "validation_loss", "r2", "pcc", "mse"]
    written = (output / "ccc.csv").read_bytes()
    main(["infer", "--config", str(patients), "--weights", str(output / "model.pt")])
    inferred = pd.read_csv(output / "ccc_inferred.csv", index_col=0)
    np.testing.assert_array_equal(inferred.to_numpy(), trained.to_numpy())
    assert (output / "ccc.csv").read_bytes() == written


def test_sections_are_checked_before_output_is_written(patients):
    pytest.importorskip("optuna")
    for command in ("bootstrap", "tune"):
        with pytest.raises(ValueError, match="section"):
            main([command, "--config", str(patients)])
    assert not (patients.parent / "out").exists()


def test_tune_writes_trials_and_best_model(patients):
    pytest.importorskip("optuna")
    first = {"loss": "mse", "activation": "elu", "n_layers": 2, "lambda_enzyme_metabolite": 1e-4,
             "lambda_other_pairs": 1e-3, "lambda_reaction_sharing": 1e-5}
    tuning = {"n_trials": 2, "metric": "r2", "max_epochs": 6, "sampler_seed": 0, "model_seeds": [0, 1],
              "fold_seeds": [1, 2], "first_trial": first,
              "search_space": {"n_layers": [1, 2], "activation": ["tanh", "elu"], "loss": ["mse", "mae"],
                               "lambda_range": [1e-6, 1e-2]}}
    patients.write_text(patients.read_text() + yaml.safe_dump({"tuning": tuning}))
    main(["tune", "--config", str(patients)])
    output = patients.parent / "out"
    trials = pd.read_csv(output / "trials.csv")
    assert len(trials) == 2
    assert trials.loc[0, "params_activation"] == "elu" and trials.loc[0, "params_n_layers"] == 2
    assert {"user_attrs_r2", "user_attrs_pcc", "user_attrs_mse"} <= set(trials.columns)
    assert trials["value"].tolist() == trials["user_attrs_r2"].tolist()
    best = yaml.safe_load((output / "best_model.yaml").read_text())["model"]
    assert set(best) == set(first)
