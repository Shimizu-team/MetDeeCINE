"""The bundled example reproduces the model and the CCC matrix obtained with the code used for the paper.

``data/uematsu2022_reference_ccc.csv`` was produced by that code with the settings of
``configs/uematsu2022.yaml`` (seed 61, one thread).
"""
import platform

import numpy as np
import pandas as pd
import pytest
import sklearn
import torch

from metdeecine import Config, MetDeeCINE

from conftest import DATA, ROOT

WEIGHTS = ROOT / "input" / "Uematsu_2022" / "pretrained_weight.pth"
INSTALLED = {"torch": torch.__version__.split("+")[0], "numpy": np.__version__, "pandas": pd.__version__,
             "scikit-learn": sklearn.__version__}
PINNED = {"torch": "2.0.1", "numpy": "1.23.5", "pandas": "2.0.3", "scikit-learn": "1.3.0"}
REFERENCE_PLATFORM = INSTALLED == PINNED and (platform.system(), platform.machine()) == ("Linux", "x86_64")


@pytest.fixture(scope="module")
def reference() -> pd.DataFrame:
    table = pd.read_csv(DATA / "uematsu2022_reference_ccc.csv", index_col=0)
    table.index = table.index.astype(str)
    return table


def test_pretrained_weights_give_the_reference_ccc(example, reference):
    trained = example.load(WEIGHTS)
    assert trained.standardizer is not None
    ccc = example.infer(trained)
    assert list(ccc.index) == list(reference.index) and list(ccc.columns) == list(reference.columns)
    np.testing.assert_allclose(ccc.to_numpy(), reference.to_numpy(), rtol=0, atol=1e-4)


@pytest.mark.skipif(not REFERENCE_PLATFORM, reason="training is compared bit by bit only with the package versions "
                    "of requirements.txt on Linux x86-64; other versions and platforms round differently")
def test_training_reproduces_the_released_model_exactly(example, reference):
    trained, released = example.train(), example.load(WEIGHTS)
    assert trained.folds["stop_epoch"].tolist() == [87, 68, 113, 80] and trained.final_epochs == 77
    for name, weight in released.model.state_dict().items():
        assert torch.equal(trained.model.state_dict()[name], weight), name
    np.testing.assert_array_equal(trained.standardizer.mean, released.standardizer.mean)
    np.testing.assert_array_equal(trained.standardizer.scale, released.standardizer.scale)
    np.testing.assert_allclose(trained.ccc.to_numpy(), reference.to_numpy(), rtol=0, atol=1e-12)


def test_weights_are_rejected_when_the_configuration_states_another_architecture():
    config = Config.from_yaml(ROOT / "configs" / "uematsu2022.yaml")
    config.model.n_layers = 1
    with pytest.raises(ValueError, match="layer"):
        MetDeeCINE(config).load(WEIGHTS)


def test_weight_file_of_an_earlier_version_is_rejected(example, tmp_path):
    torch.save(example.load(WEIGHTS).model.state_dict(), tmp_path / "weights.pth")
    with pytest.raises(ValueError, match="earlier versions"):
        example.load(tmp_path / "weights.pth")
