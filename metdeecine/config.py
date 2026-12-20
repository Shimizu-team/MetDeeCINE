"""Run configuration: one YAML file per run, parsed into typed sections."""
from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ACTIVATIONS = ("tanh", "relu", "elu", "swish", "mish")
LOSSES = ("mae", "mse")
TRANSFORMS = ("log", "none")
STANDARDIZATIONS = ("none", "all_pairs", "training_pairs")
CV_UNITS = ("condition", "group")
BOOTSTRAP_UNITS = ("sample", "group", "none")
TUNING_METRICS = ("pcc", "r2")


class ConfigError(ValueError):
    """Raised when a configuration file is incomplete or inconsistent."""


def _check(value, allowed, name):
    if value not in allowed:
        raise ConfigError(f"{name} must be one of {list(allowed)}, got {value!r}")


@dataclass
class ConditionConfig:
    """One experimental condition and its abundance table."""
    name: str
    table: str


@dataclass
class DataConfig:
    """Input files and the definition of the nodes."""
    directory: str
    conditions: list[ConditionConfig]
    reactions: str
    groups: str | None = None
    ghost_nodes: bool = False
    ghost_exclude: list[str] = field(default_factory=list)

    def __post_init__(self):
        names = [c.name for c in self.conditions]
        if len(names) < 2 or len(set(names)) != len(names):
            raise ConfigError("data.conditions needs at least two conditions with unique names")
        if self.ghost_exclude and not self.ghost_nodes:
            raise ConfigError("data.ghost_exclude applies only with data.ghost_nodes: true")


@dataclass
class PreprocessingConfig:
    """How sample pairs and their fold changes are formed."""
    transform: str
    within_condition_pairs: bool
    standardization: str

    def __post_init__(self):
        _check(self.transform, TRANSFORMS, "preprocessing.transform")
        _check(self.standardization, STANDARDIZATIONS, "preprocessing.standardization")


@dataclass
class ModelConfig:
    """MiGNN architecture, loss and regularisation weights."""
    n_layers: int
    activation: str
    loss: str
    lambda_enzyme_metabolite: float
    lambda_reaction_sharing: float
    lambda_other_pairs: float

    def __post_init__(self):
        _check(self.activation, ACTIVATIONS, "model.activation")
        _check(self.loss, LOSSES, "model.loss")
        if self.n_layers < 1:
            raise ConfigError("model.n_layers must be at least 1")


@dataclass
class TrainingConfig:
    """Optimisation settings."""
    batch_size: int
    max_epochs: int
    seed: int
    patience: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2


@dataclass
class CrossValidationConfig:
    """Cross-validation used to choose the number of epochs of the final model."""
    unit: str
    n_folds: int | None = None
    seed: int | None = None
    stratify_paired: bool | None = None
    fold_file: str | None = None

    def __post_init__(self):
        _check(self.unit, CV_UNITS, "cross_validation.unit")
        random_folds = (self.n_folds, self.seed, self.stratify_paired)
        given = [value is not None for value in random_folds]
        if self.unit == "condition" and (self.fold_file or any(given)):
            raise ConfigError("cross_validation: n_folds, seed, stratify_paired and fold_file apply to "
                              "unit 'group' only")
        if self.fold_file and any(given):
            raise ConfigError("cross_validation: n_folds, seed and stratify_paired cannot be combined with fold_file")
        if self.unit == "group" and not self.fold_file and not all(given[:2]):
            raise ConfigError("cross_validation: unit 'group' needs n_folds and seed, or fold_file")
        if self.n_folds is not None and self.n_folds < 2:
            raise ConfigError("cross_validation.n_folds must be at least 2")
        if self.stratify_paired is None:
            self.stratify_paired = True


@dataclass
class CCCConfig:
    """Condition pairs whose mean enzyme changes are used as probes."""
    condition_pairs: str | list[list[str]] = "all"

    def __post_init__(self):
        if isinstance(self.condition_pairs, str) and self.condition_pairs != "all":
            raise ConfigError("ccc.condition_pairs must be 'all' or a list of [condition, reference] pairs")


@dataclass
class BootstrapConfig:
    """Repeated training on resampled data."""
    n_replicates: int
    unit: str
    resample_seed: int
    model_seed: int
    vary_model_seed: bool = True
    condition_order: list[str] | None = None

    def __post_init__(self):
        _check(self.unit, BOOTSTRAP_UNITS, "bootstrap.unit")
        if self.condition_order is not None and self.unit != "sample":
            raise ConfigError("bootstrap.condition_order applies to unit 'sample' only")
        if self.n_replicates < 1:
            raise ConfigError("bootstrap.n_replicates must be at least 1")


@dataclass
class HoldoutConfig:
    """Groups that are left out of training and used to test the final model."""
    groups: list[str]

    def __post_init__(self):
        self.groups = [str(group) for group in self.groups]
        if not self.groups or len(set(self.groups)) != len(self.groups):
            raise ConfigError("holdout.groups must list at least one group, each of them once")


@dataclass
class SearchSpaceConfig:
    """Hyperparameter search space."""
    n_layers: list[int]
    activation: list[str]
    loss: list[str]
    lambda_range: list[float]

    def __post_init__(self):
        for value in self.activation:
            _check(value, ACTIVATIONS, "tuning.search_space.activation")
        for value in self.loss:
            _check(value, LOSSES, "tuning.search_space.loss")
        if len(self.lambda_range) != 2:
            raise ConfigError("tuning.search_space.lambda_range must be [low, high]")


@dataclass
class TuningConfig:
    """Hyperparameter optimisation with Optuna."""
    n_trials: int
    metric: str
    max_epochs: int
    sampler_seed: int
    search_space: SearchSpaceConfig
    model_seeds: list[int] | None = None
    fold_seeds: list[int] | None = None
    first_trial: dict | None = None

    def __post_init__(self):
        _check(self.metric, TUNING_METRICS, "tuning.metric")


@dataclass
class RuntimeConfig:
    """Computational settings."""
    threads: int
    device: str = "cpu"


@dataclass
class Config:
    """Complete configuration of a run."""
    data: DataConfig
    preprocessing: PreprocessingConfig
    model: ModelConfig
    training: TrainingConfig
    cross_validation: CrossValidationConfig
    runtime: RuntimeConfig
    output: str
    ccc: CCCConfig = field(default_factory=CCCConfig)
    holdout: HoldoutConfig | None = None
    bootstrap: BootstrapConfig | None = None
    tuning: TuningConfig | None = None
    base_dir: Path = Path(".")

    def __post_init__(self):
        names = [c.name for c in self.data.conditions]
        cv = self.cross_validation
        needs_groups = ((cv.unit == "group" and not cv.fold_file) or self.holdout
                        or (self.bootstrap and self.bootstrap.unit == "group"))
        if needs_groups and not self.data.groups:
            raise ConfigError("data.groups is required for group-wise cross-validation, bootstrap or holdout")
        if self.holdout and self.bootstrap:
            raise ConfigError("holdout cannot be combined with bootstrap")
        if self.tuning and self.tuning.fold_seeds and (cv.unit != "group" or cv.fold_file):
            raise ConfigError("tuning.fold_seeds applies only to group-wise cross-validation without fold_file")
        pairs = self.ccc.condition_pairs
        if pairs != "all":
            for pair in pairs:
                if len(pair) != 2 or pair[0] == pair[1] or not set(pair) <= set(names):
                    raise ConfigError(f"ccc.condition_pairs: invalid pair {pair}")
        order = self.bootstrap.condition_order if self.bootstrap else None
        if order is not None and sorted(order) != sorted(names):
            raise ConfigError("bootstrap.condition_order must list every condition exactly once")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        """Read a configuration file. Relative paths in it refer to its own directory."""
        path = Path(path)
        with open(path, encoding="utf-8") as handle:
            values = yaml.safe_load(handle)
        config = _build(cls, values, "config")
        config.base_dir = path.resolve().parent
        return config

    def path(self, *parts: str) -> Path:
        """Resolve a path given in the configuration file."""
        return self.base_dir.joinpath(*parts)

    def data_path(self, name: str) -> Path:
        """Resolve a file inside ``data.directory``."""
        return self.path(self.data.directory, name)

    @property
    def output_dir(self) -> Path:
        return self.path(self.output)


def _convert(value, hint, where: str):
    """Check ``value`` against the type hint of its key.

    Numbers written as text are converted (YAML reads ``1e-3`` as text); any other mismatch is an error.
    """
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        for arg in args:
            if arg is not type(None):
                try:
                    return _convert(value, arg, where)
                except ConfigError as error:
                    failure = error
        raise failure
    if dataclasses.is_dataclass(hint):
        return _build(hint, value, where)
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{where} must be a list, got {value!r}")
        return [_convert(item, args[0], f"{where}[{i}]") for i, item in enumerate(value)]
    if hint in (int, float):
        if isinstance(value, str):
            try:
                value = hint(value)
            except ValueError:
                pass
        valid = (int,) if hint is int else (int, float)
        if isinstance(value, bool) or not isinstance(value, valid):
            raise ConfigError(f"{where} must be {'an integer' if hint is int else 'a number'}, got {value!r}")
        return value
    if hint is str and isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if not isinstance(value, hint):
        raise ConfigError(f"{where} must be of type {hint.__name__}, got {value!r}")
    return value


def _build(cls, values, where: str):
    """Create dataclass ``cls`` from a mapping, rejecting unknown and missing keys and wrong types."""
    if not isinstance(values, dict):
        raise ConfigError(f"{where}: expected a mapping")
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls) if f.name != "base_dir"}
    unknown = sorted(set(values) - set(fields), key=str)
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {unknown}")
    kwargs = {}
    for name, spec in fields.items():
        if name not in values:
            if spec.default is dataclasses.MISSING and spec.default_factory is dataclasses.MISSING:
                raise ConfigError(f"{where}.{name} is required")
            continue
        kwargs[name] = _convert(values[name], hints[name], f"{where}.{name}")
    return cls(**kwargs)
