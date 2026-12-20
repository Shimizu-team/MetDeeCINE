"""Input tables, node definition and fold changes between sample pairs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .network import ReactionNetwork


class OmicsTables:
    """Abundance tables, one per condition.

    In each file the first column holds the identifiers (enzymes and
    metabolites), every other column is one sample, and empty cells are
    missing values. All tables must list the same identifiers in the same order.
    Whitespace around an identifier is removed; an identifier may occur only once.
    """

    def __init__(self, conditions: list[str], frames: list[pd.DataFrame]):
        self.conditions = list(conditions)
        self.frames = frames
        identifiers = frames[0].columns
        if identifiers.has_duplicates:
            raise ValueError(f"identifiers in the tables must be unique; repeated: "
                             f"{sorted(identifiers[identifiers.duplicated()].unique())[:5]}")
        for name, frame in zip(conditions, frames):
            if not frame.columns.equals(identifiers):
                raise ValueError(f"table of condition {name!r} lists different identifiers")

    @classmethod
    def read(cls, paths: dict[str, Path]) -> "OmicsTables":
        """Read ``{condition: file}``; the order of the mapping is the order of the conditions."""
        frames = []
        for path in paths.values():
            table = pd.read_csv(path, header=0, index_col=0, dtype=str)
            table.index = table.index.astype(str).str.strip()
            frames.append(table.T.astype(float))
        return cls(list(paths), frames)

    @property
    def identifiers(self) -> list[str]:
        return list(self.frames[0].columns)

    def sample_names(self) -> list[list[str]]:
        """Sample names of each condition, in table order."""
        return [list(frame.index) for frame in self.frames]

    def measured(self) -> pd.Series:
        """Whether each identifier has at least one value in any table."""
        return pd.concat(self.frames).notna().any()


@dataclass(frozen=True)
class Nodes:
    """Enzyme and metabolite nodes of the model."""
    enzymes: list[str]
    metabolites: list[str]
    ghosts: list[str]

    @classmethod
    def define(cls, tables: OmicsTables, network: ReactionNetwork,
               ghost_nodes: bool, ghost_exclude: list[str]) -> "Nodes":
        """Assign the rows of the tables to enzymes and metabolites.

        A row is an enzyme if its identifier is an enzyme of the reaction file;
        every other row is a metabolite. Enzymes without any value are dropped.
        Without ghost nodes, the metabolites are the rows with at least one
        value, in table order. With ghost nodes, the metabolites of the reaction
        file that have no value (and are not in ``ghost_exclude``) are added and
        all metabolites are sorted by identifier.
        """
        reaction_enzymes = set(network.enzymes)
        measured = tables.measured()
        enzymes = [i for i in tables.identifiers if i in reaction_enzymes and measured[i]]
        metabolites = [i for i in tables.identifiers if i not in reaction_enzymes and measured[i]]
        ghosts = []
        if ghost_nodes:
            skip = set(metabolites) | set(ghost_exclude)
            ghosts = sorted(m for m in network.metabolites if m not in skip)
            metabolites = sorted(metabolites + ghosts)
        if not enzymes or not metabolites:
            raise ValueError("no enzyme or no metabolite found; check the tables and the reaction file")
        return cls(enzymes, metabolites, ghosts)


@dataclass
class SampleSelection:
    """Rows of each condition table that enter a run (repeats allowed)."""
    rows: list[np.ndarray]

    @classmethod
    def all(cls, tables: OmicsTables) -> "SampleSelection":
        return cls([np.arange(len(frame)) for frame in tables.frames])


class Standardizer:
    """Standardisation of enzyme fold changes to mean 0 and SD 1."""

    def __init__(self, mean: np.ndarray, scale: np.ndarray):
        self.mean = np.asarray(mean, dtype=float)
        self.scale = np.asarray(scale, dtype=float)

    @classmethod
    def fit(cls, x: np.ndarray) -> "Standardizer":
        scaler = StandardScaler().fit(np.ascontiguousarray(x))
        return cls(scaler.mean_, scaler.scale_)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=float) - self.mean) / self.scale


@dataclass
class Fold:
    """Boolean masks over sample pairs for one cross-validation fold."""
    train: np.ndarray
    validation: np.ndarray


class FoldChangeData:
    """Log fold changes of enzymes (input) and metabolites (target) for all sample pairs.

    Missing enzyme values are replaced by the mean of the selected samples of
    the same condition, or by the mean over all selected samples if the
    condition has no value. Metabolites are not imputed. Pairs are ordered
    (both directions are present); a sample is never paired with a copy of itself.

    With ``reference`` (the data of the training samples), missing enzyme values
    are instead replaced by the condition means of the reference. This is used
    for held-out samples, whose own values must not enter the imputation.
    """

    def __init__(self, tables: OmicsTables, nodes: Nodes, selection: SampleSelection,
                 transform: str, within_condition_pairs: bool, reference: "FoldChangeData | None" = None):
        self.selection = selection
        self.conditions = tables.conditions
        parts, condition, sample, offset = [], [], [], 0
        ghosts = set(nodes.ghosts)
        columns = nodes.enzymes + [m for m in nodes.metabolites if m not in ghosts]
        for index, (frame, rows) in enumerate(zip(tables.frames, selection.rows)):
            part = frame[columns].iloc[rows].copy()
            if reference is None:
                self._fill_missing(part, nodes.enzymes)
            else:
                part[nodes.enzymes] = part[nodes.enzymes].fillna(reference.enzyme_level_means.loc[index])
            parts.append(part)
            condition.extend([index] * len(rows))
            sample.extend(offset + np.asarray(rows))
            offset += len(frame)
        values = pd.concat(parts, axis=0, ignore_index=True)
        self._fill_missing(values, nodes.enzymes)
        values = values.reindex(columns=nodes.enzymes + nodes.metabolites)
        if values[nodes.enzymes].isna().any().any():
            raise ValueError("an enzyme has no value among the selected samples")
        self.condition = np.asarray(condition)
        self.sample = np.asarray(sample)

        means = values[nodes.enzymes].groupby(self.condition).mean()
        if reference is None and len(means) != len(self.conditions):
            raise ValueError("a condition has no sample in this selection")
        self.enzyme_level_means = means
        self.condition_means = means.to_numpy()
        level = values.to_numpy()
        if transform == "log":
            if np.nanmin(level) <= 0:
                raise ValueError("transform 'log' requires positive values")
            level, self.condition_means = np.log(level), np.log(self.condition_means)

        first, second = np.meshgrid(np.arange(len(level)), np.arange(len(level)), indexing="ij")
        keep = self.sample[first] != self.sample[second]
        if not within_condition_pairs:
            keep &= self.condition[first] != self.condition[second]
        self.first, self.second = first[keep], second[keep]
        enzyme_level, metabolite_level = level[:, :len(nodes.enzymes)], level[:, len(nodes.enzymes):]
        self.enzyme_change = enzyme_level[self.first] - enzyme_level[self.second]
        self.metabolite_change = metabolite_level[self.first] - metabolite_level[self.second]

    @staticmethod
    def _fill_missing(frame: pd.DataFrame, columns: list[str]) -> None:
        for column in columns:
            frame[column] = frame[column].fillna(frame[column].mean())

    @property
    def n_pairs(self) -> int:
        return len(self.first)

    def condition_folds(self) -> list[Fold]:
        """Leave one condition out: pairs involving the held-out condition form the validation set."""
        first, second = self.condition[self.first], self.condition[self.second]
        folds = []
        for index in range(len(self.conditions)):
            validation = (first == index) | (second == index)
            folds.append(Fold(~validation, validation))
        return folds

    def group_folds(self, sample_fold: np.ndarray) -> list[Fold]:
        """Hold out groups: both samples in the fold -> validation, neither -> training, otherwise unused.

        ``sample_fold`` gives the fold label of every selected sample.
        """
        first, second = sample_fold[self.first], sample_fold[self.second]
        return [Fold((first != label) & (second != label), (first == label) & (second == label))
                for label in sorted(set(sample_fold.tolist()))]

    def probes(self, condition_pairs: str | list[list[str]]) -> np.ndarray:
        """Differences between condition means of the enzymes (condition pairs x enzymes).

        With transform 'log' this is the difference of the logarithms of the
        arithmetic means. ``condition_pairs`` is "all" (every ordered pair) or a
        list of ``[condition, reference]`` names.
        """
        n = len(self.conditions)
        if condition_pairs == "all":
            pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
        else:
            pairs = [(self.conditions.index(a), self.conditions.index(b)) for a, b in condition_pairs]
        return np.stack([self.condition_means[i] - self.condition_means[j] for i, j in pairs])
