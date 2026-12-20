"""Sample groups, bootstrap resampling and group-wise fold assignment."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import OmicsTables, SampleSelection


class SampleLabels:
    """One label per sample (for example its patient, strain or fold), aligned with the tables."""

    def __init__(self, labels: list[np.ndarray]):
        self.labels = labels

    @classmethod
    def read(cls, path: str | Path, tables: OmicsTables, column: str,
             groups: "SampleLabels | None" = None) -> "SampleLabels":
        """Read a CSV file with a ``sample`` column and a ``column`` holding the labels.

        If ``column`` is not "group" and the file has a ``group`` column instead
        of ``sample``, the labels are assigned through ``groups``. Sample names
        are the column headers of the tables and must be unique across tables
        for a sample-level file. Labels in a "fold" column are integers.
        """
        table = pd.read_csv(path, dtype=str)
        key = "sample" if "sample" in table.columns or column == "group" else "group"
        if key not in table.columns or column not in table.columns:
            raise ValueError(f"{path}: expected the columns '{key}' and '{column}'")
        if table[key].duplicated().any():
            raise ValueError(f"{path}: duplicated entries in column '{key}'")
        values = table[column].astype(int) if column == "fold" else table[column]
        lookup = dict(zip(table[key], values))
        names = tables.sample_names()
        if key == "group":
            if groups is None:
                raise ValueError(f"{path}: a group-level file requires data.groups")
            keys = groups.labels
        else:
            flat = [name for condition in names for name in condition]
            if len(set(flat)) != len(flat):
                raise ValueError("sample names must be unique across tables to use a sample-level file")
            keys = names
        missing = sorted({k for condition in keys for k in condition} - set(lookup))
        if missing:
            raise ValueError(f"{path}: no entry for {missing[:5]}")
        dtype = int if column == "fold" else object
        return cls([np.array([lookup[k] for k in condition], dtype=dtype) for condition in keys])

    def of(self, selection: SampleSelection) -> np.ndarray:
        """Labels of the selected samples, in the order used by FoldChangeData."""
        return np.concatenate([labels[rows] for labels, rows in zip(self.labels, selection.rows)])

    def split(self, held_out: list[str]) -> tuple[SampleSelection, SampleSelection]:
        """Selections of the samples without and with one of the labels ``held_out``."""
        unknown = sorted(set(held_out) - set(np.concatenate(self.labels)))
        if unknown:
            raise ValueError(f"unknown group(s) {unknown}")
        inside = [np.isin(labels, held_out) for labels in self.labels]
        return (SampleSelection([np.flatnonzero(~mask) for mask in inside]),
                SampleSelection([np.flatnonzero(mask) for mask in inside]))


class Resampler:
    """Draws samples with replacement before fold changes are formed.

    unit "sample": within each condition, as many samples as the condition has
    are drawn. unit "group": as many groups as exist are drawn, and every
    sample of a drawn group enters once per draw. unit "none": all samples.
    ``condition_order`` is the order in which the conditions are resampled
    (default: table order); it only affects which random numbers each
    condition receives.
    """

    def __init__(self, tables: OmicsTables, unit: str, groups: SampleLabels | None = None,
                 condition_order: list[str] | None = None):
        if unit == "group" and groups is None:
            raise ValueError("unit 'group' requires sample groups")
        self.tables, self.unit, self.groups = tables, unit, groups
        self.order = [tables.conditions.index(name) for name in condition_order or tables.conditions]

    def draw(self, seed: int) -> SampleSelection:
        sizes = [len(frame) for frame in self.tables.frames]
        if self.unit == "none":
            return SampleSelection.all(self.tables)
        rng = np.random.default_rng(seed)
        rows: list[np.ndarray] = [np.empty(0, dtype=int)] * len(sizes)
        if self.unit == "sample":
            for index in self.order:
                rows[index] = np.sort(rng.choice(np.arange(sizes[index]), size=sizes[index], replace=True))
        else:
            unique = np.array(sorted(set(np.concatenate(self.groups.labels))), dtype=object)
            drawn = rng.choice(unique, size=len(unique), replace=True)
            for index, labels in enumerate(self.groups.labels):
                members = {group: np.flatnonzero(labels == group) for group in set(labels)}
                picked = [members[group] for group in drawn if group in members]
                rows[index] = np.sort(np.concatenate(picked)) if picked else np.empty(0, dtype=int)
        return SampleSelection(rows)


def assign_group_folds(groups: np.ndarray, conditions: np.ndarray, n_folds: int, seed: int,
                       stratify_paired: bool = True) -> np.ndarray:
    """Assign each group to one of ``n_folds`` folds and return the fold of every sample.

    ``groups`` and ``conditions`` give the group and the condition of every
    selected sample. Groups are shuffled and dealt to the folds in turn. With
    ``stratify_paired``, groups with samples in more than one condition (for
    example patients with tumour and normal tissue) are dealt first and the
    remaining groups continue the same round, so that both kinds are spread
    evenly over the folds.
    """
    frame = pd.DataFrame({"group": groups, "condition": conditions})
    n_conditions = frame.groupby("group")["condition"].nunique()
    if stratify_paired:
        strata = [n_conditions.index[n_conditions > 1], n_conditions.index[n_conditions <= 1]]
    else:
        strata = [n_conditions.index]
    rng = np.random.default_rng(seed)
    fold_of, offset = {}, 0
    for stratum in strata:
        members = np.array(sorted(stratum), dtype=object)
        rng.shuffle(members)
        for position, group in enumerate(members):
            fold_of[group] = (position + offset) % n_folds
        offset += len(members)
    if len(fold_of) < n_folds:
        raise ValueError(f"{n_folds} folds were requested for {len(fold_of)} group(s)")
    return np.array([fold_of[group] for group in groups])
