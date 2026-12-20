"""Ghost nodes: metabolites of the reaction file without any measurement."""
import json

import numpy as np
import pandas as pd
import pytest

from metdeecine import Config, MetDeeCINE

from conftest import DATA, write_dataset

with open(DATA / "ghost_nodes.json", encoding="utf-8") as handle:
    NODE_SETS = json.load(handle)
EXPECTED = {"ccrcc": (24, 32), "donati": (15, 41)}


def build(directory, name, ghost_nodes, with_empty_rows=False):
    """Random tables with the identifiers of a dataset used in the manuscript."""
    spec = NODE_SETS[name]
    metabolites = spec["analysis_metabolite_nodes"] if with_empty_rows else spec["measured_metabolites"]
    identifiers = metabolites + spec["enzymes"]
    rng = np.random.default_rng(0)
    tables = {}
    for condition in ("A", "B"):
        table = pd.DataFrame(rng.normal(size=(len(identifiers), 5)), index=identifiers,
                             columns=[f"{condition}{i}" for i in range(5)])
        table.loc[[m for m in metabolites if m not in spec["measured_metabolites"]]] = np.nan
        tables[condition] = table
    data = {"ghost_nodes": True, "ghost_exclude": ["C00001", "C00007", "C00080"]} if ghost_nodes else {}
    path = write_dataset(directory, tables, spec["reactions"], preprocessing={"transform": "none"}, data=data)
    return MetDeeCINE(Config.from_yaml(path))


@pytest.mark.parametrize("name", ["ccrcc", "donati"])
def test_node_sets_of_the_analysis_are_reproduced(tmp_path, name):
    spec = NODE_SETS[name]
    n_measured, n_ghost = EXPECTED[name]
    with_ghosts = build(tmp_path / "on", name, ghost_nodes=True)
    assert with_ghosts.nodes.metabolites == spec["analysis_metabolite_nodes"]
    assert with_ghosts.nodes.enzymes == spec["enzymes"]
    assert len(with_ghosts.nodes.ghosts) == n_ghost
    assert len(with_ghosts.nodes.metabolites) == n_measured + n_ghost
    assert set(with_ghosts.nodes.ghosts).isdisjoint(spec["measured_metabolites"])

    without = build(tmp_path / "off", name, ghost_nodes=False)
    assert without.nodes.metabolites == spec["measured_metabolites"]
    assert without.nodes.ghosts == []


@pytest.mark.parametrize("name", ["ccrcc", "donati"])
def test_switch_is_a_no_op_when_the_tables_already_hold_the_empty_rows(tmp_path, name):
    added = build(tmp_path / "added", name, ghost_nodes=True)
    present = build(tmp_path / "present", name, ghost_nodes=True, with_empty_rows=True)
    assert present.nodes == added.nodes
    assert np.array_equal(present.enzyme_mask, added.enzyme_mask)
    assert np.array_equal(present.adjacency, added.adjacency)
    dropped = build(tmp_path / "dropped", name, ghost_nodes=False, with_empty_rows=True)
    assert dropped.nodes.metabolites == NODE_SETS[name]["measured_metabolites"]


def test_ghost_nodes_are_connected_but_have_no_targets(tmp_path):
    workflow = build(tmp_path, "ccrcc", ghost_nodes=True)
    data = workflow.dataset()
    ghost = np.isin(workflow.nodes.metabolites, workflow.nodes.ghosts)
    assert np.isnan(data.metabolite_change[:, ghost]).all()
    assert not np.isnan(data.metabolite_change[:, ~ghost]).any()
    assert workflow.enzyme_mask[:, ghost].sum() > 0
    assert workflow.adjacency[np.ix_(ghost, ~ghost)].sum() > 0


def test_excluded_metabolites_do_not_become_ghost_nodes(tmp_path):
    table = pd.DataFrame(np.ones((2, 2)), index=["E1", "M1"], columns=["s1", "s2"])
    path = write_dataset(tmp_path, {"A": table, "B": table + 1}, ["E1:M1 M2 C00001"],
                         data={"ghost_nodes": True, "ghost_exclude": ["C00001"]})
    workflow = MetDeeCINE(Config.from_yaml(path))
    assert workflow.nodes.metabolites == ["M1", "M2"]
    assert workflow.nodes.ghosts == ["M2"]
