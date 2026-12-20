"""Enzyme-to-metabolite mask B and metabolite adjacency A."""
import numpy as np

from metdeecine import ReactionNetwork


def test_bundled_example_has_75_and_37_entries(example):
    assert len(example.nodes.enzymes) == 15
    assert len(example.nodes.metabolites) == 27
    assert int(example.adjacency.sum()) == 75
    assert int(example.enzyme_mask.sum()) == 37
    assert np.array_equal(example.adjacency, example.adjacency.T)


def test_identifiers_are_matched_exactly(tmp_path):
    path = tmp_path / "reactions.txt"
    path.write_text("E1:C0001 C00010\r\nE11: C00011 = C0002\nE1.1:C0003\tUNMEASURED\n\nE1:C0005\n")
    network = ReactionNetwork.read(path)
    enzymes = ["E", "E1", "E11", "E1.1"]
    metabolites = ["C000", "C0001", "C00010", "C00011", "C0002", "C0003", "C0005", "C00079"]

    mask = network.enzyme_mask(enzymes, metabolites)
    connected = {(enzymes[i], metabolites[j]) for i, j in zip(*np.nonzero(mask))}
    assert connected == {("E1", "C0001"), ("E1", "C00010"), ("E1", "C0005"),
                         ("E11", "C00011"), ("E11", "C0002"), ("E1.1", "C0003")}

    adjacency = network.metabolite_adjacency(metabolites)
    pairs = {(metabolites[i], metabolites[j]) for i, j in zip(*np.nonzero(adjacency)) if i < j}
    assert pairs == {("C0001", "C00010"), ("C00011", "C0002")}
    assert [metabolites[i] for i in np.nonzero(np.diag(adjacency))[0]] == metabolites[1:7]
    # a reaction member that is not a node creates no entry, in particular none for the last metabolite
    assert adjacency[:, -1].sum() == 0 and mask[:, -1].sum() == 0
    assert adjacency[0].sum() == 0 and mask[:, 0].sum() == 0


def test_adjacency_uses_reactions_of_enzymes_that_are_not_nodes(tmp_path):
    path = tmp_path / "reactions.txt"
    path.write_text("E1:A B\nE2:B C\n")
    network = ReactionNetwork.read(path)
    assert network.enzyme_mask(["E1"], ["A", "B", "C"]).tolist() == [[1, 1, 0]]
    assert network.metabolite_adjacency(["A", "B", "C"]).tolist() == [[1, 1, 0], [1, 1, 1], [0, 1, 1]]
