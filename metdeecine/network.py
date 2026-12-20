"""Reaction connectivity and the two matrices derived from it."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class ReactionNetwork:
    """Reaction map read from a reaction file.

    Each non-empty line has the form ``enzyme: metabolite metabolite ...`` and
    lists the substrates, products and cofactors of the reaction catalysed by
    that enzyme. A ``=`` between substrates and products is ignored. An enzyme
    may occupy several lines. Identifiers are compared by exact string equality.
    """

    def __init__(self, reactions: list[tuple[str, tuple[str, ...]]]):
        self.reactions = reactions

    @classmethod
    def read(cls, path: str | Path) -> "ReactionNetwork":
        reactions = []
        with open(path, encoding="utf-8-sig") as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                enzyme, separator, members = line.partition(":")
                if not separator or not enzyme.strip():
                    raise ValueError(f"{path}, line {number}: expected 'enzyme: metabolite ...'")
                metabolites = tuple(token for token in members.split() if token != "=")
                reactions.append((enzyme.strip(), metabolites))
        return cls(reactions)

    @property
    def enzymes(self) -> list[str]:
        """Enzyme identifiers in order of first appearance."""
        return list(dict.fromkeys(enzyme for enzyme, _ in self.reactions))

    @property
    def metabolites(self) -> list[str]:
        """Metabolite identifiers in order of first appearance."""
        return list(dict.fromkeys(m for _, members in self.reactions for m in members))

    def enzyme_mask(self, enzymes: list[str], metabolites: list[str]) -> np.ndarray:
        """Mask B (enzymes x metabolites): 1 if the metabolite takes part in a reaction of the enzyme."""
        row = {enzyme: i for i, enzyme in enumerate(enzymes)}
        column = {metabolite: j for j, metabolite in enumerate(metabolites)}
        mask = np.zeros((len(enzymes), len(metabolites)), dtype=np.float32)
        for enzyme, members in self.reactions:
            if enzyme in row:
                for metabolite in members:
                    if metabolite in column:
                        mask[row[enzyme], column[metabolite]] = 1.0
        return mask

    def metabolite_adjacency(self, metabolites: list[str]) -> np.ndarray:
        """Matrix A (metabolites x metabolites): 1 if both metabolites take part in the same reaction.

        Every reaction of the file is used, whether or not its enzyme is a node.
        A metabolite that takes part in a reaction is adjacent to itself.
        """
        column = {metabolite: j for j, metabolite in enumerate(metabolites)}
        adjacency = np.zeros((len(metabolites), len(metabolites)), dtype=np.float32)
        for _, members in self.reactions:
            index = [column[m] for m in members if m in column]
            adjacency[np.ix_(index, index)] = 1.0
        return adjacency
