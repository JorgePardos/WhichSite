"""Baselines that need no chemical reasoning.

These exist to make a model's score interpretable. A model that does not beat
`HalogenOrder` on the easy tier, or `PositionPrior` on the hard tier, has not
shown any understanding of selectivity: it has reproduced a surface pattern of
the corpus.
"""

from __future__ import annotations

import collections
import random
from collections.abc import Sequence

from rdkit import Chem

from .chem import HALOGEN_ORDER
from .items import Item


class Baseline:
    name = "baseline"

    def predict(self, item: Item) -> int:  # pragma: no cover - interface
        raise NotImplementedError

    def predict_all(self, items: Sequence[Item]) -> list[int]:
        return [self.predict(item) for item in items]


class RandomChoice(Baseline):
    """Uniform over the offered sites. Defines the chance level empirically."""

    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def predict(self, item: Item) -> int:
        return self.rng.choice([site.index for site in item.sites])


class HalogenOrder(Baseline):
    """Pick the best leaving group: I > Br > Cl > F. Ties go to the lowest index.

    On the easy tier this is the shortcut the benchmark is built to expose; on
    the hard tier, where every site carries the same halogen, it degenerates to
    'lowest index' and so measures index bias instead.
    """

    name = "halogen_order"

    def predict(self, item: Item) -> int:
        return max(item.sites, key=lambda s: (HALOGEN_ORDER.get(s.halogen, 0), -s.index)).index


def environment_key(smiles: str, index: int, radius: int = 2) -> str:
    """A canonical string for the atoms within `radius` bonds of a site."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    bonds = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, index)
    if not bonds:
        return mol.GetAtomWithIdx(index).GetSymbol()
    atoms = {index}
    for bond_id in bonds:
        bond = mol.GetBondWithIdx(bond_id)
        atoms.add(bond.GetBeginAtomIdx())
        atoms.add(bond.GetEndAtomIdx())
    return Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(atoms), bondsToUse=list(bonds),
                                   rootedAtAtom=index, canonical=True)


class PositionPrior(Baseline):
    """Learned frequency of each local environment being the reactive one.

    It never sees the reaction partner or the conditions, so a model that only
    matches this baseline is answering from substrate statistics alone.
    """

    name = "position_prior"

    def __init__(self, radius: int = 2, seed: int = 0):
        self.radius = radius
        self.reactive: collections.Counter[str] = collections.Counter()
        self.seen: collections.Counter[str] = collections.Counter()
        self.fallback = HalogenOrder()
        self.rng = random.Random(seed)

    def fit(self, items: Sequence[Item]) -> PositionPrior:
        for item in items:
            for site in item.sites:
                key = environment_key(item.substrate, site.index, self.radius)
                self.seen[key] += 1
                if site.index == item.answer_index:
                    self.reactive[key] += 1
        return self

    def score(self, item: Item, index: int) -> float:
        key = environment_key(item.substrate, index, self.radius)
        if self.seen[key] == 0:
            return -1.0
        return self.reactive[key] / self.seen[key]

    def predict(self, item: Item) -> int:
        scored = [(self.score(item, s.index), -s.index, s.index) for s in item.sites]
        best = max(scored)
        if best[0] < 0:  # nothing seen in training for any site
            return self.fallback.predict(item)
        return best[2]


ALL_BASELINES = (RandomChoice, HalogenOrder, PositionPrior)
