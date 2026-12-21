"""Post-hoc annotation of difficulty, computed from the stored items alone.

Two candidate chlorines on opposite ends of a large molecule are not really a
selectivity question: the distractor is far from the reacting centre and any
model can ignore it. Items are therefore annotated with how close the
candidate sites sit, and the report separates them.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from rdkit import Chem

from .items import Item


@dataclass
class SiteGeometry:
    same_ring_system: bool  # every candidate site lies in one fused ring system
    min_separation: int  # smallest bond distance between two candidate sites
    max_separation: int


def site_geometry(item: Item) -> SiteGeometry | None:
    mol = Chem.MolFromSmiles(item.substrate)
    if mol is None:
        return None
    indices = [site.index for site in item.sites]
    distances = Chem.GetDistanceMatrix(mol)
    separations = [
        int(distances[a][b]) for i, a in enumerate(indices) for b in indices[i + 1 :]
    ]
    if not separations:
        return None
    systems = _ring_systems(mol)
    same = any(all(index in system for index in indices) for system in systems)
    return SiteGeometry(
        same_ring_system=same, min_separation=min(separations), max_separation=max(separations)
    )


def _ring_systems(mol: Chem.Mol) -> list[set[int]]:
    """Fused ring systems as sets of atom indices."""
    systems: list[set[int]] = []
    for ring in mol.GetRingInfo().AtomRings():
        ring_set = set(ring)
        merged = [s for s in systems if s & ring_set]
        for s in merged:
            systems.remove(s)
            ring_set |= s
        systems.append(ring_set)
    return systems


def difficulty(item: Item) -> str:
    """`core` (hard tier, one ring system), `hard`, or `easy`."""
    geometry = site_geometry(item)
    if item.tier == "easy":
        return "easy"
    if geometry is not None and geometry.same_ring_system:
        return "core"
    return "hard"


def mark_prior_resistant(train: Sequence[Item], test: Iterable[Item]) -> list[Item]:
    """Flag the test items that the training-set position prior answers wrongly.

    This is an adversarially selected subset: it is reported as a diagnostic
    alongside the main result, never as the headline number, because selecting
    items a baseline fails on inflates the apparent difficulty of the task.
    """
    from .baselines import PositionPrior

    prior = PositionPrior().fit(train)
    out = []
    for item in test:
        item.prior_resistant = prior.predict(item) != item.answer_index
        out.append(item)
    return out


def annotate(items: Iterable[Item]) -> list[Item]:
    """Rewrite `tier` as easy / hard / core. Idempotent."""
    out = []
    for item in items:
        if item.tier in ("easy", "hard"):
            item.tier = difficulty(item)
        out.append(item)
    return out
