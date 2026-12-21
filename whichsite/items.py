"""The item schema and its JSONL storage.

One item is one question: given a substrate with several candidate reactive
sites and a reaction partner, which site reacts?
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Site:
    index: int  # canonical atom index in Item.substrate
    halogen: str  # F / Cl / Br / I
    label: str


@dataclass
class Item:
    """A single selectivity question with its provenance."""

    item_id: str
    substrate: str  # canonical SMILES, no atom maps
    partner: str  # canonical SMILES of the coupling/substitution partner
    sites: list[Site]
    answer_index: int  # canonical atom index of the site that reacts
    product: str  # canonical SMILES of the recorded product
    tier: str  # "easy" (halogens differ) or "hard" (same halogen everywhere)
    family: str  # reaction family, e.g. suzuki / amination / etherification
    conditions: list[str] = field(default_factory=list)  # reagent/solvent names

    # --- provenance: every field below points back to the record it came from ---
    reaction_id: str = ""  # ORD reaction id
    dataset_id: str = ""  # ORD dataset id
    patent: str = ""  # USPTO grant number
    year: int = 0
    yield_pct: float | None = None
    source: str = "Open Reaction Database (CC BY-SA 4.0)"

    # --- split bookkeeping, filled in by the splitter ---
    split: str = ""
    max_train_similarity: float | None = None
    prior_resistant: bool = False  # the training-set position prior gets this one wrong

    def n_sites(self) -> int:
        return len(self.sites)

    def chance_level(self) -> float:
        return 1.0 / len(self.sites)

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> Item:
        raw = dict(raw)
        raw["sites"] = [Site(**s) for s in raw["sites"]]
        return cls(**raw)


def write_items(items: Iterable[Item], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item.to_json(), sort_keys=True) + "\n")
            count += 1
    return count


def read_items(path: str | Path) -> list[Item]:
    return list(iter_items(path))


def iter_items(path: str | Path) -> Iterator[Item]:
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield Item.from_json(json.loads(line))
