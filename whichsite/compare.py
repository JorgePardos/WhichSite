"""One table for several ways of asking, with the baselines beside them.

Every row is a system's correct/incorrect flags on the same items in the same
order. Each gets an accuracy with a bootstrap interval, the same by tier, and its
paired difference from one reference row, which is the zero-shot run.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .items import Item
from .metrics import Score, breakdown, paired_difference, score_items

TIERS = ("easy", "hard", "core")


@dataclass
class Row:
    system: str
    overall: Score
    by_tier: dict[str, Score]
    difference: float  # this system minus the reference, on the same items
    low: float
    high: float
    unparsable: float | None  # share of replies with no readable answer; None for baselines
    is_reference: bool = False

    def verdict(self) -> str:
        if self.is_reference:
            return "reference"
        if self.low > 0:
            return "better"
        if self.high < 0:
            return "worse"
        return "no clear difference"


def _cell(score: Score | None) -> str:
    if score is None:
        return "-"
    return f"{score.accuracy:.2f} [{score.low:.2f}, {score.high:.2f}]"


def comparison_rows(
    items: Sequence[Item],
    systems: Mapping[str, Sequence[bool]],
    reference: str,
    unparsable: Mapping[str, float] | None = None,
) -> list[Row]:
    """Score every system and compare it with `reference`. Order follows `systems`."""
    if reference not in systems:
        raise ValueError(f"reference {reference!r} is not among the systems")
    unparsable = unparsable or {}
    rows = []
    for name, flags in systems.items():
        if len(flags) != len(items):
            raise ValueError(f"{name!r} has {len(flags)} answers for {len(items)} items")
        diff, low, high = paired_difference(flags, systems[reference])
        rows.append(
            Row(
                system=name,
                overall=score_items(items, flags),
                by_tier=breakdown(items, flags, "tier"),
                difference=diff,
                low=low,
                high=high,
                unparsable=unparsable.get(name),
                is_reference=name == reference,
            )
        )
    return rows


def as_table(rows: Sequence[Row], chance: float | None = None) -> list[dict[str, str]]:
    """The rows as plain dicts of strings, ready for a DataFrame or a print."""
    table = []
    for row in rows:
        table.append(
            {
                "system": row.system,
                "overall": _cell(row.overall),
                **{tier: _cell(row.by_tier.get(tier)) for tier in TIERS},
                "minus zero-shot": (
                    "-"
                    if row.is_reference
                    else f"{row.difference:+.3f} [{row.low:+.3f}, {row.high:+.3f}]"
                ),
                "no answer line": "-" if row.unparsable is None else f"{row.unparsable:.0%}",
            }
        )
    if chance is not None:
        table.append(
            {
                "system": "chance level",
                "overall": f"{chance:.2f}",
                **dict.fromkeys(TIERS, ""),
                "minus zero-shot": "",
                "no answer line": "",
            }
        )
    return table
