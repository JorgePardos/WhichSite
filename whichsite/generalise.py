"""Does a tuned model reason about the question, or has it learned the corpus?

A model trained on the training split can score well in two ways. It can learn the
local atom environments that usually react, which is what the position prior
already knows and which the training split makes easy. Or it can learn something
that carries to substrates the prior gets wrong. The tables here cut the same
answers along the lines that tell the two apart:

* the tier of the question (easy, core, hard);
* whether the position prior gets the question right, `Item.prior_resistant` being
  the questions it gets wrong, where an environment lookup scores zero by
  construction;
* how close the question's substrate is to the nearest training substrate, split at
  the median of the questions;
* how often the system names the same site as the position prior.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence

from .grade import grade
from .items import Item
from .metrics import Score, score_items

TIER_ORDER = ("easy", "core", "hard")


def slices(items: Sequence[Item]) -> dict[str, list[int]]:
    """Positions of the questions in each slice. A slice with no question is left out."""
    out: dict[str, list[int]] = {"all": list(range(len(items)))}
    for tier in TIER_ORDER:
        members = [i for i, item in enumerate(items) if item.tier == tier]
        if members:
            out[tier] = members
    out["prior wrong"] = [i for i, item in enumerate(items) if item.prior_resistant]
    out["prior right"] = [i for i, item in enumerate(items) if not item.prior_resistant]
    sims = [item.max_train_similarity for item in items if item.max_train_similarity is not None]
    if len(sims) == len(items) and sims:
        cut = statistics.median(sims)
        out[f"far from train (sim <= {cut:.2f})"] = [
            i for i, item in enumerate(items) if item.max_train_similarity <= cut
        ]
        out[f"near train (sim > {cut:.2f})"] = [
            i for i, item in enumerate(items) if item.max_train_similarity > cut
        ]
    return {name: members for name, members in out.items() if members}


def generalisation_table(
    items: Sequence[Item], systems: Mapping[str, Sequence[bool]]
) -> list[dict[str, str]]:
    """One row per slice, one column per system, each cell accuracy [95 % interval] and n."""
    table = []
    for name, members in slices(items).items():
        row = {"slice": name, "n": str(len(members))}
        for system, flags in systems.items():
            if len(flags) != len(items):
                raise ValueError(f"{system!r} has {len(flags)} answers for {len(items)} items")
            score: Score = score_items([items[i] for i in members], [flags[i] for i in members])
            row[system] = f"{score.accuracy:.2f} [{score.low:.2f}, {score.high:.2f}]"
        table.append(row)
    return table


def named_sites(items: Sequence[Item], replies: Sequence[str]) -> list[int | None]:
    """The atom index each reply names, or None when it names none that the grader can read."""
    named: list[int | None] = []
    for item, reply in zip(items, replies, strict=True):
        parsed = grade(item, reply).parsed
        try:
            named.append(int(parsed) if parsed is not None else None)
        except ValueError:
            named.append(None)
    return named


def agreement_with_prior(named: Sequence[int | None], prior: Sequence[int]) -> float:
    """Share of the questions where the system names the site the position prior names."""
    if len(named) != len(prior):
        raise ValueError("both lists must cover the same questions")
    return sum(a == b for a, b in zip(named, prior, strict=True)) / len(named) if named else 0.0


def reading(
    tuned: Sequence[bool], base: Sequence[bool], prior_wrong: Sequence[bool], agreement: float
) -> str:
    """One sentence that says what the numbers do and do not show. It states no more than
    the counts support: with a few dozen questions in a slice, small gaps are noise."""
    n_wrong = sum(prior_wrong)
    if n_wrong == 0:
        return "No question here is one the position prior gets wrong, so this cannot be split."
    gained = sum(t for t, w in zip(tuned, prior_wrong, strict=True) if w)
    base_gained = sum(b for b, w in zip(base, prior_wrong, strict=True) if w)
    return (
        f"On the {n_wrong} question{'' if n_wrong == 1 else 's'} where the position prior is "
        f"wrong, the tuned model gets "
        f"{gained} right and the untuned one {base_gained}; it names the prior's site on "
        f"{agreement:.0%} of all questions."
    )
