"""Metrics: accuracy with bootstrap confidence intervals, and honest baselines.

Accuracy alone says little here, because an item with two candidate sites is
guessable half the time. Every report therefore carries the chance level of the
same items, which is the mean of 1/n_sites.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .items import Item


@dataclass
class Score:
    n: int
    accuracy: float
    low: float  # 95% bootstrap lower bound
    high: float  # 95% bootstrap upper bound
    chance: float

    def above_chance(self) -> bool:
        return self.low > self.chance

    def __str__(self) -> str:
        return (
            f"n={self.n}  acc={self.accuracy:.3f} "
            f"[{self.low:.3f}, {self.high:.3f}]  chance={self.chance:.3f}"
        )


def bootstrap_accuracy(
    correct: Sequence[bool],
    chance_levels: Sequence[float] | None = None,
    draws: int = 10_000,
    seed: int = 0,
) -> Score:
    n = len(correct)
    if n == 0:
        return Score(0, float("nan"), float("nan"), float("nan"), float("nan"))
    values = np.asarray(correct, dtype=float)
    accuracy = float(values.mean())
    chance = float(np.mean(chance_levels)) if chance_levels else float("nan")
    # Resampling n booleans with replacement and taking the mean is exactly a
    # Binomial(n, accuracy) count divided by n, so the bootstrap is drawn
    # directly instead of materialising a draws x n index matrix.
    rng = np.random.default_rng(seed)
    draw = rng.binomial(n, accuracy, size=draws) / n
    low, high = np.percentile(draw, [2.5, 97.5])
    return Score(n, accuracy, float(low), float(high), chance)


def score_items(
    items: Sequence[Item], correct: Sequence[bool], draws: int = 10_000, seed: int = 0
) -> Score:
    return bootstrap_accuracy(
        correct, [item.chance_level() for item in items], draws=draws, seed=seed
    )


def breakdown(
    items: Sequence[Item], correct: Sequence[bool], key: str, min_n: int = 10, seed: int = 0
) -> dict[str, Score]:
    """Scores grouped by an item attribute, e.g. 'tier' or 'family'."""
    groups: dict[str, list[int]] = {}
    for position, item in enumerate(items):
        groups.setdefault(str(getattr(item, key)), []).append(position)
    out: dict[str, Score] = {}
    for name, positions in sorted(groups.items()):
        if len(positions) < min_n:
            continue
        out[name] = score_items(
            [items[p] for p in positions], [correct[p] for p in positions], seed=seed
        )
    return out


def paired_difference(
    first: Sequence[bool], second: Sequence[bool], draws: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Accuracy difference (first - second) on the same items, with a 95% CI."""
    if len(first) != len(second):
        raise ValueError("paired comparison needs the same items in the same order")
    n = len(first)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    a = np.asarray(first, dtype=bool)
    b = np.asarray(second, dtype=bool)
    observed = float(a.mean() - b.mean())
    # The paired difference depends only on how many items one system got right
    # and the other wrong, so the bootstrap is a multinomial over the four cells
    # of the agreement table rather than an index matrix.
    only_first = int(np.sum(a & ~b))
    only_second = int(np.sum(~a & b))
    both = n - only_first - only_second
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, [only_first / n, only_second / n, both / n], size=draws)
    draw = (counts[:, 0] - counts[:, 1]) / n
    low, high = np.percentile(draw, [2.5, 97.5])
    return observed, float(low), float(high)
