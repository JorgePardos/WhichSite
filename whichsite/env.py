"""A small reinforcement-learning environment around the same items.

The episode is one step: the agent sees a prompt, answers, and is graded. The
reward is the grade, so training and evaluation share one definition of
correctness and cannot drift apart.

Optional hints let an agent trade accuracy for information. Each hint it asks
for subtracts `hint_cost` from the reward, which makes "ask for everything"
a losing policy and keeps the task honest.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .grade import grade
from .items import Item
from .prompts import build_prompt

HINTS = ("halogens", "conditions", "n_sites")


@dataclass
class StepResult:
    observation: str
    reward: float
    done: bool
    info: dict[str, Any] = field(default_factory=dict)


class SelectivityEnv:
    """Single-step environment over a list of items.

    >>> env = SelectivityEnv(items)
    >>> obs = env.reset(0)
    >>> step = env.step("ANSWER: 3")
    >>> step.reward in (0.0, 1.0)
    True
    """

    def __init__(
        self,
        items: Sequence[Item],
        fmt: str = "site",
        hint_cost: float = 0.1,
        shuffled_partner: bool = False,
    ):
        if not items:
            raise ValueError("the environment needs at least one item")
        self.items = list(items)
        self.fmt = fmt
        self.hint_cost = hint_cost
        self.shuffled_partner = shuffled_partner
        self.index = 0
        self.penalty = 0.0
        self.done = True

    # --- episode control -------------------------------------------------
    def reset(self, index: int | None = None) -> str:
        self.index = 0 if index is None else index % len(self.items)
        self.penalty = 0.0
        self.done = False
        return self.observation()

    @property
    def item(self) -> Item:
        return self.items[self.index]

    def observation(self) -> str:
        partner = self._other_partner() if self.shuffled_partner else None
        return build_prompt(self.item, fmt=self.fmt, partner=partner)

    def _other_partner(self) -> str | None:
        """A partner from a different item, for the shuffled-partner control.

        A partner identical to the item's own would void the control, so the
        search walks on until it finds a different one.
        """
        own = self.item.partner
        for offset in range(1, len(self.items)):
            candidate = self.items[(self.index + offset) % len(self.items)].partner
            if candidate != own:
                return candidate
        return None

    # --- actions ---------------------------------------------------------
    def hint(self, name: str) -> StepResult:
        if self.done:
            raise RuntimeError("episode is over; call reset() first")
        if name not in HINTS:
            return StepResult(f"No such hint. Available: {', '.join(HINTS)}", 0.0, False)
        self.penalty += self.hint_cost
        item = self.item
        if name == "halogens":
            text = ", ".join(f"{s.index}: {s.halogen}" for s in item.sites)
        elif name == "conditions":
            text = "; ".join(item.conditions) or "not recorded"
        else:
            text = str(item.n_sites())
        return StepResult(text, -self.hint_cost, False, {"hint": name})

    def step(self, action: str) -> StepResult:
        if self.done:
            raise RuntimeError("episode is over; call reset() first")
        result = grade(self.item, action, fmt=self.fmt)
        self.done = True
        reward = (1.0 if result.correct else 0.0) - self.penalty
        return StepResult(
            observation="",
            reward=reward,
            done=True,
            info={
                "item_id": self.item.item_id,
                "correct": result.correct,
                "reason": result.reason,
                "parsed": result.parsed,
                "answer_index": self.item.answer_index,
                "tier": self.item.tier,
                "family": self.item.family,
                "hint_penalty": self.penalty,
            },
        )
