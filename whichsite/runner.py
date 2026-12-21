"""Running an evaluation.

A model is any callable that takes a prompt and returns text, so nothing here
depends on a particular API. The same runner evaluates the real items, the
shortcut controls and the memorisation probe, and returns one report.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .grade import grade
from .items import Item
from .leakage import recitation_prompt, recited_patent
from .metrics import Score, breakdown, paired_difference, score_items
from .prompts import build_prompt

Model = Callable[[str], str]


@dataclass
class Run:
    """One pass of one model over one set of items."""

    name: str
    items: list[Item]
    replies: list[str]
    correct: list[bool]
    reasons: list[str]

    def score(self) -> Score:
        return score_items(self.items, self.correct)

    def by(self, key: str) -> dict[str, Score]:
        return breakdown(self.items, self.correct, key)


@dataclass
class Report:
    main: Run
    controls: dict[str, Run] = field(default_factory=dict)
    recited: list[str] = field(default_factory=list)  # item ids the model could name

    def as_dict(self) -> dict:
        out = {
            "model": self.main.name,
            "overall": vars(self.main.score()),
            "by_tier": {k: vars(v) for k, v in self.main.by("tier").items()},
            "by_family": {k: vars(v) for k, v in self.main.by("family").items()},
            "controls": {},
            "memorised_items": len(self.recited),
            "memorised_fraction": (
                round(len(self.recited) / len(self.main.items), 4) if self.main.items else None
            ),
        }
        for name, run in self.controls.items():
            observed, low, high = paired_difference(self.main.correct, run.correct)
            out["controls"][name] = {
                "score": vars(run.score()),
                "main_minus_control": {"difference": observed, "low": low, "high": high},
            }
        return out

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.as_dict(), indent=2), encoding="utf-8")

    def summary(self) -> str:
        lines = [f"{self.main.name}: {self.main.score()}"]
        for tier, score in self.main.by("tier").items():
            lines.append(f"  tier {tier:5s} {score}")
        for name, run in self.controls.items():
            observed, low, high = paired_difference(self.main.correct, run.correct)
            lines.append(
                f"  control {name:18s} {run.score()}  "
                f"main - control = {observed:+.3f} [{low:+.3f}, {high:+.3f}]"
            )
        if self.main.items:
            share = len(self.recited) / len(self.main.items)
            lines.append(f"  named the source patent for {len(self.recited)} items ({share:.1%})")
        return "\n".join(lines)


def run_items(
    model: Model,
    items: Sequence[Item],
    name: str = "model",
    fmt: str = "site",
    partner_for: Callable[[int], str | None] | None = None,
) -> Run:
    replies, correct, reasons = [], [], []
    for position, item in enumerate(items):
        partner = partner_for(position) if partner_for else None
        reply = model(build_prompt(item, fmt=fmt, partner=partner))
        result = grade(item, reply, fmt=fmt)
        replies.append(reply)
        correct.append(result.correct)
        reasons.append(result.reason)
    return Run(name=name, items=list(items), replies=replies, correct=correct, reasons=reasons)


def evaluate(
    model: Model,
    items: Sequence[Item],
    name: str = "model",
    fmt: str = "site",
    controls: Sequence[str] = ("shuffled_partner", "no_partner"),
    check_memorisation: bool = True,
) -> Report:
    """Main pass, then each requested control on the same items in the same order.

    * `shuffled_partner` - the partner of the next item is shown instead. A model
      that still scores well is not reading the partner.
    * `no_partner`       - the partner is replaced by a placeholder, which gives
      the substrate-only ceiling.
    """
    main = run_items(model, items, name=name, fmt=fmt)
    report = Report(main=main)
    for control in controls:
        if control == "shuffled_partner":
            report.controls[control] = run_items(
                model,
                items,
                name=f"{name} [{control}]",
                fmt=fmt,
                partner_for=lambda i: items[(i + 1) % len(items)].partner,
            )
        elif control == "no_partner":
            report.controls[control] = run_items(
                model,
                items,
                name=f"{name} [{control}]",
                fmt=fmt,
                partner_for=lambda i: "not disclosed",
            )
        else:
            raise ValueError(f"unknown control: {control!r}")
    if check_memorisation:
        report.recited = [
            item.item_id for item in items if recited_patent(item, model(recitation_prompt(item)))
        ]
    return report
