"""Batched evaluation for models that are slow to call one prompt at a time.

`evaluate` wants a callable from prompt to text. A local model on a GPU is far
faster when many prompts go through together, so this module splits the work in
two. `collect_prompts` replays the evaluation with a stand-in model to list
every prompt that will be asked, and `lookup_model` turns a finished table of
replies back into the callable `evaluate` expects. In between, the caller
generates the replies however it likes, in batches.

Prompts are built deterministically from the items, so the second pass asks
exactly the questions the first pass recorded.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .items import Item
from .runner import Model, evaluate

DEFAULT_CONTROLS = ("shuffled_partner", "no_partner")


def collect_prompts(
    items: Sequence[Item],
    fmt: str = "site",
    controls: Sequence[str] = DEFAULT_CONTROLS,
    check_memorisation: bool = True,
) -> list[str]:
    """Every distinct prompt `evaluate` would send, in the order it first asks."""
    seen: dict[str, None] = {}

    def record(prompt: str) -> str:
        seen.setdefault(prompt, None)
        return ""

    evaluate(
        record,
        items,
        name="prompt-collector",
        fmt=fmt,
        controls=controls,
        check_memorisation=check_memorisation,
    )
    return list(seen)


def lookup_model(replies: Mapping[str, str]) -> Model:
    """A model that answers from a table of replies made earlier."""

    def call(prompt: str) -> str:
        try:
            return replies[prompt]
        except KeyError:
            raise KeyError(
                "no stored reply for this prompt; the replies were generated for a different "
                "set of items, format or controls than the ones being evaluated"
            ) from None

    return call
