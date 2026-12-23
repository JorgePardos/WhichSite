"""Ways of asking the same question that give the model more to work with.

Three conditions sit on top of the zero-shot prompt, and all of them are scored
by the same grader on the same items, so each can be compared with zero-shot as
a paired difference.

* few-shot            - `k` solved examples from the training split, chosen for
                        how much their substrate looks like the question's.
* reasoning           - a template that asks the model to list and compare the
                        candidate sites before it writes the ANSWER line.
* reasoning + voting  - the reasoning prompt answered several times and the most
                        common site taken (self-consistency).

Nothing here changes the items, the zero-shot prompt or the baselines.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from rdkit import DataStructs

from .grade import grade
from .items import Item
from .leakage import fingerprint
from .prompts import build_fewshot_prompt, build_prompt, build_reasoning_prompt
from .runner import Run

PromptFor = Callable[[Item], str]
Sampler = Callable[[str, int], str]  # (prompt, sample number) -> reply


class ExampleSelector:
    """Picks the training items whose substrate is closest to a question's.

    Closeness is the Tanimoto similarity of Morgan fingerprints (radius 2, 2048
    bits) of the substrates, the same measure the split uses. The examples come
    back with the closest one last, so it sits next to the question.

    The question's own item can never be returned, however the pool was built.
    An example is skipped when it has the question's item id or reaction id, when
    its substrate is the question's substrate, or, unless `allow_same_patent` is
    set, when it comes from the question's patent. A pool that contains items from
    the test split is refused outright.
    """

    def __init__(self, pool: Sequence[Item], k: int = 5, allow_same_patent: bool = False):
        if k < 0:
            raise ValueError("k cannot be negative")
        bad = [item.item_id for item in pool if item.split in ("test", "dropped")]
        if bad:
            raise ValueError(
                f"the example pool holds {len(bad)} items from the test split "
                f"(first: {bad[0]}); examples must come from the training split"
            )
        self.k = k
        self.allow_same_patent = allow_same_patent
        self.pool = [item for item in pool if fingerprint(item.substrate) is not None]
        self._fps = [fingerprint(item.substrate) for item in self.pool]

    def _blocked(self, item: Item, candidate: Item) -> bool:
        if candidate.item_id == item.item_id:
            return True
        if item.reaction_id and candidate.reaction_id == item.reaction_id:
            return True
        if candidate.substrate == item.substrate:
            return True
        return bool(not self.allow_same_patent and item.patent and candidate.patent == item.patent)

    def select(self, item: Item) -> list[Item]:
        if self.k == 0 or not self.pool:
            return []
        fp = fingerprint(item.substrate)
        if fp is None:
            return []
        similarity = DataStructs.BulkTanimotoSimilarity(fp, self._fps)
        order = sorted(range(len(self.pool)), key=lambda i: (-similarity[i], self.pool[i].item_id))
        chosen: list[Item] = []
        for i in order:
            if not self._blocked(item, self.pool[i]):
                chosen.append(self.pool[i])
                if len(chosen) == self.k:
                    break
        chosen.reverse()  # the closest example goes last
        return chosen

    def prompt_for(self, item: Item) -> str:
        return build_fewshot_prompt(item, self.select(item))


def zero_shot_prompt(item: Item) -> str:
    return build_prompt(item)


def reasoning_prompt(item: Item) -> str:
    return build_reasoning_prompt(item)


def collect_prompts(items: Sequence[Item], prompt_for: PromptFor) -> list[str]:
    """Every distinct prompt a condition will ask, in order of first use."""
    return list(dict.fromkeys(prompt_for(item) for item in items))


def run_condition(
    model: Callable[[str], str], items: Sequence[Item], prompt_for: PromptFor, name: str
) -> Run:
    """One reply per item, graded. Same `Run` as the zero-shot pass, so the same
    scoring, breakdown and paired-difference code applies."""
    replies, correct, reasons = [], [], []
    for item in items:
        reply = model(prompt_for(item))
        result = grade(item, reply)
        replies.append(reply)
        correct.append(result.correct)
        reasons.append(result.reason)
    return Run(name=name, items=list(items), replies=replies, correct=correct, reasons=reasons)


@dataclass
class Vote:
    answer: int | None  # the site that won, or None when no reply named an offered site
    counts: dict[int, int]  # votes per offered site
    n_replies: int
    n_valid: int  # replies that named one of the offered sites

    @property
    def agreement(self) -> float:
        """Share of the valid replies that agree with the winner (nan when none is valid)."""
        if self.answer is None:
            return float("nan")
        return self.counts[self.answer] / self.n_valid


def vote(item: Item, replies: Sequence[str]) -> Vote:
    """Majority vote over replies. A reply with no ANSWER line, or one that names
    a site the question did not offer, casts no vote. A tie goes to the tied site
    that was named first, so with the greedy reply listed first the result does
    not depend on a random draw."""
    offered = {site.index for site in item.sites}
    ballots: list[int] = []
    for reply in replies:
        result = grade(item, reply)
        if result.parsed is not None and result.reason in ("correct", "wrong_site"):
            ballots.append(int(result.parsed))
    counts = collections.Counter(b for b in ballots if b in offered)
    if not counts:
        return Vote(None, {}, len(replies), 0)
    top = max(counts.values())
    winner = next(b for b in ballots if counts[b] == top)
    return Vote(winner, dict(counts), len(replies), len(ballots))


@dataclass
class VoteRun:
    run: Run  # one row per item; `replies` holds the winning answer line
    samples: list[list[str]] = field(default_factory=list)
    votes: list[Vote] = field(default_factory=list)

    def mean_agreement(self) -> float:
        values = [v.agreement for v in self.votes if v.answer is not None]
        return sum(values) / len(values) if values else float("nan")


def run_vote(
    sampler: Sampler,
    items: Sequence[Item],
    prompt_for: PromptFor,
    n_samples: int,
    name: str,
) -> VoteRun:
    """Ask each question `n_samples` times and take the majority site.

    `sampler(prompt, k)` returns the k-th reply to the prompt, k from 0. Reply 0
    is meant to be the greedy one; the others are sampled.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    samples, votes, replies, correct, reasons = [], [], [], [], []
    for item in items:
        prompt = prompt_for(item)
        drawn = [sampler(prompt, k) for k in range(n_samples)]
        result = vote(item, drawn)
        samples.append(drawn)
        votes.append(result)
        if result.answer is None:
            replies.append("")
            correct.append(False)
            reasons.append("unparsable")
        else:
            replies.append(f"ANSWER: {result.answer}")
            correct.append(result.answer == item.answer_index)
            reasons.append("correct" if correct[-1] else "wrong_site")
    run = Run(name=name, items=list(items), replies=replies, correct=correct, reasons=reasons)
    return VoteRun(run=run, samples=samples, votes=votes)


def lookup_sampler(table: Mapping[str, Sequence[str]]) -> Sampler:
    """A sampler that answers from replies made earlier: `table[prompt][k]`."""

    def call(prompt: str, k: int) -> str:
        try:
            return table[prompt][k]
        except (KeyError, IndexError):
            raise KeyError(
                "no stored reply for this prompt and sample number; the replies were generated "
                "for different items, a different prompt, or fewer samples"
            ) from None

    return call
