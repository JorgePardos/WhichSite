import hashlib
from pathlib import Path

import pytest

from whichsite.compare import as_table, comparison_rows
from whichsite.conditions import (
    ExampleSelector,
    collect_prompts,
    lookup_sampler,
    run_condition,
    run_vote,
    vote,
)
from whichsite.items import read_items
from whichsite.prompts import (
    REASONING_INSTRUCTIONS,
    SITE_INSTRUCTIONS,
    build_fewshot_prompt,
    build_prompt,
    build_reasoning_prompt,
)

from .conftest import make_item

DATA = Path(__file__).resolve().parent.parent / "data"

# sha256 of the 300 zero-shot prompts of data/test.jsonl, joined by a NUL line. The replies
# already generated for those prompts are cached by prompt text, so a change to the zero-shot
# prompt would silently orphan them and make old and new runs incomparable.
ZERO_SHOT_PROMPT_HASH = "f6c4bcd3d54294992ffe3601332f0329877f2799f147d97de084e73c59e92516"


def _pool():
    train = [
        make_item("ws-t1", "Clc1ncc(Cl)cn1", answer_index=1),
        make_item("ws-t2", "Clc1ncnc(Cl)c1", answer_index=1),
        make_item("ws-t3", "Brc1ccc(F)cc1", partner="OB(O)c1ccccc1", tier="easy"),
        make_item("ws-t4", "Brc1ccc(Cl)cc1", partner="OB(O)c1ccccc1", tier="easy"),
    ]
    for n, item in enumerate(train):
        item.split = "train"
        item.reaction_id = f"ord-train-{n}"
        item.patent = f"US0000000{n}"
    return train


def test_the_zero_shot_prompt_has_not_changed():
    items = read_items(DATA / "test.jsonl")
    joined = "\n\x00\n".join(build_prompt(item) for item in items)
    assert hashlib.sha256(joined.encode()).hexdigest() == ZERO_SHOT_PROMPT_HASH


def test_a_fewshot_prompt_without_examples_is_the_zero_shot_prompt(item):
    assert build_fewshot_prompt(item, []) == build_prompt(item)


def test_fewshot_prompt_shows_each_example_with_its_answer_and_nothing_else(item):
    examples = _pool()[:2]
    prompt = build_fewshot_prompt(item, examples)
    assert prompt.count("Example ") == 2
    assert f"ANSWER: {examples[0].answer_index}" in prompt
    question_only = build_prompt(item).split(SITE_INSTRUCTIONS + "\n\n", 1)[1]
    assert prompt.endswith(question_only)
    for example in examples:
        assert example.product not in prompt
        assert example.patent not in prompt
    # the question comes last and carries no answer line of its own
    question = prompt.rsplit("Now the question to answer.", 1)[1]
    assert "ANSWER:" not in question


def test_reasoning_prompt_asks_for_a_comparison_and_keeps_the_answer_line(item):
    prompt = build_reasoning_prompt(item)
    assert prompt.startswith(REASONING_INSTRUCTIONS)
    assert "compare the candidate sites" in prompt
    assert "ANSWER: <atom index>" in prompt
    assert item.substrate in prompt and item.partner in prompt


def test_selector_picks_the_closest_substrates_and_puts_the_closest_last():
    pool = _pool()
    query = make_item("ws-q", "Clc1ncc(Cl)cn1", partner="NCCC")
    query.patent = "US99999999"
    # the identical substrate in the pool is blocked
    chosen = ExampleSelector(pool, k=2).select(query)
    assert len(chosen) == 2 and "ws-t1" not in [c.item_id for c in chosen]
    similar = make_item("ws-q2", "Clc1ncnc(Cl)c1", partner="NCCC")
    similar.patent = "US99999998"
    chosen = ExampleSelector(pool, k=3).select(similar)
    assert chosen[-1].item_id == "ws-t1"  # the nearest is the last one shown


def test_the_question_itself_never_comes_back_as_an_example():
    pool = _pool()
    own = pool[0]
    selector = ExampleSelector(pool, k=10)
    assert own.item_id not in [e.item_id for e in selector.select(own)]
    # same reaction under a different item id
    twin = make_item("ws-twin", "Clc1ncnc(Cl)c1")
    twin.reaction_id = own.reaction_id
    assert own.item_id not in [e.item_id for e in selector.select(twin)]
    # same substrate under another id and reaction
    again = make_item("ws-again", own.substrate)
    assert own.item_id not in [e.item_id for e in selector.select(again)]


def test_examples_from_the_same_patent_are_left_out_unless_allowed():
    pool = _pool()
    query = make_item("ws-q", "Clc1ncnc(Cl)c1")
    query.patent = pool[1].patent
    assert pool[1].item_id not in [e.item_id for e in ExampleSelector(pool, k=10).select(query)]
    allowed = ExampleSelector(pool, k=10, allow_same_patent=True).select(query)
    assert pool[1].item_id not in [e.item_id for e in allowed]  # same substrate, still blocked
    other = make_item("ws-q3", "Clc1ccc(Cl)nc1")
    other.patent = pool[0].patent
    assert pool[0].item_id not in [e.item_id for e in ExampleSelector(pool, k=10).select(other)]
    assert pool[0].item_id in [
        e.item_id for e in ExampleSelector(pool, k=10, allow_same_patent=True).select(other)
    ]


def test_a_pool_with_test_items_is_refused():
    pool = _pool()
    pool[2].split = "test"
    with pytest.raises(ValueError, match="test split"):
        ExampleSelector(pool)


def test_on_the_real_data_no_selected_example_is_a_test_item_or_shares_its_reaction():
    train = read_items(DATA / "train.jsonl")
    test = read_items(DATA / "test.jsonl")[:40]
    selector = ExampleSelector(train, k=5)
    train_ids = {t.item_id for t in train}
    for item in test:
        chosen = selector.select(item)
        assert len(chosen) == 5
        assert {c.item_id for c in chosen} <= train_ids
        assert item.item_id not in {c.item_id for c in chosen}
        assert item.reaction_id not in {c.reaction_id for c in chosen}
        assert item.substrate not in {c.substrate for c in chosen}
        assert item.patent not in {c.patent for c in chosen}


def test_k_is_configurable_and_zero_gives_the_zero_shot_prompt(item):
    pool = _pool()
    assert len(ExampleSelector(pool, k=1).select(item)) == 1
    assert ExampleSelector(pool, k=0).prompt_for(item) == build_prompt(item)


def test_selection_is_deterministic(item):
    pool = _pool()
    first = [e.item_id for e in ExampleSelector(pool, k=3).select(item)]
    again = [e.item_id for e in ExampleSelector(list(reversed(pool)), k=3).select(item)]
    assert first == again


def _reply(item, index, text="Site comparison.\n"):
    return f"{text}ANSWER: {index}"


def test_vote_takes_the_majority_and_ignores_unreadable_replies(item):
    right, wrong = item.answer_index, item.sites[1].index
    result = vote(
        item, [_reply(item, wrong), _reply(item, right), "no line", _reply(item, right)]
    )
    assert result.answer == right
    assert result.counts == {wrong: 1, right: 2}
    assert result.n_replies == 4 and result.n_valid == 3
    assert result.agreement == pytest.approx(2 / 3)


def test_vote_ties_go_to_the_site_named_first(item):
    right, wrong = item.answer_index, item.sites[1].index
    assert vote(item, [_reply(item, wrong), _reply(item, right)]).answer == wrong
    assert vote(item, [_reply(item, right), _reply(item, wrong)]).answer == right


def test_vote_with_no_valid_reply_has_no_answer(item):
    result = vote(item, ["nothing", "ANSWER: 999", "ANSWER: no idea"])
    assert result.answer is None and result.n_valid == 0
    assert result.agreement != result.agreement  # nan


def test_run_vote_grades_the_winner_and_reports_agreement(items):
    def sampler(prompt, k):
        item = next(i for i in items if i.substrate in prompt)
        other = item.sites[1].index
        return _reply(item, item.answer_index if k < 2 else other)

    result = run_vote(sampler, items, build_reasoning_prompt, n_samples=3, name="vote")
    assert result.run.correct == [True] * len(items)
    assert result.mean_agreement() == pytest.approx(2 / 3)
    assert all(len(s) == 3 for s in result.samples)


def test_run_vote_with_one_sample_is_the_plain_reply(items):
    def sampler(prompt, k):
        return "ANSWER: 1"

    one = run_vote(sampler, items, build_reasoning_prompt, n_samples=1, name="v")
    plain = run_condition(lambda p: "ANSWER: 1", items, build_reasoning_prompt, "p")
    assert one.run.correct == plain.correct
    with pytest.raises(ValueError):
        run_vote(sampler, items, build_reasoning_prompt, n_samples=0, name="v")


def test_lookup_sampler_replays_stored_replies_and_explains_a_gap(items):
    prompts = collect_prompts(items, build_reasoning_prompt)
    table = {p: [f"ANSWER: {k}" for k in range(2)] for p in prompts}
    sampler = lookup_sampler(table)
    assert sampler(prompts[0], 1) == "ANSWER: 1"
    with pytest.raises(KeyError, match="no stored reply"):
        sampler(prompts[0], 2)
    with pytest.raises(KeyError, match="no stored reply"):
        sampler("another prompt", 0)


def test_collect_prompts_is_ordered_and_distinct(items):
    prompts = collect_prompts(items + items, build_reasoning_prompt)
    assert len(prompts) == len(items) and len(set(prompts)) == len(prompts)


def test_comparison_table_has_one_row_per_condition_and_a_paired_difference(items):
    flags = {
        "zero-shot": [True, False, False],
        "few-shot": [True, True, False],
        "random": [False, False, True],
    }
    rows = comparison_rows(items, flags, reference="zero-shot", unparsable={"zero-shot": 0.0})
    assert [r.system for r in rows] == ["zero-shot", "few-shot", "random"]
    assert rows[0].is_reference and rows[0].difference == 0.0
    assert rows[1].difference == pytest.approx(1 / 3)
    assert rows[1].low <= rows[1].difference <= rows[1].high
    table = as_table(rows, chance=0.47)
    assert len(table) == 4 and table[-1]["system"] == "chance level"
    assert table[0]["minus zero-shot"] == "-" and table[0]["no answer line"] == "0%"
    assert table[2]["no answer line"] == "-"


def test_comparison_rejects_a_missing_reference_and_misaligned_answers(items):
    with pytest.raises(ValueError, match="reference"):
        comparison_rows(items, {"a": [True] * 3}, reference="zero-shot")
    with pytest.raises(ValueError, match="answers for"):
        comparison_rows(items, {"zero-shot": [True]}, reference="zero-shot")
