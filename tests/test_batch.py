import pytest

from whichsite.batch import collect_prompts, lookup_model
from whichsite.runner import evaluate


def test_collect_prompts_lists_main_controls_and_probe(items):
    prompts = collect_prompts(items)
    # one prompt per item for the main pass, each control and the memorisation probe
    assert len(prompts) == 4 * len(items)
    assert len(set(prompts)) == len(prompts)


def test_collect_prompts_follows_the_options(items):
    assert len(collect_prompts(items, controls=(), check_memorisation=False)) == len(items)
    assert len(collect_prompts(items, controls=("shuffled_partner",))) == 3 * len(items)


def test_a_lookup_model_reproduces_a_direct_evaluation(items):
    def model(prompt: str) -> str:
        return "ANSWER: 1"

    direct = evaluate(model, items, name="m")
    replies = {prompt: model(prompt) for prompt in collect_prompts(items)}
    batched = evaluate(lookup_model(replies), items, name="m")
    assert batched.main.correct == direct.main.correct
    assert batched.as_dict() == direct.as_dict()


def test_lookup_model_explains_a_missing_reply(items):
    with pytest.raises(KeyError, match="no stored reply"):
        lookup_model({})("anything")
