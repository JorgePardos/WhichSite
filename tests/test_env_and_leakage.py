import pytest

from whichsite.env import SelectivityEnv
from whichsite.items import read_items, write_items
from whichsite.leakage import recitation_prompt, recited_patent, split
from whichsite.prompts import build_prompt, marked_smiles


def test_prompt_tags_every_candidate_site(item):
    tagged = marked_smiles(item)
    for site in item.sites:
        assert f":{site.index}]" in tagged


def test_prompt_never_shows_the_answer(item):
    prompt = build_prompt(item)
    assert item.product not in prompt
    assert "ANSWER:" in prompt


def test_env_rewards_a_correct_answer(item):
    env = SelectivityEnv([item])
    observation = env.reset(0)
    assert "Candidate sites" in observation
    result = env.step(f"ANSWER: {item.answer_index}")
    assert result.reward == 1.0
    assert result.done and result.info["correct"]


def test_env_charges_for_hints(item):
    env = SelectivityEnv([item], hint_cost=0.25)
    env.reset(0)
    hint = env.hint("halogens")
    assert hint.reward == -0.25
    assert not hint.done
    result = env.step(f"ANSWER: {item.answer_index}")
    assert result.reward == pytest.approx(0.75)


def test_env_refuses_a_step_after_the_episode_ends(item):
    env = SelectivityEnv([item])
    env.reset(0)
    env.step("ANSWER: 0")
    with pytest.raises(RuntimeError):
        env.step("ANSWER: 0")


def test_shuffled_partner_control_changes_the_prompt(items):
    plain = SelectivityEnv(items)
    shuffled = SelectivityEnv(items, shuffled_partner=True)
    plain.reset(0)
    shuffled.reset(0)
    assert plain.observation() != shuffled.observation()


def test_split_is_deterministic_and_records_similarity(items):
    first = split(items, test_fraction=0.5, threshold=0.9)
    second = split(items, test_fraction=0.5, threshold=0.9)
    assert [i.item_id for i in first.test] == [i.item_id for i in second.test]
    for test_item in first.test:
        assert test_item.max_train_similarity is not None


def test_recitation_check_detects_the_patent_number(item):
    assert "UNKNOWN" in recitation_prompt(item)
    assert recited_patent(item, "ANSWER: US 1,234,567 B2")
    assert not recited_patent(item, "ANSWER: UNKNOWN")


def test_items_round_trip_through_jsonl(tmp_path, items):
    path = tmp_path / "items.jsonl"
    assert write_items(items, path) == len(items)
    restored = read_items(path)
    assert [i.item_id for i in restored] == [i.item_id for i in items]
    assert restored[0].sites[0].halogen == items[0].sites[0].halogen
