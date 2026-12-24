import json
from pathlib import Path

import pytest

from whichsite.conditions import ExampleSelector
from whichsite.finetune import (
    TEST_TIER_MIX,
    Encoded,
    TrainConfig,
    check_no_leak,
    encode_example,
    example_order,
    lr_at,
    rebuild_cached_conditions,
    run_signature,
    sample_training_items,
    sft_pair,
    total_steps,
    training_pool,
)
from whichsite.generalise import (
    agreement_with_prior,
    generalisation_table,
    named_sites,
    reading,
    slices,
)
from whichsite.grade import grade
from whichsite.items import read_items
from whichsite.prompts import build_prompt, build_reasoning_prompt

from .conftest import make_item

DATA = Path(__file__).resolve().parent.parent / "data"


def _train(n=12):
    out = []
    for k in range(n):
        item = make_item(
            f"ws-t{k}",
            "Clc1ncc(Cl)cn1" if k % 2 else "Clc1ncnc(Cl)c1",
            tier=("easy", "core", "hard")[k % 3],
        )
        item.split = "train"
        item.reaction_id = f"ord-t{k}"
        item.patent = f"US{k:08d}"
        out.append(item)
    return out


def _question(**kw):
    q = make_item("ws-q", "Brc1ccc(Cl)cc1", partner="OB(O)c1ccccc1", **kw)
    q.split = "test"
    q.reaction_id = "ord-q"
    q.patent = "US99999999"
    return q


# --- what the adapter may train on -------------------------------------------------


def test_the_pool_drops_the_questions_item_reaction_substrate_and_patent():
    train = _train(6)
    q = _question()
    train[0].item_id = q.item_id  # the question itself
    train[1].reaction_id = q.reaction_id  # same reaction
    train[2].substrate = q.substrate  # same substrate
    train[3].patent = q.patent  # same patent
    pool, counts = training_pool(train, [q])
    assert [i.item_id for i in pool] == ["ws-t4", "ws-t5"]
    assert (counts.item_id, counts.reaction, counts.substrate, counts.patent) == (1, 1, 1, 1)
    assert counts.kept == 2 and counts.removed == 4


def test_an_item_is_counted_once_under_its_first_reason():
    train = _train(1)
    q = _question()
    train[0].reaction_id, train[0].patent, train[0].substrate = q.reaction_id, q.patent, q.substrate
    _, counts = training_pool(train, [q])
    assert (counts.reaction, counts.substrate, counts.patent) == (1, 0, 0)


def test_the_same_patent_can_be_allowed_on_request():
    train = _train(2)
    q = _question()
    train[0].patent = q.patent
    assert len(training_pool(train, [q])[0]) == 1
    assert len(training_pool(train, [q], allow_same_patent=True)[0]) == 2


def test_the_pool_refuses_test_items():
    train = _train(3)
    train[1].split = "test"
    with pytest.raises(ValueError, match="test split"):
        training_pool(train, [_question()])


def test_the_pool_obeys_the_same_rule_as_the_example_selector():
    train = _train(8)
    questions = [_question(), _question()]
    questions[1].item_id, questions[1].patent = "ws-q2", "US00000003"
    questions[1].substrate = train[5].substrate
    pool, _ = training_pool(train, questions)
    check_no_leak(pool, questions)  # passes
    with pytest.raises(AssertionError, match="blocked"):
        check_no_leak(train, questions)  # the unfiltered split does not
    # and the selector, handed the filtered pool, never returns an item the pool dropped
    selector = ExampleSelector(pool, k=len(pool))
    dropped = {i.item_id for i in train} - {i.item_id for i in pool}
    for q in questions:
        assert not dropped & {e.item_id for e in selector.select(q)}


def test_the_real_split_has_nothing_in_common_with_the_questions_after_filtering():
    train = read_items(DATA / "train.jsonl")
    questions = read_items(DATA / "test.jsonl")
    pool, counts = training_pool(train, questions)
    assert counts.removed > 0 and counts.kept == len(pool) > 5000
    patents = {q.patent for q in questions}
    assert not patents & {i.patent for i in pool}
    assert not {q.substrate for q in questions} & {i.substrate for i in pool}
    assert not {q.reaction_id for q in questions} & {i.reaction_id for i in pool}
    assert all(i.split == "train" for i in pool)
    check_no_leak(pool, questions[:25])


def test_the_draw_follows_the_tier_mix_and_is_reproducible():
    pool = read_items(DATA / "train.jsonl")
    first = sample_training_items(pool, 600, seed=1, tier_mix=TEST_TIER_MIX)
    again = sample_training_items(pool, 600, seed=1, tier_mix=TEST_TIER_MIX)
    assert [i.item_id for i in first] == [i.item_id for i in again]
    assert len(first) == 600 and len({i.item_id for i in first}) == 600
    share = {t: sum(i.tier == t for i in first) / 600 for t in TEST_TIER_MIX}
    assert share["easy"] == pytest.approx(1 / 3, abs=0.02)
    assert share["core"] == pytest.approx(1 / 2, abs=0.02)
    other = sample_training_items(pool, 600, seed=2, tier_mix=TEST_TIER_MIX)
    assert {i.item_id for i in other} != {i.item_id for i in first}


def test_a_small_tier_gives_all_it_has_and_the_rest_fills_up():
    pool = _train(12)
    got = sample_training_items(pool, 12, seed=0, tier_mix={"easy": 1, "core": 1, "hard": 10})
    assert len(got) == 12
    assert len(sample_training_items(pool, 99, seed=0)) == 12


# --- examples ----------------------------------------------------------------------


def test_the_prompt_is_the_zero_shot_prompt_and_the_target_is_the_answer_line(item):
    prompt, completion = sft_pair(item)
    assert prompt == build_prompt(item)
    assert completion == f"ANSWER: {item.answer_index}"
    assert grade(item, completion).correct


class _Tok:
    eos_token = "<end>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 200 for c in text.replace("<end>", "\x01")]}


def test_the_loss_is_on_the_completion_only(item):
    tok = _Tok()
    encoded = encode_example(tok, lambda p: "[" + p + "]", item, max_len=5000)
    assert encoded is not None
    assert len(encoded.input_ids) == len(encoded.labels)
    visible = [t for t in encoded.labels if t != -100]
    assert len(visible) == len(f"ANSWER: {item.answer_index}") + 1  # the answer line and the end
    assert encoded.labels[-len(visible) :] == visible
    assert encoded.labels[: -len(visible)] == [-100] * (len(encoded.labels) - len(visible))
    assert encode_example(tok, lambda p: p, item, max_len=20) is None


# --- schedule and order ------------------------------------------------------------


def test_steps_order_and_schedule():
    cfg = TrainConfig(micro_batch=2, grad_accum=4, epochs=1.5)
    assert cfg.batch == 8
    assert total_steps(100, cfg) == 19
    order = example_order(100, 19, cfg)
    assert len(order) == 19 * 8
    assert sorted(order[:100]) == list(range(100))  # the first epoch uses every example once
    assert order == example_order(100, 19, cfg)
    other = TrainConfig(seed=1, micro_batch=2, grad_accum=4, epochs=1.5)
    assert order != example_order(100, 19, other)
    rates = [lr_at(s, 100, cfg) for s in range(100)]
    assert rates[0] < rates[4] and max(rates) == pytest.approx(cfg.learning_rate, rel=0.05)
    assert rates[-1] == pytest.approx(cfg.learning_rate * 0.1, rel=0.1)


def test_a_signature_changes_with_the_data_the_config_or_the_model():
    enc = [Encoded("a", [1], [1]), Encoded("b", [1], [1])]
    base = run_signature(enc, TrainConfig(), "m")
    assert base == run_signature(enc, TrainConfig(), "m")
    assert base != run_signature(enc[:1], TrainConfig(), "m")
    assert base != run_signature(enc, TrainConfig(rank=8), "m")
    assert base != run_signature(enc, TrainConfig(), "other")


# --- the earlier conditions, rebuilt from their files ------------------------------


def test_cached_conditions_are_rebuilt_and_missing_ones_are_named(tmp_path, items):
    train = _train(6)
    slug = "m"
    selector = ExampleSelector(train, k=2)
    gold = {i.item_id: i.answer_index for i in items}
    reasoning = {build_reasoning_prompt(i): f"so\nANSWER: {gold[i.item_id]}" for i in items}
    (tmp_path / f"{slug}_reasoning.json").write_text(json.dumps(reasoning))
    runs, notes = rebuild_cached_conditions(items, train, tmp_path, slug, k_shots=2)
    assert list(runs) == ["reasoning"] and all(runs["reasoning"].correct)
    assert any("few-shot" in n for n in notes) and any("voting" in n for n in notes)

    fewshot = {selector.prompt_for(i): f"ANSWER: {gold[i.item_id]}" for i in items}
    (tmp_path / f"{slug}_fewshot_k2.json").write_text(json.dumps(fewshot))
    sampled = {p: [r] * 2 for p, r in reasoning.items()}
    (tmp_path / f"{slug}_reasoning_samples_n2_t0.7.json").write_text(json.dumps(sampled))
    runs, notes = rebuild_cached_conditions(items, train, tmp_path, slug, k_shots=2, n_samples=3)
    assert list(runs) == ["few-shot (k=2)", "reasoning", "reasoning + voting (3 votes)"]
    assert notes == []


def test_cached_replies_for_other_questions_are_not_silently_used(tmp_path, items):
    (tmp_path / "m_reasoning.json").write_text(json.dumps({"another prompt": "ANSWER: 1"}))
    runs, notes = rebuild_cached_conditions(items, _train(6), tmp_path, "m")
    assert "reasoning" not in runs
    assert any("do not cover" in n for n in notes)


# --- generalisation tables ---------------------------------------------------------


def _scored(n=8):
    out = []
    for k in range(n):
        item = make_item(f"ws-{k}", tier=("easy", "core", "hard", "core")[k % 4])
        item.prior_resistant = k % 2 == 1
        item.max_train_similarity = 0.3 + 0.05 * k
        out.append(item)
    return out


def test_slices_cover_tiers_prior_and_similarity():
    items = _scored()
    got = slices(items)
    assert {"all", "easy", "core", "hard", "prior wrong", "prior right"} <= set(got)
    assert len(got["prior wrong"]) == 4
    near = [m for name, m in got.items() if name.startswith("near")][0]
    far = [m for name, m in got.items() if name.startswith("far")][0]
    assert len(near) + len(far) == 8 and not set(near) & set(far)


def test_the_table_has_one_cell_per_slice_and_system():
    items = _scored()
    table = generalisation_table(items, {"a": [True] * 8, "b": [i.prior_resistant for i in items]})
    by = {row["slice"]: row for row in table}
    assert by["all"]["n"] == "8" and by["all"]["a"].startswith("1.00")
    assert by["prior wrong"]["b"].startswith("1.00") and by["prior right"]["b"].startswith("0.00")
    with pytest.raises(ValueError):
        generalisation_table(items, {"short": [True]})


def test_agreement_and_reading():
    items = _scored(4)
    replies = [f"ANSWER: {i.answer_index}" for i in items[:3]] + ["no idea"]
    named = named_sites(items, replies)
    assert named[:3] == [i.answer_index for i in items[:3]] and named[3] is None
    prior = [i.answer_index for i in items]
    assert agreement_with_prior(named, prior) == 0.75
    wrong = [i.prior_resistant for i in items]
    text = reading([True] * 4, [False] * 4, wrong, 0.75)
    assert "2 questions" in text and "2 right" in text and "75%" in text
    assert "cannot be split" in reading([True], [True], [False], 0.0)


# --- one real optimiser step on a tiny model ---------------------------------------


@pytest.fixture(scope="module")
def tiny():
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("safetensors")
    transformers = pytest.importorskip("transformers")
    name = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
    try:
        tok = transformers.AutoTokenizer.from_pretrained(name)
        model = transformers.AutoModelForCausalLM.from_pretrained(name)
    except Exception as err:  # offline, or the hub is unreachable
        pytest.skip(f"cannot load {name}: {err}")
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return torch, tok, model


def _render(tok):
    return lambda p: tok.apply_chat_template(
        [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
    )


def test_training_changes_the_adapter_and_a_resume_matches_an_uninterrupted_run(tiny, tmp_path):
    from whichsite.finetune import (
        attach_lora,
        encode_all,
        generate_missing,
        train_lora,
    )

    torch, tok, model = tiny
    cfg = TrainConfig(
        n_train=8,
        micro_batch=2,
        grad_accum=2,
        save_every=1,
        max_len=2048,
        rank=4,
        alpha=8,
        dropout=0.0,
    )
    pool = [i for i in read_items(DATA / "train.jsonl")[:40]]
    encoded, skipped = encode_all(tok, _render(tok), pool[:8], cfg.max_len)
    assert skipped == 0 and len(encoded) == 8

    def fresh():
        import copy

        torch.manual_seed(0)
        return attach_lora(copy.deepcopy(model), cfg)

    full = fresh()
    before = {k: v.clone() for k, v in full.state_dict().items() if "lora_B" in k}
    result = train_lora(full, tok, encoded, cfg, tmp_path / "full", "tiny", log=lambda s: None)
    assert result.steps == 2 and result.resumed_from == 0
    assert all(loss == loss for loss in result.losses)  # no nan
    after = {k: v for k, v in full.state_dict().items() if "lora_B" in k}
    assert any(not torch.equal(before[k], after[k]) for k in before)
    assert (tmp_path / "full" / "adapter" / "adapter_model.safetensors").exists()

    # a run cut after step 1 and resumed ends on the same adapter weights as the full run
    out = tmp_path / "cut"
    part = train_lora(fresh(), tok, encoded, cfg, out, "tiny", log=lambda s: None, stop_after=1)
    assert part.steps == 1 and not (out / "adapter").exists()
    resumed = fresh()
    res = train_lora(resumed, tok, encoded, cfg, out, "tiny", log=lambda s: None)
    assert res.resumed_from == 1 and len(res.losses) == 1
    again = {k: v for k, v in resumed.state_dict().items() if "lora_B" in k}
    for key in after:
        assert torch.allclose(after[key], again[key], atol=1e-6), key

    # a checkpoint from another run is refused
    with pytest.raises(RuntimeError, match="different model"):
        train_lora(fresh(), tok, encoded[:6], cfg, out, "tiny", log=lambda s: None)

    # and the tuned model can be asked questions
    questions = read_items(DATA / "test.jsonl")[:3]
    prompts = [build_prompt(q) for q in questions]
    table, minutes = generate_missing(
        full,
        tok,
        _render(tok),
        prompts,
        tmp_path / "r.json",
        max_new_tokens=6,
        batch_size=2,
        log=lambda s: None,
    )
    assert set(table) == set(prompts) and minutes >= 0
    again, _ = generate_missing(
        full,
        tok,
        _render(tok),
        prompts,
        tmp_path / "r.json",
        max_new_tokens=6,
        batch_size=2,
        log=lambda s: None,
    )
    assert again == table  # the second call answers from the file
