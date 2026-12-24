"""LoRA fine-tuning on the training split, the fourth way of helping a model.

Few-shot and reasoning change the prompt. This changes the weights: a LoRA
adapter is trained on solved items from the training split, with the zero-shot
prompt as input and the answer line as the target, and is then asked the same
300 questions as everything else.

The part that decides whether the result means anything is what the training set
is allowed to contain. `training_pool` applies the rule `ExampleSelector` applies
to each question (never the question's own item, reaction, substrate or patent),
but against all the questions at once, because an adapter has no per-question
pool: whatever it trains on, it carries into every answer.

Only the pure functions are imported with the module. Everything that needs torch,
peft or transformers imports them when it is called, so the tests and the rest
of the package run without them.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .conditions import ExampleSelector, VoteRun, lookup_sampler, run_condition, run_vote
from .items import Item
from .prompts import build_prompt, build_reasoning_prompt

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

# Share of each tier in the 300 released questions. The training split holds
# mostly easy items, and a random draw from it would teach the leaving-group order
# and little else, so the default draw follows the question mix instead.
TEST_TIER_MIX = {"easy": 100, "core": 150, "hard": 50}


# ----------------------------------------------------------------------------
# what the adapter may train on
# ----------------------------------------------------------------------------


@dataclass
class Exclusions:
    """Why training items were removed from the pool, counted once per item.

    An item is counted under the first reason that applies, in this order, so the
    counts add up to `removed`.
    """

    item_id: int = 0
    reaction: int = 0
    substrate: int = 0
    patent: int = 0
    kept: int = 0

    @property
    def removed(self) -> int:
        return self.item_id + self.reaction + self.substrate + self.patent

    def summary(self) -> str:
        return (
            f"kept {self.kept} training items; removed {self.removed} "
            f"({self.patent} from a patent of a question, {self.substrate} with a question's "
            f"substrate, {self.reaction} from a question's reaction, {self.item_id} that "
            "are a question)"
        )


def training_pool(
    train: Sequence[Item], questions: Sequence[Item], allow_same_patent: bool = False
) -> tuple[list[Item], Exclusions]:
    """The training items that are safe to train on given these questions.

    Same rule as `ExampleSelector._blocked`, applied to every question at once.
    A training item goes when it has the item id or reaction id of any question,
    when its substrate is any question's substrate, or, unless `allow_same_patent`
    is set, when its patent is any question's patent. Items from the test split are
    refused outright, as the selector does.
    """
    bad = [item.item_id for item in train if item.split in ("test", "dropped")]
    if bad:
        raise ValueError(
            f"the training pool holds {len(bad)} items from the test split (first: {bad[0]}); "
            "an adapter may only be trained on the training split"
        )
    ids = {q.item_id for q in questions}
    reactions = {q.reaction_id for q in questions if q.reaction_id}
    substrates = {q.substrate for q in questions}
    patents = {q.patent for q in questions if q.patent}

    pool, counts = [], Exclusions()
    for item in train:
        if item.item_id in ids:
            counts.item_id += 1
        elif item.reaction_id and item.reaction_id in reactions:
            counts.reaction += 1
        elif item.substrate in substrates:
            counts.substrate += 1
        elif not allow_same_patent and item.patent and item.patent in patents:
            counts.patent += 1
        else:
            pool.append(item)
    counts.kept = len(pool)
    return pool, counts


def check_no_leak(
    pool: Sequence[Item], questions: Sequence[Item], allow_same_patent: bool = False
) -> None:
    """Raise if any pool item would be blocked by `ExampleSelector` for any question.

    `training_pool` is meant to make this pass. It is a second implementation of
    the same rule, written against the selector itself, so that the two cannot
    drift apart unnoticed.
    """
    selector = ExampleSelector([], k=0, allow_same_patent=allow_same_patent)
    for question in questions:
        for candidate in pool:
            if selector._blocked(question, candidate):
                raise AssertionError(
                    f"training item {candidate.item_id} is blocked for question "
                    f"{question.item_id} (same item, reaction, substrate or patent)"
                )


def sample_training_items(
    pool: Sequence[Item],
    n: int,
    seed: int = 0,
    tier_mix: Mapping[str, float] | None = None,
) -> list[Item]:
    """Draw `n` items, by tier in the proportions of `tier_mix`.

    A tier with fewer items than its share gives all of them, and the shortfall
    goes to the other tiers in proportion. With `tier_mix=None` the draw is plain
    random. The result is shuffled and depends only on `seed` and the pool.
    """
    rng = random.Random(seed)
    ordered = sorted(pool, key=lambda item: item.item_id)
    n = min(n, len(ordered))
    if tier_mix is None:
        rng.shuffle(ordered)
        return ordered[:n]

    by_tier: dict[str, list[Item]] = {}
    for item in ordered:
        by_tier.setdefault(item.tier, []).append(item)
    for members in by_tier.values():
        rng.shuffle(members)
    weights = {t: tier_mix.get(t, 0.0) for t in by_tier if tier_mix.get(t, 0.0) > 0}
    taken: dict[str, int] = dict.fromkeys(weights, 0)
    remaining = n
    open_tiers = set(weights)
    while remaining > 0 and open_tiers:
        total = sum(weights[t] for t in open_tiers)
        progressed = 0
        for tier in sorted(open_tiers):
            want = max(1, round(remaining * weights[tier] / total))
            give = min(want, len(by_tier[tier]) - taken[tier], remaining - progressed)
            taken[tier] += give
            progressed += give
            if taken[tier] >= len(by_tier[tier]):
                open_tiers.discard(tier)
        if progressed == 0:
            break
        remaining -= progressed
    chosen = [item for tier in weights for item in by_tier[tier][: taken[tier]]]
    rng.shuffle(chosen)
    return chosen


def tier_counts(items: Sequence[Item]) -> dict[str, int]:
    return dict(Counter(item.tier for item in items))


# ----------------------------------------------------------------------------
# examples
# ----------------------------------------------------------------------------


def sft_pair(item: Item) -> tuple[str, str]:
    """(prompt, completion): the zero-shot prompt and the answer line, nothing else.

    The prompt is `build_prompt(item)` unchanged, so the adapter is tested on the
    same text the zero-shot run saw. The completion is exactly the line the grader
    reads.
    """
    return build_prompt(item), f"ANSWER: {item.answer_index}"


@dataclass
class Encoded:
    item_id: str
    input_ids: list[int]
    labels: list[int]  # -100 where the loss is not taken (the prompt)


def encode_example(
    tokenizer: Any,
    render: Callable[[str], str],
    item: Item,
    max_len: int = 1024,
) -> Encoded | None:
    """Token ids for one item, with the loss on the completion only.

    `render` puts the prompt into the model's chat format, the same function the
    evaluation uses, so training and evaluation see the same text. The completion
    ends with the end-of-turn token, which is what teaches the model to stop after
    the answer line. Returns None when the example is longer than `max_len`.
    """
    prompt, completion = sft_pair(item)
    prompt_ids = tokenizer(render(prompt), add_special_tokens=False)["input_ids"]
    end = tokenizer.eos_token or ""
    completion_ids = tokenizer(completion + end, add_special_tokens=False)["input_ids"]
    if len(prompt_ids) + len(completion_ids) > max_len:
        return None
    return Encoded(
        item_id=item.item_id,
        input_ids=prompt_ids + completion_ids,
        labels=[-100] * len(prompt_ids) + completion_ids,
    )


def encode_all(
    tokenizer: Any, render: Callable[[str], str], items: Sequence[Item], max_len: int = 1024
) -> tuple[list[Encoded], int]:
    """Encode every item; the second value is how many were too long and skipped."""
    out, skipped = [], 0
    for item in items:
        encoded = encode_example(tokenizer, render, item, max_len)
        if encoded is None:
            skipped += 1
        else:
            out.append(encoded)
    return out, skipped


# ----------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------


@dataclass
class TrainConfig:
    n_train: int = 3000
    epochs: float = 1.0
    micro_batch: int = 2
    grad_accum: int = 8
    learning_rate: float = 2e-4
    warmup_fraction: float = 0.05
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    max_len: int = 1024
    seed: int = 0
    save_every: int = 20  # optimizer steps between checkpoints
    tier_mix: dict[str, float] | None = field(default_factory=lambda: dict(TEST_TIER_MIX))

    @property
    def batch(self) -> int:
        return self.micro_batch * self.grad_accum


def total_steps(n_examples: int, cfg: TrainConfig) -> int:
    return max(1, math.ceil(n_examples * cfg.epochs / cfg.batch))


def example_order(n_examples: int, steps: int, cfg: TrainConfig) -> list[int]:
    """Which example each training slot uses: a fresh shuffle per epoch, from the seed.

    Fixed by `seed` alone, so a run that resumes at step s sees the same examples
    from there on as an uninterrupted run would have.
    """
    rng = random.Random(cfg.seed)
    order: list[int] = []
    while len(order) < steps * cfg.batch:
        epoch = list(range(n_examples))
        rng.shuffle(epoch)
        order.extend(epoch)
    return order[: steps * cfg.batch]


def lr_at(step: int, steps: int, cfg: TrainConfig) -> float:
    """Linear warm-up, then cosine decay to a tenth of the peak."""
    warm = max(1, round(steps * cfg.warmup_fraction))
    if step < warm:
        return cfg.learning_rate * (step + 1) / warm
    progress = (step - warm) / max(1, steps - warm)
    return cfg.learning_rate * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def run_signature(encoded: Sequence[Encoded], cfg: TrainConfig, model_id: str) -> str:
    """A hash of what a checkpoint was trained on, so a resume cannot mix runs."""
    body = json.dumps(
        {
            "model": model_id,
            "config": asdict(cfg),
            "items": [e.item_id for e in encoded],
        },
        sort_keys=True,
    )
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def collate(batch: Sequence[Encoded], pad_id: int):
    """Right-padded tensors for training: input_ids, attention_mask, labels."""
    import torch

    width = max(len(e.input_ids) for e in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for row, e in enumerate(batch):
        n = len(e.input_ids)
        ids[row, :n] = torch.tensor(e.input_ids)
        labels[row, :n] = torch.tensor(e.labels)
        mask[row, :n] = 1
    return ids, mask, labels


def attach_lora(model: Any, cfg: TrainConfig, targets: Sequence[str] = LORA_TARGETS):
    """Wrap a loaded (possibly 4-bit) causal LM with a trainable LoRA adapter."""
    from peft import LoraConfig, get_peft_model

    model.config.use_cache = False
    # transformers 5 renamed the method and its keyword
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    config = LoraConfig(
        r=cfg.rank,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        target_modules=list(targets),
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, config)


def prepare_for_generation(model: Any) -> Any:
    """Undo what training switched on: dropout off, activation checkpointing off, cache on."""
    model.eval()
    for name in ("activation_checkpointing_disable", "gradient_checkpointing_disable"):
        if hasattr(model, name):
            getattr(model, name)()
            break
    model.config.use_cache = True
    return model


def _save_checkpoint(model, optimizer, scaler, step, signature, out_dir: Path) -> None:
    """Write adapter, optimizer and step to `out_dir/ckpt` without ever leaving it half-written."""
    import torch

    tmp, final, old = out_dir / "ckpt.tmp", out_dir / "ckpt", out_dir / "ckpt.old"
    for leftover in (tmp, old):
        shutil.rmtree(leftover, ignore_errors=True)
    tmp.mkdir(parents=True)
    model.save_pretrained(tmp / "adapter")
    torch.save(
        {
            "step": step,
            "signature": signature,
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
        },
        tmp / "state.pt",
    )
    if final.exists():
        os.replace(final, old)
    os.replace(tmp, final)
    shutil.rmtree(old, ignore_errors=True)


def load_checkpoint(model, optimizer, scaler, signature, out_dir: str | Path) -> int:
    """Restore the last checkpoint into `model` and return its step, or 0 when there is none.

    Raises if the checkpoint was made with a different model, configuration or
    training set, because continuing it would train on a different order than it was
    planned for.
    """
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    ckpt = Path(out_dir) / "ckpt"
    if not (ckpt / "state.pt").exists():
        return 0
    state = torch.load(ckpt / "state.pt", map_location="cpu", weights_only=False)
    if state["signature"] != signature:
        raise RuntimeError(
            f"the checkpoint in {ckpt} was made for a different model, configuration or "
            "training set. Delete it or point OUT_DIR somewhere new."
        )
    weights = load_file(str(ckpt / "adapter" / "adapter_model.safetensors"))
    set_peft_model_state_dict(model, weights)
    optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    return int(state["step"])


@dataclass
class TrainResult:
    steps: int
    resumed_from: int
    losses: list[float]  # mean loss of each optimizer step run in this call
    minutes: float  # time spent in this call only


def train_lora(
    model: Any,
    tokenizer: Any,
    encoded: Sequence[Encoded],
    cfg: TrainConfig,
    out_dir: str | Path,
    model_id: str = "model",
    log: Callable[[str], None] = print,
    stop_after: int | None = None,
) -> TrainResult:
    """Train the adapter on `encoded`, checkpointing every `cfg.save_every` steps.

    `model` is the output of `attach_lora`. When `out_dir/ckpt` holds a checkpoint
    of the same run, training continues from it. The final adapter is saved to
    `out_dir/adapter`. `stop_after` ends this call after that many steps, with a
    checkpoint written, which is how an interrupted session is simulated in tests.
    """
    import torch

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("the model has no trainable parameters; call attach_lora first")
    steps = total_steps(len(encoded), cfg)
    order = example_order(len(encoded), steps, cfg)
    signature = run_signature(encoded, cfg, model_id)

    device = next(model.parameters()).device
    on_gpu = device.type == "cuda"
    half = torch.bfloat16 if (on_gpu and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda") if (on_gpu and half == torch.float16) else None
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    start = load_checkpoint(model, optimizer, scaler, signature, out)
    if start:
        log(f"resuming from step {start} of {steps}")
    if start >= steps:
        log("the checkpoint already covers every step")

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    model.train()
    torch.manual_seed(cfg.seed + start)
    losses: list[float] = []
    started = time.time()
    for step in range(start, steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, steps, cfg)
        slots = order[step * cfg.batch : (step + 1) * cfg.batch]
        step_loss = 0.0
        for micro in range(cfg.grad_accum):
            first = micro * cfg.micro_batch
            chosen = [encoded[i] for i in slots[first : first + cfg.micro_batch]]
            ids, mask, labels = (t.to(device) for t in collate(chosen, pad_id))
            if on_gpu:
                with torch.autocast("cuda", dtype=half):
                    loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            else:
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            step_loss += float(loss.detach())
            scaled = loss / cfg.grad_accum
            (scaler.scale(scaled) if scaler else scaled).backward()
        if scaler:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
        if scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(step_loss / cfg.grad_accum)

        done = step + 1
        spent = (time.time() - started) / 60
        if done % 5 == 0 or done == steps or done == start + 1:
            per_step = spent / (done - start)
            log(
                f"step {done}/{steps}  loss {losses[-1]:.4f}  "
                f"{per_step * 60:.1f} s/step  about {per_step * (steps - done):.0f} min left"
            )
        stopping = stop_after is not None and done - start >= stop_after and done < steps
        if (done % cfg.save_every == 0 and done < steps) or stopping:
            _save_checkpoint(model, optimizer, scaler, done, signature, out)
        if stopping:
            return TrainResult(
                steps=done, resumed_from=start, losses=losses, minutes=(time.time() - started) / 60
            )
    model.save_pretrained(out / "adapter")
    _save_checkpoint(model, optimizer, scaler, steps, signature, out)
    log_path = out / "train_log.json"
    earlier: list[float] = []
    if start and log_path.exists():
        try:
            earlier = json.loads(log_path.read_text()).get("losses", [])[:start]
        except ValueError:
            earlier = []
    log_path.write_text(
        json.dumps(
            {"config": asdict(cfg), "signature": signature, "losses": earlier + losses}, indent=1
        )
    )
    return TrainResult(
        steps=steps, resumed_from=start, losses=losses, minutes=(time.time() - started) / 60
    )


# ----------------------------------------------------------------------------
# asking the questions
# ----------------------------------------------------------------------------


def generate_missing(
    model: Any,
    tokenizer: Any,
    render: Callable[[str], str],
    prompts: Sequence[str],
    cache_path: str | Path,
    max_new_tokens: int,
    batch_size: int,
    log: Callable[[str], None] = print,
) -> tuple[dict[str, str], float]:
    """Greedy replies for the prompts not yet in `cache_path`; returns (table, minutes).

    The table is written after every batch, longest prompts first, and a batch that
    runs out of GPU memory is retried at half the size.
    """
    import torch

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    table: dict[str, str] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [p for p in dict.fromkeys(prompts) if p not in table]
    log(f"{cache_path.name}: {len(prompts) - len(todo)} already answered, {len(todo)} to go")
    todo.sort(key=lambda p: -len(tokenizer(render(p), add_special_tokens=False)["input_ids"]))
    model.eval()
    size, position, started = max(1, batch_size), 0, time.time()
    while position < len(todo):
        batch = todo[position : position + size]
        enc = tokenizer(
            [render(p) for p in batch], return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
        try:
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tokenizer.pad_token_id,
                )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if size == 1:
                raise
            size = max(1, size // 2)
            log(f"out of memory, batch size is now {size}")
            continue
        new_tokens = out[:, enc["input_ids"].shape[1] :]
        texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        table.update(zip(batch, texts, strict=True))
        position += len(batch)
        cache_path.write_text(json.dumps(table))
    return table, (time.time() - started) / 60


# ----------------------------------------------------------------------------
# earlier conditions, rebuilt from their cached replies
# ----------------------------------------------------------------------------


def slug_for(model_id: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id)


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def rebuild_cached_conditions(
    items: Sequence[Item],
    train: Sequence[Item],
    results_dir: str | Path,
    model_id: str,
    k_shots: int = 5,
    n_samples: int = 5,
    temperature: float = 0.7,
) -> tuple[dict[str, Any], list[str]]:
    """Score few-shot, reasoning and voting from the reply files the other notebook saved.

    Returns ({name: Run or VoteRun's run}, notes). A condition whose file is missing,
    or does not hold a reply for every one of these questions, is left out and named
    in the notes, so the table shows only what was really measured on this model and
    these items.
    """
    results = Path(results_dir)
    slug = slug_for(model_id)
    runs: dict[str, Any] = {}
    notes: list[str] = []

    selector = ExampleSelector(train, k=k_shots)
    fewshot = _load(results / f"{slug}_fewshot_k{k_shots}.json")
    name = f"few-shot (k={k_shots})"
    if fewshot is None:
        notes.append(f"{name}: no file {slug}_fewshot_k{k_shots}.json in {results}")
    else:
        try:
            runs[name] = run_condition(lambda p: fewshot[p], items, selector.prompt_for, name)
        except KeyError:
            notes.append(f"{name}: the saved replies do not cover these questions")

    reasoning = _load(results / f"{slug}_reasoning.json")
    if reasoning is None:
        notes.append(f"reasoning: no file {slug}_reasoning.json in {results}")
    else:
        try:
            runs["reasoning"] = run_condition(
                lambda p: reasoning[p], items, build_reasoning_prompt, "reasoning"
            )
        except KeyError:
            notes.append("reasoning: the saved replies do not cover these questions")

    sampled_file = f"{slug}_reasoning_samples_n{n_samples - 1}_t{temperature}.json"
    sampled = _load(results / sampled_file)
    name = f"reasoning + voting ({n_samples} votes)"
    if reasoning is None or sampled is None:
        notes.append(f"{name}: needs {slug}_reasoning.json and {sampled_file} in {results}")
    else:
        try:
            ballots = {
                build_reasoning_prompt(i): [reasoning[build_reasoning_prompt(i)]]
                + sampled[build_reasoning_prompt(i)]
                for i in items
            }
            voted: VoteRun = run_vote(
                lookup_sampler(ballots), items, build_reasoning_prompt, n_samples, name
            )
            runs[name] = voted.run
        except KeyError:
            notes.append(f"{name}: the saved replies do not cover these questions")
    return runs, notes
