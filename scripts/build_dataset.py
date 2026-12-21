"""Rebuild the dataset end to end from ORD parquet shards.

    python scripts/build_dataset.py --cache .cache --out data

Downloads the six USPTO year shards listed below from the Open Reaction
Database's Hugging Face mirror (skipping any already in the cache), curates
items, annotates difficulty, splits on scaffolds, flags the prior-resistant
subset, samples the released evaluation set and runs the shortcut baselines.
Everything is seeded, so a rerun reproduces the files byte for byte.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import urllib.request
from pathlib import Path

from whichsite.annotate import annotate, mark_prior_resistant
from whichsite.baselines import HalogenOrder, PositionPrior, RandomChoice
from whichsite.curate import curate_parquet, deduplicate
from whichsite.items import write_items
from whichsite.leakage import split as split_items
from whichsite.metrics import breakdown, score_items

BASE = "https://huggingface.co/datasets/open-reaction-database/ord-data/resolve/main/"

# Years spread across the corpus rather than taken consecutively.
SHARDS = {
    1998: "data/5e/ord_dataset-5efc247455d702206edf2e3e9a7d611e.parquet",
    2004: "data/52/ord_dataset-52eb859eec1d012e947a2cf560024948.parquet",
    2008: "data/97/ord_dataset-9711b36895ef05e2fb77f0b439c5f985.parquet",
    2011: "data/8d/ord_dataset-8de1755b921e4726dc5a2851519cf398.parquet",
    2014: "data/3d/ord_dataset-3d996df040a270112aabe120c3727a51.parquet",
    2016: "data/87/ord_dataset-8739070cee44634940b6d9717333a5bb.parquet",
}

RELEASE_SIZES = {"core": 150, "hard": 50, "easy": 100}
SEED = 20261221


def download(cache: Path) -> dict[int, Path]:
    cache.mkdir(parents=True, exist_ok=True)
    paths = {}
    for year, relative in SHARDS.items():
        target = cache / f"uspto{year}.parquet"
        if not target.exists():
            print(f"downloading {year} ...", flush=True)
            urllib.request.urlretrieve(BASE + relative, target)
        paths[year] = target
    return paths


def eligible_for_release(item) -> bool:
    """Few enough sites to reason about, and not a near-failed reaction."""
    return item.n_sites() <= 3 and (item.yield_pct is None or item.yield_pct >= 40)


def sample_release(pool, rng) -> list:
    """Stratified by tier, then spread round-robin over reaction families."""
    chosen = []
    for tier, size in RELEASE_SIZES.items():
        candidates = [i for i in pool if i.tier == tier and eligible_for_release(i)]
        by_family = collections.defaultdict(list)
        for item in candidates:
            by_family[item.family].append(item)
        for family in by_family:
            rng.shuffle(by_family[family])
        families = sorted(by_family, key=lambda f: -len(by_family[f]))
        picks: list = []
        while len(picks) < min(size, len(candidates)):
            for family in families:
                if by_family[family] and len(picks) < size:
                    picks.append(by_family[family].pop())
        print(f"{tier}: {len(candidates)} eligible -> {len(picks)} released")
        chosen.extend(picks)
    rng.shuffle(chosen)
    return chosen


def run_baselines(train, items, label: str) -> dict:
    out: dict[str, dict] = {}
    print(f"\n--- baselines on {label} (n={len(items)}) ---")
    for model in (RandomChoice(seed=0), HalogenOrder(), PositionPrior().fit(train)):
        predictions = model.predict_all(items)
        correct = [p == item.answer_index for p, item in zip(predictions, items, strict=True)]
        overall = score_items(items, correct)
        print(f"{model.name:16s} {overall}")
        tiers = breakdown(items, correct, "tier")
        for tier, score in tiers.items():
            print(f"   {tier:5s} {score}")
        resistant = [i for i in items if i.prior_resistant]
        resistant_correct = [c for c, i in zip(correct, items, strict=True) if i.prior_resistant]
        out[model.name] = {
            "overall": vars(overall),
            "by_tier": {k: vars(v) for k, v in tiers.items()},
            "prior_resistant": vars(score_items(resistant, resistant_correct))
            if resistant
            else None,
        }
        if resistant:
            print(f"   prior-resistant subset {score_items(resistant, resistant_correct)}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=".cache")
    parser.add_argument("--out", default="data")
    parser.add_argument("--test-fraction", type=float, default=0.35)
    parser.add_argument("--threshold", type=float, default=0.9)
    args = parser.parse_args()

    out = Path(args.out)
    paths = download(Path(args.cache))

    reasons: collections.Counter[str] = collections.Counter()
    raw = []
    for year, path in paths.items():
        items, shard_reasons = curate_parquet(
            path, dataset_id=SHARDS[year].split("-")[-1][:-8], year=year
        )
        reasons.update(shard_reasons)
        raw.extend(items)
        read = sum(shard_reasons.values())
        print(f"{year}: {len(items)} items from {read} reactions", flush=True)

    items = annotate(list(deduplicate(raw)))
    print(f"\nraw {len(raw)} -> deduplicated {len(items)}")
    print("tiers:", dict(collections.Counter(i.tier for i in items)))

    report = split_items(items, test_fraction=args.test_fraction, threshold=args.threshold)
    mark_prior_resistant(report.train, report.test)
    print(report.summary())
    print(
        "prior-resistant in the test pool:",
        sum(1 for i in report.test if i.prior_resistant),
        f"of {len(report.test)}",
    )

    released = sample_release(report.test, random.Random(SEED))
    write_items(report.train, out / "train.jsonl")
    write_items(report.test, out / "test_full.jsonl")
    write_items(report.dropped, out / "dropped.jsonl")
    write_items(released, out / "test.jsonl")

    summary = {
        "reactions_read": sum(reasons.values()),
        "drop_reasons": dict(reasons.most_common()),
        "items_raw": len(raw),
        "items_deduplicated": len(items),
        "tiers": dict(collections.Counter(i.tier for i in items)),
        "families": dict(collections.Counter(i.family for i in items).most_common()),
        "split": {
            "train": len(report.train),
            "test_full": len(report.test),
            "dropped_for_similarity": len(report.dropped),
            "similarity_threshold": report.threshold,
        },
        "released": {
            "n": len(released),
            "tiers": dict(collections.Counter(i.tier for i in released)),
            "families": dict(collections.Counter(i.family for i in released).most_common()),
            "prior_resistant": sum(1 for i in released if i.prior_resistant),
        },
        "baselines": {
            "released": run_baselines(report.train, released, "the released set"),
            "test_full": run_baselines(report.train, report.test, "the full test pool"),
        },
    }
    (out / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nwrote {out}/test.jsonl, train.jsonl, test_full.jsonl, build_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
