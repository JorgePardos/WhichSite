"""Command line interface: curate, split, baselines."""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

from .baselines import HalogenOrder, PositionPrior, RandomChoice
from .curate import curate_parquet, deduplicate
from .items import read_items, write_items
from .leakage import split as split_items
from .metrics import breakdown, score_items


def _curate(args: argparse.Namespace) -> int:
    all_items = []
    reasons: collections.Counter[str] = collections.Counter()
    for path in args.parquet:
        year = 0
        for part in Path(path).stem.replace("-", "_").split("_"):
            if part.isdigit() and len(part) == 4:
                year = int(part)
        items, shard_reasons = curate_parquet(path, year=year, limit=args.limit)
        reasons.update(shard_reasons)
        all_items.extend(items)
        print(f"{path}: {len(items)} items", file=sys.stderr)
    kept = list(deduplicate(all_items))
    written = write_items(kept, args.out)
    print(f"wrote {written} items to {args.out} ({len(all_items) - written} duplicates removed)")
    for reason, count in reasons.most_common():
        print(f"  {reason}: {count}")
    return 0


def _split(args: argparse.Namespace) -> int:
    items = read_items(args.items)
    report = split_items(items, test_fraction=args.test_fraction, threshold=args.threshold)
    out = Path(args.out_dir)
    write_items(report.train, out / "train.jsonl")
    write_items(report.test, out / "test.jsonl")
    write_items(report.dropped, out / "dropped.jsonl")
    print(report.summary())
    return 0


def _baselines(args: argparse.Namespace) -> int:
    train = read_items(args.train)
    test = read_items(args.test)
    models = [RandomChoice(seed=0), HalogenOrder(), PositionPrior().fit(train)]
    results = {}
    for model in models:
        predictions = model.predict_all(test)
        correct = [p == item.answer_index for p, item in zip(predictions, test, strict=True)]
        overall = score_items(test, correct)
        results[model.name] = {
            "overall": str(overall),
            "by_tier": {k: str(v) for k, v in breakdown(test, correct, "tier").items()},
        }
        print(f"{model.name:16s} {overall}")
        for tier, score in breakdown(test, correct, "tier").items():
            print(f"  {tier:14s} {score}")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="whichsite", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    curate = sub.add_parser("curate", help="extract items from ORD parquet shards")
    curate.add_argument("parquet", nargs="+")
    curate.add_argument("--out", default="data/items.jsonl")
    curate.add_argument("--limit", type=int, default=None)
    curate.set_defaults(func=_curate)

    split = sub.add_parser("split", help="scaffold split with a similarity cut")
    split.add_argument("--items", default="data/items.jsonl")
    split.add_argument("--out-dir", default="data")
    split.add_argument("--test-fraction", type=float, default=0.5)
    split.add_argument("--threshold", type=float, default=0.9)
    split.set_defaults(func=_split)

    base = sub.add_parser("baselines", help="run the shortcut baselines")
    base.add_argument("--train", default="data/train.jsonl")
    base.add_argument("--test", default="data/test.jsonl")
    base.add_argument("--json", default=None)
    base.set_defaults(func=_baselines)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
