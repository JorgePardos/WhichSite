"""Evaluate a Claude model on the test split.

The runner takes any callable `prompt -> text`, so this file is only an
adapter. The API key is read from the environment and never written down.

    pip install anthropic
    export ANTHROPIC_API_KEY=...        # set it in your shell, not in a file
    python examples/run_claude.py --items data/test.jsonl --limit 50

Running the full test split three times (main pass plus two controls) plus the
memorisation probe costs four calls per item, so start with --limit.
"""

from __future__ import annotations

import argparse
import os

from whichsite.items import read_items
from whichsite.runner import evaluate


def make_model(model_id: str, max_tokens: int = 2048):
    import anthropic

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    def call(prompt: str) -> str:
        message = client.messages.create(
            model=model_id,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in message.content if block.type == "text")

    return call


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", default="data/test.jsonl")
    parser.add_argument("--model", default="claude-sonnet-4-5")
    parser.add_argument("--format", default="site", choices=["site", "product"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default="results/claude.json")
    args = parser.parse_args()

    items = read_items(args.items)
    if args.limit:
        items = items[: args.limit]
    report = evaluate(make_model(args.model), items, name=args.model, fmt=args.format)
    print(report.summary())
    report.save(args.out)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
