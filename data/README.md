# Data

Built by `python scripts/build_dataset.py`. Items are derived from the Open
Reaction Database and are redistributed under CC BY-SA 4.0; each one carries its
ORD reaction id and USPTO patent number.

| File | What it is |
| --- | --- |
| `test.jsonl` | the released evaluation set, stratified by tier and family |
| `test_full.jsonl` | every test-split item, for larger runs |
| `train.jsonl` | the training split; only the baselines are fitted on it |
| `dropped.jsonl` | test items removed for similarity to a training substrate |
| `build_summary.json` | counts, the full filter ledger and the baseline scores |
