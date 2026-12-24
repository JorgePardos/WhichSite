# WhichSite: can a language model tell which position reacts?

A substrate carries three chlorines. One of them is substituted and the other
two are still there at the end. Picking the right one is a routine judgement in
medicinal chemistry, and it is the kind of thing a model has to get right before
anyone lets it plan a synthesis.

This repo turns that judgement into a graded task. It builds the items from
granted US patents, grades answers automatically, ships the baselines that solve
the task without any chemistry, and reports every number against those baselines
rather than against chance.

```python
from whichsite import read_items
from whichsite.env import SelectivityEnv

env = SelectivityEnv(read_items("data/test.jsonl"))
print(env.reset(0))           # the prompt
step = env.step("ANSWER: 4")  # reward 1.0 if atom 4 is the site that reacts
print(step.reward, step.info["reason"])
```

## Why selectivity and not product prediction

Reaction-outcome benchmarks score the whole product string, and a model can land
the right string for the wrong reason: given the reactants, the product often
follows from a template. Site selectivity takes that away. The substrate, the
partner and the product contain the same atoms; only the position changes. If
the answer is wrong, it is wrong about chemistry, not about formatting.

It also grades cleanly. The reacting site comes from the atom mapping published
with the reaction, so the key is an integer, and nothing is scored by a second
model.

## The task

The model sees the substrate with its candidate sites tagged, the partner, and
the reagents recorded for the reaction. It answers with one atom index.

```
Substrate (candidate sites tagged): O=Cc1c[c:4](Br)cc[c:8]1Br
Substrate (plain): O=Cc1cc(Br)ccc1Br
Reaction partner: OB(O)C1CC1
Reagents and solvents: nitrogen, tetrakis(triphenylphosphine)palladium.

Candidate sites:
  4: aromatic C bearing Br
  8: aromatic C bearing Br

ANSWER: <atom index>
```

There is a second format in which no sites are listed and the model writes the
product SMILES, graded by canonical SMILES with InChI as a tie-break.

## Two tiers, and a core subset

| Tier | Candidate sites | What it takes |
| --- | --- | --- |
| easy | different halogens | mostly the leaving-group order, I > Br > Cl > F |
| hard | the same halogen everywhere | ring electronics, sterics, the partner |
| core | same halogen, all sites in one fused ring system | the same, with a distractor that genuinely competes |

I kept the easy tier on purpose. It is the task's own shortcut, and a baseline
that knows nothing but the halogen order solves most of it. Reporting the tiers
separately is what stops an overall accuracy from hiding which half a model is
really solving.

## What the baselines already say

From 469,394 patent reactions the build keeps 17,061 items and releases 300 of
them as the evaluation set.

| Baseline | overall | easy | core |
| --- | --- | --- | --- |
| chance | 0.471 | 0.468 | 0.482 |
| halogen order | 0.483 | 0.710 | 0.387 |
| position prior | 0.833 | 0.800 | 0.840 |

Two results came out of this, and they change how any model score should be
read.

The halogen order carries the easy tier and lands *below* chance on the core
tier, where every site has the same halogen and the rule degenerates into
picking the lowest atom index. The sign flip is the useful part: a single
overall number averages the two and says nothing.

The position prior is a frequency table over the local atom environment of each
site, fitted on the training split. It never sees the partner or the conditions
and it still answers five items in six. That is not a flaw in the data. Much of
aromatic selectivity really is local, and C4 of a 2,4-dichloropyrimidine reacts
whatever you couple to it. But it does mean chance is the wrong reference point.
A model has to beat the frequency table, and `whichsite.runner` reports that
comparison as a paired difference with an interval.

Full tables and the filter ledger are in [docs/RESULTS.md](docs/RESULTS.md).

## Controls

Four, and the report prints all of them.

*Shuffled partner.* The same substrate with another item's partner. If accuracy
barely moves, the model is not reading the partner.

*No partner.* The partner is replaced by a placeholder, which gives the
substrate-only ceiling and makes the position prior's score comparable.

*Position prior.* Described above, fitted only on the training split.

*Memorisation probe.* The model is asked for the patent number of the reaction.
These are public patents and I cannot stop a model from having read them, so
instead the items it can name are counted and reported apart.

## How items are kept

An item survives only if the answer is unambiguous from the mapping. Exactly one
candidate site in the whole reaction reacts, every other candidate site still
carries its halogen in the product, and no unreactive site is
symmetry-equivalent to the answer, which would make two answers correct. The
patent's procedure text is kept for provenance and never shown in a prompt,
because it states the answer in words.

Text mining is wrong at the source often enough to matter. I found records whose
product had lost both chlorines and gained a CF3 that was never in the
reactants, so two consistency checks now reject any record whose product is not
one molecule or whose partner's skeleton does not survive into it.

Splits are made on Bemis-Murcko scaffolds, so a scaffold never lands on both
sides. Test items within Tanimoto 0.9 of a training substrate are dropped rather
than quietly kept, and every surviving item stores its nearest-training
similarity.

## Metrics

Every accuracy comes with a 95 % bootstrap interval and with the chance level of
the same items, which is the mean of 1/n_sites and is not 0.5 in general.
Comparisons against a baseline are paired. A result counts as above chance only
when the lower bound clears it.

## Install

```bash
pip install -e ".[dev]"          # evaluation, environment, baselines
pip install -e ".[dev,curate]"   # plus rebuilding the items from ORD
```

`ord-schema` pins `protobuf`, so the curation extras are installed and tested on
their own in CI.

## Rebuilding the dataset

```bash
python scripts/build_dataset.py   # downloads the shards, writes data/
python scripts/write_results.py   # regenerates docs/RESULTS.md
```

Or one shard at a time:

```bash
whichsite curate uspto2014.parquet --out data/items.jsonl
whichsite split --items data/items.jsonl --out-dir data
whichsite baselines --train data/train.jsonl --test data/test.jsonl
```

Everything is seeded, so a rerun gives the same files.
[docs/DATASHEET.md](docs/DATASHEET.md) has the provenance, the full filter
ledger and the limitations.

## Evaluating a model

The runner takes any callable from prompt to text:

```python
from whichsite.runner import evaluate
report = evaluate(my_model, items, name="my-model")
print(report.summary())
report.save("results/my-model.json")
```

`examples/run_claude.py` is a short adapter for the Anthropic API. The key is
read from the environment and never written down.

### Open models on Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JorgePardos/WhichSite/blob/main/notebooks/evaluate_open_model.ipynb)

`notebooks/evaluate_open_model.ipynb` runs the 300 questions through an open
7-8B model (Qwen2.5-7B-Instruct by default) on a Colab GPU and prints the same
table as above with the model added, plus the two controls and the patent
recitation check. Open it, choose a GPU runtime and run all cells. Nothing is
trained and no API key is needed. Llama-3.1-8B-Instruct works too, but it is
gated on Hugging Face and needs a token in Colab Secrets.

The notebook first collects every prompt, generates the replies in batches, and
then scores them with the same `evaluate` call as everything else. Replies are
cached in `results/`, so a disconnected runtime can resume. I tested it on CPU
with a tiny random model first, and then ran the real thing on a free Colab T4.

### A first result: Qwen2.5-7B-Instruct

On a T4 with the model loaded in 4 bits, the 300 questions, the two controls and
the patent probe took 36 minutes. Qwen2.5-7B-Instruct got 0.450 right (95%
interval 0.393 to 0.503). Chance on these items is 0.471 and the position prior
gets 0.833. So the model sits at chance, 38 points under the frequency table.

By tier it scored 0.51 on easy, 0.48 on hard and 0.40 on core. Every one of those
intervals is wide at 100 to 150 items per tier, so I would not read anything into
the ordering. No reply failed to parse, so the low score is not a formatting
problem.

The controls say the same thing. Shuffling the partner moved accuracy by -0.017
and withholding it by -0.023, both inside the noise. The model is not using the
reaction partner, which fits a model that is guessing a site from the substrate
alone and not very well. It did not name the source patent for any item.

This is one small model, quantised to 4 bits, answering in a single pass. It is
not Claude and it says nothing about larger models. I have not run those. What
the number shows is that the task is not solved by a 7B model out of the box and
that the baseline to beat is the frequency table, not chance.

### Does help in the prompt change the answer?

The 0.450 above is one greedy reply with no examples. Three more ways of asking
the same 300 questions are in `whichsite/conditions.py`, and the notebook runs
them after the zero-shot pass and puts all of them in one table, next to chance,
the halogen order and the position prior.

With `k` examples (5 by default, 10 is the other setting I would try), each
question is preceded by the `k` training items whose substrate is closest to its
own by Morgan-fingerprint Tanimoto, the closest one last. An example shows its
substrate, partner, reagents and sites and then its answer line; its product and
patent number are left out. An example is dropped when it has the question's item
id, reaction id, substrate or patent, and `ExampleSelector` refuses a pool that
contains test items, so a question cannot be handed its own answer. A test checks
this on 40 real test items.

With reasoning, the template asks the model to say what sits around each
candidate site, what the partner and reagents point to, and which site wins,
before the ANSWER line. With voting, the same prompt is answered `N_SAMPLES`
times (5 by default: the greedy reply and four sampled at temperature 0.7) and
the site named most often wins. A tie goes to the site named first, which is the
greedy reply's when it is among the tied, and a reply with no readable answer
casts no vote.

Each condition is scored by the same grader on the same items, so the table gives
its accuracy with a bootstrap interval, the same split by tier, and the paired
difference from zero-shot with a 95 % interval. A last column gives the share of
replies with no answer line, because a reasoning reply that is cut off at the
token limit counts as wrong and would otherwise pass for a chemistry failure.

`build_prompt` is untouched, and a test pins the hash of the 300 zero-shot
prompts so the replies already cached for them stay valid. I have run the new
cells on CPU with a tiny random model, which checks that they execute and that
the table comes out, and nothing more. I have not run them on a GPU, so there is
no result for these conditions yet and the README does not claim one. My estimate
for a T4 is 1.3 to 2 times the zero-shot main pass for few-shot, 2 to 3 times for
reasoning and 6 to 10 times for five votes, which together is 1.5 to 4 hours on
top of the 36 minutes. That estimate comes from prompt and reply lengths, and the
notebook prints the measured minutes of each condition.

### Fine-tuning with LoRA

The fourth way changes the weights and not the prompt. `notebooks/finetune_lora.ipynb`
trains a LoRA adapter on Qwen2.5-7B-Instruct in 4 bits (QLoRA, so it fits the free
T4), with the zero-shot prompt as input and the line `ANSWER: <atom index>` as the
target, and the loss on that line only. The code is in `whichsite/finetune.py`. It
then asks the same 300 questions, with the two controls, and adds the tuned model
to the table above.

I expect it to go up, because the training split comes from the same patents as
the questions and the position prior already scores 0.83 from local environments
alone. So the notebook does not stop at the accuracy. `whichsite/generalise.py`
cuts the same answers by tier, by whether the position prior gets the question
right (the 50 questions where it is wrong score 0.00 for a lookup table by
construction), by how close the substrate is to the nearest training substrate,
and by how often the tuned model names the prior's site. A model that matches the
prior and nothing more has learned the corpus.

What it may train on matters more than the settings. `training_pool` drops every
training item that has the item id, reaction, substrate or patent of any of the
300 questions, which is the rule `ExampleSelector` applies per question, applied
to all of them at once because an adapter carries what it saw into every answer.
That removes 1,356 of the 10,193 training items, all of them by patent. A test
checks the filtered pool against `ExampleSelector` itself, and the notebook runs
the same check before it trains. The draw of 3,000 items follows the tier mix of
the questions, because a random draw from the split is about 70 % easy items.

Checkpoints go to Drive every 20 steps and a rerun with the same settings resumes
from the last one, with the same examples in the same order. A checkpoint made
with other settings or another training set is refused.

I have run the notebook on CPU with a tiny random model, which checks that every
cell executes, that a training run cut after one step and resumed ends on the
adapter weights of an uninterrupted run, and that the tables come out. I have not
run it on a GPU, so the 4-bit load, the fp16 training step and the memory use on
a T4 are untested, and there is no result yet. My estimate is 20 to 60 minutes for
the 188 training steps and about an hour and a half for the whole notebook; the
notebook prints measured seconds per step after the first step.

## Licence

Code is MIT. The items are derived from the Open Reaction Database and are
redistributed under CC BY-SA 4.0; the underlying USPTO grant text is public
domain. Every item carries its ORD reaction id and its patent number.
