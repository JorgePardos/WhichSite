# Datasheet: WhichSite items

Following *Datasheets for Datasets* (Gebru et al.). The numbers here come out of
`python scripts/build_dataset.py`; rerun it and you get them back.

## What this is for

Measuring whether a model can tell which of several halogenated positions on an
aromatic substrate actually reacts. Existing reaction benchmarks score whole
products, and there a model can be right because the product follows from the
reactants by template. Holding the atoms fixed and varying only the position
leaves the chemistry and nothing else.

## What an item contains

One substrate, one reaction partner, the reagents recorded for the reaction, the
list of candidate sites, and the index of the site that reacts. The answer is
read from the atom mapping published with the reaction: it is not my annotation
and it is not a model's. The fields are defined in `whichsite/items.py`, and
every item carries its ORD reaction id, ORD dataset id, USPTO patent number,
grant year and reported yield.

Items are labelled `easy` when the candidate sites carry different halogens, so
the leaving-group order usually decides; `hard` when every site carries the same
halogen; and `core` when a hard item has all its candidate sites in one fused
ring system, so the distractor is close enough to compete.

## Where it comes from

The Open Reaction Database, specifically the `uspto-grants-YYYY` datasets, which
hold Daniel Lowe's text-mined extraction of granted US patents, downloaded as
parquet from the project's Hugging Face mirror.

I took 1998, 2004, 2008, 2011, 2014 and 2016, spread across the corpus instead
of consecutive, so no single era's chemistry dominates. Nothing was annotated by
hand. Curation is deterministic, so the same shards give the same items.

## Filters

A record is kept only if all of these hold.

| Filter | Why |
| --- | --- |
| mapped reaction CXSMILES present | without the atom map there is no answer |
| exactly one recorded product | multi-product records make "the" site ambiguous |
| product is a single molecule | a salt or stray fragment signals a bad extraction |
| the partner's skeleton survives into the product | otherwise the record contradicts itself |
| exactly one candidate site in the whole reaction reacts | keeps it a single question |
| every other candidate site keeps its halogen in the product | otherwise two things happened |
| the substrate offers at least two candidate sites | one site is not a choice |
| no unreactive site is symmetry-equivalent to the answer | two answers would be correct |
| the partner molecule can be identified from the map | the prompt has to say what reacts with what |

The build prints a count for every rejection reason, so the ledger from records
read to items kept is complete. After filtering, one item is kept per
(substrate, partner, answer) triple, keeping the highest reported yield.

## Splits

Bemis-Murcko scaffolds are hashed to a split, so the same scaffold never lands
on both sides and the assignment does not depend on item order. Test items whose
nearest training substrate reaches Tanimoto 0.9 or more on 2048-bit Morgan
fingerprints (radius 2) go to `dropped.jsonl` instead of being quietly kept, and
every surviving test item stores its `max_train_similarity`.

## What it will not tell you

Patents report what worked. Selectivity that failed is mostly absent, so these
items describe the chemistry people chose to protect, not the chemistry that is
possible.

The reaction SMILES and the atom maps come from automated extraction of patent
prose, so a minority of records are wrong at the source. The filters catch the
ones that contradict themselves, not the ones that are confidently wrong.

Memorisation cannot be excluded. The patents are public and a model may have
read them, which is why the memorisation probe ships with the evaluation and its
result is reported next to the accuracy.

Only halogen-bearing aromatic carbons are covered, so the task says nothing
about selectivity between different functional groups. And ORD records reagents
and solvents but often not temperature, equivalents or time, so the prompt is a
partial description of the experiment.

## Licence

Items are derived from ORD and are redistributed under CC BY-SA 4.0. The
underlying USPTO grant text is public domain. The code is MIT.
