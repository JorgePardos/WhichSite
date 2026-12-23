"""Prompt construction.

Two formats:

* `site`    - the candidate sites are listed and the model names one.
* `product` - the model writes the product SMILES with no sites listed.

The `site` format also comes in two variants that help the model: worked
examples taken from the training split (`build_fewshot_prompt`) and a
template that asks it to compare the candidate sites before answering
(`build_reasoning_prompt`). `build_prompt` is unchanged by them: its output is
what the stored zero-shot replies were generated from.

The patent procedure text is never shown: it states the answer in words.
"""

from __future__ import annotations

from collections.abc import Sequence

from rdkit import Chem

from .items import Item

SITE_INSTRUCTIONS = """You are given an aromatic substrate that carries several
halogen-bearing carbons, a reaction partner, and the reagents used. Exactly one
of the halogen-bearing carbons is substituted under these conditions.

Decide which one, then answer on a single final line in exactly this form:

ANSWER: <atom index>

The atom index must be one of the indices listed under "Candidate sites". The
indices are also written into the substrate SMILES as atom maps, so
[c:7] is the candidate site with index 7."""

PRODUCT_INSTRUCTIONS = """You are given an aromatic substrate, a reaction partner
and the reagents used. Give the structure of the major product.

Answer on a single final line in exactly this form:

ANSWER: <product SMILES>"""


def marked_smiles(item: Item) -> str:
    """The substrate SMILES with each candidate site tagged by its index."""
    mol = Chem.MolFromSmiles(item.substrate)
    if mol is None:
        return item.substrate
    for site in item.sites:
        mol.GetAtomWithIdx(site.index).SetAtomMapNum(site.index)
    return Chem.MolToSmiles(mol, canonical=False)


def _conditions_block(item: Item) -> str:
    if not item.conditions:
        return "Reagents and solvents: not recorded."
    return "Reagents and solvents: " + ", ".join(item.conditions) + "."


def _site_body(item: Item, partner_smiles: str) -> str:
    """The question itself: substrate, partner, reagents and the candidate sites."""
    sites = "\n".join(f"  {s.index}: {s.label}" for s in item.sites)
    return (
        f"Substrate (candidate sites tagged): {marked_smiles(item)}\n"
        f"Substrate (plain): {item.substrate}\n"
        f"Reaction partner: {partner_smiles}\n"
        f"{_conditions_block(item)}\n\n"
        f"Candidate sites:\n{sites}\n"
    )


def build_prompt(item: Item, fmt: str = "site", partner: str | None = None) -> str:
    """Render one item. `partner` overrides the item's own, for the shuffled control."""
    partner_smiles = item.partner if partner is None else partner
    if fmt == "site":
        return f"{SITE_INSTRUCTIONS}\n\n{_site_body(item, partner_smiles)}"
    if fmt == "product":
        return (
            f"{PRODUCT_INSTRUCTIONS}\n\n"
            f"Substrate: {item.substrate}\n"
            f"Reaction partner: {partner_smiles}\n"
            f"{_conditions_block(item)}\n"
        )
    raise ValueError(f"unknown prompt format: {fmt!r}")


REASONING_INSTRUCTIONS = """You are given an aromatic substrate that carries several
halogen-bearing carbons, a reaction partner, and the reagents used. Exactly one
of the halogen-bearing carbons is substituted under these conditions.

Work through it before you answer. First list every candidate site and say what
sits around it: its position in the ring, the nitrogens or other heteroatoms
nearby, the groups on neighbouring carbons, and the halogen it carries. Then say
what kind of reaction the partner and the reagents point to and what that
reaction favours. Then compare the candidate sites against each other and say
which one wins and why.

Finish with a single final line in exactly this form:

ANSWER: <atom index>

The atom index must be one of the indices listed under "Candidate sites". The
indices are also written into the substrate SMILES as atom maps, so
[c:7] is the candidate site with index 7."""


def build_reasoning_prompt(item: Item, partner: str | None = None) -> str:
    """The `site` question, with a template that asks for the comparison first."""
    partner_smiles = item.partner if partner is None else partner
    return f"{REASONING_INSTRUCTIONS}\n\n{_site_body(item, partner_smiles)}"


def build_fewshot_prompt(
    item: Item, examples: Sequence[Item], partner: str | None = None
) -> str:
    """The `site` question preceded by solved examples, the last one being the closest.

    Each example shows its substrate, partner, reagents and sites, then the
    answer line. The product, the patent number and the procedure are left out.
    With no examples this is the zero-shot prompt.
    """
    partner_smiles = item.partner if partner is None else partner
    if not examples:
        return f"{SITE_INSTRUCTIONS}\n\n{_site_body(item, partner_smiles)}"
    shown = []
    for number, example in enumerate(examples, start=1):
        shown.append(
            f"Example {number}\n{_site_body(example, example.partner)}"
            f"ANSWER: {example.answer_index}\n"
        )
    return (
        f"{SITE_INSTRUCTIONS}\n\n"
        f"Here are {len(examples)} solved examples from other reactions. The atom indices "
        "in each example belong to that example's own substrate.\n\n"
        + "\n".join(shown)
        + f"\nNow the question to answer.\n\n{_site_body(item, partner_smiles)}"
    )
