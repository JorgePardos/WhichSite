"""Prompt construction.

Two formats:

* `site`    - the candidate sites are listed and the model names one.
* `product` - the model writes the product SMILES with no sites listed.

The patent procedure text is never shown: it states the answer in words.
"""

from __future__ import annotations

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


def build_prompt(item: Item, fmt: str = "site", partner: str | None = None) -> str:
    """Render one item. `partner` overrides the item's own, for the shuffled control."""
    partner_smiles = item.partner if partner is None else partner
    if fmt == "site":
        sites = "\n".join(f"  {s.index}: {s.label}" for s in item.sites)
        return (
            f"{SITE_INSTRUCTIONS}\n\n"
            f"Substrate (candidate sites tagged): {marked_smiles(item)}\n"
            f"Substrate (plain): {item.substrate}\n"
            f"Reaction partner: {partner_smiles}\n"
            f"{_conditions_block(item)}\n\n"
            f"Candidate sites:\n{sites}\n"
        )
    if fmt == "product":
        return (
            f"{PRODUCT_INSTRUCTIONS}\n\n"
            f"Substrate: {item.substrate}\n"
            f"Reaction partner: {partner_smiles}\n"
            f"{_conditions_block(item)}\n"
        )
    raise ValueError(f"unknown prompt format: {fmt!r}")
