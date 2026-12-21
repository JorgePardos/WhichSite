"""Automatic grading. No model judges anything here.

`site` answers are graded by integer equality against the atom index taken from
the atom mapping. `product` answers are graded by canonical SMILES equality,
with InChI as a tie-break so that two different but equivalent SMILES strings
of the same molecule still match.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rdkit import Chem, RDLogger

from .items import Item

RDLogger.DisableLog("rdApp.*")

_ANSWER = re.compile(r"ANSWER\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


@dataclass
class Grade:
    correct: bool
    parsed: str | None  # what was read out of the reply
    reason: str  # "correct", "wrong_site", "unparsable", ...


def extract_answer(reply: str) -> str | None:
    """The content of the last `ANSWER:` line, or None."""
    matches = _ANSWER.findall(reply or "")
    if not matches:
        return None
    return matches[-1].strip().strip("`").strip()


def canonical(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)


def same_molecule(first: str, second: str) -> bool:
    left, right = canonical(first), canonical(second)
    if left is None or right is None:
        return False
    if left == right:
        return True
    try:
        return Chem.MolToInchi(Chem.MolFromSmiles(left)) == Chem.MolToInchi(
            Chem.MolFromSmiles(right)
        )
    except Exception:
        return False


def grade_site(item: Item, reply: str) -> Grade:
    raw = extract_answer(reply)
    if raw is None:
        return Grade(False, None, "unparsable")
    match = re.search(r"-?\d+", raw)
    if match is None:
        return Grade(False, raw, "unparsable")
    index = int(match.group())
    valid = {site.index for site in item.sites}
    if index not in valid:
        return Grade(False, str(index), "site_not_offered")
    if index == item.answer_index:
        return Grade(True, str(index), "correct")
    return Grade(False, str(index), "wrong_site")


def grade_product(item: Item, reply: str) -> Grade:
    raw = extract_answer(reply)
    if raw is None:
        return Grade(False, None, "unparsable")
    if canonical(raw) is None:
        return Grade(False, raw, "invalid_smiles")
    if same_molecule(raw, item.product):
        return Grade(True, canonical(raw), "correct")
    return Grade(False, canonical(raw), "wrong_product")


def grade(item: Item, reply: str, fmt: str = "site") -> Grade:
    if fmt == "site":
        return grade_site(item, reply)
    if fmt == "product":
        return grade_product(item, reply)
    raise ValueError(f"unknown prompt format: {fmt!r}")
