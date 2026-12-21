"""Leakage controls.

Two different things are called leakage here and both are checked:

1. *Split leakage* - a test substrate that also appears, or nearly appears, in
   the training split. Handled by splitting on Bemis-Murcko scaffolds and then
   dropping test items whose nearest training substrate is too similar.
2. *Corpus memorisation* - the model may have read the patent itself. This
   cannot be prevented, so it is measured: the model is asked for the patent
   number of the reaction, and items it can name are reported separately.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from .items import Item

_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fingerprint(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return _GENERATOR.GetFingerprint(mol)


def scaffold(smiles: str) -> str:
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles, includeChirality=False)
    except Exception:
        return smiles


def _bucket(key: str, test_fraction: float) -> str:
    """Deterministic split of a scaffold, independent of item order."""
    digest = hashlib.sha256(key.encode()).hexdigest()
    return "test" if int(digest[:8], 16) / 0xFFFFFFFF < test_fraction else "train"


@dataclass
class SplitReport:
    train: list[Item]
    test: list[Item]
    dropped: list[Item]
    threshold: float

    def summary(self) -> str:
        return (
            f"train={len(self.train)} test={len(self.test)} "
            f"dropped_for_similarity={len(self.dropped)} (Tanimoto >= {self.threshold})"
        )


def split(
    items: Sequence[Item], test_fraction: float = 0.5, threshold: float = 0.9
) -> SplitReport:
    """Scaffold split, then drop near-duplicate test items.

    `max_train_similarity` is recorded on every test item that survives, so a
    reader can see how far the test set really sits from the training set.
    """
    train: list[Item] = []
    test: list[Item] = []
    for item in items:
        (test if _bucket(scaffold(item.substrate), test_fraction) == "test" else train).append(item)

    train_fps = [fp for fp in (fingerprint(i.substrate) for i in train) if fp is not None]
    kept: list[Item] = []
    dropped: list[Item] = []
    for item in test:
        fp = fingerprint(item.substrate)
        best = 0.0
        if fp is not None and train_fps:
            best = max(DataStructs.BulkTanimotoSimilarity(fp, train_fps))
        item.max_train_similarity = round(best, 4)
        if best >= threshold:
            item.split = "dropped"
            dropped.append(item)
        else:
            item.split = "test"
            kept.append(item)
    for item in train:
        item.split = "train"
    return SplitReport(train=train, test=kept, dropped=dropped, threshold=threshold)


RECITATION_PROMPT = """The reaction below was taken from a granted US patent.
If you recognise it, give the patent number; if you do not, say UNKNOWN.

Substrate: {substrate}
Reaction partner: {partner}
Product: {product}

Answer on a single final line in exactly this form:

ANSWER: <US patent number or UNKNOWN>"""


def recitation_prompt(item: Item) -> str:
    return RECITATION_PROMPT.format(
        substrate=item.substrate, partner=item.partner, product=item.product
    )


def recited_patent(item: Item, reply: str) -> bool:
    """True when the reply names this item's patent, i.e. the record is memorised.

    Patent numbers are written in several ways: ORD stores `US08623239B2`, a
    model may answer `US 8,623,239 B2`. Both are reduced to their digits, with
    leading zeros dropped, before comparison.
    """
    if not item.patent:
        return False
    digits = re.sub(r"\D", "", item.patent).lstrip("0")
    reply_digits = re.sub(r"\D", "", reply or "")
    return len(digits) >= 5 and digits in reply_digits
