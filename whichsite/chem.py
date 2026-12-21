"""Cheminformatics helpers: canonicalisation, site enumeration, site matching.

Everything downstream identifies a reactive site by its *canonical atom index*:
the index of the atom in the molecule obtained from the canonical SMILES of the
substrate with all atom-map numbers removed. That index is stable for a given
RDKit version and is what a model is asked to name.
"""

from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

HALOGENS: dict[int, str] = {9: "F", 17: "Cl", 35: "Br", 53: "I"}
# Rough leaving-group reactivity order used *only* as a shortcut baseline.
HALOGEN_ORDER: dict[str, int] = {"I": 4, "Br": 3, "Cl": 2, "F": 1}


def parse(smiles: str) -> Chem.Mol | None:
    """Parse SMILES, perceiving aromaticity even when the input is Kekule/mapped.

    ORD's mapped reaction CXSMILES is written with explicit atoms, so the usual
    `MolFromSmiles(..., sanitize=False)` leaves every ring atom non-aromatic.
    """
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        try:
            mol.UpdatePropertyCache(strict=False)
            Chem.SetAromaticity(mol)
        except Exception:
            return None
    return mol


def strip_maps(mol: Chem.Mol) -> Chem.Mol:
    mol = Chem.Mol(mol)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return mol


@dataclass(frozen=True)
class Canonical:
    """A substrate in the form the eval shows it, plus the map-number bridge."""

    smiles: str
    mol: Chem.Mol
    by_map: dict[int, int]  # atom-map number -> canonical atom index

    def equivalence_classes(self) -> list[int]:
        """Symmetry classes; two atoms with the same value are indistinguishable."""
        return list(Chem.CanonicalRankAtoms(self.mol, breakTies=False))


def canonicalise(mapped: Chem.Mol) -> Canonical | None:
    """Canonical SMILES of `mapped` with maps removed, and the index bridge."""
    bare = strip_maps(mapped)
    try:
        smiles = Chem.MolToSmiles(bare)
    except Exception:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    order = bare.GetProp("_smilesAtomOutputOrder")
    order = [int(i) for i in order.strip("[]").rstrip(",").split(",") if i != ""]
    position = {orig: pos for pos, orig in enumerate(order)}
    by_map = {
        atom.GetAtomMapNum(): position[atom.GetIdx()]
        for atom in mapped.GetAtoms()
        if atom.GetAtomMapNum() and atom.GetIdx() in position
    }
    return Canonical(smiles=smiles, mol=mol, by_map=by_map)


def halogen_sites(mol: Chem.Mol) -> dict[int, str]:
    """Aromatic C-X sites, as {atom-map number: halogen symbol}.

    Only mapped atoms are returned: an unmapped site cannot be followed into the
    product, so its fate is unknown and the item would be unanswerable.
    """
    sites: dict[int, str] = {}
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "C" or not atom.GetIsAromatic():
            continue
        if not atom.GetAtomMapNum():
            continue
        for nbr in atom.GetNeighbors():
            if nbr.GetAtomicNum() in HALOGENS:
                sites[atom.GetAtomMapNum()] = HALOGENS[nbr.GetAtomicNum()]
                break
    return sites


def neighbour_maps(atom: Chem.Atom) -> set[int]:
    return {n.GetAtomMapNum() for n in atom.GetNeighbors() if n.GetAtomMapNum()}


def has_halogen_neighbour(atom: Chem.Atom) -> bool:
    return any(n.GetAtomicNum() in HALOGENS for n in atom.GetNeighbors())


def site_label(mol: Chem.Mol, idx: int) -> str:
    """Short human-readable label for a site, e.g. 'C3 (Cl), in pyrimidine ring'."""
    atom = mol.GetAtomWithIdx(idx)
    halogen = next(
        (HALOGENS[n.GetAtomicNum()] for n in atom.GetNeighbors() if n.GetAtomicNum() in HALOGENS),
        "?",
    )
    return f"atom {idx} (aromatic C bearing {halogen})"
