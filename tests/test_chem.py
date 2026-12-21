from rdkit import Chem

from whichsite.chem import canonicalise, halogen_sites, parse


def test_parse_perceives_aromaticity_in_mapped_smiles():
    """ORD writes mapped SMILES with explicit atoms; plain parsing loses aromaticity."""
    mapped = "[Cl:17][C:18]1[N:23]=[C:22](Cl)[C:21]([N+:25]([O-:27])=[O:26])=[CH:20][N:19]=1"
    naive = Chem.MolFromSmiles(mapped, sanitize=False)
    assert not any(atom.GetIsAromatic() for atom in naive.GetAtoms())
    mol = parse(mapped)
    assert mol is not None
    assert any(atom.GetIsAromatic() for atom in mol.GetAtoms())


def test_halogen_sites_finds_both_chlorines():
    mol = parse("[Cl:17][C:18]1[N:23]=[C:22](Cl)[C:21]([N+:25]([O-:27])=[O:26])=[CH:20][N:19]=1")
    sites = halogen_sites(mol)
    assert sorted(sites) == [18, 22]
    assert set(sites.values()) == {"Cl"}


def test_canonicalise_bridges_map_numbers_to_canonical_indices():
    mol = parse("[Cl:17][C:18]1[N:23]=[C:22](Cl)[C:21]([N+:25]([O-:27])=[O:26])=[CH:20][N:19]=1")
    canonical = canonicalise(mol)
    assert canonical is not None
    assert canonical.smiles == Chem.CanonSmiles(canonical.smiles)
    for map_num, index in canonical.by_map.items():
        original = next(a for a in mol.GetAtoms() if a.GetAtomMapNum() == map_num)
        assert canonical.mol.GetAtomWithIdx(index).GetSymbol() == original.GetSymbol()


def test_symmetry_equivalent_atoms_share_a_class():
    mol = parse("Clc1ccc(Cl)cc1")  # para-dichlorobenzene: the two sites are the same site
    canonical = canonicalise(mol)
    classes = canonical.equivalence_classes()
    chlorinated = [
        atom.GetIdx()
        for atom in canonical.mol.GetAtoms()
        if atom.GetIsAromatic() and any(n.GetSymbol() == "Cl" for n in atom.GetNeighbors())
    ]
    assert len(chlorinated) == 2
    assert classes[chlorinated[0]] == classes[chlorinated[1]]
