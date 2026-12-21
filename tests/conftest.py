import pytest
from rdkit import Chem

from whichsite.items import Item, Site


def make_item(
    item_id="ws-test",
    substrate="Clc1ncc(Cl)cn1",
    answer_index=None,
    partner="NCC",
    tier="hard",
    family="amination",
    product="CCNc1ncc(Cl)cn1",
):
    halogens = ("Cl", "Br", "F", "I")
    mol = Chem.MolFromSmiles(substrate)
    sites = []
    for atom in mol.GetAtoms():
        if atom.GetSymbol() == "C" and atom.GetIsAromatic():
            attached = [n.GetSymbol() for n in atom.GetNeighbors() if n.GetSymbol() in halogens]
            if attached:
                sites.append(
                    Site(index=atom.GetIdx(), halogen=attached[0], label=f"atom {atom.GetIdx()}")
                )
    assert len(sites) >= 2, "the fixture must offer at least two sites"
    return Item(
        item_id=item_id,
        substrate=substrate,
        partner=partner,
        sites=sites,
        answer_index=sites[0].index if answer_index is None else answer_index,
        product=product,
        tier=tier,
        family=family,
        conditions=["N,N-diisopropylethylamine", "dioxane"],
        reaction_id="ord-test",
        patent="US01234567B2",
        year=2014,
        yield_pct=71.0,
    )


@pytest.fixture
def item():
    return make_item()


@pytest.fixture
def items():
    return [
        make_item(item_id="ws-a", substrate="Clc1ncc(Cl)cn1", tier="hard"),
        make_item(
            item_id="ws-b",
            substrate="Brc1ccc(F)cc1",
            partner="OB(O)c1ccccc1",
            tier="easy",
            family="suzuki",
        ),
        make_item(
            item_id="ws-c",
            substrate="Ic1ccc(Cl)nc1",
            partner="C#Cc1ccccc1",
            tier="easy",
            family="sonogashira",
        ),
    ]
