"""Curation tests. They build ORD records in memory, so no download is needed."""

import pytest

pytest.importorskip("ord_schema", reason="curation extras are optional")

from ord_schema.proto import reaction_pb2  # noqa: E402

from whichsite.curate import classify_family, deduplicate, extract  # noqa: E402

# 2,4-dichloropyrimidine + ethylamine: C4 is substituted, C2 keeps its chlorine.
MAPPED = (
    "[Cl:1][C:2]1=[N:3][CH:4]=[CH:5][C:6](Cl)=[N:7]1.[CH3:8][CH2:9][NH2:10]"
    ">CCN(CC)CC>"
    "[Cl:1][C:2]1=[N:3][CH:4]=[CH:5][C:6]([NH:10][CH2:9][CH3:8])=[N:7]1"
)


def build(mapped=MAPPED, product="CCNc1ccnc(Cl)n1", yield_pct=71.0, patent="US08623239B2"):
    reaction = reaction_pb2.Reaction()
    reaction.reaction_id = "ord-unit-test"
    identifier = reaction.identifiers.add()
    identifier.type = reaction_pb2.ReactionIdentifier.REACTION_CXSMILES
    identifier.value = mapped
    identifier.is_mapped = True
    outcome = reaction.outcomes.add()
    item = outcome.products.add()
    smiles = item.identifiers.add()
    smiles.type = reaction_pb2.CompoundIdentifier.SMILES
    smiles.value = product
    if yield_pct is not None:
        measurement = item.measurements.add()
        measurement.type = reaction_pb2.ProductMeasurement.YIELD
        measurement.percentage.value = yield_pct
    reaction.provenance.patent = patent
    return reaction


def test_extract_reads_the_reacting_site_from_the_atom_map():
    item, reason = extract(build(), year=2014)
    assert reason == "kept"
    assert item.n_sites() == 2
    assert item.tier == "hard"  # both sites carry chlorine
    assert item.family == "amination"
    assert item.patent == "US08623239B2"
    assert item.yield_pct == 71.0
    # the answer must be one of the offered sites, and the right one
    assert item.answer_index in {site.index for site in item.sites}
    answer_atom = item.sites[[s.index for s in item.sites].index(item.answer_index)]
    assert answer_atom.halogen == "Cl"


def test_extract_rejects_a_record_without_a_single_product():
    reaction = build()
    reaction.outcomes[0].products.pop()
    assert extract(reaction)[1] == "not_one_product"


def test_extract_rejects_symmetry_equivalent_sites():
    mapped = (
        "[Cl:1][C:2]1=[CH:3][CH:4]=[C:5](Cl)[CH:6]=[CH:7]1.[CH3:8][CH2:9][NH2:10]"
        ">>[Cl:1][C:2]1=[CH:3][CH:4]=[C:5]([NH:10][CH2:9][CH3:8])[CH:6]=[CH:7]1"
    )
    item, reason = extract(build(mapped=mapped, product="CCNc1ccc(Cl)cc1"))
    assert item is None
    assert reason == "symmetry_equivalent_sites"


def test_extract_rejects_a_single_site_substrate():
    mapped = (
        "[Cl:1][C:2]1=[N:3][CH:4]=[CH:5][CH:6]=[N:7]1.[CH3:8][CH2:9][NH2:10]"
        ">>[CH3:8][CH2:9][NH:10][C:2]1=[N:3][CH:4]=[CH:5][CH:6]=[N:7]1"
    )
    assert extract(build(mapped=mapped, product="CCNc1ccccn1"))[1] == "single_site_substrate"


def test_extract_rejects_a_product_that_is_not_one_molecule():
    """Text mining sometimes leaves a salt or an unrelated fragment in the product."""
    mapped = MAPPED.replace(
        "[C:6]([NH:10][CH2:9][CH3:8])=[N:7]1", "[C:6]([NH:10][CH2:9][CH3:8])=[N:7]1.Cl"
    )
    assert extract(build(mapped=mapped))[1] == "product_not_one_molecule"


def test_extract_rejects_a_product_that_lost_the_partner():
    """If the partner's skeleton is gone, the record contradicts itself."""
    mapped = MAPPED.replace(
        "[C:6]([NH:10][CH2:9][CH3:8])=[N:7]1", "[C:6]([NH2:10])=[N:7]1"
    )
    assert extract(build(mapped=mapped))[1] == "partner_not_retained"


def test_extract_rejects_an_unmapped_record():
    reaction = build()
    reaction.identifiers[0].is_mapped = False
    assert extract(reaction)[1] == "no_mapped_smiles"


@pytest.mark.parametrize(
    "partner,family",
    [
        ("OB(O)c1ccccc1", "suzuki"),
        ("C#Cc1ccccc1", "sonogashira"),
        ("CCN", "amination"),
        ("Sc1ccccc1", "thioether"),
        ("[C-]#N", "cyanation"),
    ],
)
def test_classify_family(partner, family):
    assert classify_family(partner) == family


def test_deduplicate_keeps_the_best_yield():
    low, _ = extract(build(yield_pct=10.0))
    high, _ = extract(build(yield_pct=90.0))
    kept = list(deduplicate([low, high]))
    assert len(kept) == 1
    assert kept[0].yield_pct == 90.0
