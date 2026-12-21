"""Turn Open Reaction Database records into selectivity items.

The filters here are deliberately strict. An item is kept only when the answer
is unambiguous from the atom mapping alone: exactly one candidate site in the
whole reaction reacts, every other candidate site keeps its halogen, and the
reacting site is not symmetry-equivalent to one that does not react.
"""

from __future__ import annotations

import collections
import hashlib
from collections.abc import Iterable, Iterator

from rdkit import Chem

from .chem import (
    canonicalise,
    halogen_sites,
    has_halogen_neighbour,
    neighbour_maps,
    parse,
    site_label,
)
from .items import Item, Site

# Reaction roles worth recording as "conditions"; the procedure text is never
# shown to a model, because it states the answer in words.
CONDITION_ROLES = {"REAGENT", "SOLVENT", "CATALYST", "INTERNAL_STANDARD"}


def mapped_reaction_smiles(reaction) -> str | None:
    from ord_schema.proto import reaction_pb2

    for identifier in reaction.identifiers:
        if (
            identifier.type == reaction_pb2.ReactionIdentifier.REACTION_CXSMILES
            and identifier.is_mapped
        ):
            return identifier.value.split(" |")[0]
    return None


def sole_product(reaction) -> tuple[str, float | None] | None:
    """The single recorded product, with its percentage yield when stated."""
    from ord_schema.proto import reaction_pb2

    found: list[tuple[str, float | None]] = []
    for outcome in reaction.outcomes:
        for product in outcome.products:
            smiles = next(
                (
                    i.value
                    for i in product.identifiers
                    if i.type == reaction_pb2.CompoundIdentifier.SMILES
                ),
                None,
            )
            if smiles is None:
                continue
            pct = None
            for measurement in product.measurements:
                is_yield = measurement.type == reaction_pb2.ProductMeasurement.YIELD
                if is_yield and measurement.HasField("percentage"):
                    pct = measurement.percentage.value
            found.append((smiles, pct))
    if len(found) != 1:
        return None
    return found[0]


def condition_names(reaction) -> list[str]:
    from ord_schema.proto import reaction_pb2

    names: list[str] = []
    for value in reaction.inputs.values():
        for component in value.components:
            role = component.reaction_role
            name = next(
                (
                    i.value
                    for i in component.identifiers
                    if i.type == reaction_pb2.CompoundIdentifier.NAME
                ),
                None,
            )
            if name and _role_name(role) in CONDITION_ROLES and name not in names:
                names.append(name)
    return names


def _role_name(role: int) -> str:
    from ord_schema.proto import reaction_pb2

    return reaction_pb2.ReactionRole.ReactionRoleType.Name(role)


def classify_family(partner: str) -> str:
    """Coarse reaction family, from the partner's functional group."""
    mol = Chem.MolFromSmiles(partner) if partner else None
    if mol is None:
        return "other"
    patterns = [
        ("suzuki", "[B]([OX2])[OX2]"),
        ("sonogashira", "[CX2]#[CX2H1]"),
        ("thioether", "[SX2H1]"),
        ("amination", "[NX3;H1,H2;!$(NC=O);!$(N[a])]"),
        ("amidation", "[NX3;H1,H2][CX3]=[OX1]"),
        ("etherification", "[OX2H1]"),
        ("cyanation", "[CX1-]#[NX1]"),
        ("organometallic", "[Mg,Zn,Sn,Li]"),
    ]
    for name, smarts in patterns:
        query = Chem.MolFromSmarts(smarts)
        if query is not None and mol.HasSubstructMatch(query):
            return name
    if mol.GetNumAtoms() > 2 and any(a.GetSymbol() == "N" for a in mol.GetAtoms()):
        return "n_heterocycle_partner"
    return "other"


def _item_id(reaction_id: str, answer_map: int) -> str:
    digest = hashlib.sha256(f"{reaction_id}:{answer_map}".encode()).hexdigest()
    return f"ws-{digest[:12]}"


def extract(reaction, dataset_id: str = "", year: int = 0) -> tuple[Item | None, str]:
    """Return (item, reason). `reason` says why a record was dropped."""
    smiles = mapped_reaction_smiles(reaction)
    if not smiles or smiles.count(">") != 2:
        return None, "no_mapped_smiles"
    reactant_part, _agent_part, product_part = smiles.split(">")

    product_record = sole_product(reaction)
    if product_record is None:
        return None, "not_one_product"
    _product_smiles, yield_pct = product_record

    product_mol = parse(product_part)
    if product_mol is None:
        return None, "product_parse_failed"
    product_atoms = {
        atom.GetAtomMapNum(): atom for atom in product_mol.GetAtoms() if atom.GetAtomMapNum()
    }

    fragments: list[tuple[str, Chem.Mol, dict[int, str]]] = []
    for fragment in reactant_part.split("."):
        mol = parse(fragment)
        if mol is None:
            continue
        fragments.append((fragment, mol, halogen_sites(mol)))
    if not fragments:
        return None, "reactant_parse_failed"

    # Which candidate sites, anywhere in the reaction, actually react?
    reacted: list[tuple[int, int]] = []  # (fragment position, atom-map number)
    unknown = False
    for position, (_fragment, mol, sites) in enumerate(fragments):
        atom_by_map = {a.GetAtomMapNum(): a for a in mol.GetAtoms() if a.GetAtomMapNum()}
        for map_num in sites:
            product_atom = product_atoms.get(map_num)
            if product_atom is None:
                unknown = True
                continue
            if has_halogen_neighbour(product_atom):
                continue
            before = neighbour_maps(atom_by_map[map_num])
            after = neighbour_maps(product_atom)
            if after - before:
                reacted.append((position, map_num))
    if unknown:
        return None, "site_missing_from_product"
    if len(reacted) != 1:
        return None, f"reacted_sites={len(reacted)}"

    position, answer_map = reacted[0]
    fragment, mol, sites = fragments[position]
    if len(sites) < 2:
        return None, "single_site_substrate"

    canonical = canonicalise(mol)
    if canonical is None or any(m not in canonical.by_map for m in sites):
        return None, "canonicalisation_failed"

    # A site that is symmetry-equivalent to the answer makes the item ambiguous.
    classes = canonical.equivalence_classes()
    answer_index = canonical.by_map[answer_map]
    for map_num in sites:
        index = canonical.by_map[map_num]
        if index != answer_index and classes[index] == classes[answer_index]:
            return None, "symmetry_equivalent_sites"

    # The product side of a text-mined record is sometimes wrong. Two cheap
    # consistency checks catch most of it: a coupling product is one molecule,
    # and the partner's skeleton must survive into the product.
    if "." in product_part:
        return None, "product_not_one_molecule"

    partner = _partner_smiles(fragments, position, answer_map, product_atoms, mol)
    if partner is None:
        return None, "partner_not_identified"
    if not _partner_retained(fragments, position, answer_map, product_atoms, mol, product_mol):
        return None, "partner_not_retained"

    site_list = [
        Site(
            index=canonical.by_map[m],
            halogen=halogen,
            label=site_label(canonical.mol, canonical.by_map[m]),
        )
        for m, halogen in sorted(sites.items(), key=lambda kv: canonical.by_map[kv[0]])
    ]
    tier = "hard" if len({s.halogen for s in site_list}) == 1 else "easy"

    product_canonical = canonicalise(product_mol)
    if product_canonical is None:
        return None, "product_canonicalisation_failed"

    item = Item(
        item_id=_item_id(reaction.reaction_id, answer_map),
        substrate=canonical.smiles,
        partner=partner,
        sites=site_list,
        answer_index=answer_index,
        product=product_canonical.smiles,
        tier=tier,
        family=classify_family(partner),
        conditions=condition_names(reaction),
        reaction_id=reaction.reaction_id,
        dataset_id=dataset_id,
        patent=reaction.provenance.patent,
        year=year,
        yield_pct=yield_pct,
    )
    return item, "kept"


def _partner_smiles(
    fragments, position: int, answer_map: int, product_atoms, substrate_mol
) -> str | None:
    """Canonical SMILES of the molecule that supplies the new bond."""
    atom_by_map = {a.GetAtomMapNum(): a for a in substrate_mol.GetAtoms() if a.GetAtomMapNum()}
    before = neighbour_maps(atom_by_map[answer_map])
    after = neighbour_maps(product_atoms[answer_map])
    new_maps = after - before
    for new_map in new_maps:
        for other_position, (_fragment, mol, _sites) in enumerate(fragments):
            if other_position == position:
                continue
            if any(a.GetAtomMapNum() == new_map for a in mol.GetAtoms()):
                canonical = canonicalise(mol)
                return canonical.smiles if canonical else None
    return None


PARTNER_RETENTION = 0.7


def _partner_retained(
    fragments, position: int, answer_map: int, product_atoms, substrate_mol, product_mol
) -> bool:
    """Do most of the partner's mapped atoms appear in the product?

    A mis-extracted record often pairs a substrate with a partner that is simply
    absent from the recorded product; the new bond then points at atoms that are
    not the partner's own. Anything below `PARTNER_RETENTION` is rejected.
    """
    atom_by_map = {a.GetAtomMapNum(): a for a in substrate_mol.GetAtoms() if a.GetAtomMapNum()}
    new_maps = neighbour_maps(product_atoms[answer_map]) - neighbour_maps(atom_by_map[answer_map])
    for other_position, (_fragment, mol, _sites) in enumerate(fragments):
        if other_position == position:
            continue
        maps = {a.GetAtomMapNum() for a in mol.GetAtoms() if a.GetAtomMapNum()}
        if not maps & new_maps:
            continue
        present = sum(1 for m in maps if m in product_atoms)
        return present / len(maps) >= PARTNER_RETENTION
    return False


def curate_parquet(path, dataset_id: str = "", year: int = 0, limit: int | None = None):
    """Yield (items, reasons) from one ORD parquet shard."""
    import pyarrow.parquet as pq
    from ord_schema.proto import reaction_pb2

    table = pq.read_table(path)
    blobs = table.column("reaction").to_pylist()
    if limit is not None:
        blobs = blobs[:limit]
    reasons: collections.Counter[str] = collections.Counter()
    items: list[Item] = []
    for blob in blobs:
        reaction = reaction_pb2.Reaction()
        reaction.ParseFromString(blob)
        item, reason = extract(reaction, dataset_id=dataset_id, year=year)
        reasons[reason] += 1
        if item is not None:
            items.append(item)
    return items, reasons


def deduplicate(items: Iterable[Item]) -> Iterator[Item]:
    """Keep one item per (substrate, partner, answer) triple, best yield first."""
    best: dict[tuple[str, str, int], Item] = {}
    for item in items:
        key = (item.substrate, item.partner, item.answer_index)
        current = best.get(key)
        if current is None or (item.yield_pct or -1) > (current.yield_pct or -1):
            best[key] = item
    yield from best.values()
