"""Workflow regression tests for glycosidic acceptor parent H inventory."""

from dataclasses import replace

import pytest
from tests.support.glycosidic_links import (
    ASN,
    ROOT,
    ROOT_HYDROGENS,
    TIP,
    bond,
    deposited_glycan,
    hydrogens_by_parent,
    prepare_glycan,
    with_bonds,
)

from protrepair.chemistry import build_default_component_library
from protrepair.diagnostics.kinds import RepairEventKind, ValidationIssueKind
from protrepair.io import (
    read_structure_string,
    write_structure_string,
)
from protrepair.structure import AtomRef, AtomSite, ProteinStructure, ResidueId
from protrepair.structure.geometry import ResidueGeometry
from protrepair.structure.provenance import FileFormat
from protrepair.structure.topology import (
    BondProvenance,
    BondRelationshipType,
    TopologyBond,
)
from protrepair.transformer.completion.retained_non_polymer_hydrogen.repair import (
    add_retained_non_polymer_hydrogens,
    resolve_retained_non_polymer_topology,
)
from protrepair.workflow.contracts import RequestedGoalStatus
from protrepair.workflow.contracts.result import ProcessResult


def _goal_statuses(result: ProcessResult) -> list[RequestedGoalStatus]:
    assert result.requested_goal_report is not None
    return [outcome.status for outcome in result.requested_goal_report.outcomes]


def _relinked_root_with_generated_ho4() -> ProteinStructure:
    """Generate non-source H (including HO4) on unlinked D:1, then restore D:1.O4--D:2.C1."""
    base = deposited_glycan(ASN).read()
    library = build_default_component_library()
    root_o4 = AtomRef(ROOT, "O4")
    tip_c1 = AtomRef(TIP, "C1")
    original_bond = bond(base, root_o4, tip_c1)
    assert original_bond is not None

    unlinked = with_bonds(
        base,
        tuple(
            existing
            for existing in base.topology.bonds
            if existing.endpoint_pair() != original_bond.endpoint_pair()
        ),
    )
    hydrogenated = add_retained_non_polymer_hydrogens(
        unlinked,
        component_library=library,
        target_residue_ids=frozenset((ROOT,)),
    ).structure
    relinked_bond = TopologyBond(
        hydrogenated.constitution.atom_index(root_o4),
        hydrogenated.constitution.atom_index(tip_c1),
        order=None,
        relationship_type=BondRelationshipType.COVALENT,
        provenance=BondProvenance.SOURCE_EXPLICIT,
        source_metadata=original_bond.source_metadata,
    )
    return with_bonds(hydrogenated, (*hydrogenated.topology.bonds, relinked_bond))


def _rename_hydrogens(
    structure: ProteinStructure,
    residue_id: ResidueId,
    *,
    renames: dict[str, str],
    element_by_new_name: dict[str, str] | None = None,
) -> ProteinStructure:
    index = structure.constitution.residue_index(residue_id)
    site = structure.constitution.residue_site_at(index)
    geometry = structure.residue_geometry(index)
    charges = dict(structure.residue_formal_charge_by_atom_name(index))
    updated_sites = tuple(
        replace(
            atom,
            name=renames.get(atom.name, atom.name),
            element=(element_by_new_name or {}).get(
                renames.get(atom.name, atom.name), atom.element
            ),
        )
        for atom in site.atom_sites
    )
    updated_geometry = ResidueGeometry(
        atoms_by_name={
            renames.get(name, name): atom_geom
            for name, atom_geom in geometry.atoms_by_name.items()
        }
    )
    updated_charges = {
        renames.get(name, name): charge for name, charge in charges.items()
    }
    updated = structure.with_updated_residue_facets_batch(
        (
            (
                replace(site, atom_sites=updated_sites),
                updated_geometry,
                tuple(updated_charges.items()),
            ),
        )
    )
    bonds = []
    for existing in structure.topology.bonds:
        first_ref = structure.constitution.atom_ref_at(existing.atom_index_1)
        second_ref = structure.constitution.atom_ref_at(existing.atom_index_2)
        if first_ref.residue_id == residue_id:
            first_ref = AtomRef(
                residue_id, renames.get(first_ref.atom_name, first_ref.atom_name)
            )
        if second_ref.residue_id == residue_id:
            second_ref = AtomRef(
                residue_id, renames.get(second_ref.atom_name, second_ref.atom_name)
            )
        bonds.append(
            replace(
                existing,
                atom_index_1=updated.constitution.atom_index(first_ref),
                atom_index_2=updated.constitution.atom_index(second_ref),
            )
        )
    return with_bonds(updated, tuple(bonds))


def _without_generated_bonds(
    structure: ProteinStructure, residue_id: ResidueId
) -> ProteinStructure:
    kept = tuple(
        existing
        for existing in structure.topology.bonds
        if existing.provenance is BondProvenance.SOURCE_EXPLICIT
        or not any(
            structure.constitution.atom_ref_at(idx).residue_id == residue_id
            for idx in existing.endpoint_pair()
        )
    )
    return with_bonds(structure, kept)


def test_acceptor_with_generated_ho4_and_missing_ho3_repairs_inventory_and_repeat_is_idempotent() -> (
    None
):
    relinked_13 = _relinked_root_with_generated_ho4().without_atom_refs(
        (AtomRef(ROOT, "HO3"),)
    )
    result = prepare_glycan(relinked_13)

    assert _goal_statuses(result) == [RequestedGoalStatus.SATISFIED]
    root_site = result.structure.constitution.residue_or_ligand(ROOT)
    assert root_site is not None and not root_site.has_atom_site("HO4")
    assert hydrogens_by_parent(result.structure, ROOT) == ROOT_HYDROGENS
    link_bond = bond(result.structure, AtomRef(ROOT, "O4"), AtomRef(TIP, "C1"))
    assert link_bond is not None and link_bond.order == 1
    assert [i for i in result.issues if i.residue_id == ROOT] == []
    kinds = {r.kind for r in result.repairs if r.residue_id == ROOT}
    assert {RepairEventKind.HYDROGENS_REMOVED, RepairEventKind.HYDROGENS_ADDED} <= kinds

    repeat = prepare_glycan(result.structure)
    assert _goal_statuses(repeat) == [RequestedGoalStatus.ALREADY_SATISFIED]
    assert repeat.structure.constitution.residue_or_ligand(ROOT) == root_site
    assert not any(
        r.residue_id == ROOT
        and r.kind
        in {RepairEventKind.HYDROGENS_ADDED, RepairEventKind.HYDROGENS_REMOVED}
        for r in repeat.repairs
    )


def test_acceptor_with_noncanonical_generated_o4_hydrogen_and_missing_ho3() -> None:
    relinked_13 = _relinked_root_with_generated_ho4().without_atom_refs(
        (AtomRef(ROOT, "HO3"),)
    )
    root_site = relinked_13.constitution.residue_or_ligand(ROOT)
    assert root_site is not None
    valid_h = sorted(
        atom.name
        for atom in root_site.atom_sites
        if atom.is_hydrogen() and atom.name != "HO4"
    )
    renames = {name: f"H{i:03d}" for i, name in enumerate(valid_h, start=1)}
    renames["HO4"] = "H013"
    result = prepare_glycan(_rename_hydrogens(relinked_13, ROOT, renames=renames))

    assert _goal_statuses(result) == [RequestedGoalStatus.SATISFIED]
    final_root = result.structure.constitution.residue_or_ligand(ROOT)
    assert final_root is not None and not final_root.has_atom_site("H013")
    assert hydrogens_by_parent(result.structure, ROOT) == ROOT_HYDROGENS
    link_bond = bond(result.structure, AtomRef(ROOT, "O4"), AtomRef(TIP, "C1"))
    assert link_bond is not None and link_bond.order == 1
    assert [i for i in result.issues if i.residue_id == ROOT] == []


def test_acceptor_with_wrongly_distributed_bonded_h_does_not_bypass_completeness() -> (
    None
):
    relinked_14 = _relinked_root_with_generated_ho4()
    ho4_geom = relinked_14.geometry.atom_geometry(
        relinked_14.constitution.atom_index(AtomRef(ROOT, "HO4"))
    )
    # Drop HO6 and HO4, then attach an extra H99 to O3 -> 13 H total, O3=2, O6=0.
    trimmed = relinked_14.without_atom_refs(
        (AtomRef(ROOT, "HO4"), AtomRef(ROOT, "HO6"))
    )
    index = trimmed.constitution.residue_index(ROOT)
    site = trimmed.constitution.residue_site_at(index)
    geometry = trimmed.residue_geometry(index).with_atom_geometry("H99", ho4_geom)
    charges = (*trimmed.residue_formal_charge_by_atom_name(index), ("H99", 0))
    updated_site = replace(site, atom_sites=(*site.atom_sites, AtomSite("H99", "H")))
    with_extra_atom = trimmed.with_updated_residue_facets_batch(
        ((updated_site, geometry, charges),)
    )
    extra_bond = TopologyBond(
        with_extra_atom.constitution.atom_index(AtomRef(ROOT, "O3")),
        with_extra_atom.constitution.atom_index(AtomRef(ROOT, "H99")),
        order=1,
        relationship_type=BondRelationshipType.COVALENT,
        provenance=BondProvenance.SOURCE_EXPLICIT,
    )
    wrongly_distributed = with_bonds(
        with_extra_atom, (*with_extra_atom.topology.bonds, extra_bond)
    )

    result = prepare_glycan(wrongly_distributed)
    assert _goal_statuses(result) == [RequestedGoalStatus.UNMET]
    assert result.structure.constitution.residue_or_ligand(
        ROOT
    ) == wrongly_distributed.constitution.residue_or_ligand(ROOT)
    assert any(
        i.residue_id == ROOT and i.kind is ValidationIssueKind.UNSUPPORTED_HYDROGENATION
        for i in result.issues
    )


def test_acceptor_with_overfull_unbonded_isotope_name_does_not_bypass_completeness() -> (
    None
):
    clean_12 = _relinked_root_with_generated_ho4().without_atom_refs(
        (AtomRef(ROOT, "HO4"), AtomRef(ROOT, "HO6"))
    )
    index = clean_12.constitution.residue_index(ROOT)
    site = clean_12.constitution.residue_site_at(index)
    ho3_geom = clean_12.geometry.atom_geometry(
        clean_12.constitution.atom_index(AtomRef(ROOT, "HO3"))
    )
    # Unbonded HO3 + DO3 (both map to O3) with missing HO6 -> 13 H total, O3=2.
    with_do3 = _without_generated_bonds(
        clean_12.with_updated_residue_facets_batch(
            (
                (
                    replace(site, atom_sites=(*site.atom_sites, AtomSite("DO3", "D"))),
                    clean_12.residue_geometry(index).with_atom_geometry(
                        "DO3", ho3_geom
                    ),
                    (*clean_12.residue_formal_charge_by_atom_name(index), ("DO3", 0)),
                ),
            )
        ),
        ROOT,
    )
    result = prepare_glycan(with_do3)
    assert _goal_statuses(result) == [RequestedGoalStatus.UNMET]
    assert any(
        i.residue_id == ROOT and i.kind is ValidationIssueKind.UNSUPPORTED_HYDROGENATION
        for i in result.issues
    )


def test_acceptor_with_unmapped_unbonded_h99_replacing_ho3_does_not_bypass_completeness() -> (
    None
):
    relinked_missing_ho3 = _relinked_root_with_generated_ho4().without_atom_refs(
        (AtomRef(ROOT, "HO3"),)
    )
    bondless = _without_generated_bonds(
        _rename_hydrogens(relinked_missing_ho3, ROOT, renames={"HO4": "H99"}),
        ROOT,
    )
    result = prepare_glycan(bondless)
    assert _goal_statuses(result) == [RequestedGoalStatus.UNMET]
    final_root = result.structure.constitution.residue_or_ligand(ROOT)
    assert (
        final_root is not None
        and final_root.has_atom_site("H99")
        and not final_root.has_atom_site("HO3")
    )
    assert any(
        i.residue_id == ROOT and i.kind is ValidationIssueKind.UNSUPPORTED_HYDROGENATION
        for i in result.issues
    )


@pytest.mark.parametrize("name", ("H99", "HO4"))
@pytest.mark.parametrize("reread", (None, FileFormat.PDB, FileFormat.MMCIF))
def test_recorded_hydrogen_parent_takes_precedence_over_its_name(
    name: str, reread: FileFormat | None
) -> None:
    clean_13 = _relinked_root_with_generated_ho4().without_atom_refs(
        (AtomRef(ROOT, "HO4"),)
    )
    renamed = _rename_hydrogens(clean_13, ROOT, renames={"HO3": name})
    if reread is not None:
        renamed = read_structure_string(
            write_structure_string(renamed, file_format=reread), file_format=reread
        )
    ref = AtomRef(ROOT, name)
    parent = AtomRef(ROOT, "O3")
    assert bond(renamed, ref, parent) is not None
    original = renamed.geometry.atom_geometry(renamed.constitution.atom_index(ref))

    result = prepare_glycan(renamed)
    assert _goal_statuses(result) == [RequestedGoalStatus.SATISFIED]
    assert (
        result.structure.geometry.atom_geometry(
            result.structure.constitution.atom_index(ref)
        )
        == original
    )
    attached = bond(result.structure, ref, parent)
    assert attached is not None and attached.order == 1
    assert hydrogens_by_parent(result.structure, ROOT) == ROOT_HYDROGENS
    link_bond = bond(result.structure, AtomRef(ROOT, "O4"), AtomRef(TIP, "C1"))
    assert link_bond is not None and link_bond.order == 1


@pytest.mark.parametrize("extra_parent", ("O4", "O6"))
def test_two_declared_hydrogen_parents_do_not_override_a_link_conflict(
    extra_parent: str,
) -> None:
    clean = _relinked_root_with_generated_ho4().without_atom_refs(
        (AtomRef(ROOT, "HO4"),)
    )
    renamed = _rename_hydrogens(clean, ROOT, renames={"HO3": "HO4"})
    ref = AtomRef(ROOT, "HO4")
    extra = TopologyBond(
        renamed.constitution.atom_index(ref),
        renamed.constitution.atom_index(AtomRef(ROOT, extra_parent)),
        order=1,
        relationship_type=BondRelationshipType.COVALENT,
        provenance=BondProvenance.SOURCE_EXPLICIT,
    )
    conflicting = with_bonds(renamed, (*renamed.topology.bonds, extra))
    result = prepare_glycan(conflicting)
    assert _goal_statuses(result) == [RequestedGoalStatus.UNMET]
    for parent in ("O3", extra_parent):
        assert bond(result.structure, ref, AtomRef(ROOT, parent)) is not None


def test_acceptor_with_all_product_hydrogens_plus_generated_ho4_prunes_ho4() -> None:
    relinked_14 = _relinked_root_with_generated_ho4()
    expected_ho3 = relinked_14.geometry.position(
        relinked_14.constitution.atom_index(AtomRef(ROOT, "HO3"))
    )
    result = prepare_glycan(relinked_14)
    assert _goal_statuses(result) == [RequestedGoalStatus.SATISFIED]
    final_root = result.structure.constitution.residue_or_ligand(ROOT)
    assert final_root is not None and not final_root.has_atom_site("HO4")
    assert (
        result.structure.geometry.position(
            result.structure.constitution.atom_index(AtomRef(ROOT, "HO3"))
        )
        == expected_ho3
    )
    assert hydrogens_by_parent(result.structure, ROOT) == ROOT_HYDROGENS


@pytest.mark.parametrize("new_name,element", (("DO3", "D"), ("TO3", "T")))
@pytest.mark.parametrize("reread", (None, FileFormat.PDB, FileFormat.MMCIF))
def test_acceptor_with_alternate_isotope_uses_topology_only_without_pruning(
    new_name: str, element: str, reread: FileFormat | None
) -> None:
    clean_13 = _relinked_root_with_generated_ho4().without_atom_refs(
        (AtomRef(ROOT, "HO4"),)
    )
    isotoped = _without_generated_bonds(
        _rename_hydrogens(
            clean_13,
            ROOT,
            renames={"HO3": new_name},
            element_by_new_name={new_name: element},
        ),
        ROOT,
    )
    if reread is not None:
        isotoped = read_structure_string(
            write_structure_string(isotoped, file_format=reread), file_format=reread
        )
    ref = AtomRef(ROOT, new_name)
    assert bond(isotoped, ref, AtomRef(ROOT, "O3")) is None
    original = isotoped.geometry.atom_geometry(isotoped.constitution.atom_index(ref))

    result = prepare_glycan(isotoped)
    assert _goal_statuses(result) == [RequestedGoalStatus.SATISFIED]
    final_root = result.structure.constitution.residue_or_ligand(ROOT)
    assert final_root is not None and final_root.atom_site(new_name).element == element
    assert (
        result.structure.geometry.atom_geometry(
            result.structure.constitution.atom_index(ref)
        )
        == original
    )
    root_repairs = [r for r in result.repairs if r.residue_id == ROOT]
    assert any(
        r.kind is RepairEventKind.RETAINED_NON_POLYMER_TOPOLOGY_RESOLVED
        for r in root_repairs
    )
    assert not any(
        r.kind in {RepairEventKind.HYDROGENS_ADDED, RepairEventKind.HYDROGENS_REMOVED}
        for r in root_repairs
    )


def test_direct_topology_only_refuses_to_prune_generated_ho4() -> None:
    relinked_13 = _relinked_root_with_generated_ho4().without_atom_refs(
        (AtomRef(ROOT, "HO3"),)
    )
    result = resolve_retained_non_polymer_topology(
        relinked_13,
        component_library=build_default_component_library(),
        target_residue_ids=frozenset((ROOT,)),
    )
    final_root = result.structure.constitution.residue_or_ligand(ROOT)
    assert final_root is not None and final_root.has_atom_site("HO4")
    assert not final_root.has_atom_site("HO3")
    assert any(
        i.residue_id == ROOT and i.kind is ValidationIssueKind.CHEMISTRY_CONTRADICTION
        for i in result.issues
    )


def test_source_supplied_ho4_refuses_both_link_ends_while_independent_residues_complete() -> (
    None
):
    relinked_13 = _relinked_root_with_generated_ho4().without_atom_refs(
        (AtomRef(ROOT, "HO3"),)
    )
    roundtripped = read_structure_string(
        write_structure_string(relinked_13, file_format=FileFormat.MMCIF),
        file_format=FileFormat.MMCIF,
    )
    result = prepare_glycan(roundtripped)
    assert _goal_statuses(result) == [RequestedGoalStatus.UNMET]
    final_root = result.structure.constitution.residue_or_ligand(ROOT)
    assert final_root is not None and final_root.has_atom_site("HO4")
    assert not final_root.has_atom_site("HO3")
    assert any(
        i.residue_id == ROOT
        and i.kind is ValidationIssueKind.UNRESOLVED_RETAINED_HYDROGEN
        for i in result.issues
    )
    final_tip = result.structure.constitution.residue_or_ligand(TIP)
    assert final_tip is not None
    assert sum(atom.is_hydrogen() for atom in final_tip.atom_sites) == 0
    link_bond = bond(result.structure, AtomRef(ROOT, "O4"), AtomRef(TIP, "C1"))
    assert link_bond is not None and link_bond.order is None
    for seq_num in (204, 206):
        flank = result.structure.constitution.residue_or_ligand(ResidueId("A", seq_num))
        assert flank is not None and any(a.is_hydrogen() for a in flank.atom_sites)
