"""Inventory proof tests for unresolved mandatory polymer hydrogens."""

from dataclasses import replace

import pytest
from tests.support.canonical_builders import (
    CanonicalAtomPayload,
    CanonicalResiduePayload,
    atom_payload,
    build_bonded_structure,
    chain_payload,
    residue_payload,
)
from tests.support.request_builders import whole_structure_requested_goals

from protrepair.api import process_structure
from protrepair.chemistry import build_default_component_library
from protrepair.geometry import Vec3
from protrepair.scope import AtomSetScope, ResidueSetScope, WholeStructureScope
from protrepair.state import (
    HydrogenApplicabilityState,
    HydrogenCoverageState,
    TopologyAvailabilityState,
)
from protrepair.state.chemistry_observation import StructureChemistryObservation
from protrepair.state.polymer_mandatory_hydrogen import (
    has_missing_mandatory_polymer_hydrogen,
)
from protrepair.structure import AtomRef, ProteinStructure, ResidueId
from protrepair.structure.observation import StructureObservation
from protrepair.structure.provenance import FileFormat
from protrepair.structure.topology import (
    BondProvenance,
    BondRelationshipType,
    SourceBondMetadata,
    SourceBondRecordType,
    StructureTopology,
    TopologyBond,
)
from protrepair.workflow.contracts import LigandPolicy, StructureIngressOptions
from protrepair.workflow.contracts.request import (
    RequestedGoalSet,
    requested_process_goal,
)
from protrepair.workflow.planning.assessment.goal_support import (
    observed_requested_goal_value,
)
from protrepair.workflow.planning.completion.transformer_candidates import (
    plan_hydrogen_completion_transformers,
)

RES1 = ResidueId("A", 1)
RES2 = ResidueId("A", 2)
RES3 = ResidueId("A", 3)
METAL = ResidueId("Z", 1)

ALA1_ATOMS = (
    atom_payload("N", "N", Vec3(0.0, 0.0, 0.0)),
    atom_payload("CA", "C", Vec3(1.46, 0.0, 0.0)),
    atom_payload("C", "C", Vec3(2.00, 1.42, 0.0)),
    atom_payload("O", "O", Vec3(1.30, 2.43, 0.0)),
    atom_payload("CB", "C", Vec3(1.46, -0.80, 1.25)),
    atom_payload("H1", "H", Vec3(-0.35, 0.94, 0.0)),
    atom_payload("H2", "H", Vec3(-0.35, -0.47, 0.81)),
    atom_payload("H3", "H", Vec3(-0.35, -0.47, -0.81)),
    atom_payload("HA", "H", Vec3(1.85, -0.50, -0.88)),
    atom_payload("HB1", "H", Vec3(1.06, -1.78, 0.88)),
    atom_payload("HB2", "H", Vec3(2.50, -0.88, 1.38)),
    atom_payload("HB3", "H", Vec3(0.85, -0.27, 1.84)),
)
ALA3_ATOMS = (
    atom_payload("N", "N", Vec3(6.25, 3.83, 0.0)),
    atom_payload("CA", "C", Vec3(7.71, 3.83, 0.0)),
    atom_payload("C", "C", Vec3(8.25, 5.25, 0.0)),
    atom_payload("O", "O", Vec3(7.55, 6.26, 0.0)),
    atom_payload("OXT", "O", Vec3(9.48, 5.28, 0.0)),
    atom_payload("CB", "C", Vec3(8.25, 3.00, -1.18)),
    atom_payload("H", "H", Vec3(5.68, 4.65, 0.0)),
    atom_payload("HA", "H", Vec3(8.05, 3.25, 0.86)),
    atom_payload("HB1", "H", Vec3(9.30, 3.15, -1.28)),
    atom_payload("HB2", "H", Vec3(7.68, 3.28, -2.05)),
    atom_payload("HB3", "H", Vec3(8.12, 1.95, -0.95)),
)
RES2_BACKBONE = (
    atom_payload("N", "N", Vec3(3.33, 1.42, 0.0)),
    atom_payload("CA", "C", Vec3(4.06, 2.68, 0.0)),
    atom_payload("C", "C", Vec3(5.58, 2.68, 0.0)),
    atom_payload("O", "O", Vec3(6.20, 1.62, 0.0)),
    atom_payload("CB", "C", Vec3(3.56, 3.38, 1.25)),
)
ALA2_FIXED_H = (
    atom_payload("HA", "H", Vec3(3.84, 3.36, -0.82)),
    atom_payload("HB1", "H", Vec3(2.50, 3.55, 1.15)),
    atom_payload("HB2", "H", Vec3(3.72, 2.72, 2.11)),
    atom_payload("HB3", "H", Vec3(4.02, 4.35, 1.42)),
)
HIS2_HEAVY = (
    *RES2_BACKBONE,
    atom_payload("CG", "C", Vec3(4.20, 4.70, 1.55)),
    atom_payload("ND1", "N", Vec3(3.62, 5.90, 1.28)),
    atom_payload("CD2", "C", Vec3(5.45, 4.96, 2.02)),
    atom_payload("CE1", "C", Vec3(4.49, 6.91, 1.57)),
    atom_payload("NE2", "N", Vec3(5.63, 6.32, 2.04)),
)
HIS2_FIXED_H = (
    atom_payload("HA", "H", Vec3(3.84, 3.36, -0.82)),
    atom_payload("HB1", "H", Vec3(2.50, 3.55, 1.15)),
    atom_payload("HB2", "H", Vec3(3.72, 2.72, 2.11)),
    atom_payload("HE1", "H", Vec3(4.28, 7.92, 1.44)),
    atom_payload("HD2", "H", Vec3(6.18, 4.21, 2.27)),
)
LYS2_HEAVY = (
    *RES2_BACKBONE,
    atom_payload("CG", "C", Vec3(4.20, 4.70, 1.55)),
    atom_payload("CD", "C", Vec3(3.70, 5.40, 2.80)),
    atom_payload("CE", "C", Vec3(4.34, 6.72, 3.10)),
    atom_payload("NZ", "N", Vec3(3.84, 7.42, 4.35)),
)
LYS2_FIXED_H = (
    atom_payload("HA", "H", Vec3(3.84, 3.36, -0.82)),
    atom_payload("HB1", "H", Vec3(2.50, 3.55, 1.15)),
    atom_payload("HB2", "H", Vec3(3.72, 2.72, 2.11)),
    atom_payload("HG1", "H", Vec3(5.26, 4.53, 1.65)),
    atom_payload("HG2", "H", Vec3(4.04, 5.36, 0.69)),
    atom_payload("HD1", "H", Vec3(2.64, 5.57, 2.70)),
    atom_payload("HD2", "H", Vec3(3.86, 4.74, 3.66)),
    atom_payload("HE1", "H", Vec3(5.40, 6.55, 3.20)),
    atom_payload("HE2", "H", Vec3(4.18, 7.38, 2.24)),
)


def _strip_h(
    atoms: tuple[CanonicalAtomPayload, ...],
) -> tuple[CanonicalAtomPayload, ...]:
    return tuple(atom for atom in atoms if not atom[0].is_hydrogen())


def _build_tripeptide(
    component_id: str,
    atoms: tuple[CanonicalAtomPayload, ...],
    *,
    source_component_id: str | None = None,
    source_atoms: tuple[CanonicalAtomPayload, ...] | None = None,
    ligands: tuple[CanonicalResiduePayload, ...] = (),
    extra_bonds: tuple[
        tuple[AtomRef, AtomRef, BondRelationshipType, int | None], ...
    ] = (),
    apply_extra_bonds_to_source: bool = True,
    include_neighbor_h: bool = True,
    keep_peptide_links: bool = True,
    unresolved_polymer_endpoints: frozenset[AtomRef] = frozenset(),
    unverified_polymer_ports: frozenset[AtomRef] = frozenset(),
) -> ProteinStructure:
    ala1 = ALA1_ATOMS if include_neighbor_h else _strip_h(ALA1_ATOMS)
    ala3 = ALA3_ATOMS if include_neighbor_h else _strip_h(ALA3_ATOMS)

    def _assemble(
        res2_comp: str,
        res2_atoms: tuple[CanonicalAtomPayload, ...],
        bonds_to_add: tuple[
            tuple[AtomRef, AtomRef, BondRelationshipType, int | None], ...
        ],
    ) -> ProteinStructure:
        base = build_bonded_structure(
            chains=(
                chain_payload(
                    "A",
                    (
                        residue_payload(
                            component_id="ALA", residue_id=RES1, atoms=ala1
                        ),
                        residue_payload(
                            component_id=res2_comp, residue_id=RES2, atoms=res2_atoms
                        ),
                        residue_payload(
                            component_id="ALA", residue_id=RES3, atoms=ala3
                        ),
                    ),
                ),
            ),
            ligands=ligands,
            source_format=FileFormat.MMCIF,
        )
        bonds = base.topology.bonds
        if not keep_peptide_links:
            bonds = tuple(
                bond
                for bond in bonds
                if base.constitution.atom_ref_at(bond.atom_index_1).residue_id
                == base.constitution.atom_ref_at(bond.atom_index_2).residue_id
            )
        if bonds_to_add:
            bonds = (
                *bonds,
                *(
                    TopologyBond(
                        base.constitution.atom_index(first),
                        base.constitution.atom_index(second),
                        relationship_type=relationship,
                        order=order,
                        provenance=BondProvenance.SOURCE_EXPLICIT,
                        source_metadata=(
                            SourceBondMetadata(
                                record_type=SourceBondRecordType.MMCIF_STRUCT_CONN,
                                reported_relationship_type=relationship,
                            )
                            if relationship is BondRelationshipType.METAL_COORDINATION
                            else None
                        ),
                    )
                    for first, second, relationship, order in bonds_to_add
                ),
            )
        return ProteinStructure.from_payload(
            constitution=base.constitution,
            geometry=base.geometry,
            topology=StructureTopology(
                constitution=base.constitution,
                atom_topologies=base.topology.atom_topologies,
                bonds=bonds,
            ),
            polymer_blueprint=base.polymer_blueprint,
            provenance=base.provenance,
        )

    current = _assemble(component_id, atoms, extra_bonds)
    source = _assemble(
        source_component_id or component_id,
        atoms if source_atoms is None else source_atoms,
        extra_bonds if apply_extra_bonds_to_source else (),
    )
    observation = StructureObservation.from_source_facets(
        constitution=source.constitution,
        geometry=source.geometry,
        topology=source.topology,
        unresolved_polymer_endpoints=unresolved_polymer_endpoints,
        unverified_polymer_ports=unverified_polymer_ports,
    )
    return current.with_provenance(
        replace(
            current.provenance,
            ingress=replace(current.provenance.ingress, observation=observation),
        )
    )


@pytest.mark.parametrize("isotope", ("D", "T"))
def test_ala_source_unmapped_isotope_present_vs_removed_vs_bonded(
    isotope: str,
) -> None:
    dx = atom_payload("DX", isotope, Vec3(2.90, 0.90, 0.70))
    source_atoms = (*RES2_BACKBONE, *ALA2_FIXED_H, dx)

    present = _build_tripeptide("ALA", source_atoms)
    obs_present = StructureChemistryObservation(present)
    assert (
        obs_present.residue_completion_facts(RES2).hydrogen_coverage_state
        is HydrogenCoverageState.COMPLETE
    )

    removed = _build_tripeptide(
        "ALA",
        (*RES2_BACKBONE, *ALA2_FIXED_H),
        source_atoms=source_atoms,
    )
    obs_removed = StructureChemistryObservation(removed)
    facts_removed = obs_removed.residue_completion_facts(RES2)
    assert (
        facts_removed.hydrogen_applicability_state
        is HydrogenApplicabilityState.APPLICABLE
    )
    assert facts_removed.hydrogen_coverage_state is HydrogenCoverageState.PARTIAL
    assert (
        observed_requested_goal_value(
            obs_removed,
            snapshot=None,
            boundary_facts=None,
            goal=requested_process_goal(
                scope=WholeStructureScope(),
                value=HydrogenCoverageState.COMPLETE,
            ),
        )[0]
        is HydrogenCoverageState.PARTIAL
    )
    assert (
        observed_requested_goal_value(
            obs_removed,
            snapshot=None,
            boundary_facts=None,
            goal=requested_process_goal(
                scope=ResidueSetScope(residue_ids=(RES2,)),
                value=HydrogenCoverageState.COMPLETE,
            ),
        )[0]
        is HydrogenCoverageState.PARTIAL
    )
    assert (
        observed_requested_goal_value(
            obs_removed,
            snapshot=None,
            boundary_facts=None,
            goal=requested_process_goal(
                scope=AtomSetScope(atom_refs=(AtomRef(RES2, "N"),)),
                value=HydrogenCoverageState.COMPLETE,
            ),
        )[0]
        is HydrogenCoverageState.PARTIAL
    )
    assert (
        observed_requested_goal_value(
            obs_removed,
            snapshot=None,
            boundary_facts=None,
            goal=requested_process_goal(
                scope=ResidueSetScope(residue_ids=(RES1,)),
                value=HydrogenCoverageState.COMPLETE,
            ),
        )[0]
        is HydrogenCoverageState.COMPLETE
    )

    zero_h = _build_tripeptide("ALA", RES2_BACKBONE, source_atoms=source_atoms)
    assert (
        StructureChemistryObservation(zero_h)
        .residue_completion_facts(RES2)
        .hydrogen_coverage_state
        is HydrogenCoverageState.NONE
    )

    bonded_to_ca = _build_tripeptide(
        "ALA",
        source_atoms,
        extra_bonds=(
            (
                AtomRef(RES2, "CA"),
                AtomRef(RES2, "DX"),
                BondRelationshipType.COVALENT,
                1,
            ),
        ),
        apply_extra_bonds_to_source=False,
    )
    assert (
        StructureChemistryObservation(bonded_to_ca)
        .residue_completion_facts(RES2)
        .hydrogen_coverage_state
        is HydrogenCoverageState.PARTIAL
    )


def test_lys_source_unmapped_isotopes_and_external_edit_boundary() -> None:
    amide_h = atom_payload("H", "H", Vec3(2.85, 1.00, 0.82))
    dx1 = atom_payload("DX1", "D", Vec3(4.10, 8.20, 4.90))
    dx2 = atom_payload("DX2", "T", Vec3(3.30, 8.20, 4.10))
    source_atoms = (*LYS2_HEAVY, *LYS2_FIXED_H, amide_h, dx1)

    one_unmapped = _build_tripeptide("LYS", source_atoms)
    assert (
        StructureChemistryObservation(one_unmapped)
        .residue_completion_facts(RES2)
        .hydrogen_coverage_state
        is HydrogenCoverageState.PARTIAL
    )

    two_unmapped = _build_tripeptide("LYS", (*source_atoms, dx2))
    assert (
        StructureChemistryObservation(two_unmapped)
        .residue_completion_facts(RES2)
        .hydrogen_coverage_state
        is HydrogenCoverageState.COMPLETE
    )

    removed = _build_tripeptide(
        "LYS", (*LYS2_HEAVY, *LYS2_FIXED_H, amide_h), source_atoms=source_atoms
    )
    assert (
        StructureChemistryObservation(removed)
        .residue_completion_facts(RES2)
        .hydrogen_coverage_state
        is HydrogenCoverageState.PARTIAL
    )

    ligand = residue_payload(
        component_id="LIG",
        residue_id=ResidueId("L", 1),
        is_hetero=True,
        atoms=(atom_payload("C1", "C", Vec3(4.40, 8.60, 4.90)),),
    )
    crosslinked = _build_tripeptide(
        "LYS",
        (*LYS2_HEAVY, *LYS2_FIXED_H, amide_h),
        source_atoms=source_atoms,
        ligands=(ligand,),
        extra_bonds=(
            (
                AtomRef(RES2, "NZ"),
                AtomRef(ResidueId("L", 1), "C1"),
                BondRelationshipType.COVALENT,
                1,
            ),
        ),
    )
    assert (
        StructureChemistryObservation(crosslinked)
        .residue_completion_facts(RES2)
        .hydrogen_coverage_state
        is HydrogenCoverageState.COMPLETE
    )


@pytest.mark.parametrize(
    "tautomer_h",
    (
        atom_payload("HD1", "H", Vec3(2.65, 6.02, 1.01)),
        atom_payload("HE2", "H", Vec3(6.50, 6.80, 2.25)),
    ),
)
def test_ambiguous_his_tautomers_preserve_inventory_without_connectivity(
    tautomer_h: CanonicalAtomPayload,
) -> None:
    amide_h = atom_payload("H", "H", Vec3(2.85, 1.00, 0.82))
    dx = atom_payload("DX", "D", Vec3(2.90, 0.90, 0.70))
    source_atoms = (*HIS2_HEAVY, *HIS2_FIXED_H, amide_h, dx)

    present_tautomer = _build_tripeptide(
        "HIS",
        (*HIS2_HEAVY, *HIS2_FIXED_H, amide_h, tautomer_h),
        source_atoms=source_atoms,
    )
    facts = StructureChemistryObservation(present_tautomer).residue_completion_facts(
        RES2
    )
    assert facts.hydrogen_coverage_state is HydrogenCoverageState.COMPLETE
    assert (
        facts.chemistry_readiness_facts.hydrogen_topology_availability_state
        is TopologyAvailabilityState.ABSENT
    )

    missing_both = _build_tripeptide(
        "HIS",
        (*HIS2_HEAVY, *HIS2_FIXED_H, amide_h),
        source_atoms=source_atoms,
    )
    assert (
        StructureChemistryObservation(missing_both)
        .residue_completion_facts(RES2)
        .hydrogen_coverage_state
        is HydrogenCoverageState.PARTIAL
    )


def test_coordinated_cys_and_non_evidence_refusals_yield_no_bound() -> None:
    cys_atoms = (
        *RES2_BACKBONE,
        atom_payload("SG", "S", Vec3(4.40, 4.90, 1.65)),
        atom_payload("H", "H", Vec3(2.85, 1.00, 0.82)),
        atom_payload("HA", "H", Vec3(3.84, 3.36, -0.82)),
        atom_payload("HB1", "H", Vec3(2.50, 3.55, 1.15)),
        atom_payload("HB2", "H", Vec3(3.72, 2.72, 2.11)),
    )
    zn = residue_payload(
        component_id="ZN",
        residue_id=METAL,
        is_hetero=True,
        atoms=(atom_payload("ZN", "ZN", Vec3(6.20, 5.40, 2.20)),),
    )
    cys_zn = _build_tripeptide(
        "CYS",
        cys_atoms,
        ligands=(zn,),
        extra_bonds=(
            (
                AtomRef(RES2, "SG"),
                AtomRef(METAL, "ZN"),
                BondRelationshipType.METAL_COORDINATION,
                None,
            ),
        ),
    )
    cys_facts = StructureChemistryObservation(cys_zn).residue_completion_facts(RES2)
    assert cys_facts.hydrogen_coverage_state is HydrogenCoverageState.COMPLETE
    assert cys_facts.chemistry_readiness_facts.has_unrealized_microstates()

    for structure in (
        _build_tripeptide(
            "HIS", (*HIS2_HEAVY, *HIS2_FIXED_H), source_component_id="HSD"
        ),
        _build_tripeptide(
            "LYS", (*LYS2_HEAVY, *LYS2_FIXED_H), source_component_id="ASP"
        ),
        _build_tripeptide(
            "ALA",
            (*RES2_BACKBONE, *ALA2_FIXED_H),
            source_atoms=(
                *RES2_BACKBONE,
                *ALA2_FIXED_H,
                atom_payload("DX", "D", Vec3(2.90, 0.90, 0.70)),
            ),
            keep_peptide_links=False,
        ),
    ):
        facts = StructureChemistryObservation(structure).residue_completion_facts(RES2)
        assert facts.hydrogen_coverage_state is HydrogenCoverageState.COMPLETE
        assert all(
            not target.resolution.inventory_alternatives
            for target in facts.chemistry_readiness_facts.polymer_microstate_targets
        )

    # Touching source unresolved endpoint or unverified free port also abstains even
    # when inventory_alternatives is present.
    source_with_dx = (
        *RES2_BACKBONE,
        *ALA2_FIXED_H,
        atom_payload("DX", "D", Vec3(2.90, 0.90, 0.70)),
    )
    unresolved_endpoint = _build_tripeptide(
        "ALA",
        (*RES2_BACKBONE, *ALA2_FIXED_H),
        source_atoms=source_with_dx,
        unresolved_polymer_endpoints=frozenset({AtomRef(RES2, "N")}),
    )
    assert (
        StructureChemistryObservation(unresolved_endpoint)
        .residue_completion_facts(RES2)
        .hydrogen_coverage_state
        is HydrogenCoverageState.COMPLETE
    )

    unverified_free_port = build_bonded_structure(
        chains=(
            chain_payload(
                "A",
                (
                    residue_payload(
                        component_id="ALA",
                        residue_id=RES1,
                        atoms=tuple(
                            atom
                            for atom in ALA1_ATOMS
                            if atom[0].name not in {"H1", "H2", "H3"}
                        ),
                    ),
                    residue_payload(
                        component_id="ALA",
                        residue_id=RES3,
                        atoms=ALA3_ATOMS,
                    ),
                ),
            ),
        ),
        source_format=FileFormat.MMCIF,
    )
    dx_res1 = atom_payload("DX", "D", Vec3(-0.35, 0.94, 0.0))
    obs_base_res1 = build_bonded_structure(
        chains=(
            chain_payload(
                "A",
                (
                    residue_payload(
                        component_id="ALA",
                        residue_id=RES1,
                        atoms=(
                            *(
                                atom
                                for atom in ALA1_ATOMS
                                if atom[0].name not in {"H1", "H2", "H3"}
                            ),
                            dx_res1,
                        ),
                    ),
                    residue_payload(
                        component_id="ALA",
                        residue_id=RES3,
                        atoms=ALA3_ATOMS,
                    ),
                ),
            ),
        ),
        source_format=FileFormat.MMCIF,
    )
    unverified_free_port = unverified_free_port.with_provenance(
        replace(
            unverified_free_port.provenance,
            ingress=replace(
                unverified_free_port.provenance.ingress,
                observation=StructureObservation.from_source_facets(
                    constitution=obs_base_res1.constitution,
                    geometry=obs_base_res1.geometry,
                    topology=obs_base_res1.topology,
                    unverified_polymer_ports=frozenset({AtomRef(RES1, "N")}),
                ),
            ),
        )
    )
    assert (
        StructureChemistryObservation(unverified_free_port)
        .residue_completion_facts(RES1)
        .hydrogen_coverage_state
        is HydrogenCoverageState.COMPLETE
    )


def test_mixed_workflow_permits_independent_h_without_futile_repeat() -> None:
    dx = atom_payload("DX", "D", Vec3(2.90, 0.90, 0.70))
    mixed = _build_tripeptide(
        "ALA",
        RES2_BACKBONE,
        source_atoms=(*RES2_BACKBONE, dx),
        include_neighbor_h=False,
    )
    goals = whole_structure_requested_goals(HydrogenCoverageState.COMPLETE)

    run1 = process_structure(
        mixed,
        ingress=StructureIngressOptions(ligand_policy=LigandPolicy.DROP),
        requested_goals=goals,
    )
    assert not run1.requested_goals_fully_satisfied()
    assert run1.requested_goal_report is not None
    h_outcome = next(
        outcome
        for outcome in run1.requested_goal_report.outcomes
        if outcome.requested_goal.value is HydrogenCoverageState.COMPLETE
    )
    assert h_outcome.observed_state is HydrogenCoverageState.PARTIAL
    ala1 = run1.structure.constitution.residue_or_ligand(RES1)
    ala2 = run1.structure.constitution.residue_or_ligand(RES2)
    ala3 = run1.structure.constitution.residue_or_ligand(RES3)
    assert ala1 is not None and {"H1", "H2", "H3", "HA", "HB1", "HB2", "HB3"} <= set(
        ala1.atom_site_names()
    )
    assert ala2 is not None and "H" not in ala2.atom_site_names()
    assert ala3 is not None and {"H", "HA", "HB1", "HB2", "HB3"} <= set(
        ala3.atom_site_names()
    )

    planned = plan_hydrogen_completion_transformers(
        run1.structure,
        requested_goals=RequestedGoalSet(goals),
        component_library=build_default_component_library(),
    )
    assert not planned.transformers

    run2 = process_structure(
        run1.structure,
        ingress=StructureIngressOptions(ligand_policy=LigandPolicy.DROP),
        requested_goals=goals,
    )
    assert not run2.requested_goals_fully_satisfied()
    assert run2.structure.constitution == run1.structure.constitution
    assert run2.structure.topology == run1.structure.topology
    assert run2.structure.geometry == run1.structure.geometry


def test_linked_lys_shared_unmapped_pool_across_disjoint_sites() -> None:
    amide_h = atom_payload("H", "H", Vec3(2.85, 1.00, 0.82))
    hz1 = atom_payload("HZ1", "H", Vec3(4.10, 8.20, 4.90))
    dx1 = atom_payload("DX1", "D", Vec3(4.10, 8.20, 4.90))
    dx2 = atom_payload("DX2", "T", Vec3(3.30, 8.20, 4.10))
    dx3 = atom_payload("DX3", "D", Vec3(2.85, 1.00, 0.82))

    two_dx = _build_tripeptide("LYS", (*LYS2_HEAVY, *LYS2_FIXED_H, dx1, dx2))
    assert (
        StructureChemistryObservation(two_dx)
        .residue_completion_facts(RES2)
        .hydrogen_coverage_state
        is HydrogenCoverageState.PARTIAL
    )
    whole_goal = requested_process_goal(
        scope=WholeStructureScope(),
        value=HydrogenCoverageState.COMPLETE,
    )
    res2_goal = requested_process_goal(
        scope=ResidueSetScope(residue_ids=(RES2,)),
        value=HydrogenCoverageState.COMPLETE,
    )
    obs_two = StructureChemistryObservation(two_dx)
    assert (
        observed_requested_goal_value(
            obs_two, snapshot=None, boundary_facts=None, goal=whole_goal
        )[0]
        is HydrogenCoverageState.PARTIAL
    )
    assert (
        observed_requested_goal_value(
            obs_two, snapshot=None, boundary_facts=None, goal=res2_goal
        )[0]
        is HydrogenCoverageState.PARTIAL
    )

    goals = whole_structure_requested_goals(HydrogenCoverageState.COMPLETE)
    run_two = process_structure(
        two_dx,
        ingress=StructureIngressOptions(ligand_policy=LigandPolicy.DROP),
        requested_goals=goals,
    )
    assert not run_two.requested_goals_fully_satisfied()
    assert run_two.requested_goal_report is not None
    h_outcome = next(
        outcome
        for outcome in run_two.requested_goal_report.outcomes
        if outcome.requested_goal.value is HydrogenCoverageState.COMPLETE
    )
    assert h_outcome.observed_state is HydrogenCoverageState.PARTIAL
    planned = plan_hydrogen_completion_transformers(
        run_two.structure,
        requested_goals=RequestedGoalSet(goals),
        component_library=build_default_component_library(),
    )
    assert not planned.transformers

    three_dx = _build_tripeptide("LYS", (*LYS2_HEAVY, *LYS2_FIXED_H, dx1, dx2, dx3))
    assert (
        StructureChemistryObservation(three_dx)
        .residue_completion_facts(RES2)
        .hydrogen_coverage_state
        is HydrogenCoverageState.COMPLETE
    )
    run_three = process_structure(
        three_dx,
        ingress=StructureIngressOptions(ligand_policy=LigandPolicy.DROP),
        requested_goals=goals,
    )
    assert run_three.requested_goals_fully_satisfied()

    two_dx_plus_amide = _build_tripeptide(
        "LYS", (*LYS2_HEAVY, *LYS2_FIXED_H, amide_h, dx1, dx2)
    )
    assert (
        StructureChemistryObservation(two_dx_plus_amide)
        .residue_completion_facts(RES2)
        .hydrogen_coverage_state
        is HydrogenCoverageState.COMPLETE
    )

    two_dx_plus_hz1 = _build_tripeptide(
        "LYS", (*LYS2_HEAVY, *LYS2_FIXED_H, hz1, dx1, dx2)
    )
    assert (
        StructureChemistryObservation(two_dx_plus_hz1)
        .residue_completion_facts(RES2)
        .hydrogen_coverage_state
        is HydrogenCoverageState.COMPLETE
    )

    one_dx_plus_hz1 = _build_tripeptide("LYS", (*LYS2_HEAVY, *LYS2_FIXED_H, hz1, dx1))
    assert (
        StructureChemistryObservation(one_dx_plus_hz1)
        .residue_completion_facts(RES2)
        .hydrogen_coverage_state
        is HydrogenCoverageState.PARTIAL
    )


def test_shared_pool_abstains_on_blocked_or_overlapping_sites() -> None:
    dx1 = atom_payload("DX1", "D", Vec3(4.10, 8.20, 4.90))
    dx2 = atom_payload("DX2", "T", Vec3(3.30, 8.20, 4.10))
    ligand = residue_payload(
        component_id="LIG",
        residue_id=ResidueId("L", 1),
        is_hetero=True,
        atoms=(atom_payload("C1", "C", Vec3(4.40, 8.60, 4.90)),),
    )
    nz_link = (
        (
            AtomRef(RES2, "NZ"),
            AtomRef(ResidueId("L", 1), "C1"),
            BondRelationshipType.COVALENT,
            1,
        ),
    )

    blocked_sc_two_dx = _build_tripeptide(
        "LYS",
        (*LYS2_HEAVY, *LYS2_FIXED_H, dx1, dx2),
        ligands=(ligand,),
        extra_bonds=nz_link,
    )
    assert (
        StructureChemistryObservation(blocked_sc_two_dx)
        .residue_completion_facts(RES2)
        .hydrogen_coverage_state
        is HydrogenCoverageState.COMPLETE
    )

    blocked_sc_zero_h = _build_tripeptide(
        "LYS",
        (*LYS2_HEAVY, *LYS2_FIXED_H),
        source_atoms=(*LYS2_HEAVY, *LYS2_FIXED_H, dx1, dx2),
        ligands=(ligand,),
        extra_bonds=nz_link,
    )
    assert (
        StructureChemistryObservation(blocked_sc_zero_h)
        .residue_completion_facts(RES2)
        .hydrogen_coverage_state
        is HydrogenCoverageState.PARTIAL
    )

    ala_dx = _build_tripeptide(
        "ALA",
        (
            *RES2_BACKBONE,
            *ALA2_FIXED_H,
            atom_payload("DX", "D", Vec3(2.90, 0.90, 0.70)),
        ),
    )
    ala_facts = StructureChemistryObservation(ala_dx).residue_completion_facts(RES2)
    residue = ala_dx.constitution.residue_or_ligand(RES2)
    assert residue is not None
    backbone_n_target = next(
        target
        for target in ala_facts.chemistry_readiness_facts.polymer_microstate_targets
        if target.resolution.inventory_alternatives
    )
    assert not has_missing_mandatory_polymer_hydrogen(
        residue, (backbone_n_target, backbone_n_target)
    )
