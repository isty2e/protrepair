"""Unit tests for intrinsic-geometry and interaction fact owners."""

from dataclasses import replace
from math import sqrt
from pathlib import Path

import pytest
from tests.support.canonical_builders import (
    CanonicalAtomPayload,
    CanonicalResiduePayload,
    atom_payload,
    build_structure,
    chain_payload,
    residue_payload,
)
from tests.support.refinement_benchmarks import load_case_structure
from tests.support.refinement_cases import REFINEMENT_BENCHMARK_CASES
from typing_extensions import assert_type

from protrepair import process_structure
from protrepair.chemistry import (
    ComponentLibrary,
    UnknownElementRadiusError,
    build_default_component_library,
)
from protrepair.diagnostics import ClashPolicy, ClashReport, detect_clashes
from protrepair.diagnostics.clash_pair_generation import PreparedAtomSitePairIndex
from protrepair.diagnostics.clash_topology_rules import ClashTopologyAtomSite
from protrepair.diagnostics.clashes import (
    ClashDetectionContext,
    ClashPoseSeries,
    prepare_clash_detection_basis,
)
from protrepair.diagnostics.parser_readability import (
    RDKitNoConectSanitizeReadabilityMetrics,
)
from protrepair.geometry import Vec3
from protrepair.io import FileFormat, read_structure
from protrepair.scope import ResidueSetScope, WholeStructureScope
from protrepair.state import (
    ClashObservationMode,
    ClashPresenceState,
    ClashState,
    HydrogenCoverageState,
    OrientationCorrectionEligibilityState,
    ParserCompatibilityProfile,
    ParserCompatibilityState,
    PolymerLigandContactObservation,
    StereochemistryState,
    StructureChemistryReadinessFacts,
    StructureInteractionFacts,
    StructureIntrinsicGeometryFacts,
    StructureParserCompatibilityFacts,
    derive_projection_coverage_and_chemistry_readiness_facts,
)
from protrepair.state.chemistry_observation import StructureChemistryObservation
from protrepair.state.structure_clash_observation import (
    active_chemistry_readiness_facts,
    polymer_ligand_clashes,
)
from protrepair.structure import AtomRef, ProteinStructure
from protrepair.structure.backbone_availability import (
    BackboneAvailability,
    BackbonePlacement,
    backbone_repair_run,
)
from protrepair.structure.bound_peptide_ports import BoundPeptidePorts, peptide_port_run
from protrepair.structure.labels import ResidueId
from protrepair.transformer.completion.hydrogen import add_hydrogens
from protrepair.transformer.completion.hydrogen.rotatable import (
    build_rotatable_hydrogen_search,
    rotatable_hydrogen_placement_spec,
)
from protrepair.transformer.completion.shared.domain import CompletionResiduePayload
from protrepair.transformer.continuous.binding_policy import (
    RecommendedContinuousRelaxationBinding,
)
from protrepair.transformer.local import LocalScopeSpec
from protrepair.transformer.refinement.spec import RepairRefinementSpec
from protrepair.workflow.contracts import StructureIngressOptions
from protrepair.workflow.contracts.planning import (
    WorkflowLigandContextMode,
    WorkflowPlanningContext,
    WorkflowPlanningPhase,
)
from protrepair.workflow.contracts.policies import LigandPolicy
from protrepair.workflow.contracts.request import (
    WorkflowTransformRequests,
    requested_process_goal,
)
from protrepair.workflow.contracts.result import (
    RequestedGoalStatus,
    WorkflowBranchOutcome,
    WorkflowBranchStatus,
    WorkflowPhaseStatus,
)
from protrepair.workflow.planning.assessment.goal_support import (
    observed_requested_goal_value,
)
from protrepair.workflow.planning.intrinsic_geometry import (
    derive_structure_intrinsic_geometry_facts,
)


def test_intrinsic_geometry_facts_detect_synthetic_protein_self_clash() -> None:
    """Intrinsic facts should isolate polymer self-clash burden."""

    structure = build_structure(
        chains=(
            chain_payload(
                "A",
                (
                    residue_payload(
                        component_id="ALA",
                        residue_id=ResidueId("A", 1),
                        atoms=(
                            atom_payload("N", "N", Vec3(0.0, 0.0, 0.0)),
                            atom_payload("CA", "C", Vec3(1.0, 0.0, 0.0)),
                            atom_payload("C", "C", Vec3(2.0, 0.0, 0.0)),
                            atom_payload("O", "O", Vec3(3.0, 0.0, 0.0)),
                            atom_payload("CB", "C", Vec3(1.0, 1.0, 0.0)),
                        ),
                    ),
                ),
            ),
            chain_payload(
                "B",
                (
                    residue_payload(
                        component_id="ALA",
                        residue_id=ResidueId("B", 1),
                        atoms=(
                            atom_payload("N", "N", Vec3(0.2, 0.0, 0.0)),
                            atom_payload("CA", "C", Vec3(1.2, 0.0, 0.0)),
                            atom_payload("C", "C", Vec3(2.2, 0.0, 0.0)),
                            atom_payload("O", "O", Vec3(3.2, 0.0, 0.0)),
                            atom_payload("CB", "C", Vec3(1.2, 1.0, 0.0)),
                        ),
                    ),
                ),
            ),
        ),
        source_format=FileFormat.PDB,
        source_name="intrinsic-self-clash",
    )

    facts = StructureIntrinsicGeometryFacts.from_structure(structure)

    assert facts.protein_self_clash_state is ClashPresenceState.PRESENT
    assert facts.protein_self_clash_count > 0
    assert (
        facts.protein_self_clash_observation_mode
        is ClashObservationMode.HEAVY_ATOM_LOWER_BOUND
    )
    assert facts.observed_heavy_atom_self_clash_count == facts.protein_self_clash_count
    assert facts.observed_hydrogen_inclusive_self_clash_count is None
    assert (
        facts.orientation_correction_eligibility_state
        is OrientationCorrectionEligibilityState.NOT_ELIGIBLE
    )


def test_clash_topology_atom_site_protocol_exposes_canonical_residue_id() -> None:
    """Topology clash rules should require canonical residue identity."""

    def assert_protocol_contract(site: ClashTopologyAtomSite) -> None:
        assert_type(site.residue_id, ResidueId)

    assert callable(assert_protocol_contract)


def test_parser_compatibility_facts_preserve_rdkit_profile_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parser compatibility facts should stay separate from chemistry readiness."""

    structure = build_structure(
        chains=(
            chain_payload(
                "A",
                (
                    residue_payload(
                        component_id="GLY",
                        residue_id=ResidueId("A", 1),
                        atoms=(
                            atom_payload("N", "N", Vec3(0.0, 0.0, 0.0)),
                            atom_payload("CA", "C", Vec3(1.0, 0.0, 0.0)),
                            atom_payload("C", "C", Vec3(2.0, 0.0, 0.0)),
                            atom_payload("O", "O", Vec3(3.0, 0.0, 0.0)),
                        ),
                    ),
                ),
            ),
        ),
        source_format=FileFormat.PDB,
        source_name="parser-compatibility-facts",
    )

    def _measure_parser_metrics(
        *_args: object,
        **_kwargs: object,
    ) -> RDKitNoConectSanitizeReadabilityMetrics:
        return RDKitNoConectSanitizeReadabilityMetrics(
            sanitize_readable=False,
            extra_proximity_bond_count=3,
            extra_heavy_proximity_bond_count=2,
        )

    monkeypatch.setattr(
        "protrepair.state.structure_parser.measure_rdkit_no_conect_sanitize_readability_metrics",
        _measure_parser_metrics,
    )

    facts = StructureParserCompatibilityFacts.from_structure(structure)

    assert facts.carrier is structure
    assert facts.profile is ParserCompatibilityProfile.RDKIT_NO_CONECT_SANITIZE
    assert facts.compatibility_state is ParserCompatibilityState.INCOMPATIBLE
    assert facts.extra_proximity_bond_count == 3
    assert facts.extra_heavy_proximity_bond_count == 2
    assert facts.has_parser_visible_proximity_burden()


def test_intrinsic_geometry_facts_detect_ligand_free_orientation_pathology() -> None:
    """Intrinsic facts should surface ligand-free axis-rotation pathologies."""

    structure = load_case_structure(REFINEMENT_BENCHMARK_CASES["3g8l-asn182"])

    facts = derive_structure_intrinsic_geometry_facts(
        structure,
        component_library=build_default_component_library(),
    )

    assert (
        facts.orientation_correction_eligibility_state
        is OrientationCorrectionEligibilityState.ELIGIBLE
    )


def test_intrinsic_geometry_facts_detect_stereochemistry_violation() -> None:
    """Intrinsic facts should preserve stereochemistry diagnostics."""

    structure = read_structure(
        Path("tests/fixtures/corpus/pdb1afc.ent"),
        policy=StructureIngressOptions().structure_normalization_policy(),
    )
    residue_id = ResidueId("A", 30)
    residue_index = structure.constitution.residue_index(residue_id)
    residue_site = structure.constitution.chain("A").residue(residue_id)
    residue_geometry = structure.geometry.residue_geometry(
        constitution=structure.constitution,
        residue_index=residue_index,
    )
    inverted = structure.with_updated_residue_facets(
        residue_site,
        residue_geometry=residue_geometry.with_atom_geometries(
            (
                ("OG1", residue_geometry.atom_geometry("CG2")),
                ("CG2", residue_geometry.atom_geometry("OG1")),
            )
        ),
        formal_charge_by_atom_name=structure.topology.residue_formal_charge_by_atom_name(
            constitution=structure.constitution,
            residue_index=residue_index,
        ),
    )
    focused_structure = _focused_chain_structure(
        inverted,
        chain_id="A",
        residue_ids={residue_id},
        source_name="inverted-thr",
    )

    facts = StructureIntrinsicGeometryFacts.from_structure(
        focused_structure,
        component_library=build_default_component_library(),
    )

    assert facts.stereochemistry_state is StereochemistryState.VIOLATED


def test_intrinsic_geometry_facts_reuse_all_atom_clashes_for_heavy_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hydrogen-complete intrinsic facts should not rescan heavy-only clashes."""

    library = build_default_component_library()
    hydrogenated = add_hydrogens(
        _build_serine_window_structure(),
        component_library=library,
    ).structure
    observed_policies: list[ClashPolicy | None] = []

    def _detect_clashes_spy(
        structure: ProteinStructure,
        *,
        component_library: ComponentLibrary,
        policy: ClashPolicy | None = None,
    ) -> ClashReport:
        observed_policies.append(policy)
        return detect_clashes(
            structure,
            component_library=component_library,
            policy=policy,
        )

    monkeypatch.setattr(
        "protrepair.state.structure_geometry.detect_clashes",
        _detect_clashes_spy,
    )

    facts = StructureIntrinsicGeometryFacts.from_structure(
        hydrogenated,
        component_library=library,
    )

    assert len(observed_policies) == 1
    assert observed_policies[0] == ClashPolicy(
        include_hydrogens=True,
        include_ligands=False,
    )
    assert (
        facts.protein_self_clash_observation_mode
        is ClashObservationMode.ALL_ATOM_COMPLETE
    )
    assert facts.observed_hydrogen_inclusive_self_clash_count is not None
    assert (
        facts.observed_heavy_atom_self_clash_count
        <= facts.observed_hydrogen_inclusive_self_clash_count
    )


def test_interaction_facts_use_one_canonical_burden_with_observation_detail() -> None:
    """Interaction facts should expose one burden plus heavy/all-atom detail."""

    library = build_default_component_library()
    heavy_only = build_structure(
        chains=(
            chain_payload(
                "A",
                (
                    residue_payload(
                        component_id="ALA",
                        residue_id=ResidueId("A", 1),
                        atoms=(
                            atom_payload("N", "N", Vec3(0.0, 0.0, 0.0)),
                            atom_payload("CA", "C", Vec3(1.0, 0.0, 0.0)),
                            atom_payload("C", "C", Vec3(2.0, 0.0, 0.0)),
                            atom_payload("O", "O", Vec3(3.0, 0.0, 0.0)),
                            atom_payload("CB", "C", Vec3(1.0, 1.0, 0.0)),
                        ),
                    ),
                ),
            ),
        ),
        ligands=(
            build_ligand_residue(
                "L",
                1,
                (atom_payload("C1", "C", Vec3(1.2, 1.0, 0.0)),),
            ),
        ),
        source_format=FileFormat.PDB,
        source_name="heavy-ligand-clash",
    )

    heavy_facts = StructureInteractionFacts.from_structure(
        heavy_only,
        component_library=library,
    )

    assert heavy_facts.ligand_aware_clash_state is ClashPresenceState.PRESENT
    assert heavy_facts.ligand_aware_clash_count > 0
    assert heavy_facts.ligand_aware_worst_overlap_angstrom > 0.0
    assert heavy_facts.ligand_aware_total_overlap_angstrom > 0.0
    assert (
        heavy_facts.ligand_aware_clash_observation_mode
        is ClashObservationMode.HEAVY_ATOM_LOWER_BOUND
    )
    assert (
        heavy_facts.observed_hydrogen_inclusive_ligand_worst_overlap_angstrom
        >= heavy_facts.observed_heavy_atom_ligand_worst_overlap_angstrom
    )
    assert (
        heavy_facts.observed_hydrogen_inclusive_ligand_total_overlap_angstrom
        >= heavy_facts.observed_heavy_atom_ligand_total_overlap_angstrom
    )
    assert (
        heavy_facts.observed_heavy_atom_ligand_clash_count
        == heavy_facts.ligand_aware_clash_count
    )

    protein_only = _build_serine_window_structure()
    hydrogenated = add_hydrogens(
        protein_only,
        component_library=library,
    ).structure
    residue = _residue_payload_from_structure(hydrogenated, ResidueId("A", 17))
    ligand_payload = build_ligand_residue(
        "L",
        1,
        (_resolvable_ligand_atom(residue, component_library=library),),
    )
    hydrogen_only_holo = hydrogenated.with_ligand_facets(
        ligand_sites=(ligand_payload[0],),
        ligand_geometries=(ligand_payload[1],),
        ligand_formal_charge_payloads=(ligand_payload[2],),
    )

    hydrogen_facts = StructureInteractionFacts.from_structure(
        hydrogen_only_holo,
        component_library=library,
    )

    assert hydrogen_facts.ligand_aware_clash_state is ClashPresenceState.PRESENT
    assert (
        hydrogen_facts.ligand_aware_clash_observation_mode
        is ClashObservationMode.ALL_ATOM_COMPLETE
    )
    assert (
        hydrogen_facts.ligand_aware_clash_count
        == hydrogen_facts.observed_hydrogen_inclusive_ligand_clash_count
    )
    assert (
        hydrogen_facts.observed_hydrogen_inclusive_ligand_clash_count
        > hydrogen_facts.observed_heavy_atom_ligand_clash_count
    )
    assert (
        hydrogen_facts.observed_hydrogen_inclusive_ligand_worst_overlap_angstrom
        >= hydrogen_facts.observed_heavy_atom_ligand_worst_overlap_angstrom
    )
    assert (
        hydrogen_facts.observed_hydrogen_inclusive_ligand_total_overlap_angstrom
        > hydrogen_facts.observed_heavy_atom_ligand_total_overlap_angstrom
    )


@pytest.mark.parametrize("isotope", ["H", "D", "T"])
def test_mixed_contacts_match_separate_searches_for_hydrogen_isotopes(
    isotope: str,
) -> None:
    polymer = residue_payload(
        component_id="GLY",
        residue_id=ResidueId("A", 1),
        atoms=(
            atom_payload("CA", "C", Vec3(0, 0, 0)),
            atom_payload("HA2", isotope, Vec3(1, 0, 0)),
        ),
    )
    ligand = build_ligand_residue(
        "L",
        1,
        (
            atom_payload("C1", "C", Vec3(1, 1.5, 0)),
            atom_payload("H1", isotope, Vec3(0, 1.5, 0)),
        ),
    )
    source = build_structure(
        chains=(chain_payload("A", (polymer,)),),
        ligands=(ligand,),
        source_format=FileFormat.PDB,
        source_name="isotope-contacts",
    )
    library = build_default_component_library()
    observed = StructureInteractionFacts.from_structure(
        source, component_library=library
    ).ligand_contacts
    assert observed is not None
    assert len(observed.hydrogen_inclusive_contacts) == 3
    assert len(observed.heavy_atom_contacts) == 1
    for include_h, contacts in (
        (True, observed.hydrogen_inclusive_contacts),
        (False, observed.heavy_atom_contacts),
    ):
        report = detect_clashes(
            source,
            component_library=library,
            policy=ClashPolicy(include_ligands=True, include_hydrogens=include_h),
        )
        assert tuple(row.hit for row in contacts) == polymer_ligand_clashes(
            report.clashes
        )


def _serine_contact(*, distant: bool = False, element: str = "C") -> ProteinStructure:
    structure = add_hydrogens(_build_serine_window_structure()).structure
    ser = structure.residue_geometry(
        structure.constitution.residue_index(ResidueId("A", 17))
    )
    position = (
        Vec3(35, 50, 35)
        if distant
        else Vec3.from_iterable(
            h + 1.78 * (h - c)
            for h, c in zip(ser.position("HB1"), ser.position("CB"), strict=True)
        )
    )
    site, geometry, charges = build_ligand_residue(
        "L", 1, (atom_payload("C1", element, position),)
    )
    return structure.with_ligand_facets(
        ligand_sites=(site,),
        ligand_geometries=(geometry,),
        ligand_formal_charge_payloads=(charges,),
    )


def _branch(
    structure: ProteinStructure,
    mode: WorkflowLigandContextMode = WorkflowLigandContextMode.CONSIDER_IF_PRESENT,
) -> WorkflowBranchOutcome:
    result = process_structure(
        structure,
        ingress=StructureIngressOptions(ligand_policy=LigandPolicy.KEEP),
        planning_context=WorkflowPlanningContext(ligand_context_mode=mode),
    )
    assert result.structure.geometry == structure.geometry
    assert result.branch_report is not None
    return result.branch_report.preferred_outcome()


def test_branch_and_deferred_phase_share_one_ligand_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    structure = _serine_contact()
    searches: list[tuple[bool, frozenset[ResidueId] | None]] = []
    original = ClashDetectionContext.detect_clashes

    def record(
        self: ClashDetectionContext,
        *,
        focus_residue_ids: frozenset[ResidueId] | None = None,
        prepared_pair_index: PreparedAtomSitePairIndex | None = None,
    ) -> ClashReport:
        if self.policy.include_ligands:
            searches.append((self.policy.include_hydrogens, focus_residue_ids))
        return original(
            self,
            focus_residue_ids=focus_residue_ids,
            prepared_pair_index=prepared_pair_index,
        )

    monkeypatch.setattr(ClashDetectionContext, "detect_clashes", record)
    outcome = _branch(structure)
    assert outcome.branch_quality_score.ligand_aware_clash_count == 1
    phase = outcome.phase_report.outcome_for(
        WorkflowPlanningPhase.INTERACTION_AWARE_CORRECTION
    )
    assert phase is not None and phase.status is WorkflowPhaseStatus.UNRESOLVED
    assert searches == [(True, frozenset({ResidueId("L", 1)}))]

    ignored = _branch(structure, WorkflowLigandContextMode.IGNORE)
    phase = ignored.phase_report.outcome_for(
        WorkflowPlanningPhase.INTERACTION_AWARE_CORRECTION
    )
    assert phase is not None and phase.status is WorkflowPhaseStatus.NOT_APPLICABLE
    assert len(searches) == 1
    assert ignored.ligand_contacts is None
    assert ignored.branch_quality_score.ligand_aware_clash_count == 0

    # With a repair request, the planner needs the same contacts before scoring.
    searches.clear()
    limited = process_structure(
        structure,
        ingress=StructureIngressOptions(ligand_policy=LigandPolicy.KEEP),
        planning_context=WorkflowPlanningContext(
            ligand_context_mode=WorkflowLigandContextMode.CONSIDER_IF_PRESENT,
            max_speculative_nodes=1,
        ),
        transform_requests=WorkflowTransformRequests(
            repair_refinement=RepairRefinementSpec(
                scope_spec=LocalScopeSpec.from_residues((ResidueId("A", 17),)),
                binding=RecommendedContinuousRelaxationBinding(),
            )
        ),
    )
    assert limited.branch_report is not None
    frontier = limited.branch_report.preferred_outcome()
    assert frontier.status is WorkflowBranchStatus.FRONTIER
    assert frontier.ligand_contacts == outcome.ligand_contacts
    assert searches == [(True, frozenset({ResidueId("L", 1)}))]


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("distant", [False, True])
def test_branch_preserves_hydrogen_hits_even_when_only_heavy_atoms_count(
    partial: bool, distant: bool
) -> None:
    structure = _serine_contact(distant=distant)
    if partial:
        structure = structure.without_atom_refs((AtomRef(ResidueId("A", 16), "HA"),))
    outcome = _branch(structure)
    contacts = assert_type(
        outcome.ligand_contacts, PolymerLigandContactObservation | None
    )
    assert contacts is not None
    assert contacts.mode is (
        ClashObservationMode.HEAVY_ATOM_LOWER_BOUND
        if partial
        else ClashObservationMode.ALL_ATOM_COMPLETE
    )
    assert contacts.heavy_atom_contacts == ()
    assert contacts.unavailable == frozenset()
    hits = contacts.hydrogen_inclusive_contacts
    assert [(c.hit.left_atom_name, c.hit.right_atom_name) for c in hits] == (
        [] if distant else [("HB1", "C1")]
    )
    assert contacts.selected_contacts == (() if partial else hits)
    score = outcome.branch_quality_score
    assert score.ligand_aware_clash_count == len(contacts.selected_contacts)
    expected = hits[0].hit.overlap_angstrom if not (distant or partial) else 0.0
    assert score.ligand_aware_worst_overlap_angstrom == expected
    assert score.ligand_aware_total_overlap_angstrom == expected
    phase = outcome.phase_report.outcome_for(
        WorkflowPlanningPhase.INTERACTION_AWARE_CORRECTION
    )
    assert phase is not None
    assert phase.status is (
        WorkflowPhaseStatus.UNRESOLVED if expected else WorkflowPhaseStatus.CLEAR
    )


def _projection(
    observation: StructureChemistryObservation, *ids: ResidueId
) -> ClashState:
    value, _, _ = observed_requested_goal_value(
        observation,
        snapshot=None,
        boundary_facts=None,
        goal=requested_process_goal(scope=ResidueSetScope(ids), value=ClashState.NONE),
    )
    assert isinstance(value, ClashState)
    return value


def test_whole_clashes_reuse_current_readiness_only_on_its_carrier() -> None:
    source = _serine_contact()
    library = build_default_component_library()
    whole = StructureChemistryReadinessFacts.from_structure(
        source, component_library=library
    )
    assert (
        active_chemistry_readiness_facts(
            source, component_library=library, chemistry_readiness_facts=whole
        )
        is whole
    )
    with pytest.raises(ValueError, match="same structure"):
        StructureInteractionFacts.from_structure(
            _serine_contact(distant=True), chemistry_readiness_facts=whole
        )


@pytest.mark.parametrize("hint", ("empty", "serine", "other_library", "edited"))
def test_whole_clashes_do_not_use_incompatible_hydrogen_coverage(hint: str) -> None:
    source = _serine_contact().without_atom_refs((AtomRef(ResidueId("A", 16), "HA"),))
    if hint == "edited":
        readiness = replace(
            StructureChemistryReadinessFacts.from_structure(source),
            hydrogen_coverage_state=HydrogenCoverageState.COMPLETE,
        )
    elif hint == "other_library":
        readiness = StructureChemistryReadinessFacts.from_structure(
            source, component_library=ComponentLibrary()
        )
    else:
        ser = source.chain_site("A").residue(ResidueId("A", 17))
        _, readiness = derive_projection_coverage_and_chemistry_readiness_facts(
            context_structure=source, residues=() if hint == "empty" else (ser,)
        )
    assert readiness.hydrogen_coverage_state is HydrogenCoverageState.COMPLETE

    mixed = StructureInteractionFacts.from_structure(
        source, chemistry_readiness_facts=readiness
    )
    assert mixed.ligand_contacts is not None
    assert mixed.ligand_contacts.mode is ClashObservationMode.HEAVY_ATOM_LOWER_BOUND
    assert len(mixed.ligand_contacts.hydrogen_inclusive_contacts) == 1
    assert not mixed.ligand_contacts.selected_contacts
    assert mixed.ligand_aware_clash_count == 0
    intrinsic = StructureIntrinsicGeometryFacts.from_structure(
        source, chemistry_readiness_facts=readiness
    )
    assert (
        intrinsic.protein_self_clash_observation_mode
        is ClashObservationMode.HEAVY_ATOM_LOWER_BOUND
    )


def test_ligand_focus_differs_from_a_residue_projection() -> None:
    source = _serine_contact()
    observation = StructureChemistryObservation(source)
    ser, ligand = ResidueId("A", 17), ResidueId("L", 1)
    assert _projection(observation, ser) is ClashState.NONE
    assert _projection(observation, ligand) is ClashState.NONE
    assert _projection(observation, ser, ligand) is ClashState.PRESENT
    assert observation.interaction_facts.ligand_aware_clash_count == 1

    # A measurable projection does not add a workflow capability.
    goal = requested_process_goal(
        scope=ResidueSetScope((ser, ligand)), value=ClashState.NONE
    )
    result = process_structure(
        source,
        ingress=StructureIngressOptions(ligand_policy=LigandPolicy.KEEP),
        requested_goals=(goal,),
    )
    assert result.requested_goal_report is not None
    (reported,) = result.requested_goal_report.outcomes
    assert reported.status is RequestedGoalStatus.UNSUPPORTED


def test_unknown_ligand_radius_only_blocks_an_applicable_search() -> None:
    source = _serine_contact(distant=True, element="X")
    with pytest.raises(UnknownElementRadiusError):
        _branch(source)
    assert _branch(source, WorkflowLigandContextMode.IGNORE).ligand_contacts is None
    dropped = process_structure(
        source,
        planning_context=WorkflowPlanningContext(
            ligand_context_mode=WorkflowLigandContextMode.CONSIDER_IF_PRESENT
        ),
    )
    assert not dropped.structure.constitution.ligands
    assert dropped.branch_report is not None
    assert dropped.branch_report.preferred_outcome().ligand_contacts is None

    observation = StructureChemistryObservation(source)
    assert _projection(observation, ResidueId("A", 17)) is ClashState.NONE
    with pytest.raises(UnknownElementRadiusError):
        _projection(observation, ResidueId("A", 17), ResidueId("L", 1))


@pytest.fixture(scope="module")
def capped_peptide() -> ProteinStructure:
    path = Path(__file__).parents[1] / "fixtures/pdb/linked-caps/openmm-heavy.pdb"
    return process_structure(
        path,
        ingress=StructureIngressOptions(ligand_policy=LigandPolicy.KEEP),
        requested_goals=(
            requested_process_goal(
                scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
            ),
        ),
    ).structure


def test_interaction_cache_tracks_peptide_port_entry_and_exit(
    capped_peptide: ProteinStructure,
) -> None:
    observation = StructureChemistryObservation(capped_peptide)
    outside = observation.interaction_facts
    assert outside.ligand_aware_clash_state is ClashPresenceState.PRESENT

    with peptide_port_run(BoundPeptidePorts.bind(capped_peptide)):
        inside = StructureInteractionFacts.from_structure(capped_peptide)
        assert inside.ligand_aware_clash_state is ClashPresenceState.NONE
        observed = observation.interaction_facts
        assert observed == inside
        assert observation.interaction_facts is observed

    assert observation.interaction_facts == outside


@pytest.mark.parametrize("start_bound", [False, True])
def test_pose_series_tracks_port_changes_on_stationary_caps(
    capped_peptide: ProteinStructure, start_bound: bool
) -> None:
    library = build_default_component_library()
    policy = ClashPolicy(include_ligands=True)
    basis = prepare_clash_detection_basis(
        capped_peptide, component_library=library, policy=policy
    )
    poses = ClashPoseSeries(basis)
    ports = BoundPeptidePorts.bind(capped_peptide)

    for bound in (start_bound, not start_bound, start_bound):
        with peptide_port_run(ports if bound else None):
            fresh = detect_clashes(
                capped_peptide, component_library=library, policy=policy
            )
            assert bool(fresh.clashes) == (not bound)

            current = poses.bind_context(
                capped_peptide,
                component_library=library,
                candidate_cell_size_angstrom=poses.candidate_cell_size_angstrom,
            )
            assert current.detect_clashes() == fresh


def test_interaction_mode_rechecks_hydrogen_requirements_when_a_link_is_lost(
    capped_peptide: ProteinStructure,
) -> None:
    gly, ala = ResidueId("A", 2), ResidueId("A", 3)
    source = capped_peptide.without_atom_refs((AtomRef(ala, "H"),))
    observation = StructureChemistryObservation(source)
    original = observation.hydrogen_expectation_model
    _, outside = observation.whole_structure_facts()
    before = observation.interaction_facts
    assert (
        before.ligand_aware_clash_observation_mode
        is ClashObservationMode.HEAVY_ATOM_LOWER_BOUND
    )

    ca = AtomRef(gly, "CA")
    refusal = BackbonePlacement("GLY", frozenset({"CA"}), {}, "unresolved", ca)
    binding = BackboneAvailability(source, {gly: (refusal,)}, lambda _: {})
    with backbone_repair_run(binding):
        fresh = StructureInteractionFacts.from_structure(source)
        assert (
            fresh.ligand_aware_clash_observation_mode
            is not before.ligand_aware_clash_observation_mode
        )
        assert observation.interaction_facts == fresh
        assert (
            StructureInteractionFacts.from_structure(
                source, chemistry_readiness_facts=outside
            )
            == fresh
        )
        _, inside = observation.whole_structure_facts()
        seeded = StructureChemistryObservation(
            source, hydrogen_expectation_model=original
        )
        assert seeded.interaction_facts == fresh

    assert observation.interaction_facts == before
    assert (
        StructureInteractionFacts.from_structure(
            source, chemistry_readiness_facts=inside
        )
        == before
    )


def test_interaction_cache_tracks_pose_and_backbone_availability() -> None:
    source = _serine_contact(distant=True)
    original = StructureChemistryObservation(source)
    assert original.interaction_facts.ligand_aware_clash_count == 0

    ser, ligand = ResidueId("A", 17), ResidueId("L", 1)
    point = source.residue_geometry(source.constitution.residue_index(ser)).position(
        "CA"
    )
    geometry = source.residue_geometry(source.constitution.residue_index(ligand))
    moved = geometry.with_atom_geometry(
        "C1", geometry.atom_geometry("C1").with_position(point)
    )
    carrier = source.with_updated_residue_geometries(((ligand, moved),))
    observation = original.for_structure(carrier)
    positioned = observation.interaction_facts
    assert positioned.ligand_contacts is not None
    assert any(
        c.hit.left_atom_name == "CA"
        for c in positioned.ligand_contacts.selected_contacts
    )

    ca = AtomRef(ser, "CA")
    refusal = BackbonePlacement("SER", frozenset({"CA"}), {}, "unresolved", ca)
    binding = BackboneAvailability(carrier, {ser: (refusal,)}, lambda _: {})
    with backbone_repair_run(binding):
        partial = observation.interaction_facts.ligand_contacts
        assert partial is not None
        assert ca in partial.unavailable
        assert not any(c.hit.left_atom_name == "CA" for c in partial.selected_contacts)

    assert observation.interaction_facts.ligand_contacts == positioned.ligand_contacts
    assert original.interaction_facts.ligand_aware_clash_count == 0


def _focused_chain_structure(
    structure: ProteinStructure,
    *,
    chain_id: str,
    residue_ids: set[ResidueId],
    source_name: str,
) -> ProteinStructure:
    """Return one focused structure over selected residues in one chain."""

    residue_payloads: list[CanonicalResiduePayload] = []
    for residue_site in structure.constitution.chain(chain_id).residues:
        if residue_site.residue_id not in residue_ids:
            continue

        residue_index = structure.constitution.residue_index(residue_site.residue_id)
        residue_payloads.append(
            (
                residue_site,
                structure.geometry.residue_geometry(
                    constitution=structure.constitution,
                    residue_index=residue_index,
                ),
                structure.topology.residue_formal_charge_by_atom_name(
                    constitution=structure.constitution,
                    residue_index=residue_index,
                ),
            )
        )

    return build_structure(
        chains=(chain_payload(chain_id, tuple(residue_payloads)),),
        source_format=structure.provenance.ingress.source_format,
        source_name=source_name,
    )


def _build_serine_window_structure() -> ProteinStructure:
    """Return one real heavy-only chain window centered on Ser17."""

    structure = read_structure(
        Path("tests/fixtures/corpus/pdb1afc.ent"),
        policy=StructureIngressOptions().structure_normalization_policy(),
    )
    residue_id = ResidueId("A", 17)
    chain_site = structure.chain_site("A")
    center_index = next(
        index
        for index, residue_site in enumerate(chain_site.residues)
        if residue_site.residue_id == residue_id
    )
    window_residue_sites = chain_site.residues[
        max(0, center_index - 1) : center_index + 2
    ]
    window_payloads = tuple(
        _canonical_residue_payload_from_structure(
            structure,
            residue_site.residue_id,
        )
        for residue_site in window_residue_sites
    )
    return build_structure(
        chains=(chain_payload("A", window_payloads),),
        source_format=structure.provenance.ingress.source_format,
        source_name="pdb1afc-ser-window",
    )


def build_ligand_residue(
    chain_id: str,
    seq_num: int,
    atoms: tuple[CanonicalAtomPayload, ...],
) -> CanonicalResiduePayload:
    """Return one ligand residue from prebuilt atoms."""

    return residue_payload(
        component_id="LIG",
        residue_id=ResidueId(chain_id=chain_id, seq_num=seq_num),
        atoms=atoms,
        is_hetero=True,
    )


def _resolvable_ligand_atom(
    residue: CompletionResiduePayload,
    *,
    component_library: ComponentLibrary,
) -> CanonicalAtomPayload:
    """Return one ligand atom that clashes with the current HG only."""

    template = component_library.require(residue.component_id)
    spec = rotatable_hydrogen_placement_spec(template.hydrogen_semantics)
    assert spec is not None

    search = build_rotatable_hydrogen_search(residue, spec=spec)
    assert search is not None

    hydrogen = residue.atom_geometry(spec.hydrogen_atom_name).position
    unique_candidates: list[Vec3] = []
    for candidate in search.candidate_positions():
        candidate_position = Vec3.from_iterable(candidate)
        if all(
            candidate_position.distance_to(existing) > 1e-6
            for existing in unique_candidates
        ):
            unique_candidates.append(candidate_position)

    alternative = max(
        unique_candidates,
        key=lambda candidate_position: candidate_position.distance_to(hydrogen),
    )
    offset_x = hydrogen.x - alternative.x
    offset_y = hydrogen.y - alternative.y
    offset_z = hydrogen.z - alternative.z
    norm = sqrt((offset_x * offset_x) + (offset_y * offset_y) + (offset_z * offset_z))
    return atom_payload(
        "C1",
        "C",
        Vec3(
            hydrogen.x + (offset_x / norm * 0.2),
            hydrogen.y + (offset_y / norm * 0.2),
            hydrogen.z + (offset_z / norm * 0.2),
        ),
    )


def _residue_payload_from_structure(
    structure: ProteinStructure,
    residue_id: ResidueId,
) -> CompletionResiduePayload:
    """Return one completion payload projected from structure facets."""

    residue_index = structure.constitution.residue_index(residue_id)
    residue_site = structure.constitution.residue_or_ligand(residue_id)
    assert residue_site is not None
    return CompletionResiduePayload(
        residue_site=residue_site,
        residue_geometry=structure.geometry.residue_geometry(
            constitution=structure.constitution,
            residue_index=residue_index,
        ),
        formal_charge_by_atom_name=structure.topology.residue_formal_charge_by_atom_name(
            constitution=structure.constitution,
            residue_index=residue_index,
        ),
    )


def _canonical_residue_payload_from_structure(
    structure: ProteinStructure,
    residue_id: ResidueId,
) -> CanonicalResiduePayload:
    """Return one canonical residue payload projected from structure facets."""

    residue_index = structure.constitution.residue_index(residue_id)
    residue_site = structure.constitution.residue_or_ligand(residue_id)
    assert residue_site is not None
    return (
        residue_site,
        structure.geometry.residue_geometry(
            constitution=structure.constitution,
            residue_index=residue_index,
        ),
        structure.topology.residue_formal_charge_by_atom_name(
            constitution=structure.constitution,
            residue_index=residue_index,
        ),
    )
