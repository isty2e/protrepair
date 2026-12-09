"""Occurrence-specific H requirements and current workflow diagnostics."""

import pytest
from tests.support.canonical_builders import (
    atom_payload,
    build_bonded_structure,
    chain_payload,
    residue_payload,
)
from tests.support.request_builders import whole_structure_requested_goals

from protrepair.api import process_structure
from protrepair.chemistry import build_default_component_library
from protrepair.chemistry.inference.smiles_correspondence import bind_smiles_assignment
from protrepair.chemistry.retained_non_polymer.evidence import RefusedSmiles
from protrepair.diagnostics.kinds import ValidationIssueKind
from protrepair.geometry import Vec3
from protrepair.io import read_structure_string, write_structure_string
from protrepair.scope import AtomSetScope, ResidueSetScope
from protrepair.sources.chemistry import SmilesAssignment
from protrepair.state import HydrogenApplicabilityState, HydrogenCoverageState
from protrepair.state.chemistry_observation import StructureChemistryObservation
from protrepair.state.structure_projection import ProteinStructureObservation
from protrepair.structure import AtomRef, ResidueId
from protrepair.structure.provenance import FileFormat
from protrepair.structure.snapshot import ProteinStructureSnapshot
from protrepair.transformer.continuous.readiness import (
    derive_atom_scope_continuous_relaxation_observation,
)
from protrepair.transformer.result import TransformationResult
from protrepair.workflow.contracts import (
    LigandPolicy,
    StructureIngressOptions,
    WorkflowTransformRequests,
    requested_process_goal,
)
from protrepair.workflow.contracts.planning import WorkflowPlanningContext
from protrepair.workflow.contracts.result import RequestedGoalStatus
from protrepair.workflow.engine.hydrogen import project_hydrogen_issues
from protrepair.workflow.engine.reporting import (
    evaluate_requested_goal_report,
    evaluate_workflow_branch_quality_score,
)

pytestmark = pytest.mark.workflow

LIG = ResidueId("L", 1)
ION = ResidueId("L", 2)
ALA = ResidueId("A", 1)
KEEP = StructureIngressOptions(ligand_policy=LigandPolicy.KEEP)
H_GOAL = whole_structure_requested_goals(
    HydrogenCoverageState.COMPLETE, include_default_heavy_completion=False
)
STRICT = WorkflowTransformRequests(allow_retained_non_polymer_rdkit_fallback=False)
BLOCKED = ValidationIssueKind.RETAINED_NON_POLYMER_FALLBACK_BLOCKED
UNRESOLVED = ValidationIssueKind.UNRESOLVED_RETAINED_HYDROGEN


def _source(*, carbon=False, ion=False, peptide=False, ligand=True):
    residues = []
    if ligand:
        atoms = (
            (
                atom_payload("C1", "C", Vec3(30, 0, 0)),
                atom_payload("O1", "O", Vec3(31.43, 0, 0)),
            )
            if carbon
            else (
                atom_payload("F1", "F", Vec3(30, 0, 0)),
                atom_payload("H1", "H", Vec3(31, 0, 0)),
            )
        )
        residues.append(
            residue_payload(
                residue_id=LIG, component_id="ZZQ", atoms=atoms, is_hetero=True
            )
        )
    if ion:
        residues.append(
            residue_payload(
                residue_id=ION,
                component_id="NA",
                is_hetero=True,
                atoms=(atom_payload("NA", "Na", Vec3(50, 0, 0), formal_charge=1),),
            )
        )
    chains = ()
    if peptide:
        residue = residue_payload(
            residue_id=ALA,
            component_id="ALA",
            atoms=tuple(
                atom_payload(name, element, Vec3(*point))
                for name, element, point in (
                    ("N", "N", (0, 0, 0)),
                    ("CA", "C", (1.46, 0, 0)),
                    ("C", "C", (2.00, 1.42, 0)),
                    ("O", "O", (1.30, 2.43, 0)),
                    ("CB", "C", (1.46, -0.80, 1.25)),
                    ("OXT", "O", (3.23, 1.46, 0)),
                )
            ),
        )
        chains = (chain_payload("A", (residue,)),)
    return build_bonded_structure(
        chains=chains, ligands=tuple(residues), source_format=FileFormat.MMCIF
    )


def _blockers(result):
    return [
        i.kind
        for i in result.issues
        if i.residue_id == LIG and i.kind in (BLOCKED, UNRESOLVED)
    ]


def _h_outcome(result):
    assert result.requested_goal_report is not None
    return next(
        o
        for o in result.requested_goal_report.outcomes
        if o.requested_goal.value is HydrogenCoverageState.COMPLETE
    )


def test_unknown_h_requirement_is_not_an_empty_inventory():
    structure = _source(ion=True, peptide=True)
    observation = StructureChemistryObservation(structure)
    facts = {
        f.residue_id: f
        for f in observation.whole_structure_facts()[1].retained_non_polymer_facts
    }
    assert facts[ION].hydrogen_coverage_state is HydrogenCoverageState.COMPLETE
    ion_readiness = observation.residue_completion_facts(ION).chemistry_readiness_facts
    assert ion_readiness.component_support_state is facts[ION].component_support_state
    assert (
        ion_readiness.heavy_atom_topology_availability_state
        is facts[ION].heavy_atom_topology_availability_state
    )
    assert (
        facts[ION].hydrogen_applicability_state
        is HydrogenApplicabilityState.NOT_APPLICABLE
    )
    assert facts[LIG].chemistry_failure is not None
    assert facts[LIG].hydrogen_coverage_state is None
    unknown = HydrogenApplicabilityState.UNKNOWN
    assert not unknown.is_applicable()
    assert facts[LIG].hydrogen_applicability_state is unknown
    assert observation.residue_facts(LIG).hydrogen_applicability_fact.value is unknown
    assert observation.residue_facts(LIG).hydrogen_coverage_fact.value is None

    lig, ion = structure.constitution.ligands
    ala = next(structure.constitution.iter_residues())
    for residues, ligands, expected in (
        ((), (lig, ion), unknown),
        ((), (ion, lig), unknown),
        ((ala,), (lig,), HydrogenApplicabilityState.APPLICABLE),
    ):
        projected = ProteinStructureObservation.from_projection(
            context_structure=structure, residues=residues, ligands=ligands
        )
        assert projected.hydrogen_applicability_state is expected
        assert projected.hydrogen_coverage_state is None
    scoped = derive_atom_scope_continuous_relaxation_observation(
        ProteinStructureSnapshot.from_structure(structure),
        AtomSetScope((AtomRef(LIG, "F1"),)),
    )
    assert scoped.hydrogen_applicability_state is unknown
    assert scoped.hydrogen_coverage_state is None
    # The whole readiness fact keeps polymer coverage and retained inventories separate.
    assert (
        observation.whole_structure_facts()[1].hydrogen_coverage_state
        is HydrogenCoverageState.NONE
    )
    assert (
        ProteinStructureObservation.from_structure(structure).hydrogen_coverage_state
        is HydrogenCoverageState.NONE
    )


@pytest.mark.parametrize(
    ("query", "declared"), [("[O-]S(=O)(=O)[O-]", False), ("CCO", True)]
)
def test_rejected_query_keeps_its_own_requirement_only(query, declared):
    source = _source(carbon=True)
    evidence = bind_smiles_assignment(source, LIG, query)
    assert (
        isinstance(evidence, RefusedSmiles) and evidence.requires_hydrogens is declared
    )
    obs = StructureChemistryObservation(
        source, retained_non_polymer_chemistry_evidence=(evidence,)
    )
    resolution = obs.hydrogen_expectation_model.resolution_for_retained_non_polymer(LIG)
    assert resolution.unresolved_hydrogen_requirement is declared
    fact = obs.whole_structure_facts()[1].retained_non_polymer_facts[0]
    assert fact.hydrogen_coverage_state is None
    assert fact.hydrogen_applicability_state is HydrogenApplicabilityState.UNKNOWN

    result = process_structure(
        source,
        ingress=StructureIngressOptions(
            ligand_policy=LigandPolicy.KEEP,
            retained_non_polymer_chemistry_overrides=(SmilesAssignment(LIG, query),),
        ),
        requested_goals=H_GOAL,
    )
    assert _blockers(result) == [UNRESOLVED]
    assert _h_outcome(result).observed_state is None
    assert not _h_outcome(result).is_satisfied()


def test_unverified_ligand_does_not_block_or_change_independent_peptide_hydrogens():
    source = _source(peptide=True)
    control = process_structure(
        _source(peptide=True, ligand=False), ingress=KEEP, requested_goals=H_GOAL
    )
    assert _h_outcome(control).is_satisfied()
    current = source
    for _ in range(2):
        result = process_structure(current, ingress=KEEP, requested_goals=H_GOAL)
        assert _blockers(result) == [UNRESOLVED]
        assert _h_outcome(result).observed_state is None
        assert not _h_outcome(result).is_satisfied()
        assert result.structure.residue_geometry(
            result.structure.constitution.residue_index(ALA)
        ) == control.structure.residue_geometry(
            control.structure.constitution.residue_index(ALA)
        )
        assert result.structure.residue_geometry(
            result.structure.constitution.residue_index(LIG)
        ) == source.residue_geometry(source.constitution.residue_index(LIG))
        if current is not source:
            assert result.structure == current and not result.repairs
        current = result.structure


def test_scoped_h_coverage_counts_a_ligand_beside_a_complete_peptide() -> None:
    prepared = process_structure(
        _source(carbon=True, peptide=True), ingress=KEEP, requested_goals=H_GOAL
    )
    assert _h_outcome(prepared).is_satisfied()
    (ligand,) = prepared.structure.constitution.ligands
    structure = prepared.structure.without_atom_refs(
        tuple(
            AtomRef(LIG, atom.name) for atom in ligand.atom_sites if atom.is_hydrogen()
        )
    )

    scopes = (
        ResidueSetScope((ALA, LIG)),
        AtomSetScope((AtomRef(ALA, "CA"), AtomRef(LIG, "C1"))),
        ResidueSetScope((ALA,)),
        ResidueSetScope((LIG,)),
    )
    goals = tuple(
        requested_process_goal(scope=scope, value=HydrogenCoverageState.COMPLETE)
        for scope in scopes
    )
    report = evaluate_requested_goal_report(
        structure,
        requested_goals=goals,
        component_library=build_default_component_library(),
    )
    assert tuple(outcome.observed_state for outcome in report.outcomes) == (
        HydrogenCoverageState.PARTIAL,
        HydrogenCoverageState.PARTIAL,
        HydrogenCoverageState.COMPLETE,
        HydrogenCoverageState.NONE,
    )


@pytest.mark.parametrize(
    ("scope", "expected"),
    (
        (ResidueSetScope((LIG, ION)), None),
        (ResidueSetScope((ION,)), HydrogenCoverageState.COMPLETE),
    ),
)
def test_scoped_h_coverage_distinguishes_unknown_from_zero_requirement(
    scope: ResidueSetScope, expected: HydrogenCoverageState | None
) -> None:
    goal = requested_process_goal(scope=scope, value=HydrogenCoverageState.COMPLETE)
    report = evaluate_requested_goal_report(
        _source(ion=True),
        requested_goals=(goal,),
        component_library=build_default_component_library(),
    )
    (outcome,) = report.outcomes
    assert outcome.observed_state is expected
    assert outcome.is_satisfied() is (expected is HydrogenCoverageState.COMPLETE)


@pytest.mark.parametrize(
    "scope", [None, ResidueSetScope((LIG,)), AtomSetScope((AtomRef(LIG, "F1"),))]
)
def test_no_new_h_warning_for_unrequested_or_unsupported_scope(scope):
    goals = (
        ()
        if scope is None
        else (
            requested_process_goal(scope=scope, value=HydrogenCoverageState.COMPLETE),
        )
    )
    result = process_structure(_source(), ingress=KEEP, requested_goals=goals)
    assert not _blockers(result)
    if scope is not None:
        assert _h_outcome(result).status is RequestedGoalStatus.UNSUPPORTED


def test_strict_fallback_warning_tracks_work_not_verification():
    source = _source(carbon=True, peptide=True)
    raw = StructureChemistryObservation(
        source, allow_retained_non_polymer_rdkit_fallback=False
    )
    fact = raw.whole_structure_facts()[1].retained_non_polymer_facts[0]
    assert fact.hydrogen_coverage_state is None
    assert fact.hydrogen_applicability_state is HydrogenApplicabilityState.UNKNOWN
    current = source
    for _ in range(2):
        strict = process_structure(
            current, ingress=KEEP, transform_requests=STRICT, requested_goals=H_GOAL
        )
        assert _blockers(strict) == [BLOCKED]
        assert _h_outcome(strict).observed_state is HydrogenCoverageState.PARTIAL
        current = strict.structure

    complete = process_structure(current, ingress=KEEP, requested_goals=H_GOAL)
    assert _h_outcome(complete).is_satisfied()
    assert (
        sum(
            a.is_hydrogen()
            for a in complete.structure.constitution.ligands[0].atom_sites
        )
        == 4
    )
    checked = process_structure(
        complete.structure,
        ingress=KEEP,
        transform_requests=STRICT,
        requested_goals=H_GOAL,
    )
    assert _h_outcome(checked).is_satisfied()
    assert not _blockers(checked)
    assert checked.structure == complete.structure


def test_strict_blocker_needs_no_executor_and_expires_on_verification():
    source = _source(carbon=True)
    library = build_default_component_library()
    report = evaluate_requested_goal_report(
        source, requested_goals=H_GOAL, component_library=library
    )
    (outcome,) = report.outcomes
    assert outcome.observed_state is HydrogenCoverageState.NONE
    raw = TransformationResult(source, repairs=(), issues=())
    issues = project_hydrogen_issues(
        raw,
        requested_goal_report=report,
        component_library=library,
        allow_retained_non_polymer_rdkit_fallback=False,
    )
    assert [(i.kind, i.residue_id) for i in issues] == [(BLOCKED, LIG)]
    score = evaluate_workflow_branch_quality_score(
        raw.with_appended_issues(issues * 2),
        requested_goal_report=report,
        planning_context=WorkflowPlanningContext(),
        component_library=library,
        allow_retained_non_polymer_rdkit_fallback=False,
    )
    assert score.warning_count == 1

    complete = process_structure(source, ingress=KEEP, requested_goals=H_GOAL)
    assert complete.requested_goal_report is not None
    assert _h_outcome(complete).is_satisfied()
    history = complete.with_appended_issues(issues * 2)
    assert (
        project_hydrogen_issues(
            history,
            requested_goal_report=complete.requested_goal_report,
            component_library=library,
            allow_retained_non_polymer_rdkit_fallback=False,
        )
        == complete.issues
    )


def test_complete_h_inventory_keeps_the_blocker_for_separately_required_topology():
    complete = process_structure(
        _source(carbon=True), ingress=KEEP, requested_goals=H_GOAL
    )
    pdb = write_structure_string(complete.structure, FileFormat.PDB)
    bondless = read_structure_string(
        "\n".join(line for line in pdb.splitlines() if not line.startswith("CONECT"))
        + "\n",
        FileFormat.PDB,
        policy=KEEP.structure_normalization_policy(),
    )
    fact = (
        StructureChemistryObservation(bondless)
        .whole_structure_facts()[1]
        .retained_non_polymer_facts[0]
    )
    assert fact.hydrogen_coverage_state is HydrogenCoverageState.COMPLETE
    assert fact.requires_topology_resolution(for_hydrogen_goal=True)
    checked = process_structure(
        bondless, ingress=KEEP, transform_requests=STRICT, requested_goals=H_GOAL
    )
    assert _h_outcome(checked).is_satisfied()
    assert _blockers(checked) == [BLOCKED]
    assert checked.structure.topology == bondless.topology
