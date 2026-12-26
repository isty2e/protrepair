"""Public workflow contracts for residual bonded geometry."""

from dataclasses import replace
from pathlib import Path

import pytest

from protrepair import RepairRefinementSpec, StructureIngressOptions, process_structure
from protrepair.chemistry import (
    ComponentLibrary,
    RestraintLibrary,
    build_default_component_library,
    build_default_restraint_library,
)
from protrepair.diagnostics import geometry as geometry_diagnostics
from protrepair.diagnostics.clash_pair_generation import ContactDomain
from protrepair.diagnostics.clashes import (
    ClashDetectionContext,
    ClashReport,
    StericClash,
)
from protrepair.diagnostics.geometry import detect_heavy_geometry
from protrepair.diagnostics.kinds import ValidationIssueKind
from protrepair.geometry import Vec3
from protrepair.io import FileFormat, read_structure, read_structure_string
from protrepair.scope import (
    AtomSetScope,
    ChainSetScope,
    ResidueSetScope,
    Scope,
    WholeStructureScope,
)
from protrepair.state import BondedGeometryState, HydrogenCoverageState
from protrepair.state.bonded_geometry import FocusedBondedGeometry
from protrepair.structure import ProteinStructure
from protrepair.structure.backbone_availability import (
    BackboneAvailability,
    BackbonePlacement,
    backbone_repair_run,
)
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.transformer.completion.policies import OrphanFragmentPolicy
from protrepair.transformer.continuous.binding import (
    RecommendedContinuousRelaxationBinding,
)
from protrepair.transformer.continuous.shared import apply_position_updates
from protrepair.transformer.local.models import LocalScopeSpec
from protrepair.transformer.refinement.acceptance import (
    FocusRefinementQualityMetrics,
    refinement_acceptance_metrics,
)
from protrepair.transformer.refinement.observations import RefinementObservationQuery
from protrepair.transformer.result import TransformationResult
from protrepair.workflow.actions.bonded_geometry import (
    BondedGeometryAttemptResult,
    BondedGeometryRepairTransformer,
)
from protrepair.workflow.actions.context import TransformerExecutionContext
from protrepair.workflow.contracts import (
    LigandPolicy,
    RequestedGoalStatus,
    ResidueReferenceCoverage,
    TetrahedralCenterReport,
    WorkflowPlanningContext,
    WorkflowTransformRequests,
    requested_process_goal,
)

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "pdb"
_LEU = ResidueId("A", 8)
_KEEP_LIGANDS = StructureIngressOptions(ligand_policy=LigandPolicy.KEEP)


def _short_carbonyl(structure: ProteinStructure | None = None) -> ProteinStructure:
    if structure is None:
        structure = read_structure(_FIXTURES / "span-reconstruction" / "1ubq.pdb")
    carbon = structure.constitution.atom_index(AtomRef(_LEU, "C"))
    oxygen = structure.constitution.atom_index(AtomRef(_LEU, "O"))
    c = structure.geometry.atom_geometry(carbon).position
    o = structure.geometry.atom_geometry(oxygen).position
    compressed = Vec3.from_iterable(
        left + (right - left) * 0.8 for left, right in zip(c, o, strict=True)
    )
    return apply_position_updates(structure, moved_positions={oxygen: compressed})


def _two_chain_carbonyl() -> ProteinStructure:
    source = (_FIXTURES / "span-reconstruction" / "1ubq.pdb").read_text()
    lines = [
        line[:21] + "B" + line[22:]
        if line.startswith("ATOM") and int(line[22:26]) >= 34
        else line
        for line in source.splitlines()
        if not line.startswith("END")
    ]
    lines.extend(
        (
            "HETATM 9999 ZN    ZN W   1     100.000 100.000 100.000  1.00 20.00          ZN2+",
            "END",
        )
    )
    structure = read_structure_string("\n".join(lines) + "\n", FileFormat.PDB)
    assert any(
        ligand.residue_id == ResidueId("W", 1)
        for ligand in structure.constitution.ligands
    )
    return _short_carbonyl(structure)


@pytest.mark.parametrize("request_hydrogens", [False, True])
def test_carbonyl_report_does_not_authorize_motion(request_hydrogens: bool) -> None:
    """A report-only or H-completion run keeps the input carbonyl coordinates."""

    source = _short_carbonyl()
    h_goal = requested_process_goal(
        scope=WholeStructureScope(),
        value=HydrogenCoverageState.COMPLETE,
    )
    result = process_structure(
        source, requested_goals=(h_goal,) if request_hydrogens else ()
    )
    for name in ("C", "O"):
        ref = AtomRef(_LEU, name)
        before = source.geometry.atom_geometry(source.constitution.atom_index(ref))
        after = result.structure.geometry.atom_geometry(
            result.structure.constitution.atom_index(ref)
        )
        assert before.position == after.position

    geometry = detect_heavy_geometry(
        result.structure, component_library=build_default_component_library()
    )
    assert result.validation_report is not None
    assert result.validation_report.heavy_geometry == geometry
    expected = geometry.to_issues()
    assert any(issue.scope.residue_ids == (_LEU,) for issue in expected)
    actual = tuple(
        issue
        for issue in result.issues
        if issue.kind is ValidationIssueKind.INVALID_GEOMETRY
    )
    assert actual == expected


def test_validation_follows_the_returned_structure_only() -> None:
    result = process_structure(_short_carbonyl())
    report = result.validation_report
    assert report is not None
    assert report.structure is result.structure
    assert result.with_appended_issues(result.issues).validation_report is report
    assert "validation_report=" not in repr(result)

    other = read_structure(_FIXTURES / "span-reconstruction" / "1ubq.pdb")
    assert replace(result, structure=other).validation_report is None


@pytest.mark.parametrize("reflect", [False, True])
def test_alpha_chirality_can_change_without_a_geometry_warning(reflect: bool) -> None:
    path = _FIXTURES / "span-reconstruction" / "1ubq.pdb"
    rows = []
    for row in path.read_text().splitlines():
        if row.startswith("ATOM") and int(row[22:26]) == 8:
            if reflect:
                row = f"{row[:30]}{-float(row[30:38]):8.3f}{row[38:]}"
            rows.append(row)
    source = read_structure_string("\n".join([*rows, "END", ""]), FileFormat.PDB)
    result = process_structure(source)
    assert not result.issues and not result.repairs
    report = result.validation_report
    assert report is not None
    assert not report.heavy_geometry.bond_length_outliers
    assert not report.heavy_geometry.bond_angle_outliers
    alpha = report.alpha_carbon_chirality
    assert not alpha.unassessed_centers
    assert [v.residue_id for v in alpha.violations] == ([_LEU] if reflect else [])
    assert alpha.consistent_centers == (() if reflect else (AtomRef(_LEU, "CA"),))


def test_unscaled_dictionary_is_neither_a_warning_nor_a_satisfied_goal() -> None:
    residue = ResidueId("A", 68)
    goal = requested_process_goal(
        scope=ResidueSetScope((residue,)), value=BondedGeometryState.WITHIN_TOLERANCE
    )
    source = read_structure(_FIXTURES / "refinement" / "4pep_sep68_local.pdb")
    result = process_structure(source, requested_goals=(goal,))
    assert not any(
        issue.kind is ValidationIssueKind.INVALID_GEOMETRY
        and residue in issue.scope.residue_ids
        for issue in result.issues
    )

    report = result.validation_report
    assert report is not None
    row = next(r for r in report.reference_coverage if r.residue_id == residue)
    assert row.unmeasured_terms and row.measured_targets
    assert len(row.ungraded_measurements) == len(row.measured_targets)
    (angle,) = row.reference.angle_targets_for_center("OG")
    assert dict(row.ungraded_measurements)[angle] == pytest.approx(141.863, abs=0.001)

    assert result.requested_goal_report is not None
    outcome = result.requested_goal_report.outcome_for(goal)
    assert outcome is not None and outcome.status is RequestedGoalStatus.UNMET
    assert outcome.observed_state is None
    assert not result.relaxation_executions


def test_final_validation_keeps_findings_and_measurement_gaps_together() -> None:
    path = _FIXTURES / "span-reconstruction" / "1ubq.pdb"
    rows = []
    for row in path.read_text().splitlines():
        if not row.startswith("ATOM"):
            continue
        number = int(row[22:26])
        if number not in {3, 7, 8, 9, 10}:
            continue
        if number == 3 and row[12:16].strip() == "CG2":
            continue
        if number == 9:
            row = row[:17] + "DTH" + row[20:]
        rows.append(row)
    source = read_structure_string("\n".join([*rows, "END", ""]), FileFormat.PDB)

    # Invert the Leu alpha center and collapse C-O, leaving CA-C-O undefined.
    leu = source.residue_geometry(source.constitution.residue_index(_LEU))
    mirrored = Vec3.from_iterable(
        2 * ca - cb
        for ca, cb in zip(leu.position("CA"), leu.position("CB"), strict=True)
    )
    damaged = apply_position_updates(
        source,
        moved_positions={
            source.constitution.atom_index(AtomRef(_LEU, "CB")): mirrored,
            source.constitution.atom_index(AtomRef(_LEU, "O")): leu.position("C"),
        },
    )
    result = process_structure(damaged)
    report = result.validation_report
    assert report is not None
    assert not report.unavailable_atoms
    assert report.residues_without_references == (ResidueId("A", 9),)
    assert report.heavy_geometry.residues_without_templates == (ResidueId("A", 9),)

    ile, thr = ResidueId("A", 3), ResidueId("A", 7)
    assert report.sidechain_stereochemistry.unassessed_centers == (AtomRef(ile, "CB"),)
    assert report.sidechain_stereochemistry.consistent_centers == (AtomRef(thr, "CB"),)
    alpha: TetrahedralCenterReport = report.alpha_carbon_chirality
    assert not alpha.unassessed_centers
    assert alpha.consistent_centers == (AtomRef(ile, "CA"), AtomRef(thr, "CA"))
    (inversion,) = alpha.violations
    assert inversion.residue_id == _LEU
    assert inversion.observed_signed_volume < 0

    coverage: dict[ResidueId, ResidueReferenceCoverage] = {
        row.residue_id: row for row in report.reference_coverage
    }
    assert coverage[_LEU].unmeasured_terms == (("CA", "C", "O"),)
    assert ("CB", "CG2") in coverage[ile].unmeasured_terms
    assert not coverage[thr].unmeasured_terms
    geometry = report.heavy_geometry
    assert any(
        bond.residue_id == _LEU and bond.observed_distance_angstrom == 0
        for bond in geometry.bond_length_outliers
    )
    assert sum(angle.residue_id == _LEU for angle in geometry.bond_angle_outliers) > 1
    assert result.issues == geometry.to_issues()


def test_geometry_goal_does_not_stage_missing_hydrogens() -> None:
    """A geometry goal observes an unready site but does not prepare it."""

    source = _short_carbonyl()
    goal = requested_process_goal(
        scope=WholeStructureScope(), value=BondedGeometryState.WITHIN_TOLERANCE
    )
    result = process_structure(source, requested_goals=(goal,))

    assert result.structure == source
    report = result.requested_goal_report
    assert report is not None
    outcome = report.outcome_for(goal)
    assert outcome is not None
    assert outcome.status is RequestedGoalStatus.UNMET
    assert outcome.observed_state is BondedGeometryState.OUTLIERS
    assert outcome.details and "hydrogens" in outcome.details
    assert not result.relaxation_executions


@pytest.mark.parametrize(
    "scope",
    [WholeStructureScope(), ChainSetScope(("A",)), ResidueSetScope((_LEU,))],
    ids=["whole", "chain", "residue"],
)
def test_geometry_goal_repairs_a_readable_carbonyl_after_requested_hydrogenation(
    scope: Scope,
) -> None:
    """Independent goals can prepare H and repair bonded geometry in one run."""

    source = _short_carbonyl()
    h_goal = requested_process_goal(
        scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
    )
    bonded_goal = requested_process_goal(
        scope=scope, value=BondedGeometryState.WITHIN_TOLERANCE
    )
    h_only = process_structure(source, requested_goals=(h_goal,))
    result = process_structure(
        source,
        requested_goals=(bonded_goal, h_goal),
        planning_context=WorkflowPlanningContext(max_speculative_nodes=12),
    )

    assert not h_only.has_errors()
    assert result.structure.constitution == h_only.structure.constitution
    assert result.structure.topology == h_only.structure.topology
    report = result.requested_goal_report
    assert report is not None
    repaired = report.outcome_for(bonded_goal)
    hydrogenated = report.outcome_for(h_goal)
    assert repaired is not None and repaired.is_satisfied()
    assert hydrogenated is not None and hydrogenated.is_satisfied()
    assert result.validation_report is not None
    assert not any(
        bond.residue_id == _LEU
        for bond in result.validation_report.heavy_geometry.bond_length_outliers
    )
    assert not any(
        issue.kind is ValidationIssueKind.INVALID_GEOMETRY
        and issue.scope.residue_ids == (_LEU,)
        for issue in result.issues
    )
    assert any(
        AtomRef(_LEU, "O") in record.movable_scope.atom_refs
        for record in result.relaxation_executions
    )
    repeated = process_structure(result.structure, requested_goals=(bonded_goal,))
    repeated_report = repeated.requested_goal_report
    assert repeated_report is not None
    repeated_outcome = repeated_report.outcome_for(bonded_goal)
    assert repeated_outcome is not None
    assert repeated_outcome.status is RequestedGoalStatus.ALREADY_SATISFIED
    assert not repeated.relaxation_executions
    assert repeated.structure == result.structure


def test_scoped_geometry_can_be_satisfied_with_outliers_elsewhere() -> None:
    source = _two_chain_carbonyl()
    goals = tuple(
        requested_process_goal(
            scope=scope, value=BondedGeometryState("within_tolerance")
        )
        for scope in (ResidueSetScope((ResidueId("A", 12),)), ChainSetScope(("B",)))
    )
    result = process_structure(source, requested_goals=goals, ingress=_KEEP_LIGANDS)

    assert result.structure == source
    assert not result.relaxation_executions
    assert result.requested_goal_report is not None
    for goal in goals:
        outcome = result.requested_goal_report.outcome_for(goal)
        assert outcome is not None
        assert outcome.status is RequestedGoalStatus.ALREADY_SATISFIED
        assert outcome.observed_state is BondedGeometryState.WITHIN_TOLERANCE
    assert any(
        issue.kind is ValidationIssueKind.INVALID_GEOMETRY
        and issue.scope.residue_ids == (_LEU,)
        for issue in result.issues
    )


@pytest.mark.parametrize(
    ("scope", "unassessed"),
    [
        (
            ResidueSetScope((ResidueId("A", 999),)),
            ResidueSetScope((ResidueId("A", 999),)),
        ),
        (
            ResidueSetScope((ResidueId("A", 12), ResidueId("A", 999))),
            ResidueSetScope((ResidueId("A", 999),)),
        ),
        (ChainSetScope(("B", "Z")), ChainSetScope(("Z",))),
        (ChainSetScope(("Z",)), ChainSetScope(("Z",))),
        (ResidueSetScope((ResidueId("W", 1),)), ResidueSetScope((ResidueId("W", 1),))),
        (ChainSetScope(("W",)), ChainSetScope(("W",))),
    ],
    ids=[
        "absent-residue",
        "mixed-residues",
        "mixed-chains",
        "absent-chain",
        "ligand-residue",
        "ligand-only-chain",
    ],
)
def test_missing_geometry_scope_is_unmet_not_empty_success(
    scope: Scope, unassessed: Scope
) -> None:
    goal = requested_process_goal(
        scope=scope, value=BondedGeometryState.WITHIN_TOLERANCE
    )
    source = _two_chain_carbonyl()
    result = process_structure(source, requested_goals=(goal,), ingress=_KEEP_LIGANDS)

    assert result.structure == source
    assert not result.relaxation_executions
    assert result.requested_goal_report is not None
    outcome = result.requested_goal_report.outcome_for(goal)
    assert outcome is not None
    assert outcome.status is RequestedGoalStatus.UNMET
    assert outcome.observed_state is None
    assert outcome.blocking_scopes == (unassessed,)


def test_atom_scope_does_not_select_geometry_goal_terms() -> None:
    with pytest.raises(ValueError, match="BondedGeometryState goals"):
        requested_process_goal(
            scope=AtomSetScope((AtomRef(_LEU, "O"),)),
            value=BondedGeometryState.WITHIN_TOLERANCE,
        )


def test_observed_outliers_are_not_a_supported_repair_target() -> None:
    goal = requested_process_goal(
        scope=ResidueSetScope((_LEU,)), value=BondedGeometryState.OUTLIERS
    )
    source = _short_carbonyl()
    result = process_structure(source, requested_goals=(goal,))

    assert result.structure == source
    assert not result.relaxation_executions
    assert result.requested_goal_report is not None
    outcome = result.requested_goal_report.outcome_for(goal)
    assert outcome is not None and outcome.status is RequestedGoalStatus.UNSUPPORTED


def test_overlapping_geometry_goals_share_attempts_and_excess() -> None:
    source = _short_carbonyl()
    absent = ResidueId("A", 999)
    absent_scope = ResidueSetScope((absent,))
    goals = tuple(
        requested_process_goal(
            scope=ResidueSetScope(residue_ids),
            value=BondedGeometryState.WITHIN_TOLERANCE,
        )
        for residue_ids in ((_LEU,), (ResidueId("A", 9),), (_LEU, absent))
    )
    disjoint_goal = requested_process_goal(
        scope=absent_scope, value=BondedGeometryState.WITHIN_TOLERANCE
    )
    context = WorkflowPlanningContext(max_speculative_nodes=2)
    result = process_structure(source, requested_goals=goals, planning_context=context)
    disjoint = process_structure(
        source, requested_goals=(*goals[:2], disjoint_goal), planning_context=context
    )

    assert result.structure == disjoint.structure == source
    assert result.branch_report is not None and disjoint.branch_report is not None
    (overlapping_branch,) = result.branch_report.outcomes
    (disjoint_branch,) = disjoint.branch_report.outcomes
    preference = overlapping_branch.branch_quality_score.bonded_geometry_preference
    assert preference is not None and preference[0] == 1 and preference[1] > 0
    assert preference == disjoint_branch.branch_quality_score.bonded_geometry_preference

    assert result.requested_goal_report is not None
    for index, (count, goal) in enumerate(zip((1, 0, 1), goals, strict=True)):
        outcome = result.requested_goal_report.outcome_for(goal)
        assert outcome is not None and outcome.status is RequestedGoalStatus.UNMET
        assert outcome.observed_state is BondedGeometryState.OUTLIERS
        assert outcome.blocking_scopes == ((absent_scope,) if index == 2 else ())
        assert (
            outcome.details and f"{count} bonded-geometry attempt(s)" in outcome.details
        )


def _prepared_carbonyl_trial() -> tuple[
    BondedGeometryRepairTransformer, TransformationResult, TransformerExecutionContext
]:
    goal = requested_process_goal(
        scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
    )
    parent = process_structure(_short_carbonyl(), requested_goals=(goal,)).structure
    focus = (AtomRef(_LEU, "C"), AtomRef(_LEU, "O"))
    trial = BondedGeometryRepairTransformer(focus, AtomSetScope(focus))
    carrier = TransformationResult(parent, (), ())
    context = TransformerExecutionContext(
        component_library=build_default_component_library(),
        original_structure=parent,
        orphan_fragment_policy=OrphanFragmentPolicy.REBUILD,
    )
    return trial, carrier, context


def test_trial_measures_each_carbonyl_once(monkeypatch) -> None:
    trial, carrier, context = _prepared_carbonyl_trial()
    measure = geometry_diagnostics.bond_angle_degrees
    readings = []

    def observe(residue, *, atom_name_1, center_atom_name, atom_name_2):
        value = measure(
            residue,
            atom_name_1=atom_name_1,
            center_atom_name=center_atom_name,
            atom_name_2=atom_name_2,
        )
        if center_atom_name == "C" and {atom_name_1, atom_name_2} == {"CA", "O"}:
            readings.append(value)
        return value

    monkeypatch.setattr(geometry_diagnostics, "bond_angle_degrees", observe)
    outcome = trial.execute(carrier, context=context)
    assert isinstance(outcome, BondedGeometryAttemptResult)
    assert outcome.feedback.failure is None
    assert outcome.structure != carrier.structure
    assert readings == [
        measure(
            pose.residue_geometry(pose.constitution.residue_index(_LEU)),
            atom_name_1="CA",
            center_atom_name="C",
            atom_name_2="O",
        )
        for pose in (carrier.structure, outcome.structure)
    ]


def test_trial_geometry_reuse_requires_the_same_measurement() -> None:
    original = read_structure(_FIXTURES / "span-reconstruction" / "1ubq.pdb")
    parent = _short_carbonyl(original)
    components = build_default_component_library()
    restraints = build_default_restraint_library()
    focus = frozenset({_LEU})
    observed = FocusedBondedGeometry(
        parent, component_library=components, residue_ids=focus
    )

    def compare(
        pose: ProteinStructure = parent,
        *,
        scope: frozenset[ResidueId] = focus,
        library: ComponentLibrary = components,
        references: RestraintLibrary = restraints,
    ) -> FocusRefinementQualityMetrics:
        query = RefinementObservationQuery(
            focus_residue_ids=scope,
            component_library=library,
            restraint_library=references,
        )
        fresh = query.observe(pose)
        offered = query.observe(pose, bonded_geometry=observed)
        assert fresh == offered
        return refinement_acceptance_metrics(fresh).focus_quality

    assert compare().severe_restraint_backed_bond_length_outlier_count == 1
    assert compare(original).geometry_outlier_count == 0
    neighbor = compare(scope=frozenset({ResidueId("A", 9)}))
    assert not neighbor.severe_bond_length_outliers
    assert compare(library=ComponentLibrary()).geometry_outlier_count == 0
    assert compare(references=RestraintLibrary()).fallback_geometry_outlier_count == 1

    oxygen = AtomRef(_LEU, "O")
    placement = BackbonePlacement("LEU", frozenset({"O"}), {}, "refused", oxygen)
    binding = BackboneAvailability(parent, {_LEU: (placement,)}, lambda _: {})
    with backbone_repair_run(binding):
        assert compare().geometry_outlier_count == 0


def test_rejected_trial_reports_only_new_and_deeper_crossing_pairs(monkeypatch) -> None:
    trial, carrier, context = _prepared_carbonyl_trial()
    initial = carrier.structure
    detect = ClashDetectionContext.detect_clashes

    def hit(number: int, overlap: float) -> StericClash:
        rid = ResidueId("A", number)
        return StericClash(
            _LEU,
            "LEU",
            "O",
            ContactDomain.POLYMER,
            rid,
            initial.chain_site("A").residue(rid).component_id,
            "CA",
            ContactDomain.POLYMER,
            distance_angstrom=3.22 - overlap,
            allowed_distance_angstrom=2.62,
            overlap_angstrom=overlap,
        )

    # The count stays at three. One partner stays, one gets closer, one changes.
    before = ClashReport((hit(34, 0.8), hit(35, 0.8), hit(36, 0.9)))
    after = ClashReport((hit(34, 0.8), hit(35, 1.2), hit(37, 0.9)))

    def contacts(self, *, focus_residue_ids=None, prepared_pair_index=None):
        if focus_residue_ids == frozenset({_LEU}):
            return before if self.geometry == initial.geometry else after
        return detect(
            self,
            focus_residue_ids=focus_residue_ids,
            prepared_pair_index=prepared_pair_index,
        )

    monkeypatch.setattr(ClashDetectionContext, "detect_clashes", contacts)
    outcome = trial.execute(carrier, context=context)
    assert isinstance(outcome, BondedGeometryAttemptResult)
    assert outcome.structure == initial
    assert outcome.feedback.coupled_atoms == (
        AtomRef(ResidueId("A", 35), "CA"),
        AtomRef(ResidueId("A", 37), "CA"),
    )


def test_bonded_trial_losing_pocket_evidence_cannot_expand_or_commit() -> None:
    trial, carrier, context = _prepared_carbonyl_trial()
    parent = carrier.structure
    assert trial.execute(carrier, context=context).structure != parent

    # Simulate a lost placement outside the residues with assessed bonded terms.
    ref = AtomRef(ResidueId("A", 39), "C")
    placement = BackbonePlacement("ASP", frozenset({"C"}), {}, None, ref)
    binding = BackboneAvailability(
        parent,
        {ref.residue_id: (placement,)},
        lambda pose: (
            {ref: "lost placement"} if pose.geometry != parent.geometry else {}
        ),
    )
    with backbone_repair_run(binding):
        outcome = trial.execute(carrier, context=context)
    assert isinstance(outcome, BondedGeometryAttemptResult)
    assert outcome.relaxation_executions
    assert outcome.structure == parent
    assert outcome.feedback.failure and ref.display_token() in outcome.feedback.failure
    assert not outcome.feedback.coupled_atoms
    assert not outcome.feedback.residual_focus


def test_rejected_geometry_attempt_uses_a_single_workflow_node() -> None:
    """An unavailable solve retains one parent path and exposes budget exhaustion."""

    source = _short_carbonyl()
    goal = requested_process_goal(
        scope=WholeStructureScope(), value=BondedGeometryState.WITHIN_TOLERANCE
    )
    result = process_structure(
        source,
        requested_goals=(goal,),
        planning_context=WorkflowPlanningContext(max_speculative_nodes=2),
    )
    assert result.structure == source
    assert not result.repairs
    assert result.branch_report is not None
    assert result.branch_report.search_exhausted()
    assert len(result.branch_report.outcomes) == 1
    report = result.requested_goal_report
    assert report is not None
    outcome = report.outcome_for(goal)
    assert outcome is not None and outcome.status is RequestedGoalStatus.UNMET
    assert (
        outcome.details
        and "1 bonded-geometry attempt(s), 1 not retained" in outcome.details
    )


def test_budget_can_retain_partial_progress_without_satisfying_goal() -> None:
    """Adopt safe progress before issue burden or shallow depth can hide it."""

    h_goal = requested_process_goal(
        scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
    )
    source = process_structure(_short_carbonyl(), requested_goals=(h_goal,)).structure
    goal = requested_process_goal(
        scope=WholeStructureScope(), value=BondedGeometryState.WITHIN_TOLERANCE
    )
    result = process_structure(
        source,
        requested_goals=(goal,),
        planning_context=WorkflowPlanningContext(max_speculative_nodes=2),
    )

    assert result.branch_report is not None and result.branch_report.search_exhausted()
    assert len(result.relaxation_executions) == 1
    assert result.structure.constitution == source.constitution
    assert result.structure.topology == source.topology
    assert not any(
        issue.kind is ValidationIssueKind.INVALID_GEOMETRY
        and issue.scope.residue_ids == (_LEU,)
        for issue in result.issues
    )
    report = result.requested_goal_report
    assert report is not None
    outcome = report.outcome_for(goal)
    assert outcome is not None and outcome.status is RequestedGoalStatus.UNMET


def test_explicit_local_scope_does_not_suppress_bonded_geometry_goal() -> None:
    """Keep the explicit action and the independent geometry action distinct."""

    h_goal = requested_process_goal(
        scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
    )
    source = process_structure(_short_carbonyl(), requested_goals=(h_goal,)).structure
    goal = requested_process_goal(
        scope=WholeStructureScope(), value=BondedGeometryState.WITHIN_TOLERANCE
    )
    manual = AtomRef(ResidueId("A", 12), "O")
    result = process_structure(
        source,
        requested_goals=(goal,),
        transform_requests=WorkflowTransformRequests(
            repair_refinement=RepairRefinementSpec(
                scope_spec=LocalScopeSpec.from_atoms((manual,)),
                binding=RecommendedContinuousRelaxationBinding(),
            )
        ),
        planning_context=WorkflowPlanningContext(max_speculative_nodes=12),
    )
    returned_scopes = tuple(
        record.movable_scope.atom_refs for record in result.relaxation_executions
    )
    assert (manual,) in returned_scopes
    assert any(AtomRef(_LEU, "O") in refs for refs in returned_scopes)
    assert not any(
        issue.kind is ValidationIssueKind.INVALID_GEOMETRY
        and issue.scope.residue_ids == (_LEU,)
        for issue in result.issues
    )
