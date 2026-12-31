"""Partial publication of a coupled zero-occupancy backbone fit through public paths."""

from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from unittest.mock import patch

import pytest

from protrepair import process_structure
from protrepair.chemistry import (
    build_default_component_library,
    build_default_restraint_library,
)
from protrepair.diagnostics import detect_sidechain_stereochemistry
from protrepair.diagnostics.events import ValidationIssue
from protrepair.diagnostics.kinds import (
    IssueSeverity,
    RepairEventKind,
    ValidationIssueKind,
)
from protrepair.diagnostics.stereochemistry import sidechain_warnings
from protrepair.errors import RefinementError
from protrepair.geometry import Vec3
from protrepair.io import read_structure_string, write_structure_string
from protrepair.scope import AtomSetScope, ResidueSetScope, WholeStructureScope
from protrepair.state import (
    BackboneHeavyAtomCompletenessState,
    BondedGeometryState,
    ClashState,
    HydrogenCoverageState,
    ProteinStructureObservation,
    SidechainHeavyAtomCompletenessState,
    StereochemistryState,
    StructureIntrinsicGeometryFacts,
)
from protrepair.state.bonded_geometry import BondedGeometryObservation
from protrepair.structure import AtomRef, FileFormat, ResidueId
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.backbone_availability import (
    BackboneAvailability,
    backbone_repair_run,
    unresolved_atom_names,
    unresolved_backbone,
    usable_backbone_targets,
)
from protrepair.structure.geometry import AtomGeometry
from protrepair.structure.snapshot import ProteinStructureSnapshot
from protrepair.structure.topology import BondRelationshipType
from protrepair.transformer.completion.backbone_rebuild import (
    rebuild_selected_backbones,
)
from protrepair.transformer.completion.hydrogen import add_hydrogens
from protrepair.transformer.completion.stereochemistry import (
    correct_sidechain_stereochemistry,
)
from protrepair.transformer.completion.stereochemistry import (
    correction as stereo_correction,
)
from protrepair.transformer.continuous.binding_policy import (
    ManualContinuousRelaxationBinding,
)
from protrepair.transformer.continuous.readiness import (
    derive_atom_scope_continuous_relaxation_facts,
)
from protrepair.transformer.continuous.settings import ContinuousRelaxationForceField
from protrepair.transformer.local import LocalScopeSpec
from protrepair.transformer.packing import PackingSpec
from protrepair.transformer.packing.faspr import backend as faspr_backend
from protrepair.transformer.refinement.observations import (
    CoordinateTrialSeries,
    ProductEvidence,
    RefinementObservationQuery,
)
from protrepair.transformer.refinement.spec import RepairRefinementSpec
from protrepair.transformer.result import TransformationResult
from protrepair.workflow.actions import stereochemistry as stereo_action
from protrepair.workflow.contracts import (
    RequestedGoalStatus,
    WorkflowPhaseStatus,
    WorkflowPlanningPhase,
    WorkflowTransformRequests,
    requested_process_goal,
)
from protrepair.workflow.engine.reporting import evaluate_requested_goal_report

pytestmark = pytest.mark.workflow

_PDB = Path(__file__).parents[1] / "fixtures/pdb/span-reconstruction/1ubq.pdb"
_RESIDUES = range(3, 14)
_REMOTE = (80.0, 0.0, 0.0)
_REMOTE_GAP = AtomRef(ResidueId("B", 8), "CD1")
_OBSTACLE = AtomRef(ResidueId("A", 12), "OG1")
_TRUSTED = AtomRef(ResidueId("A", 3), "CD1")
_REQUEST = WorkflowTransformRequests(rebuild_zero_occupancy_backbone=True)
_FULL_PACKING = WorkflowTransformRequests(
    rebuild_zero_occupancy_backbone=True,
    committed_sidechain_packing=PackingSpec("faspr"),
)
_HYDROGENS = requested_process_goal(
    scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
)
_LIBRARY = build_default_component_library()
_BRANCHES = ("anchor", "pocket", "peer")


@dataclass(frozen=True, slots=True)
class _Case:
    """A selected pair whose second atom has no measurable placement."""

    selected: AtomRef
    unknown: AtomRef
    blank_residue: int
    anchor: AtomRef
    side_chain_gap: frozenset[str]
    hydroxyl_hydrogen: AtomRef


def _ref(number: int, atom: str) -> AtomRef:
    return AtomRef(ResidueId("A", number), atom)


# Lys6 C/O before an all-zero Thr7; Gly10 CA/N after an all-zero Thr9.
_CARBONYL = _Case(
    _ref(6, "C"), _ref(6, "O"), 7, _ref(6, "CA"), frozenset({"NZ"}), _ref(12, "HG1")
)
_GLYCINE = _Case(
    _ref(10, "CA"), _ref(10, "N"), 9, _ref(10, "C"), frozenset(), _ref(7, "HG1")
)
_CASES = (
    pytest.param(_CARBONYL, id="carbonyl"),
    pytest.param(_GLYCINE, id="glycine"),
)


def _rows(
    chain: str,
    offset: tuple[float, float, float],
    drop: frozenset[AtomRef] = frozenset(),
) -> list[str]:
    rows = []
    for row in _PDB.read_text().splitlines():
        if not row.startswith("ATOM  ") or int(row[22:26]) not in _RESIDUES:
            continue
        if AtomRef(ResidueId(chain, int(row[22:26])), row[12:16].strip()) in drop:
            continue
        xyz = "".join(
            f"{float(row[i : i + 8]) + d:8.3f}"
            for i, d in zip((30, 38, 46), offset, strict=True)
        )
        rows.append(f"{row[:21]}{chain}{row[22:30]}{xyz}{row[54:]}")
    return [*rows, "TER"]


def _zeroed(row: str, shift: float) -> str:
    xyz = "".join(f"{float(row[i : i + 8]) + shift:8.3f}" for i in (30, 38, 46))
    return f"{row[:30]}{xyz}  0.00{row[60:]}"


def _source(
    case: _Case,
    shift: float = 9.0,
    *,
    blank_shift: float = 9.0,
    remote: bool = False,
    drop: frozenset[AtomRef] = frozenset(),
) -> ProteinStructure:
    """Zero the pair at dummy offset ``shift`` and the neighbor at ``blank_shift``."""
    masked = {case.selected.atom_name, case.unknown.atom_name}
    rows = []
    for row in _rows("A", (0.0, 0.0, 0.0), drop):
        if row.startswith("ATOM"):
            number, atom = int(row[22:26]), row[12:16].strip()
            if number == case.blank_residue:
                row = _zeroed(row, blank_shift)
            elif number == case.selected.residue_id.seq_num and atom in masked:
                row = _zeroed(row, shift)
        rows.append(row)
    if remote:
        rows.extend(_rows("B", _REMOTE, drop))
    return read_structure_string("\n".join([*rows, "END", ""]), FileFormat.PDB)


@cache
def _native() -> ProteinStructure:
    text = "\n".join([*_rows("A", (0.0, 0.0, 0.0)), "END", ""])
    return read_structure_string(text, FileFormat.PDB)


def _geometry(structure: ProteinStructure, ref: AtomRef) -> AtomGeometry:
    return structure.geometry.atom_geometry(structure.constitution.atom_index(ref))


def _atoms(structure: ProteinStructure) -> dict[AtomRef, AtomGeometry]:
    refs = (
        AtomRef(site.residue_id, atom.name)
        for site in structure.constitution.iter_residues()
        for atom in site.atom_sites
    )
    return {ref: _geometry(structure, ref) for ref in refs}


def _hydrogen_parents(structure: ProteinStructure) -> frozenset[AtomRef]:
    c = structure.constitution
    parents = set()
    for bond in structure.topology.bonds:
        if bond.relationship_type is not BondRelationshipType.COVALENT:
            continue
        left, right = bond.endpoint_pair()
        for h, parent in ((left, right), (right, left)):
            if c.atom_site_at(h).is_hydrogen():
                parents.add(c.atom_ref_at(parent))
    return frozenset(parents)


def _rebuilt(result) -> dict[ResidueId, set[str]]:
    return {
        e.residue_id: set(e.atom_names)
        for e in result.repairs
        if e.kind is RepairEventKind.BACKBONE_ATOMS_REBUILT
    }


def _refused(result) -> dict[ResidueId, set[tuple[str, ...]]]:
    refused: dict[ResidueId, set[tuple[str, ...]]] = {}
    for issue in result.issues:
        if issue.kind is ValidationIssueKind.BACKBONE_REBUILD_REFUSED:
            refused.setdefault(issue.residue_id, set()).add(tuple(issue.atom_names))
    return refused


def _stereo_warnings(result: TransformationResult) -> tuple[ValidationIssue, ...]:
    return tuple(
        issue
        for issue in result.issues
        if issue.kind is ValidationIssueKind.INVALID_STEREOCHEMISTRY
        and issue.is_warning()
    )


def _with_atom(
    structure: ProteinStructure, ref: AtomRef, geometry: AtomGeometry
) -> ProteinStructure:
    rid = ref.residue_id
    g = structure.residue_geometry(structure.constitution.residue_index(rid))
    return structure.with_updated_residue_geometries(
        ((rid, g.with_atom_geometry(ref.atom_name, geometry)),)
    )


def _moved_to(
    structure: ProteinStructure, ref: AtomRef, point: Vec3
) -> ProteinStructure:
    return _with_atom(structure, ref, _geometry(structure, ref).with_position(point))


def _rigidly_moved(structure: ProteinStructure) -> ProteinStructure:
    moved = []
    for site in structure.constitution.iter_residues():
        rid = site.residue_id
        g = structure.residue_geometry(structure.constitution.residue_index(rid))
        rotated = []
        for atom in site.atom_sites:
            old = g.atom_geometry(atom.name)
            x, y, z = old.position
            rotated.append((atom.name, old.with_position(Vec3(-y + 3, x + 5, z - 4))))
        moved.append((rid, g.with_atom_geometries(rotated)))
    return structure.with_updated_residue_geometries(moved)


def _staged(source: ProteinStructure) -> tuple[ProteinStructure, BackboneAvailability]:
    staged, binding = rebuild_selected_backbones(source, _LIBRARY)
    assert binding is not None
    return staged.structure, binding


def _unresolved(
    binding: BackboneAvailability, structure: ProteinStructure, rid: ResidueId
) -> frozenset[str]:
    with backbone_repair_run(binding):
        return unresolved_atom_names(structure, rid)


_CG2_CONTACT = (-7.702, -6.194, -9.764)
_METHYL_H_CONTACT = (-8.876, -8.117, -7.438)


def _stereo_rows(
    chain: str,
    number: int,
    shift: tuple[float, float, float],
    *,
    masked: tuple[str, ...] = (),
    inverted: bool = False,
) -> list[str]:
    """Select Ile3 or Thr7 and optionally invert CB by exchanging two positions."""
    atoms = {
        row[12:16].strip(): row
        for row in _rows(chain, shift)
        if row.startswith("ATOM") and int(row[22:26]) == number
    }
    first, second = ("CG1" if number == 3 else "OG1"), "CG2"
    rows = []
    for name, row in atoms.items():
        if inverted and name in (first, second):
            other = atoms[second if name == first else first]
            row = row[:30] + other[30:54] + row[54:]
        rows.append(_zeroed(row, 9.0) if name in masked else row)
    return [*rows, "TER"]


def _stereo_pocket(
    offset: tuple[float, float, float],
    *,
    peer_offset: tuple[float, float, float] | None = None,
) -> ProteinStructure:
    """Put inverted Thr7 beside a modeled Ile3 CA on another chain."""
    rows = _stereo_rows("A", 3, (0.0, 0.0, 0.0), masked=("CA",))
    rows.extend(_stereo_rows("B", 7, offset, inverted=True))
    if peer_offset is not None:
        rows.extend(_stereo_rows("C", 7, peer_offset, inverted=True))
        rows.extend(_stereo_rows("D", 3, (-80.0, 0.0, 0.0), masked=("O",)))
    return read_structure_string("\n".join([*rows, "END", ""]), FileFormat.PDB)


def _masked_ile(
    masked: tuple[str, ...], *, inverted: bool, with_thr: bool = False
) -> ProteinStructure:
    """Isolate Ile3, optionally adding an independently inverted Thr7."""
    rows = _stereo_rows("A", 3, (0.0, 0.0, 0.0), masked=masked, inverted=inverted)
    if with_thr:
        rows.extend(_stereo_rows("B", 7, _REMOTE, inverted=True))
    return read_structure_string("\n".join([*rows, "END", ""]), FileFormat.PDB)


@pytest.mark.parametrize("masked", [("O",), ("C",), ("N",), ("CA", "O")])
@pytest.mark.parametrize("inverted", [False, True])
def test_sidechain_measurement_uses_its_own_atoms_on_a_refused_backbone(
    masked, inverted
):
    source = _masked_ile(masked, inverted=inverted)
    ile = ResidueId("A", 3)
    carrier, binding = _staged(source)
    expected = (
        StereochemistryState.VIOLATED if inverted else StereochemistryState.CONSISTENT
    )

    with backbone_repair_run(binding):
        assert unresolved_atom_names(carrier, ile) == set(masked) - {"CA"}
        if "CA" in masked:
            assert _ref(3, "CA") in usable_backbone_targets(carrier)
        report = detect_sidechain_stereochemistry(carrier, component_library=_LIBRARY)
        assert not report.unassessed_centers
        assert bool(report.violations) == inverted
        assert bool(report.consistent_centers) != inverted
        assert (
            ProteinStructureObservation.from_structure(carrier).stereochemistry_state
            is expected
        )
        assert (
            StructureIntrinsicGeometryFacts.from_structure(
                carrier
            ).stereochemistry_state
            is expected
        )

        direct = correct_sidechain_stereochemistry(carrier)
        assert direct.structure == carrier and not direct.repairs
        assert direct.issues == report.to_issues()

    result = process_structure(source, transform_requests=_REQUEST)
    validation = result.validation_report
    assert validation is not None
    assert validation.sidechain_stereochemistry == report
    assert _stereo_warnings(result) == report.to_issues()
    assert validation.unavailable_atoms == {
        _ref(3, name) for name in set(masked) - {"CA"}
    }
    alpha = validation.alpha_carbon_chirality
    if "C" in masked or "N" in masked:
        assert alpha.unassessed_centers == (_ref(3, "CA"),)
    else:
        assert alpha.consistent_centers == (_ref(3, "CA"),)
    assert not alpha.violations
    (coverage,) = validation.reference_coverage
    assert coverage.residue_id == ile
    missing = coverage.unmeasured_terms
    assert coverage.measured_targets and missing
    assert len(coverage.measured_targets) + len(missing) == coverage.expected_count
    assert all(set(term).intersection(set(masked) - {"CA"}) for term in missing)
    if "C" in masked:
        assert ("CA", "C", "O") in missing
    assert result.branch_report is not None
    outcome = result.branch_report.preferred_outcome()
    assert outcome.branch_quality_score.stereochemistry_violation_count == 0
    phase = outcome.phase_report.outcome_for(
        WorkflowPlanningPhase.INTRINSIC_GEOMETRY_CORRECTION
    )
    assert phase is not None
    if inverted:
        assert phase.status is WorkflowPhaseStatus.UNRESOLVED
        assert phase.details and "violation" in phase.details
    else:
        assert phase.status is WorkflowPhaseStatus.CLEAR


def test_unusable_alpha_carbon_leaves_sidechain_orientation_unknown():
    source = _masked_ile(("N", "CA", "C", "O"), inverted=True)
    carrier, binding = _staged(source)
    with backbone_repair_run(binding):
        assert "CA" in unresolved_atom_names(carrier, ResidueId("A", 3))
        report = detect_sidechain_stereochemistry(carrier, component_library=_LIBRARY)
        assert report.unassessed_centers == (_ref(3, "CB"),)
        assert (
            ProteinStructureObservation.from_structure(carrier).stereochemistry_state
            is StereochemistryState.UNASSESSED
        )
        assert (
            StructureIntrinsicGeometryFacts.from_structure(
                carrier
            ).stereochemistry_state
            is StereochemistryState.UNASSESSED
        )

    result = process_structure(source, transform_requests=_REQUEST)
    validation = result.validation_report
    assert validation is not None
    assert validation.sidechain_stereochemistry == report
    assert validation.alpha_carbon_chirality.unassessed_centers == (_ref(3, "CA"),)
    assert not _stereo_warnings(result)
    assert result.branch_report is not None
    outcome = result.branch_report.preferred_outcome()
    assert outcome.branch_quality_score.stereochemistry_violation_count == 0
    phase = outcome.phase_report.outcome_for(
        WorkflowPlanningPhase.INTRINSIC_GEOMETRY_CORRECTION
    )
    assert phase is not None and phase.status is WorkflowPhaseStatus.UNRESOLVED
    assert phase.details and "could not be assessed" in phase.details


def test_blocked_inversion_does_not_join_or_suppress_an_independent_correction():
    source = _masked_ile(("O",), inverted=True, with_thr=True)
    ile, thr = ResidueId("A", 3), ResidueId("B", 7)
    carrier, binding = _staged(source)
    with backbone_repair_run(binding):
        report = detect_sidechain_stereochemistry(carrier, component_library=_LIBRARY)
        assert [v.residue_id for v in report.violations] == [ile, thr]
        for residue in carrier.constitution.iter_residues():
            observed = ProteinStructureObservation.from_projection(
                context_structure=carrier, residues=(residue,)
            )
            assert observed.stereochemistry_state is StereochemistryState.VIOLATED

    before = process_structure(source, transform_requests=_REQUEST)
    assert before.branch_report is not None
    assert [issue.residue_id for issue in _stereo_warnings(before)] == [ile, thr]
    assert (
        before.branch_report.preferred_outcome().branch_quality_score.stereochemistry_violation_count
        == 1
    )
    requests = _thr_refinement(thr)
    with patch.object(
        stereo_action,
        "correct_sidechain_stereochemistry",
        wraps=correct_sidechain_stereochemistry,
    ) as correct:
        result = process_structure(source, transform_requests=requests)
    assert correct.called
    assert all(
        call.kwargs["target_residue_ids"] == {thr} for call in correct.call_args_list
    )
    assert {
        event.residue_id
        for event in result.repairs
        if event.kind is RepairEventKind.STEREOCHEMISTRY_CORRECTED
    } == {thr}
    assert any(
        event.kind is RepairEventKind.LOCAL_REFINEMENT_APPLIED
        for event in result.repairs
    )
    assert not any(event.residue_id == ile for event in result.repairs)
    validation = result.validation_report
    assert validation is not None
    stereo = validation.sidechain_stereochemistry
    assert [v.residue_id for v in stereo.violations] == [ile]
    assert stereo.consistent_centers == (AtomRef(thr, "CB"),)
    assert [issue.residue_id for issue in _stereo_warnings(result)] == [ile]
    assert result.branch_report is not None
    outcome = result.branch_report.preferred_outcome()
    assert outcome.branch_quality_score.stereochemistry_violation_count == 0
    # Only the backbone refusal contributes to issue burden in either branch.
    for branch in (before.branch_report.preferred_outcome(), outcome):
        assert (branch.warning_count, branch.issue_count) == (1, 1)
    phase = outcome.phase_report.outcome_for(
        WorkflowPlanningPhase.INTRINSIC_GEOMETRY_CORRECTION
    )
    assert phase is not None and phase.status is WorkflowPhaseStatus.UNRESOLVED
    assert phase.details and "violation" in phase.details


def test_direct_correction_excludes_blocked_residues_before_subtree_removal():
    source = _masked_ile(("O",), inverted=True, with_thr=True)
    ile, thr = ResidueId("A", 3), ResidueId("B", 7)
    carrier, binding = _staged(source)
    with (
        backbone_repair_run(binding),
        patch.object(
            stereo_correction,
            "repair_heavy_atoms",
            wraps=stereo_correction.repair_heavy_atoms,
        ) as rebuild,
    ):
        blocked = correct_sidechain_stereochemistry(
            carrier, target_residue_ids=frozenset({ile})
        )
        assert blocked.structure == carrier and not blocked.repairs
        assert not rebuild.called
        mixed = correct_sidechain_stereochemistry(carrier)
        rebuild.assert_called_once()
        assert rebuild.call_args.kwargs["target_residue_ids"] == {thr}
        prepared = rebuild.call_args.args[0]
        assert prepared.constitution.resolve_atom_index(_ref(3, "CG2")) is not None

    assert {event.residue_id for event in mixed.repairs} == {thr}
    assert mixed.issues == blocked.issues
    assert {issue.residue_id for issue in mixed.issues} == {ile}


def _thr_refinement(thr: ResidueId) -> WorkflowTransformRequests:
    return WorkflowTransformRequests(
        rebuild_zero_occupancy_backbone=True,
        repair_refinement=RepairRefinementSpec(
            scope_spec=LocalScopeSpec.from_residues((thr,)),
            binding=ManualContinuousRelaxationBinding(
                ContinuousRelaxationForceField.UFF
            ),
        ),
    )


def test_repeated_attempt_warnings_do_not_select_or_describe_the_final_pose():
    source = _masked_ile(("O",), inverted=True, with_thr=True)
    requests = _thr_refinement(ResidueId("B", 7))
    baseline = process_structure(source, transform_requests=requests)
    history = detect_sidechain_stereochemistry(source, component_library=_LIBRARY)
    assert len(history.violations) == 2

    def replay_warnings(*args, **kwargs):
        corrected = correct_sidechain_stereochemistry(*args, **kwargs)
        return corrected.with_appended_issues(history.to_issues() * 2)

    with patch.object(
        stereo_action, "correct_sidechain_stereochemistry", side_effect=replay_warnings
    ) as correction:
        repeated = process_structure(source, transform_requests=requests)
    assert correction.called
    assert repeated.structure == baseline.structure
    assert repeated.issues == baseline.issues
    assert baseline.branch_report is not None and repeated.branch_report is not None
    assert (
        repeated.branch_report.preferred_node_id
        == baseline.branch_report.preferred_node_id
    )
    assert {
        branch.node_id: branch.branch_quality_score
        for branch in repeated.branch_report.outcomes
    } == {
        branch.node_id: branch.branch_quality_score
        for branch in baseline.branch_report.outcomes
    }


def test_replayed_diagnostic_keeps_the_refusal_and_an_independent_error():
    source = _stereo_pocket(_CG2_CONTACT)
    thr = ResidueId("B", 7)
    report = detect_sidechain_stereochemistry(
        source, component_library=_LIBRARY, residue_ids=(thr,)
    )
    (plain,) = report.to_issues()
    error = replace(plain, severity=IssueSeverity.ERROR, message="independent error")

    def replay(*args, **kwargs):
        corrected = correct_sidechain_stereochemistry(*args, **kwargs)
        return corrected.with_appended_issues((plain, error))

    with patch.object(
        stereo_action, "correct_sidechain_stereochemistry", side_effect=replay
    ):
        result = process_structure(source, transform_requests=_thr_refinement(thr))

    (warning,) = _stereo_warnings(result)
    assert _ref(3, "CA").display_token() in warning.message
    assert warning == replace(plain, message=warning.message)
    assert result.issues.count(error) == 1
    assert result.branch_report is not None
    outcome = result.branch_report.preferred_outcome()
    assert (outcome.error_count, outcome.warning_count, outcome.issue_count) == (
        1,
        0,
        1,
    )


def test_a_changed_inversion_does_not_inherit_the_previous_refusal():
    carrier, binding = _staged(_stereo_pocket(_CG2_CONTACT))
    ref = AtomRef(ResidueId("B", 7), "CG2")
    with backbone_repair_run(binding):
        rejected = correct_sidechain_stereochemistry(carrier)
        (refusal,) = _stereo_warnings(rejected)
        assert _ref(3, "CA").display_token() in refusal.message
        before = detect_sidechain_stereochemistry(carrier, component_library=_LIBRARY)
        point = _geometry(carrier, ref).position
        moved = _moved_to(carrier, ref, point.with_offset(0.01, 0.0, 0.0))
        after = detect_sidechain_stereochemistry(moved, component_library=_LIBRARY)

    (original,) = before.violations
    (current,) = after.violations
    assert original.observed_signed_volume != current.observed_signed_volume
    assert before.to_issues()[0].message == after.to_issues()[0].message
    assert (
        sidechain_warnings(after.violations, history=rejected.issues)
        == after.to_issues()
    )


@pytest.mark.parametrize("contact", (True, False))
def test_stereo_refinement_keeps_the_other_chain_backbone_usable(contact):
    source = _stereo_pocket(_CG2_CONTACT if contact else (0.0, 0.0, 0.0))
    thr = ResidueId("B", 7)
    requests = _thr_refinement(thr)
    result = process_structure(source, transform_requests=requests)

    assert _rebuilt(result) == {ResidueId("A", 3): {"CA"}}
    assert not _refused(result)
    assert result.branch_report is not None
    outcome = result.branch_report.preferred_outcome()
    assert outcome.branch_quality_score.stereochemistry_violation_count == int(contact)
    assert (outcome.warning_count, outcome.issue_count) == (0, 0)
    warnings = _stereo_warnings(result)
    events = {event.kind for event in result.repairs if event.residue_id == thr}
    if contact:
        assert RepairEventKind.STEREOCHEMISTRY_CORRECTED not in events
        (warning,) = warnings
        assert warning == ValidationIssue.for_residue(
            kind=ValidationIssueKind.INVALID_STEREOCHEMISTRY,
            severity=IssueSeverity.WARNING,
            message=warning.message,
            residue_id=thr,
            component_id="THR",
            atom_names=("CB",),
        )
        assert _ref(3, "CA").display_token() in warning.message
    else:
        assert not warnings
        assert RepairEventKind.STEREOCHEMISTRY_CORRECTED in events
        assert any(
            event.kind is RepairEventKind.LOCAL_REFINEMENT_APPLIED
            for event in result.repairs
        )


def test_stereo_correction_rechecks_restored_hydrogens():
    carrier, binding = _staged(_stereo_pocket(_METHYL_H_CONTACT))
    ile, thr = ResidueId("A", 3), ResidueId("B", 7)

    def hydrogenated(structure: ProteinStructure) -> ProteinStructure:
        return add_hydrogens(
            structure, prepare_heavy_atoms=False, target_residue_ids=frozenset({thr})
        ).structure

    with backbone_repair_run(binding):
        heavy = correct_sidechain_stereochemistry(carrier)
        assert any(
            event.kind is RepairEventKind.STEREOCHEMISTRY_CORRECTED
            for event in heavy.repairs
        )
        assert not unresolved_backbone(heavy.structure, ile)

        source = hydrogenated(carrier)
        assert not unresolved_backbone(source, ile)
        assert unresolved_backbone(hydrogenated(heavy.structure), ile)

        result = correct_sidechain_stereochemistry(source)
        assert result.structure == source
        assert not result.repairs
        assert any(
            issue.kind is ValidationIssueKind.INVALID_STEREOCHEMISTRY
            and issue.residue_id == thr
            for issue in result.issues
        )


@pytest.mark.parametrize("near_first", (True, False))
def test_stereo_batch_keeps_independent_corrections_beside_an_existing_gap(near_first):
    offsets = (_CG2_CONTACT, _REMOTE) if near_first else (_REMOTE, _CG2_CONTACT)
    carrier, binding = _staged(_stereo_pocket(offsets[0], peer_offset=offsets[1]))
    ile, gap = ResidueId("A", 3), ResidueId("D", 3)
    near, far = (ResidueId(chain, 7) for chain in ("BC" if near_first else "CB"))
    with backbone_repair_run(binding):
        assert not unresolved_backbone(carrier, ile)
        assert unresolved_atom_names(carrier, gap) == {"O"}
        result = correct_sidechain_stereochemistry(carrier)
        assert not unresolved_backbone(result.structure, ile)
        assert unresolved_atom_names(result.structure, gap) == {"O"}
        independent = correct_sidechain_stereochemistry(
            carrier, target_residue_ids=frozenset({far})
        )

    assert {
        event.residue_id
        for event in result.repairs
        if event.kind is RepairEventKind.STEREOCHEMISTRY_CORRECTED
    } == {far}
    assert not any(event.residue_id == near for event in result.repairs)
    assert {
        issue.residue_id
        for issue in result.issues
        if issue.kind is ValidationIssueKind.INVALID_STEREOCHEMISTRY
    } == {near}
    assert result.structure == independent.structure
    assert result.repairs == independent.repairs


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("fmt", (FileFormat.PDB, FileFormat.MMCIF))
def test_reread_preserves_the_partial_placement(case, fmt):
    first = process_structure(_source(case), transform_requests=_REQUEST)
    reread = read_structure_string(write_structure_string(first.structure, fmt), fmt)
    repeated = process_structure(reread, transform_requests=_REQUEST)

    assert not _rebuilt(repeated)
    assert _refused(repeated) == {case.selected.residue_id: {(case.unknown.atom_name,)}}
    published = _geometry(repeated.structure, case.selected)
    assert published.occupancy == 0
    assert (
        published.position.distance_to(
            _geometry(first.structure, case.selected).position
        )
        <= 0.002
    )
    assert _geometry(repeated.structure, case.unknown) == _geometry(
        reread, case.unknown
    )


@pytest.mark.parametrize("hide_preceding_plane", (False, True))
def test_alpha_hydrogens_need_a_supported_nitrogen(hide_preceding_plane):
    rows = []
    for row in _rows("A", (0, 0, 0)):
        if row.startswith("ATOM"):
            number, name = int(row[22:26]), row[12:16].strip()
            if (hide_preceding_plane and number == 9) or (
                number == 10 and name in {"CA", "N"}
            ):
                row = _zeroed(row, 9)
            if (number, name) == (10, "CA"):
                for serial, h in enumerate(("HA2", "HA3"), 900):
                    rows.append(
                        f"{row[:6]}{serial:5d} {h:>4}{row[16:30]}  90.000  80.000 -70.000  0.00{row[60:76]} H"
                    )
        rows.append(row)
    src = read_structure_string("\n".join([*rows, "END", ""]), FileFormat.PDB)
    result = process_structure(src, transform_requests=_REQUEST)

    rid = ResidueId("A", 10)
    if not hide_preceding_plane:
        assert _rebuilt(result) == {rid: {"CA", "N", "HA2", "HA3"}}
        return
    assert _rebuilt(result) == {rid: {"CA"}}
    assert _refused(result) == {rid: {("N",)}}
    held = result.structure.provenance.withheld_backbone_hydrogens
    assert {h.original.source_identity.atom_ref for h in held} == {
        _ref(10, "HA2"),
        _ref(10, "HA3"),
    }
    assert all(
        result.structure.constitution.resolve_atom_index(
            h.original.source_identity.atom_ref
        )
        is None
        for h in held
    )


@pytest.mark.parametrize("case", _CASES)
def test_only_the_locatable_atom_of_an_underdetermined_group_is_published(case):
    source = _source(case)
    rid = case.selected.residue_id
    complete = requested_process_goal(
        scope=WholeStructureScope(), value=BackboneHeavyAtomCompletenessState.COMPLETE
    )
    result = process_structure(
        source, requested_goals=(complete,), transform_requests=_REQUEST
    )

    assert _rebuilt(result) == {rid: {case.selected.atom_name}}
    assert _refused(result) == {rid: {(case.unknown.atom_name,)}}
    before = _geometry(source, case.selected)
    after = _geometry(result.structure, case.selected)
    assert after == before.with_position(after.position)
    native = _geometry(_native(), case.selected).position
    assert after.position.distance_to(native) < 0.30
    blank = ResidueId("A", case.blank_residue)
    for ref, geometry in _atoms(source).items():
        if ref == case.unknown or ref.residue_id == blank:
            assert _geometry(result.structure, ref) == geometry
    records = result.structure.provenance.original_backbone_coordinates
    assert {(r.source_identity.atom_ref, r.geometry) for r in records} == {
        (case.selected, before)
    }

    # Without the rebuild request the same goal is satisfied on this source.
    ordinary = process_structure(source, requested_goals=(complete,))
    assert ordinary.requested_goal_report is not None
    assert ordinary.requested_goal_report.outcomes[0].is_satisfied()
    assert result.requested_goal_report is not None
    assert not result.requested_goal_report.outcomes[0].is_satisfied()

    carrier, binding = _staged(source)
    assert _geometry(carrier, case.selected) == after
    with backbone_repair_run(binding):
        assert unresolved_backbone(carrier, rid)
        assert usable_backbone_targets(carrier) == {case.selected}
    names = _unresolved(binding, carrier, rid)
    assert case.unknown.atom_name in names
    assert case.selected.atom_name not in names


@pytest.mark.parametrize("case", _CASES)
def test_scoped_goal_does_not_abort_a_partial_repair(case):
    rid = case.selected.residue_id
    complete = BackboneHeavyAtomCompletenessState.COMPLETE
    result = process_structure(
        _source(case),
        requested_goals=(
            requested_process_goal(scope=ResidueSetScope((rid,)), value=complete),
            requested_process_goal(scope=WholeStructureScope(), value=complete),
        ),
        transform_requests=_REQUEST,
    )

    assert result.requested_goal_report is not None
    scoped, whole = result.requested_goal_report.outcomes
    assert scoped.status is RequestedGoalStatus.UNSUPPORTED
    assert scoped.observed_state is None
    assert whole.status is RequestedGoalStatus.UNMET
    assert whole.observed_state is BackboneHeavyAtomCompletenessState.INCOMPLETE
    assert _rebuilt(result) == {rid: {case.selected.atom_name}}
    assert _refused(result) == {rid: {(case.unknown.atom_name,)}}


@pytest.mark.parametrize(
    ("case", "distort_sidechain"),
    [
        pytest.param(_CARBONYL, False, id="carbonyl"),
        pytest.param(_GLYCINE, False, id="glycine"),
        pytest.param(_CARBONYL, True, id="visible-lysine-outlier"),
    ],
)
def test_bonded_goal_uses_only_measured_terms_on_a_partial_backbone(
    case: _Case, distort_sidechain: bool
) -> None:
    rid = case.selected.residue_id
    scope = ResidueSetScope((rid,))
    goal = requested_process_goal(
        scope=scope, value=BondedGeometryState.WITHIN_TOLERANCE
    )
    source = _source(case)
    if distort_sidechain:
        nz = _ref(6, "NZ")
        p = _geometry(source, nz).position
        source = _moved_to(source, nz, Vec3(p.x + 0.85, p.y, p.z))

    staged, binding = _staged(source)
    with backbone_repair_run(binding):
        geometry = BondedGeometryObservation.from_structure(
            staged, component_library=_LIBRARY
        )
    assert any(case.selected in term for term, _ in geometry.assessed_references)
    assert all(case.unknown not in term for term, _ in geometry.assessed_references)

    coincident = _moved_to(
        source, case.unknown, _geometry(staged, case.selected).position
    )
    expected_state = BondedGeometryState.OUTLIERS if distort_sidechain else None
    preferences = []
    for carrier in (source, coincident):
        result = process_structure(
            carrier, requested_goals=(goal,), transform_requests=_REQUEST
        )
        assert _rebuilt(result) == {rid: {case.selected.atom_name}}
        assert _refused(result) == {rid: {(case.unknown.atom_name,)}}
        assert result.requested_goal_report is not None
        outcome = result.requested_goal_report.outcome_for(goal)
        assert outcome is not None and outcome.status is RequestedGoalStatus.UNMET
        assert outcome.observed_state is expected_state
        assert outcome.blocking_scopes == (scope,)
        assert outcome.details and "0 bonded-geometry attempt(s)" in outcome.details

        assert result.branch_report is not None
        score = result.branch_report.preferred_outcome().branch_quality_score
        preference = score.bonded_geometry_preference
        assert preference is not None and preference[0] == 1
        assert (preference[1] > 0) is distort_sidechain
        preferences.append(preference)
        assert (
            any(
                issue.kind is ValidationIssueKind.INVALID_GEOMETRY
                and issue.scope.residue_ids == (rid,)
                for issue in result.issues
            )
            is distort_sidechain
        )

    assert preferences[0] == preferences[1]


@pytest.mark.parametrize("case", _CASES)
def test_partial_backbone_is_observable_but_not_relaxable(case):
    carrier, binding = _staged(_source(case))
    scope = AtomSetScope((case.selected,))
    goals = tuple(
        requested_process_goal(scope=scope, value=value)
        for value in (
            BackboneHeavyAtomCompletenessState.COMPLETE,
            SidechainHeavyAtomCompletenessState.COMPLETE,
            HydrogenCoverageState.COMPLETE,
            ClashState.NONE,
        )
    )

    with backbone_repair_run(binding):
        report = evaluate_requested_goal_report(carrier, requested_goals=goals)
        backbone, sidechain, hydrogen, clash = report.outcomes
        assert backbone.status is RequestedGoalStatus.UNMET
        assert backbone.observed_state is BackboneHeavyAtomCompletenessState.INCOMPLETE
        assert sidechain.observed_state is SidechainHeavyAtomCompletenessState.COMPLETE
        assert hydrogen.observed_state is HydrogenCoverageState.NONE
        assert clash.observed_state is ClashState.NONE

        with pytest.raises(RefinementError, match="unresolved zero-occupancy backbone"):
            derive_atom_scope_continuous_relaxation_facts(
                ProteinStructureSnapshot.from_structure(carrier), scope
            )


@pytest.mark.parametrize("case", _CASES)
def test_unknown_dummies_reach_neither_full_packing_nor_hydrogens(case, monkeypatch):
    rid = case.selected.residue_id
    gap = frozenset(AtomRef(rid, name) for name in case.side_chain_gap)
    far = _source(case, 14.0, remote=True, drop=gap | {_REMOTE_GAP})

    def prepared(source: ProteinStructure) -> ProteinStructure:
        return process_structure(
            source, requested_goals=(_HYDROGENS,), transform_requests=_FULL_PACKING
        ).structure

    # A trusted atom at the hydroxyl hydrogen reorients it; the unknown must not.
    hydrogen = _geometry(prepared(far), case.hydroxyl_hydrogen)
    trusted = prepared(_moved_to(far, _TRUSTED, hydrogen.position))
    assert _geometry(trusted, case.hydroxyl_hydrogen) != hydrogen

    real_run = faspr_backend.run_faspr
    submitted: list[frozenset[ResidueId]] = []

    def recording_run(execution_input, *args, **kwargs):
        residues = execution_input.structure.constitution.iter_residues()
        submitted.append(frozenset(site.residue_id for site in residues))
        return real_run(execution_input, *args, **kwargs)

    monkeypatch.setattr(faspr_backend, "run_faspr", recording_run)
    outputs = []
    for source in (far, _moved_to(far, case.unknown, hydrogen.position)):
        # Without the H goal, heavy-atom completion leaves the gaps to FASPR.
        submitted.clear()
        packed = process_structure(source, transform_requests=_FULL_PACKING)
        assert any(r.chain_id == "B" for residues in submitted for r in residues)
        assert not any(rid in residues for residues in submitted)
        assert _REMOTE_GAP in _atoms(packed.structure)

        result = process_structure(
            source, requested_goals=(_HYDROGENS,), transform_requests=_FULL_PACKING
        )
        atoms = _atoms(result.structure)
        parents = _hydrogen_parents(result.structure)

        assert _rebuilt(result).get(rid) == {case.selected.atom_name}
        assert atoms[case.unknown] == _geometry(source, case.unknown)
        assert not any(ref.residue_id == rid for ref in parents)

        # Packing withholds the incomplete residue but still serves the remote one.
        assert not gap & atoms.keys()
        assert _REMOTE_GAP in atoms
        assert any(ref.residue_id.chain_id == "B" for ref in parents)
        outputs.append({ref: g for ref, g in atoms.items() if ref != case.unknown})

    left, right = outputs
    assert left.keys() == right.keys()
    assert {ref for ref in left if left[ref] != right[ref]} == set()


@pytest.mark.parametrize("case", _CASES)
def test_a_rigidly_moved_carrier_keeps_partial_credit(case):
    carrier, binding = _staged(_source(case))
    rid = case.selected.residue_id

    for structure in (carrier, _rigidly_moved(carrier)):
        names = _unresolved(binding, structure, rid)
        assert case.unknown.atom_name in names
        assert case.selected.atom_name not in names


@pytest.mark.parametrize("case", _CASES)
def test_refinement_rechecks_a_stationary_placement_when_its_pocket_moves(case):
    parent, binding = _staged(_source(case))
    point = _geometry(parent, _OBSTACLE).position
    clear = _moved_to(parent, _OBSTACLE, point.with_offset(0.01, 0.0, 0.0))
    trial = _moved_to(parent, _OBSTACLE, _geometry(parent, case.selected).position)
    query = RefinementObservationQuery(
        focus_residue_ids=frozenset({_OBSTACLE.residue_id}),
        component_library=_LIBRARY,
        restraint_library=build_default_restraint_library(),
    )
    with backbone_repair_run(binding):
        series = CoordinateTrialSeries(parent, query)
        _, first = series.compare(clear)
        assert first.unavailable == {case.unknown}
        before, after = series.compare(trial)
        assert before.unavailable == {case.unknown}
        assert after.unavailable == {case.unknown, case.selected}
        rid = case.selected.residue_id
        assert before.coverage is not None and after.coverage is not None
        prior, current = (
            next(row for row in coverage if row.residue_id == rid)
            for coverage in (before.coverage, after.coverage)
        )
        lost = set(current.unmeasured_terms) - set(prior.unmeasured_terms)
        assert lost and all(case.selected.atom_name in term for term in lost)
        if case is _CARBONYL:
            assert case.anchor in before.assessed - after.assessed
        assert (before, after) == tuple(
            ProductEvidence.observe(pose, _LIBRARY, query.restraint_library)
            for pose in (parent, trial)
        )

    # The same coordinates no longer carry this run's placement decisions.
    unbound = series.compare(trial)
    assert not unbound[0].unavailable
    assert unbound == CoordinateTrialSeries(parent, query).compare(trial)


@pytest.mark.parametrize("branch", _BRANCHES)
@pytest.mark.parametrize("case", _CASES)
def test_a_changed_carrier_does_not_inherit_stale_partial_credit(case, branch):
    carrier, binding = _staged(_source(case))
    rid = case.selected.residue_id
    assert case.selected.atom_name not in _unresolved(binding, carrier, rid)

    placed = _geometry(carrier, case.selected).position
    anchor = _geometry(carrier, case.anchor)
    changes = {
        "anchor": (
            case.anchor,
            anchor.with_position(anchor.position.with_offset(0.5, 0, 0)),
        ),
        "pocket": (_OBSTACLE, _geometry(carrier, _OBSTACLE).with_position(placed)),
        # The missing peer is newly observed 0.6 A from the published atom.
        "peer": (
            case.unknown,
            replace(
                _geometry(carrier, case.unknown),
                position=placed.with_offset(0.6, 0, 0),
                occupancy=1.0,
            ),
        ),
    }
    ref, geometry = changes[branch]
    changed = _with_atom(carrier, ref, geometry)
    assert case.selected.atom_name in _unresolved(binding, changed, rid)
    with backbone_repair_run(binding):
        assert not usable_backbone_targets(changed)
