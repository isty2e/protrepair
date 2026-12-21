"""Completion choices and the corresponding committed repairs."""

import pytest
from tests.support.correction_state_fixtures import (
    build_chain,
    build_residue,
    build_structure,
)
from tests.support.correction_state_registry import CORRECTION_STATE_CASES
from tests.support.request_builders import whole_structure_requested_goals

from protrepair.chemistry import build_default_component_library
from protrepair.diagnostics.kinds import RepairEventKind, ValidationIssueKind
from protrepair.scope import ResidueSetScope
from protrepair.state import HydrogenCoverageState
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.labels import ResidueId
from protrepair.workflow.actions import (
    HeavyAtomCompletionTransformer,
    HydrogenCompletionTransformer,
    TerminalAugmentationTransformer,
)
from protrepair.workflow.contracts import (
    RequestedGoalSet,
    RequestedGoalStatus,
    WorkflowTransformRequests,
)
from protrepair.workflow.engine import process_canonical_structure
from protrepair.workflow.planning.planner import plan_workflow_actions


def _completion_case(name: str) -> ProteinStructure:
    return CORRECTION_STATE_CASES[name].build_structure(
        build_default_component_library()
    )


def test_heavy_complete_glycine_needs_terminal_oxygen_before_hydrogens() -> None:
    source = _completion_case("glycine-terminal-oxygen-and-hydrogens")
    goals = whole_structure_requested_goals(HydrogenCoverageState.COMPLETE)
    plan = plan_workflow_actions(
        source,
        requested_goals=RequestedGoalSet(goals),
        transform_requests=WorkflowTransformRequests(),
    )
    (first,) = plan.transformers
    assert isinstance(first, TerminalAugmentationTransformer)
    result = process_canonical_structure(source, requested_goals=goals)

    kinds = [event.kind for event in result.repairs]
    assert RepairEventKind.HEAVY_ATOMS_ADDED not in kinds
    assert RepairEventKind.HYDROGENS_ADDED in kinds
    assert kinds.index(RepairEventKind.C_TERMINAL_OXT_ADDED) < kinds.index(
        RepairEventKind.HYDROGENS_ADDED
    )
    gly = result.structure.chain_site("A").residues[0]
    assert gly.has_atom_site("OXT")
    assert gly.has_atom_site("HA1") and gly.has_atom_site("HA2")
    assert result.requested_goals_fully_satisfied() is True


@pytest.mark.parametrize("components", [("ALA",), ("GLY", "ALA")])
def test_only_incomplete_residues_need_heavy_repair_before_hydrogenation(
    components: tuple[str, ...],
) -> None:
    residues = tuple(
        build_residue(name, "A", index, ("N", "CA", "C", "O"))
        for index, name in enumerate(components, start=1)
    )
    source = build_structure("missing-cb", (build_chain("A", residues),), bonded=True)
    ala = ResidueId("A", len(components))
    goals = whole_structure_requested_goals(HydrogenCoverageState.COMPLETE)
    plan = plan_workflow_actions(
        source,
        requested_goals=RequestedGoalSet(goals),
        transform_requests=WorkflowTransformRequests(),
    )
    (first,) = plan.transformers
    assert isinstance(first, HeavyAtomCompletionTransformer)
    assert first.scope == ResidueSetScope(residue_ids=(ala,))

    result = process_canonical_structure(source, requested_goals=goals)
    kinds = [event.kind for event in result.repairs]
    assert RepairEventKind.HYDROGENS_ADDED in kinds
    assert kinds.index(RepairEventKind.HEAVY_ATOMS_ADDED) < kinds.index(
        RepairEventKind.HYDROGENS_ADDED
    )
    assert {
        event.residue_id
        for event in result.repairs
        if event.kind is RepairEventKind.HYDROGENS_ADDED
    } == {residue.residue_id for residue in source.chain_site("A").residues}
    repaired = result.structure.chain_site("A").residue(ala)
    assert repaired.has_atom_site("CB") and repaired.has_atom_site("HB1")
    assert result.requested_goals_fully_satisfied() is True


def test_unsupported_residue_blocks_the_goal_but_not_its_supported_neighbor() -> None:
    source = _completion_case("heterogeneous-workflow-partition")
    gly, unknown = source.chain_site("A").residues
    goals = whole_structure_requested_goals(HydrogenCoverageState.COMPLETE)
    plan = plan_workflow_actions(
        source,
        requested_goals=RequestedGoalSet(goals),
        transform_requests=WorkflowTransformRequests(),
    )
    (first,) = plan.transformers
    assert isinstance(first, HydrogenCompletionTransformer)
    assert first.scope == ResidueSetScope(residue_ids=(gly.residue_id,))

    result = process_canonical_structure(source, requested_goals=goals)
    repaired, unchanged = result.structure.chain_site("A").residues
    assert repaired.has_atom_site("HA1") and repaired.has_atom_site("HA2")
    assert unchanged == unknown
    assert any(
        issue.kind is ValidationIssueKind.MISSING_COMPONENT_DEFINITION
        and issue.residue_id == unknown.residue_id
        for issue in result.issues
    )
    assert result.requested_goal_report is not None
    (hydrogen_goal,) = (
        outcome
        for outcome in result.requested_goal_report.outcomes
        if outcome.requested_goal.value is HydrogenCoverageState.COMPLETE
    )
    assert hydrogen_goal.status is RequestedGoalStatus.BLOCKED
    assert hydrogen_goal.blocking_scopes == (
        ResidueSetScope(residue_ids=(unknown.residue_id,)),
    )
