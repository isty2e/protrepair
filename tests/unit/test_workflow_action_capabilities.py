"""Goal support and proposal selection use the same active registry."""

from dataclasses import replace

import pytest
from tests.support.correction_state_fixtures import (
    build_chain,
    build_residue,
    build_structure,
)
from tests.support.request_builders import (
    heavy_atom_completion_goals,
    whole_structure_requested_goals,
)

from protrepair.scope import ResidueBoundaryScope, ResidueBoundarySide
from protrepair.state import (
    HydrogenCoverageState,
    OxtPresenceState,
    SidechainHeavyAtomCompletenessState,
)
from protrepair.structure.labels import ResidueId
from protrepair.transformer.packing import PackingScope, PackingSpec
from protrepair.workflow.actions import (
    CommittedPackingTransformer,
    HeavyAtomCompletionTransformer,
    TerminalAugmentationTransformer,
)
from protrepair.workflow.contracts import (
    RequestedGoalSet,
    WorkflowTransformRequests,
    requested_process_goal,
)
from protrepair.workflow.planning.assessment.goal_support import (
    unsupported_requested_goals,
)
from protrepair.workflow.planning.capability import WorkflowCapabilityDeficitFamily
from protrepair.workflow.planning.default_action_registry import (
    WORKFLOW_ACTION_REGISTRY,
)
from protrepair.workflow.planning.planner import plan_workflow_actions


def test_completion_and_c_terminal_goals_are_supported() -> None:
    c_terminal_goal = requested_process_goal(
        scope=ResidueBoundaryScope(
            residue_id=ResidueId("A", 10), side=ResidueBoundarySide.C_TERMINUS
        ),
        value=OxtPresenceState.PRESENT,
    )
    capabilities = tuple(entry.capability for entry in WORKFLOW_ACTION_REGISTRY)
    goals = RequestedGoalSet(
        (*heavy_atom_completion_goals(HydrogenCoverageState.COMPLETE), c_terminal_goal)
    )
    assert not unsupported_requested_goals(goals, capabilities=capabilities)
    terminal = next(
        entry
        for entry in WORKFLOW_ACTION_REGISTRY
        if entry.action_type is TerminalAugmentationTransformer
    )
    assert not terminal.capability.supports_proposition(
        scope=ResidueBoundaryScope(
            residue_id=ResidueId("A", 10), side=ResidueBoundarySide.N_TERMINUS
        ),
        value=OxtPresenceState.PRESENT,
    )


def _plan(registry):
    ala = build_residue("ALA", "A", 1, ("N", "CA", "C", "O"))
    return plan_workflow_actions(
        build_structure("missing-cb", (build_chain("A", (ala,)),), bonded=True),
        requested_goals=RequestedGoalSet(
            whole_structure_requested_goals(
                SidechainHeavyAtomCompletenessState.COMPLETE
            )
        ),
        transform_requests=WorkflowTransformRequests(
            committed_sidechain_packing=PackingSpec(
                backend_name="faspr", scope=PackingScope.FULL
            )
        ),
        action_registry=registry,
    )


def test_custom_registry_controls_goal_support_and_candidate_priority() -> None:
    entries = {entry.action_type: entry for entry in WORKFLOW_ACTION_REGISTRY}
    heavy = entries[HeavyAtomCompletionTransformer]
    packing = entries[CommittedPackingTransformer]
    ordinary = _plan((heavy, packing))
    assert not ordinary.unsupported_requested_goals
    assert isinstance(ordinary.transformers[0], HeavyAtomCompletionTransformer)

    # Keep both factories and their order. Only the declared effects change.
    custom = _plan(
        (
            replace(heavy, capability=replace(heavy.capability, supported_goals=())),
            replace(
                packing,
                capability=replace(
                    packing.capability,
                    reducible_deficit_families=(
                        WorkflowCapabilityDeficitFamily.COVERAGE_GAP,
                    ),
                ),
            ),
        )
    )
    assert custom.unsupported_requested_goals == whole_structure_requested_goals(
        SidechainHeavyAtomCompletenessState.COMPLETE
    )
    assert isinstance(custom.transformers[0], CommittedPackingTransformer)
    assert not custom.proposals[0].allows_parent_retention()


def test_ambiguous_or_misidentified_registrations_fail_before_selection() -> None:
    heavy = next(
        entry
        for entry in WORKFLOW_ACTION_REGISTRY
        if entry.action_type is HeavyAtomCompletionTransformer
    )
    with pytest.raises(ValueError, match="duplicate action family"):
        _plan((heavy, heavy))
    with pytest.raises(ValueError, match="different action family"):
        _plan((replace(heavy, action_type=CommittedPackingTransformer),))
