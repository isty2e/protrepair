"""Proposal fixtures for runtime tests that replace the concrete planner."""

from protrepair.workflow.planning.action.proposals import (
    WorkflowActionProposal,
    WorkflowProposalSelectionMode,
)
from protrepair.workflow.planning.action.registry import WorkflowStateAction


def workflow_proposals(
    transformers: tuple[WorkflowStateAction, ...],
    *,
    selection_mode: WorkflowProposalSelectionMode = (
        WorkflowProposalSelectionMode.REQUIRED
    ),
    explicitly_requested: bool = False,
) -> tuple[WorkflowActionProposal, ...]:
    """Build fixture proposals with explicit selection and request semantics."""
    return tuple(
        WorkflowActionProposal(
            transformer=transformer,
            explicitly_requested=explicitly_requested,
            selection_mode=selection_mode,
        )
        for transformer in transformers
    )
