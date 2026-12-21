"""Stereochemistry-correction workflow action proposal adapters."""

from protrepair.scope import ResidueSetScope
from protrepair.workflow.actions.stereochemistry import (
    StereochemistryCorrectionTransformer,
)
from protrepair.workflow.planning.action.domain import WorkflowActionDomain
from protrepair.workflow.planning.action.proposals import WorkflowActionProposal


def stereochemistry_correction_proposals(
    domain: WorkflowActionDomain,
) -> tuple[WorkflowActionProposal, ...]:
    """Return stereochemistry-correction proposals for the active domain."""

    geometry = domain.geometry
    if geometry is None or not geometry.stereochemistry_candidate_ids:
        return ()

    return (
        WorkflowActionProposal(
            transformer=StereochemistryCorrectionTransformer(
                scope=ResidueSetScope(
                    residue_ids=geometry.stereochemistry_candidate_ids
                )
            ),
        ),
    )


__all__ = [
    "stereochemistry_correction_proposals",
]
