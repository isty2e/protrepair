"""External span-reconstruction workflow action proposal adapters."""

from protrepair.workflow.actions.external_span_reconstruction import (
    ExternalSpanReconstructionTransformer,
)
from protrepair.workflow.planning.action.domain import WorkflowActionDomain
from protrepair.workflow.planning.action.proposals import WorkflowActionProposal


def external_span_reconstruction_proposals(
    domain: WorkflowActionDomain,
) -> tuple[WorkflowActionProposal, ...]:
    """Return explicit donor-span proposals for the active domain."""

    if not domain.planning_context.allows_span_reconstruction():
        return ()

    return tuple(
        WorkflowActionProposal(
            transformer=ExternalSpanReconstructionTransformer(
                reconstruction=reconstruction
            ),
            explicitly_requested=True,
        )
        for reconstruction in domain.transform_requests.external_span_reconstructions
        if any(
            domain.structure.constitution.residue_or_ligand(residue_id) is None
            for residue_id in reconstruction.scope.absent_residue_ids
        )
    )


__all__ = [
    "external_span_reconstruction_proposals",
]
