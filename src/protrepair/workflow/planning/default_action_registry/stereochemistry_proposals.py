"""Stereochemistry-correction workflow action proposal adapters."""

from protrepair.scope import ResidueSetScope
from protrepair.workflow.actions.stereochemistry import (
    StereochemistryCorrectionTransformer,
)
from protrepair.workflow.planning.action.domain import WorkflowActionDomain
from protrepair.workflow.planning.action.proposals import WorkflowActionProposal
from protrepair.workflow.planning.default_action_registry.capabilities import (
    STEREOCHEMISTRY_CORRECTION_CAPABILITY,
)


def stereochemistry_correction_is_admissible(domain: WorkflowActionDomain) -> bool:
    """Return whether stereochemistry correction is admissible."""

    facts = domain.intrinsic_geometry_facts
    return facts is not None and bool(facts.stereochemistry_candidate_ids)


def stereochemistry_correction_proposals(
    domain: WorkflowActionDomain,
) -> tuple[WorkflowActionProposal, ...]:
    """Return stereochemistry-correction proposals for the active domain."""

    facts = domain.intrinsic_geometry_facts
    if facts is None or not facts.stereochemistry_candidate_ids:
        return ()

    return (
        WorkflowActionProposal(
            transformer=StereochemistryCorrectionTransformer(
                scope=ResidueSetScope(residue_ids=facts.stereochemistry_candidate_ids)
            ),
            capability=STEREOCHEMISTRY_CORRECTION_CAPABILITY,
        ),
    )


__all__ = [
    "stereochemistry_correction_is_admissible",
    "stereochemistry_correction_proposals",
]
