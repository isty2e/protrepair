"""Concrete-free workflow action registry contracts."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Generic, TypeAlias, TypeVar

from protrepair.workflow.planning.action.proposals import (
    WorkflowActionProposal,
    WorkflowExecutableAction,
    WorkflowProposalAction,
)
from protrepair.workflow.planning.capability import WorkflowActionCapability

DomainT = TypeVar("DomainT")

WorkflowStateAction: TypeAlias = WorkflowExecutableAction
WorkflowStateActionType: TypeAlias = type[WorkflowProposalAction]
ActionCapabilities: TypeAlias = Mapping[
    WorkflowStateActionType, WorkflowActionCapability
]


@dataclass(frozen=True, slots=True)
class WorkflowActionRegistryEntry(Generic[DomainT]):
    """Registry entry pairing one action family with planning adapters."""

    action_type: WorkflowStateActionType
    capability: WorkflowActionCapability
    proposals_for_domain: Callable[[DomainT], tuple[WorkflowActionProposal, ...]]

    def proposals(self, domain: DomainT) -> tuple[WorkflowActionProposal, ...]:
        """Offer only actions in the registered family, in factory order."""

        proposals = self.proposals_for_domain(domain)
        if any(
            p.transformer.proposal_family() is not self.action_type for p in proposals
        ):
            raise ValueError("proposal belongs to a different action family")
        return proposals


def action_registry_capabilities(
    registry: tuple[WorkflowActionRegistryEntry[DomainT], ...],
) -> ActionCapabilities:
    """Use a single capability per family for support, ranking and adoption."""

    capabilities = {entry.action_type: entry.capability for entry in registry}
    if len(capabilities) != len(registry):
        raise ValueError("duplicate action family in workflow registry")
    return capabilities
