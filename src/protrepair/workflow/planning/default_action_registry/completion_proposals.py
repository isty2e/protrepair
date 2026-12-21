"""Completion-family workflow action proposal adapters."""

from protrepair.chemistry.microstate.bound_protonation import active_site_protonations
from protrepair.chemistry.microstate.requested_sites import RequestedSiteAssessment
from protrepair.scope import ResidueSetScope
from protrepair.transformer.completion.hydrogen.protonation import (
    histidine_microstate_requests,
    normalize_histidine_protonation_request,
)
from protrepair.workflow.actions.heavy_completion import HeavyAtomCompletionTransformer
from protrepair.workflow.actions.hydrogen_completion import (
    HydrogenCompletionTransformer,
)
from protrepair.workflow.actions.retained_non_polymer_hydrogen_completion import (
    RetainedNonPolymerHydrogenCompletionTransformer,
)
from protrepair.workflow.actions.site_protonation import SiteProtonationTransformer
from protrepair.workflow.planning.action.domain import WorkflowActionDomain
from protrepair.workflow.planning.action.proposals import (
    WorkflowActionProposal,
    WorkflowProposalSelectionMode,
)
from protrepair.workflow.planning.completion.transformer_candidates import (
    heavy_completion_targets,
    hydrogen_completion_targets,
)


def site_protonation_proposals(
    domain: WorkflowActionDomain,
) -> tuple[WorkflowActionProposal, ...]:
    if not domain.transform_requests.site_protonations:
        return ()
    binding = active_site_protonations()
    if binding is None:
        return ()
    context = domain.observed_preparation.context
    return tuple(
        WorkflowActionProposal(
            transformer=SiteProtonationTransformer(request),
            selection_mode=WorkflowProposalSelectionMode.QUALITY_ALTERNATIVE,
        )
        for request in binding.requests.values()
        if RequestedSiteAssessment.observe(
            binding, context, domain.component_library, request
        ).requires_commit()
    )


def heavy_atom_completion_proposals(
    domain: WorkflowActionDomain,
) -> tuple[WorkflowActionProposal, ...]:
    """Return concrete heavy-completion proposals for the active domain."""

    if not domain.requires_atom_completion():
        return ()
    selected = heavy_completion_targets(
        domain.chemistry_observation,
        requested_goals=domain.requested_goals,
        required_residue_ids=domain.explicit_repair.prerequisite_residue_ids(),
    )
    if not selected:
        return ()
    return (
        WorkflowActionProposal(
            transformer=HeavyAtomCompletionTransformer.from_completion_scope(
                ResidueSetScope(residue_ids=selected)
            )
        ),
    )


def hydrogen_completion_proposals(
    domain: WorkflowActionDomain,
) -> tuple[WorkflowActionProposal, ...]:
    """Plan H writes only after the caller requests preparation."""

    if not domain.hydrogen_preparation_is_requested():
        return ()
    request = normalize_histidine_protonation_request(
        domain.transform_requests.histidine_protonation_request()
    )
    preparation = domain.observed_preparation.for_inputs(
        domain.structure,
        domain.component_library,
        requests=histidine_microstate_requests(domain.structure, request),
    )
    selected = hydrogen_completion_targets(
        domain.chemistry_readiness_facts,
        preparation=preparation,
        whole_structure=domain.requested_goals.requests_whole_structure_hydrogen_population(),
        required_residue_ids=domain.explicit_repair.prerequisite_residue_ids(),
    )
    if not selected:
        return ()
    return (
        WorkflowActionProposal(
            transformer=HydrogenCompletionTransformer.from_completion_scope(
                ResidueSetScope(residue_ids=selected)
            )
        ),
    )


def retained_non_polymer_hydrogen_completion_proposals(
    domain: WorkflowActionDomain,
) -> tuple[WorkflowActionProposal, ...]:
    """Offer one retained-component batch for a whole-structure H goal."""

    if not domain.requested_goals.requests_whole_structure_hydrogen_population():
        return ()
    selected = tuple(
        fact.residue_id
        for fact in domain.chemistry_readiness_facts.retained_non_polymer_facts
        if fact.requires_hydrogen_completion(for_hydrogen_goal=True)
    )
    if not selected:
        return ()
    return (
        WorkflowActionProposal(
            transformer=RetainedNonPolymerHydrogenCompletionTransformer.from_completion_scope(
                ResidueSetScope(residue_ids=selected)
            )
        ),
    )


__all__ = [
    "heavy_atom_completion_proposals",
    "hydrogen_completion_proposals",
    "retained_non_polymer_hydrogen_completion_proposals",
    "site_protonation_proposals",
]
