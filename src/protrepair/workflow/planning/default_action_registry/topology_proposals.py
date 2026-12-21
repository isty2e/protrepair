"""Evidence-based topology-resolution workflow proposal adapters."""

from protrepair.scope import ResidueSetScope
from protrepair.state import HydrogenCoverageState, TopologyAvailabilityState
from protrepair.workflow.actions.disulfide_hydrogen import (
    DisulfideHydrogenNormalizationTransformer,
)
from protrepair.workflow.actions.disulfide_topology import (
    DisulfideTopologyResolutionTransformer,
)
from protrepair.workflow.actions.hydrogen_topology import (
    PolymerHydrogenTopologyResolutionTransformer,
)
from protrepair.workflow.actions.retained_non_polymer_topology import (
    RetainedNonPolymerTopologyResolutionTransformer,
)
from protrepair.workflow.planning.action.domain import WorkflowActionDomain
from protrepair.workflow.planning.action.proposals import WorkflowActionProposal
from protrepair.workflow.planning.completion.transformer_candidates import (
    polymer_cap_hydrogen_target_residue_ids,
)


def retained_non_polymer_topology_resolution_proposals(
    domain: WorkflowActionDomain,
) -> tuple[WorkflowActionProposal, ...]:
    """Select topology-only ligand prerequisites from owned readiness facts.

    Parameters
    ----------
    domain : WorkflowActionDomain
        Current chemistry facts and requested completion/refinement goals.

    Returns
    -------
    tuple[WorkflowActionProposal, ...]
        A batch of graph-only edits, or no proposal if none is required.
    """
    whole_structure = (
        domain.requested_goals.requests_whole_structure_hydrogen_population()
    )
    required = domain.explicit_repair.prerequisite_residue_ids()
    selected = tuple(
        fact.residue_id
        for fact in domain.chemistry_readiness_facts.retained_non_polymer_facts
        if (
            whole_structure or (fact.linked_cap is None and fact.residue_id in required)
        )
        and fact.requires_topology_resolution(for_hydrogen_goal=whole_structure)
    )
    if not selected:
        return ()
    return (
        WorkflowActionProposal(
            transformer=RetainedNonPolymerTopologyResolutionTransformer(
                scope=ResidueSetScope(residue_ids=selected)
            ),
        ),
    )


def polymer_hydrogen_topology_resolution_proposals(
    domain: WorkflowActionDomain,
) -> tuple[WorkflowActionProposal, ...]:
    """Propose topology-only repair for complete H inventories with missing bonds.

    Parameters
    ----------
    domain : WorkflowActionDomain
        Assessed structure, chemistry, goals, and active component library.

    Returns
    -------
    tuple[WorkflowActionProposal, ...]
        One batch of supported fixed-H edits, or no proposal. Missing H atoms and
        unrealized coupled sites remain owned by hydrogen completion, which also
        resolves present fixed-H bonds.
    """
    if not domain.hydrogen_preparation_is_requested():
        return ()
    whole_structure = (
        domain.requested_goals.requests_whole_structure_hydrogen_population()
    )
    required = domain.explicit_repair.prerequisite_residue_ids()
    cap_targets = polymer_cap_hydrogen_target_residue_ids(
        domain.chemistry_readiness_facts,
        whole_structure=whole_structure,
        required_residue_ids=required,
    )
    pending_caps = [
        fact.residue_id
        for fact in domain.chemistry_readiness_facts.residue_facts
        if fact.residue_id in cap_targets
        and fact.linked_cap is not None
        and fact.linked_cap.heavy_bond_updates
    ]
    candidates = tuple(
        fact.residue_id
        for fact in domain.chemistry_readiness_facts.residue_facts
        if (whole_structure or fact.residue_id in required)
        and fact.linked_cap is None
        and fact.hydrogen_coverage_state is HydrogenCoverageState.COMPLETE
        and not fact.requires_microstate_realization()
        and fact.hydrogen_topology_availability_state
        is TopologyAvailabilityState.ABSENT
    )
    if not (candidates or pending_caps):
        return ()
    prepared = domain.observed_preparation
    selected = pending_caps
    for residue_id in candidates:
        try:
            if prepared.fixed_hydrogen_topology_updates(residue_id):
                selected.append(residue_id)
        except ValueError:
            continue
    if not selected:
        return ()
    return (
        WorkflowActionProposal(
            transformer=PolymerHydrogenTopologyResolutionTransformer(
                scope=ResidueSetScope(residue_ids=tuple(selected))
            ),
        ),
    )


def disulfide_hydrogen_normalization_proposals(
    domain: WorkflowActionDomain,
) -> tuple[WorkflowActionProposal, ...]:
    """Return one atomic proposal for all forbidden disulfide hydrogens."""

    if not domain.disulfide_hydrogen_facts.has_contradictions():
        return ()

    return (
        WorkflowActionProposal(
            transformer=DisulfideHydrogenNormalizationTransformer(
                forbidden_hydrogen_atom_refs=(
                    domain.disulfide_hydrogen_facts.forbidden_hydrogen_atom_refs()
                )
            ),
        ),
    )


def disulfide_topology_resolution_proposals(
    domain: WorkflowActionDomain,
) -> tuple[WorkflowActionProposal, ...]:
    """Return one atomic proposal for all independent likely disulfides."""

    if not domain.disulfide_topology_facts.has_promotable_candidates():
        return ()

    return (
        WorkflowActionProposal(
            transformer=DisulfideTopologyResolutionTransformer(
                candidates=domain.disulfide_topology_facts.promotable_candidates,
                source_atom_ref_pairs=domain.disulfide_topology_facts.source_atom_ref_pairs,
            ),
        ),
    )


__all__ = [
    "disulfide_hydrogen_normalization_proposals",
    "disulfide_topology_resolution_proposals",
    "polymer_hydrogen_topology_resolution_proposals",
    "retained_non_polymer_topology_resolution_proposals",
]
