"""Residues eligible for independent or coupled completion writes."""

from protrepair.chemistry.microstate.preparation import AminoAcidPreparation
from protrepair.state import HydrogenCoverageState, StructureChemistryReadinessFacts
from protrepair.state.chemistry_observation import StructureChemistryObservation
from protrepair.structure.backbone_availability import unresolved_backbone
from protrepair.structure.labels import ResidueId
from protrepair.workflow.contracts.request import RequestedGoalSet


def polymer_cap_hydrogen_target_residue_ids(
    facts: StructureChemistryReadinessFacts,
    *,
    whole_structure: bool,
    required_residue_ids: tuple[ResidueId, ...],
) -> frozenset[ResidueId]:
    """Limit graph and H writes to the same authorized polymer cap targets."""
    return frozenset(
        fact.residue_id
        for fact in facts.residue_facts
        if fact.linked_cap is not None
        and (
            whole_structure
            or (fact.is_supported() and fact.residue_id in required_residue_ids)
        )
    )


def heavy_completion_targets(
    observation: StructureChemistryObservation,
    *,
    requested_goals: RequestedGoalSet,
    required_residue_ids: tuple[ResidueId, ...],
) -> tuple[ResidueId, ...]:
    """Select supported heavy gaps needed directly or as H or repair prerequisites."""

    backbone = requested_goals.requests_whole_structure_backbone_heavy_atom_completion()
    sidechain = (
        requested_goals.requests_whole_structure_sidechain_heavy_atom_completion()
    )
    hydrogens = requested_goals.requests_whole_structure_hydrogen_population()
    required = frozenset(required_residue_ids)
    selected = []
    coverage, _ = observation.whole_structure_facts()
    for gap in coverage.residue_facts:
        missing_backbone = gap.requires_backbone_completion()
        missing_sidechain = gap.requires_sidechain_completion()
        if not (missing_backbone or missing_sidechain):
            continue
        facts = observation.residue_completion_facts(gap.residue_id)
        if facts.is_supported() and (
            (backbone and missing_backbone)
            or (sidechain and missing_sidechain)
            or (hydrogens and facts.needs_hydrogenation())
            or gap.residue_id in required
        ):
            selected.append(gap.residue_id)
    return tuple(selected)


def hydrogen_completion_targets(
    facts: StructureChemistryReadinessFacts,
    *,
    preparation: AminoAcidPreparation,
    whole_structure: bool,
    required_residue_ids: tuple[ResidueId, ...] = (),
) -> tuple[ResidueId, ...]:
    """Select writable H sites, excluding prerequisites owned by other actions."""

    structure = facts.carrier
    if preparation.context.source is not structure:
        raise ValueError("hydrogen preparation belongs to another structure")
    cap_targets = polymer_cap_hydrogen_target_residue_ids(
        facts,
        whole_structure=whole_structure,
        required_residue_ids=required_residue_ids,
    )
    required = frozenset(required_residue_ids)
    selected: set[ResidueId] = set()
    for fact in facts.residue_facts:
        if unresolved_backbone(structure, fact.residue_id):
            continue
        if (cap := fact.linked_cap) is not None:
            if (
                fact.residue_id in cap_targets
                and cap.link_is_realized()
                and not cap.hydrogens_are_complete()
            ):
                selected.add(fact.residue_id)
            continue
        if not whole_structure and fact.residue_id not in required:
            continue
        residue = structure.constitution.residue_or_ligand(fact.residue_id)
        template = (
            None
            if residue is None
            else preparation.component_library.get(residue.component_id)
        )
        if (
            template is not None
            and template.has_unprepared_hydrogen_reference()
            and fact.hydrogen_coverage_state is HydrogenCoverageState.COMPLETE
        ):
            # Read-only validation does not authorize replacing source chemistry
            # with the preparation defaults of independently supported sites.
            continue
        if (
            not fact.is_supported()
            or fact.heavy_atom_topology_availability_state.is_unavailable()
        ):
            continue
        targets = preparation.targets_for(fact.residue_id)
        if any(target.requires_terminal_oxygen() for target in targets):
            continue
        ordinary_targets = preparation.ordinary_hydrogen_targets_for(fact.residue_id)
        if fact.needs_hydrogenation() or any(
            target.resolution.graph is not None and not target.is_realized()
            for target in ordinary_targets
        ):
            selected.add(fact.residue_id)
        fixed = preparation.fixed_hydrogen_context(fact.residue_id)
        if (
            fixed is not None
            and residue is not None
            and any(
                residue.has_atom_site(name)
                for name in fixed.removable_alcohol_hydrogen_names
            )
        ):
            selected.add(fact.residue_id)
        # Residue-wide coverage also counts H reserved for another writer
        # or proved missing at an unresolved site.
        if (
            fact.residue_id in selected
            and (
                len(ordinary_targets) != len(targets)
                or (fixed is not None and fixed.unresolved_parent_names)
                or any(target.resolution.graph is None for target in targets)
            )
            and not preparation.has_pending_hydrogen_updates(fact.residue_id)
        ):
            selected.discard(fact.residue_id)
    if structure.provenance.withheld_backbone_hydrogens:
        selected.difference_update(
            structure.provenance.withheld_hydrogen_residues(structure.constitution)
        )
    # Defer the partner only if the cap write is allowed by this request.
    selected.difference_update(
        cap.partner.residue_id
        for fact in (
            *facts.residue_facts,
            *facts.retained_non_polymer_facts,
        )
        if (whole_structure or fact.residue_id in cap_targets)
        and (cap := fact.linked_cap) is not None
        and cap.heavy_bond_updates
        and cap.partner is not None
    )
    return tuple(sorted(selected))
