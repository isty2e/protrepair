"""Primitive heavy-atom completion over direct atom transforms."""

from collections.abc import Iterator
from dataclasses import dataclass

from protrepair.chemistry import (
    ComponentLibrary,
    IdealGeometryHeavyAtomSemantics,
    build_default_component_library,
)
from protrepair.chemistry.component.topology import (
    template_resolved_topology_bonds_for_new_atoms,
)
from protrepair.diagnostics.component_support import (
    diagnose_component_support,
    missing_component_definition_issue,
    unsupported_template_repair_issue,
)
from protrepair.diagnostics.events import RepairEvent, ValidationIssue
from protrepair.diagnostics.kinds import (
    IssueSeverity,
    RepairEventKind,
    ValidationIssueKind,
)
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.backbone_availability import eligible_geometry_targets
from protrepair.structure.constitution import ChainSite, StructureConstitution
from protrepair.structure.geometry import StructureGeometry
from protrepair.structure.labels import ResidueId
from protrepair.structure.slots import ChainIndex, ResidueIndex
from protrepair.structure.snapshot import ProteinStructureSnapshot
from protrepair.structure.topology import AtomTopology, StructureTopology
from protrepair.transformer.completion.atom.graft import ReferenceAtomGraftTransformer
from protrepair.transformer.completion.atom.internal_coordinates import (
    InternalCoordinatePlacementTransformer,
)
from protrepair.transformer.completion.atom.outcome import GeometryPlacementOutcome
from protrepair.transformer.completion.atom.rigid_frame import (
    RigidFramePlacementTransformer,
)
from protrepair.transformer.completion.atom.terminal import (
    TerminalAtomPlacementTransformer,
)
from protrepair.transformer.completion.diagnostics import (
    skipped_geometry_placement_issue,
)
from protrepair.transformer.completion.fragment_matching import match_residue_fragment
from protrepair.transformer.completion.heavy.orphan_fragments import (
    applicable_fragment_policy,
    prepare_residue_for_fragment_repair,
)
from protrepair.transformer.completion.heavy.placement import select_heavy_placement
from protrepair.transformer.completion.heavy.policy import (
    allows_refinement_gated_component_repair,
    should_add_terminal_oxt,
)
from protrepair.transformer.completion.heavy.reconstruction import (
    build_component_reconstruction_plan,
)
from protrepair.transformer.completion.normalization import (
    normalize_completion_atom_names,
    normalize_residue_inputs,
    normalized_reference_residue_by_id,
)
from protrepair.transformer.completion.policies import OrphanFragmentPolicy
from protrepair.transformer.completion.shared.domain import (
    CompletionResiduePayload,
    ResidueBackboneNeighborhood,
    ResidueCompletionSite,
    resolve_completion_residue_payload,
)
from protrepair.transformer.completion.targets import (
    BACKBONE_ATOM_NAMES,
    missing_atoms_for_completion,
)
from protrepair.transformer.context import ProteinTransformationContext
from protrepair.transformer.refinement.directive import RepairLocalRefinementDirective
from protrepair.transformer.result import TransformationResult


@dataclass(frozen=True, slots=True)
class _ChainHeavyRepairStageResult:
    """One chain-local heavy-completion stage result."""

    chain_id: str
    residues: tuple[CompletionResiduePayload, ...]
    repairs: tuple[RepairEvent, ...]
    issues: tuple[ValidationIssue, ...]


def repair_heavy_atoms_core(
    structure: ProteinStructure,
    component_library: ComponentLibrary | None = None,
    reference_structure: ProteinStructure | None = None,
    *,
    augment_c_terminal_oxt: bool = True,
    target_residue_ids: frozenset[ResidueId] | None = None,
    orphan_fragment_policy: OrphanFragmentPolicy = OrphanFragmentPolicy.REBUILD,
    local_refinement: RepairLocalRefinementDirective | None = None,
) -> TransformationResult:
    """Return heavy placements compatible with the current fixed hydrogen poses."""

    return stage_heavy_atoms(
        structure,
        component_library=component_library or build_default_component_library(),
        reference_structure=reference_structure,
        augment_c_terminal_oxt=augment_c_terminal_oxt,
        target_residue_ids=target_residue_ids,
        orphan_fragment_policy=orphan_fragment_policy,
        local_refinement=local_refinement,
        fixed_hydrogens=True,
    )


def stage_heavy_atoms(
    structure: ProteinStructure,
    *,
    component_library: ComponentLibrary,
    reference_structure: ProteinStructure | None,
    augment_c_terminal_oxt: bool,
    target_residue_ids: frozenset[ResidueId] | None,
    orphan_fragment_policy: OrphanFragmentPolicy,
    local_refinement: RepairLocalRefinementDirective | None,
    fixed_hydrogens: bool,
) -> TransformationResult:
    """Build a trial for standalone heavy repair or coupled hydrogen preparation.

    Parameters
    ----------
    structure : ProteinStructure
        Current carrier including H/D/T and external connections.
    component_library : ComponentLibrary
        Active chemical definitions.
    reference_structure : ProteinStructure or None
        Optional donor of heavy coordinates.
    augment_c_terminal_oxt : bool
        Include eligible terminal oxygen placements.
    target_residue_ids : frozenset of ResidueId or None
        Selected polymer residues, or all residues.
    orphan_fragment_policy : OrphanFragmentPolicy
        Requested handling of disconnected heavy fragments.
    local_refinement : RepairLocalRefinementDirective or None
        Authority for refinement-gated components.
    fixed_hydrogens : bool
        Only joint H preparation may defer checks until H placement.

    Returns
    -------
    TransformationResult
        Staged heavy geometry. Deferred checks must pass before refinement or publication.
    """
    library = component_library
    target_residue_ids = eligible_geometry_targets(structure, target_residue_ids)
    if target_residue_ids == frozenset():
        return TransformationResult(structure=structure, repairs=(), issues=())
    source = normalize_completion_atom_names(structure, library, target_residue_ids)
    stripped_reference_structure = (
        None
        if reference_structure is None
        else (
            reference_structure.without_hydrogens()
            if target_residue_ids is None
            else reference_structure.without_hydrogens_in_residues(target_residue_ids)
        )
    )
    repaired_chain_results: list[_ChainHeavyRepairStageResult] = []
    repairs: list[RepairEvent] = []
    issues: list[ValidationIssue] = []

    for chain_offset, chain_site in enumerate(source.constitution.chains):
        chain_result = _repair_heavy_atom_chain(
            chain_id=chain_site.chain_id,
            chain_residue_indices=(
                source.constitution.residue_indices_for_chain_index(
                    ChainIndex(chain_offset)
                )
            ),
            source_structure=source,
            reference_structure=stripped_reference_structure,
            component_library=library,
            augment_c_terminal_oxt=augment_c_terminal_oxt,
            target_residue_ids=target_residue_ids,
            orphan_fragment_policy=orphan_fragment_policy,
            local_refinement=local_refinement,
            fixed_hydrogens=fixed_hydrogens,
        )
        repaired_chain_results.append(chain_result)
        repairs.extend(chain_result.repairs)
        issues.extend(chain_result.issues)

    repaired_structure = _structure_from_repaired_chain_results(
        source_structure=source,
        chain_results=tuple(repaired_chain_results),
        component_library=library,
    )
    return TransformationResult(
        structure=repaired_structure,
        repairs=tuple(repairs),
        issues=tuple(issues),
    ).checked_against_stationary_waters(structure, library)


def _is_targeted_residue(
    residue_id: ResidueId,
    *,
    target_residue_ids: frozenset[ResidueId] | None,
) -> bool:
    """Return whether one residue is in the active workflow-stage scope."""

    return target_residue_ids is None or residue_id in target_residue_ids


def _chain_snapshot(
    *,
    chain_id: str,
    chain_residues: tuple[CompletionResiduePayload, ...],
    source_structure: ProteinStructure,
) -> ProteinStructureSnapshot:
    """Return one chain-local snapshot for residue-local completion transforms."""

    chain_constitution = ChainSite(
        chain_id=chain_id,
        residues=tuple(residue.residue_site for residue in chain_residues),
    )
    chain_structure_constitution = StructureConstitution(
        chains=(chain_constitution,), ligands=(), waters=()
    )
    chain_geometry = StructureGeometry(
        constitution=chain_structure_constitution,
        atom_geometries=tuple(
            residue.atom_geometry(atom.name)
            for residue in chain_residues
            for atom in residue.atom_sites
        ),
    )
    chain_topology = StructureTopology(
        constitution=chain_structure_constitution,
        atom_topologies=tuple(
            (
                None
                if formal_charge is None
                else AtomTopology(formal_charge=formal_charge)
            )
            for residue in chain_residues
            for atom_site in residue.residue_site.atom_sites
            for formal_charge in (
                dict(residue.formal_charge_by_atom_name).get(atom_site.name),
            )
        ),
        bonds=source_structure.topology.bonds_for_constitution(
            source_constitution=source_structure.constitution,
            target_constitution=chain_structure_constitution,
        ),
    )
    return ProteinStructureSnapshot.from_structure(
        ProteinStructure.from_payload(
            constitution=chain_structure_constitution,
            geometry=chain_geometry,
            topology=chain_topology,
            polymer_blueprint=(
                None
                if source_structure.polymer_blueprint is None
                else source_structure.polymer_blueprint.select_chains((chain_id,))
            ),
            provenance=source_structure.provenance,
        )
    )


def _structure_from_repaired_chain_results(
    *,
    source_structure: ProteinStructure,
    chain_results: tuple[_ChainHeavyRepairStageResult, ...],
    component_library: ComponentLibrary,
) -> ProteinStructure:
    """Return one structure rebuilt from repaired chain residue payload."""

    repaired_chain_result_by_id = {
        chain_result.chain_id: chain_result for chain_result in chain_results
    }
    repaired_chain_sites: list[ChainSite] = []
    updated_residue_entries_by_index: list[
        tuple[CompletionResiduePayload, tuple[tuple[str, int | None], ...]]
    ] = []

    for source_chain_site in source_structure.constitution.chains:
        chain_result = repaired_chain_result_by_id[source_chain_site.chain_id]
        repaired_chain_sites.append(
            ChainSite(
                chain_id=chain_result.chain_id,
                residues=tuple(
                    residue.residue_site for residue in chain_result.residues
                ),
            )
        )
        updated_residue_entries_by_index.extend(
            (residue, residue.formal_charge_by_atom_name)
            for residue in chain_result.residues
        )

    updated_constitution = source_structure.constitution.with_chains(
        repaired_chain_sites
    )
    updated_residue_entries_by_index.extend(
        (
            CompletionResiduePayload(
                residue_site=ligand_site,
                residue_geometry=source_structure.residue_geometry(
                    source_structure.constitution.residue_index(ligand_site.residue_id)
                ),
                formal_charge_by_atom_name=(
                    source_structure.residue_formal_charge_by_atom_name(
                        source_structure.constitution.residue_index(
                            ligand_site.residue_id
                        )
                    )
                ),
            ),
            source_structure.residue_formal_charge_by_atom_name(
                source_structure.constitution.residue_index(ligand_site.residue_id)
            ),
        )
        for ligand_site in (
            *source_structure.constitution.ligands,
            *source_structure.constitution.waters,
        )
    )
    preserved_bonds = source_structure.topology.bonds_for_constitution(
        source_constitution=source_structure.constitution,
        target_constitution=updated_constitution,
    )
    repaired_atom_bonds = template_resolved_topology_bonds_for_new_atoms(
        source_constitution=source_structure.constitution,
        target_constitution=updated_constitution,
        component_library=component_library,
    )
    return ProteinStructure.from_payload(
        constitution=updated_constitution,
        geometry=StructureGeometry(
            constitution=updated_constitution,
            atom_geometries=tuple(
                residue.residue_geometry.atom_geometry(atom_site.name)
                for residue, _formal_charge_payload in updated_residue_entries_by_index
                for atom_site in residue.residue_site.atom_sites
            ),
        ),
        topology=StructureTopology(
            constitution=updated_constitution,
            atom_topologies=tuple(
                (
                    None
                    if formal_charge is None
                    else AtomTopology(formal_charge=formal_charge)
                )
                for residue, formal_charge_payload in updated_residue_entries_by_index
                for atom_site in residue.residue_site.atom_sites
                for formal_charge in (dict(formal_charge_payload).get(atom_site.name),)
            ),
            bonds=(*preserved_bonds, *repaired_atom_bonds),
        ),
        polymer_blueprint=source_structure.polymer_blueprint,
        provenance=source_structure.provenance.with_polymer_component_changes(
            source_structure.constitution,
            updated_constitution,
            {
                repair.residue_id
                for chain in chain_results
                for repair in chain.repairs
                if repair.kind is RepairEventKind.COMPONENT_NORMALIZED
                and repair.residue_id is not None
            },
            replaces_chemistry=False,
        ),
    )


def _repair_heavy_atom_chain(
    *,
    chain_id: str,
    chain_residue_indices: tuple[ResidueIndex, ...],
    source_structure: ProteinStructure,
    reference_structure: ProteinStructure | None,
    component_library: ComponentLibrary,
    augment_c_terminal_oxt: bool,
    target_residue_ids: frozenset[ResidueId] | None,
    orphan_fragment_policy: OrphanFragmentPolicy,
    local_refinement: RepairLocalRefinementDirective | None,
    fixed_hydrogens: bool,
) -> _ChainHeavyRepairStageResult:
    """Execute the chain-local heavy-completion stage for one chain."""

    normalized_residues: list[CompletionResiduePayload] = []
    repairs: list[RepairEvent] = []
    issues: list[ValidationIssue] = []

    for residue_index in chain_residue_indices:
        source_residue_site = source_structure.constitution.residue_site_at(
            residue_index
        )
        source_residue_geometry = source_structure.residue_geometry(residue_index)
        residue = CompletionResiduePayload(
            residue_site=source_residue_site,
            residue_geometry=source_residue_geometry,
            formal_charge_by_atom_name=(
                source_structure.residue_formal_charge_by_atom_name(residue_index)
            ),
        )
        if not _is_targeted_residue(
            residue.residue_id,
            target_residue_ids=target_residue_ids,
        ):
            normalized_residues.append(residue)
            continue

        normalized_residue, normalization_details = normalize_residue_inputs(
            residue,
            component_library,
        )
        if normalization_details is not None:
            repairs.append(
                RepairEvent.for_residue(
                    kind=RepairEventKind.COMPONENT_NORMALIZED,
                    residue_id=residue.residue_id,
                    component_id=normalized_residue.component_id,
                    atom_names=(),
                    details=normalization_details,
                )
            )
        normalized_residues.append(normalized_residue)

    reference_residue_by_id = normalized_reference_residue_by_id(
        reference_structure,
        chain_id=chain_id,
        component_library=component_library,
    )
    working_snapshot = _chain_snapshot(
        chain_id=chain_id,
        chain_residues=tuple(normalized_residues),
        source_structure=source_structure,
    )

    for residue_index_value in range(len(normalized_residues)):
        residue_index = ResidueIndex(residue_index_value)
        current_residue = resolve_completion_residue_payload(
            working_snapshot,
            residue_index,
        )
        assert current_residue is not None
        if not _is_targeted_residue(
            current_residue.residue_id,
            target_residue_ids=target_residue_ids,
        ):
            continue

        template = component_library.get(current_residue.component_id)
        if template is None:
            diagnosis = diagnose_component_support(
                current_residue.component_id,
                component_library,
            )
            issues.append(
                missing_component_definition_issue(
                    current_residue.residue_site,
                    diagnosis=diagnosis,
                    action="leaving residue unchanged",
                )
            )
            continue

        fragment_match = match_residue_fragment(
            current_residue,
            template,
            exclude_atom_names=frozenset({"OXT"}),
        )
        policy = applicable_fragment_policy(
            source_structure, fragment_match, orphan_fragment_policy
        )
        prepared_residue = prepare_residue_for_fragment_repair(
            current_residue,
            fragment_match=fragment_match,
            orphan_fragment_policy=policy,
        )
        missing_atom_names = missing_atoms_for_completion(
            prepared_residue.residue_site,
            template,
        )
        if not missing_atom_names:
            continue
        if any(name in BACKBONE_ATOM_NAMES for name in missing_atom_names):
            issues.append(
                ValidationIssue.for_residue(
                    kind=ValidationIssueKind.INVALID_BACKBONE,
                    severity=IssueSeverity.ERROR,
                    message=(
                        f"{prepared_residue.residue_id.display_token()} "
                        "is missing required backbone atoms and cannot be repaired"
                    ),
                    residue_id=prepared_residue.residue_id,
                )
            )
            continue

        site = ResidueCompletionSite(
            residue_index=residue_index,
            template=template,
            original_payload=current_residue,
            reference_payload=reference_residue_by_id.get(current_residue.residue_id),
            neighborhood=ResidueBackboneNeighborhood.from_linear_residue_slots(
                residue_index, residue_count=len(normalized_residues)
            ),
        )
        # Pruning and reference grafts belong to the trial, not the next residue's input.
        pruned = prepared_residue != current_residue
        hydrogens = tuple(
            a.name for a in prepared_residue.atom_sites if a.is_hydrogen()
        )
        if hydrogens:
            prepared_residue = prepared_residue.without_atom_sites(hydrogens)
        trial = (
            site.replace_residue(working_snapshot, prepared_residue)
            if pruned or hydrogens
            else working_snapshot
        )
        proposals = _heavy_atom_proposals(
            site,
            trial,
            prepared_residue=prepared_residue,
            component_library=component_library,
            orphan_fragment_policy=policy,
            local_refinement=local_refinement,
        )
        outcome = select_heavy_placement(
            site,
            proposals,
            original=working_snapshot,
            source=source_structure,
            fragment_match=fragment_match,
            target_atom_names=missing_atom_names,
            pruned=pruned,
            orphan_fragment_policy=policy,
            component_library=component_library,
            fixed_hydrogens=fixed_hydrogens,
        )
        if outcome is None:
            issues.append(
                unsupported_template_repair_issue(
                    current_residue.residue_site,
                    diagnosis=diagnose_component_support(
                        current_residue.component_id, component_library
                    ),
                )
            )
            continue

        working_snapshot = outcome.snapshot
        repaired = site.payload(working_snapshot)
        assert repaired is not None

        added_atom_names = _added_atom_names(
            repaired, original_atom_name_set=frozenset(current_residue.atom_names())
        )
        if added_atom_names:
            repairs.append(
                RepairEvent.for_residue(
                    kind=RepairEventKind.HEAVY_ATOMS_ADDED,
                    residue_id=repaired.residue_id,
                    component_id=repaired.component_id,
                    atom_names=added_atom_names,
                )
            )
        if outcome.has_skipped_atoms():
            assert outcome.failure_reason is not None
            issues.append(
                skipped_geometry_placement_issue(
                    repaired,
                    atom_names=outcome.skipped_atom_names,
                    reason=outcome.failure_reason,
                )
            )

    repaired_residues = _chain_residue_payloads_from_snapshot(
        working_snapshot,
        residue_count=len(normalized_residues),
    )
    if (
        augment_c_terminal_oxt
        and repaired_residues
        and should_add_terminal_oxt(
            repaired_residues[-1].residue_site,
            structure=source_structure,
            component_library=component_library,
        )
    ):
        terminal_template = component_library.get(repaired_residues[-1].component_id)
        assert terminal_template is not None
        terminal_site = ResidueCompletionSite(
            residue_index=ResidueIndex(len(repaired_residues) - 1),
            template=terminal_template,
            original_payload=repaired_residues[-1],
        )
        terminal_outcome = TerminalAtomPlacementTransformer(
            terminal_site, component_library
        ).placement_outcome(
            ProteinTransformationContext.from_snapshot_atom_input(
                working_snapshot,
                terminal_site.atom_input(working_snapshot),
            )
        )
        repaired_terminal_residue = terminal_site.payload(terminal_outcome.snapshot)
        assert repaired_terminal_residue is not None
        working_snapshot = terminal_outcome.snapshot
        if terminal_outcome.has_skipped_atoms():
            assert terminal_outcome.failure_reason is not None
            issues.append(
                skipped_geometry_placement_issue(
                    repaired_terminal_residue,
                    atom_names=terminal_outcome.skipped_atom_names,
                    reason=terminal_outcome.failure_reason,
                )
            )
        if repaired_terminal_residue.has_atom_site("OXT"):
            repairs.append(
                RepairEvent.for_residue(
                    kind=RepairEventKind.C_TERMINAL_OXT_ADDED,
                    residue_id=repaired_terminal_residue.residue_id,
                    component_id=repaired_terminal_residue.component_id,
                    atom_names=("OXT",),
                )
            )
            repaired_residues = _chain_residue_payloads_from_snapshot(
                working_snapshot,
                residue_count=len(normalized_residues),
            )

    return _ChainHeavyRepairStageResult(
        chain_id=chain_id,
        residues=repaired_residues,
        repairs=tuple(repairs),
        issues=tuple(issues),
    )


def _chain_residue_payloads_from_snapshot(
    snapshot: ProteinStructureSnapshot,
    *,
    residue_count: int,
) -> tuple[CompletionResiduePayload, ...]:
    """Resolve the current chain residue payloads from one working snapshot."""

    payloads: list[CompletionResiduePayload] = []
    for residue_index_value in range(residue_count):
        residue = resolve_completion_residue_payload(
            snapshot,
            ResidueIndex(residue_index_value),
        )
        assert residue is not None
        payloads.append(residue)

    return tuple(payloads)


def _heavy_atom_proposals(
    site: ResidueCompletionSite,
    snapshot: ProteinStructureSnapshot,
    *,
    prepared_residue: CompletionResiduePayload,
    component_library: ComponentLibrary,
    orphan_fragment_policy: OrphanFragmentPolicy,
    local_refinement: RepairLocalRefinementDirective | None,
) -> Iterator[GeometryPlacementOutcome]:
    """Try the guided pose first, then start afresh if it does not fit."""

    if site.template.heavy_atom_semantics is None:
        return

    context = ProteinTransformationContext.from_snapshot_atom_input(
        snapshot, site.atom_input(snapshot)
    )
    graft = ReferenceAtomGraftTransformer(site)
    seeds = (
        (graft.transform(context), snapshot)
        if graft.is_applicable(context)
        else (snapshot,)
    )

    for seed in seeds:
        if not site.missing_atom_names(seed):
            guided = site.payload(seed)
            assert guided is not None
            ordered = guided.reordered(site.template.ordered_atom_names())
            yield GeometryPlacementOutcome(
                seed if ordered == guided else site.replace_residue(seed, ordered)
            )
            continue

        proposal = _complete_from_seed(
            site,
            context
            if seed is snapshot
            else ProteinTransformationContext.from_snapshot_atom_input(
                seed, site.atom_input(seed)
            ),
            prepared_residue=prepared_residue,
            component_library=component_library,
            orphan_fragment_policy=orphan_fragment_policy,
            local_refinement=local_refinement,
        )
        if proposal is not None:
            yield proposal


def _complete_from_seed(
    site: ResidueCompletionSite,
    context: ProteinTransformationContext,
    *,
    prepared_residue: CompletionResiduePayload,
    component_library: ComponentLibrary,
    orphan_fragment_policy: OrphanFragmentPolicy,
    local_refinement: RepairLocalRefinementDirective | None,
) -> GeometryPlacementOutcome | None:
    template = site.template
    semantics = template.heavy_atom_semantics
    if not isinstance(semantics, IdealGeometryHeavyAtomSemantics):
        return InternalCoordinatePlacementTransformer(site).placement_outcome(context)

    if not allows_refinement_gated_component_repair(
        template,
        local_refinement=local_refinement,
        residue_id=prepared_residue.residue_id,
    ):
        return None

    snapshot = context.source_snapshot
    guided = site.payload(snapshot)
    assert guided is not None
    parent_id = template.lineage_parent_component_id
    plan = build_component_reconstruction_plan(
        guided,
        semantics.component,
        template=template,
        parent_template=None if parent_id is None else component_library.get(parent_id),
        orphan_fragment_policy=orphan_fragment_policy,
    )
    directive = plan.rigid_component_placement_directive(
        original_residue=site.original_payload,
        residue=prepared_residue,
        semantics=semantics,
        target_atom_names=site.missing_atom_names(snapshot),
        orphan_fragment_policy=orphan_fragment_policy,
    )
    if directive is None:
        return None

    placement = RigidFramePlacementTransformer(site, directive)
    if not placement.is_applicable(context):
        return None
    return GeometryPlacementOutcome(placement.transform(context))


def _added_atom_names(
    residue: CompletionResiduePayload,
    *,
    original_atom_name_set: frozenset[str],
) -> tuple[str, ...]:
    """Return newly added atom names relative to one original residue."""

    return tuple(
        atom_site.name
        for atom_site in residue.atom_sites
        if atom_site.name not in original_atom_name_set
    )
