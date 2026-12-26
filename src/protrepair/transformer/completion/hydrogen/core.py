"""Hydrogen materialization with one authority for coupled polymer chemistry."""

from collections import Counter
from math import isfinite

from protrepair.chemistry import (
    ComponentLibrary,
    IdealGeometryHydrogenSemantics,
    build_default_component_library,
)
from protrepair.chemistry.microstate.catalog import PolymerChemicalSite
from protrepair.chemistry.microstate.context import PolymerMicrostateContext
from protrepair.chemistry.microstate.polymer import PolymerMicrostateSite
from protrepair.chemistry.microstate.preparation import (
    AminoAcidPreparation,
    AminoAcidSitePreparation,
)
from protrepair.chemistry.microstate.resolution import MicrostateResolutionStatus
from protrepair.chemistry.polar_contacts import PolarContactChemistry
from protrepair.chemistry.retained_non_polymer.glycosidic import (
    GlycosidicTemplateBinding,
)
from protrepair.diagnostics.component_support import (
    diagnose_component_support,
    missing_component_definition_issue,
    unsupported_hydrogenation_issue,
)
from protrepair.diagnostics.events import RepairEvent, ValidationIssue
from protrepair.diagnostics.kinds import (
    IssueSeverity,
    RepairEventKind,
    ValidationIssueKind,
)
from protrepair.diagnostics.polymer_hydrogen import (
    PendingCapLinkageIssue,
    declared_thiolate_conflict,
    unresolved_fixed_hydrogen_issue,
)
from protrepair.geometry import GeometryPlacementError, Vec3
from protrepair.geometry.placement_vector import normalized_vector_or_none
from protrepair.state.structure_topology import StructureDisulfideHydrogenFacts
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.backbone_availability import (
    active_backbone_availability,
    eligible_geometry_targets,
    unresolved_atom_names,
)
from protrepair.structure.disulfide import disulfide_bonded_cysteine_residue_ids
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.slots import ResidueIndex
from protrepair.structure.topology import (
    BondProvenance,
    BondRelationshipType,
    StructureTopology,
    TopologyBond,
)
from protrepair.transformer.completion.diagnostics import (
    skipped_geometry_placement_issue,
)
from protrepair.transformer.completion.hydrogen.component_patch import (
    generate_component_hydrogen_patch,
)
from protrepair.transformer.completion.hydrogen.domain import (
    HydrogenCompletionEnvironment,
    HydrogenResidueSite,
)
from protrepair.transformer.completion.hydrogen.group_orientation import (
    admit_hydrogen_trial,
)
from protrepair.transformer.completion.hydrogen.linked_caps import (
    place_linked_cap_hydrogens,
)
from protrepair.transformer.completion.hydrogen.microstate import (
    place_polymer_microstate_hydrogens,
)
from protrepair.transformer.completion.hydrogen.protonation import (
    DisabledHistidineProtonationRequest,
    HistidineProtonationRequest,
    histidine_microstate_requests,
    normalize_histidine_protonation_request,
)
from protrepair.transformer.completion.hydrogen.static_patch import (
    generate_hydrogen_patch,
)
from protrepair.transformer.completion.hydrogen.topology import (
    resolve_fixed_hydrogen_topology,
)
from protrepair.transformer.completion.shared.domain import CompletionResiduePayload
from protrepair.transformer.completion.shared.patch import OrderedAtomPatch
from protrepair.transformer.completion.shared.peptide_attachment import (
    RetainedHydrogenConstraints,
)
from protrepair.transformer.completion.targets import require_non_water_hydrogen_targets
from protrepair.transformer.polymer_microstate import (
    MicrostateHydrogenPlacement,
    apply_polymer_microstate_patches,
)
from protrepair.transformer.result import TransformationResult

_NO_NEW_HISTIDINE_REQUEST = DisabledHistidineProtonationRequest()


def materialize_hydrogens_core(
    structure: ProteinStructure,
    component_library: ComponentLibrary | None = None,
    *,
    source_isotope_structure: ProteinStructure | None = None,
    target_residue_ids: frozenset[ResidueId] | None = None,
    histidine_protonation: HistidineProtonationRequest = _NO_NEW_HISTIDINE_REQUEST,
    rebuild_existing: bool = False,
    preparation: AminoAcidPreparation | None = None,
    prefer_mmff_hydrogen_orientations: bool = False,
) -> TransformationResult:
    """Place fixed-template H and atomically realize resolved polymer sites.

    Parameters
    ----------
    structure : ProteinStructure
        Current heavy scaffold. Missing heavy atoms, including OXT, are diagnosed
        rather than manufactured by this hydrogen-only operation.
    component_library : ComponentLibrary or None
        Active component definitions; None selects the default library.
    source_isotope_structure : ProteinStructure or None
        Pre-repair geometry used to detect moved H anchors. Original chemical
        evidence comes from provenance, not this argument.
    target_residue_ids : frozenset[ResidueId] or None
        Polymer residues to change. None selects all polymer residues.
    histidine_protonation : HistidineProtonationRequest
        New ratio selection or no-new-request, normalized at this boundary.
    rebuild_existing : bool
        Regenerate H coordinates while preserving identities and scalars.
        Moved pre-repair anchors also trigger residue-local rebuilding.
    preparation : AminoAcidPreparation or None
        Optional seed. Each stage rebinds it after any snapshot, library or
        request change; a count-compatible older snapshot is not reused.
    prefer_mmff_hydrogen_orientations : bool
        Compare clear turns of newly generated three-H groups by local
        single-point MMFF94s energy, where available.

    Returns
    -------
    TransformationResult
        Complete site graph edits and local diagnostics. Unresolved sites remain
        unchanged; unrelated successful sites are retained.

    Raises
    ------
    TypeError
        A request or rebuilding flag is not a supported value.
    RdkitUnavailableError
        Required native H placement is unavailable.
    """
    require_non_water_hydrogen_targets(structure.constitution, target_residue_ids)
    target_residue_ids = eligible_geometry_targets(structure, target_residue_ids)
    if type(rebuild_existing) is not bool:
        raise TypeError("hydrogen rebuilding must be a bool")
    if type(prefer_mmff_hydrogen_orientations) is not bool:
        raise TypeError("MMFF hydrogen orientation preference must be a bool")
    if target_residue_ids == frozenset():
        return TransformationResult(structure=structure, repairs=(), issues=())
    library = component_library or build_default_component_library()
    request = normalize_histidine_protonation_request(histidine_protonation)
    targets = frozenset(
        residue.residue_id
        for chain in structure.constitution.chains
        for residue in chain.residues
        if target_residue_ids is None or residue.residue_id in target_residue_ids
    )
    if structure.provenance.withheld_backbone_hydrogens:
        targets -= structure.provenance.withheld_hydrogen_residues(
            structure.constitution
        )
    water_baseline = structure
    rebuilding = frozenset(
        residue_id
        for residue_id in targets
        if rebuild_existing
        or _heavy_anchors_changed(structure, source_isotope_structure, residue_id)
    )
    forbidden = tuple(
        atom_ref
        for atom_ref in StructureDisulfideHydrogenFacts.from_structure(
            structure
        ).forbidden_hydrogen_atom_refs()
        if atom_ref.residue_id in targets
    )
    normalized = structure.without_atom_refs(forbidden) if forbidden else structure
    topology_result = resolve_fixed_hydrogen_topology(
        normalized,
        library,
        target_residue_ids=targets,
        observed_preparation=preparation,
    )
    normalized = topology_result.structure
    result = TransformationResult(
        normalized,
        topology_result.repairs,
        topology_result.issues,
    )
    if forbidden:
        result = TransformationResult(
            result.structure,
            (
                *result.repairs,
                *(
                    RepairEvent.for_residue(
                        kind=RepairEventKind.HYDROGENS_REMOVED,
                        residue_id=residue_id,
                        component_id="CYS",
                        atom_names=tuple(
                            ref.atom_name
                            for ref in forbidden
                            if ref.residue_id == residue_id
                        ),
                        details=(
                            "removed thiol H incompatible with canonical "
                            "disulfide topology"
                        ),
                    )
                    for residue_id in sorted({ref.residue_id for ref in forbidden})
                ),
            ),
            result.issues,
        )

    # Carbonyl orders are prerequisites for neighboring amide-H geometry.
    # These immutable staging snapshots never escape to FF or the workflow.
    prepared = preparation
    track_hydrogen_positions = (
        bool(structure.provenance.original_backbone_coordinates)
        or active_backbone_availability() is not None
    )
    settled_hydrogens: dict[AtomRef, MicrostateHydrogenPlacement] = {}
    generated: set[AtomRef] = set()
    for carbonyls in (True, False):
        requests = histidine_microstate_requests(result.structure, request)
        prepared = (
            AminoAcidPreparation(
                PolymerMicrostateContext(result.structure), library, requests=requests
            )
            if prepared is None
            else prepared.for_inputs(result.structure, library, requests=requests)
        )
        patches = []
        repairs = list(result.repairs)
        issues = list(result.issues)
        for residue_id in sorted(targets):
            for target in prepared.ordinary_hydrogen_targets_for(residue_id):
                if (target.site.kind is PolymerChemicalSite.BACKBONE_C) != carbonyls:
                    continue
                try:
                    patch = place_polymer_microstate_hydrogens(
                        target.context,
                        residue_id,
                        target.site,
                        override=target.override,
                        preferences=target.selection_preferences,
                        retain_applied_choice=target.retain_applied_choice,
                        rebuild_existing=residue_id in rebuilding,
                    )
                except GeometryPlacementError as error:
                    issues.append(
                        skipped_geometry_placement_issue(
                            _payload(result.structure, residue_id),
                            atom_names=tuple(
                                atom.name for atom, _ in target.hydrogen_atom_sites()
                            ),
                            reason=str(error),
                        )
                    )
                    continue
                except ValueError as error:
                    issues.append(_site_failure(target, str(error)))
                    continue

                patches.append(patch)
                added = tuple(
                    entry.atom.name
                    for entry in patch.hydrogens
                    if not result.structure.constitution.residue_site_at(
                        result.structure.constitution.residue_index(residue_id)
                    ).has_atom_site(entry.atom.name)
                )
                if added:
                    generated.update(
                        AtomRef(residue_id, entry.atom.name)
                        for entry in patch.hydrogens
                        if entry.generated_position and entry.atom.name in added
                    )
                    repairs.append(
                        RepairEvent.for_residue(
                            kind=RepairEventKind.HYDROGENS_ADDED,
                            residue_id=residue_id,
                            component_id=target.site.template.component_id,
                            atom_names=added,
                        )
                    )
                if not target.is_realized():
                    graph = patch.resolution.graph
                    assert graph is not None and patch.resolution.basis is not None
                    repairs.append(
                        RepairEvent.for_residue(
                            kind=RepairEventKind.POLYMER_MICROSTATE_APPLIED,
                            residue_id=residue_id,
                            component_id=target.site.template.component_id,
                            atom_names=tuple(atom.name for atom in graph.atoms),
                            details=(
                                f"{target.site.kind.value}: "
                                f"{patch.resolution.basis.value}; "
                                + "; ".join(patch.resolution.details)
                            ),
                        )
                    )
        result = TransformationResult(
            structure=apply_polymer_microstate_patches(
                result.structure, tuple(patches)
            ),
            repairs=tuple(repairs),
            issues=tuple(issues),
        )
        if track_hydrogen_positions:
            settled_hydrogens.update(
                (AtomRef(patch.residue_id, entry.atom.name), entry)
                for patch in patches
                for entry in patch.hydrogens
            )

    # Orient fixed H against applied chemistry, not choices that may fail or
    # belong to residues outside the requested mutation scope.
    assert prepared is not None
    prepared = prepared.for_inputs(
        result.structure,
        library,
        requests=histidine_microstate_requests(result.structure, request),
    )
    fixed, new_fixed = _fixed_hydrogens(
        result.structure,
        library,
        prepared,
        targets=targets,
        rebuilding=rebuilding,
        settled_hydrogens=settled_hydrogens,
    )
    generated.update(new_fixed)
    structure = fixed.structure
    repairs = [*result.repairs, *fixed.repairs]
    issues = [*result.issues, *fixed.issues]
    for residue_id in sorted(targets):
        cap = prepared.linked_peptide_cap(residue_id)
        if cap is None or cap.refusal is not None:
            continue
        prepared = prepared.for_inputs(structure, library)
        cap = prepared.linked_peptide_cap(residue_id)
        assert cap is not None
        placed = place_linked_cap_hydrogens(structure, cap, library)
        structure = placed.structure
        repairs.extend(placed.repairs)
        issues.extend(placed.issues)
    return admit_hydrogen_trial(
        water_baseline,
        TransformationResult(structure, tuple(repairs), tuple(issues)),
        {
            ref
            for ref in generated
            if water_baseline.constitution.resolve_atom_index(ref) is None
            and (
                source_isotope_structure is None
                or source_isotope_structure.constitution.resolve_atom_index(ref) is None
            )
        },
        library,
        tuple(prepared.retained_selections.values()),
        prefer_mmff=prefer_mmff_hydrogen_orientations,
    )


def _stationary_hydrogen_positions(
    structure: ProteinStructure,
    prepared: AminoAcidPreparation,
    targets: frozenset[ResidueId],
    rebuilding: frozenset[ResidueId],
    settled: dict[AtomRef, MicrostateHydrogenPlacement],
) -> tuple[Vec3, ...]:
    binding = active_backbone_availability()
    # History scopes the search on a subsequent workflow call. It never supplies an H coordinate.
    residues = {
        record.source_identity.atom_ref.residue_id
        for record in structure.provenance.original_backbone_coordinates
        if not record.element.is_hydrogen()
        and structure.provenance.replacement_for(
            record.source_identity.atom_ref.residue_id
        )
        is None
        and record.source_identity.resolve_index(
            structure.constitution, structure.geometry
        )
        is not None
    }
    if binding is not None:
        for rid in binding.placements:
            placements = binding.placements_for(structure, rid)
            if placements:
                if any(
                    not binding.placement_unresolved(structure, p) for p in placements
                ):
                    residues.add(rid)
                else:
                    residues.discard(rid)

    positions = []
    for rid in sorted(residues):
        idx = structure.constitution.residue_index(rid)
        site = structure.constitution.residue_site_at(idx)
        geometry = structure.residue_geometry(idx)
        pending: set[str] = set()
        unusable = unresolved_atom_names(structure, rid)
        accepted = binding.accepted_position_names(structure, rid) if binding else ()
        for atom in site.atom_sites:
            if not atom.is_hydrogen() or atom.name in unusable:
                continue
            g = geometry.atom_geometry(atom.name)
            entry = settled.get(AtomRef(rid, atom.name))
            if (
                not isfinite(g.occupancy)
                or g.occupancy < 0
                or not all(isfinite(x) for x in g.position)
            ):
                continue
            confirmed = g.occupancy > 0 if entry is None else entry.confirms_position(g)
            if not confirmed and atom.name not in accepted:
                continue
            if entry is not None or rid not in targets:
                positions.append(g.position)
            elif rid not in rebuilding:
                pending.add(atom.name)
        if pending:
            # Only selected existing identities survive the fixed-template stage.
            try:
                identities = prepared.fixed_hydrogen_atom_sites(rid)
            except ValueError:
                continue
            positions.extend(
                geometry.position(atom.name)
                for atom, _ in identities
                if atom.name in pending
            )
    return tuple(positions)


def _fixed_hydrogens(
    structure: ProteinStructure,
    library: ComponentLibrary,
    prepared: AminoAcidPreparation,
    *,
    targets: frozenset[ResidueId],
    rebuilding: frozenset[ResidueId],
    settled_hydrogens: dict[AtomRef, MicrostateHydrogenPlacement],
) -> tuple[TransformationResult, set[AtomRef]]:
    updates = []
    repairs = []
    issues = []
    fixed_bond_refs = []
    disulfides = disulfide_bonded_cysteine_residue_ids(structure)
    polar_chemistry = PolarContactChemistry(
        structure.constitution, structure.topology, library
    )
    stationary_hydrogens = _stationary_hydrogen_positions(
        structure, prepared, targets, rebuilding, settled_hydrogens
    )
    for chain in structure.constitution.chains:
        if not any(residue.residue_id in targets for residue in chain.residues):
            continue
        payloads = tuple(
            _payload(structure, residue.residue_id) for residue in chain.residues
        )
        heavy = tuple(
            payload.without_atom_sites(
                {atom.name for atom in payload.atom_sites if atom.is_hydrogen()}
                | unresolved_atom_names(structure, payload.residue_id)
            )
            for payload in payloads
        )
        templates = tuple(library.get(payload.component_id) for payload in payloads)
        environment = HydrogenCompletionEnvironment.from_payloads(
            heavy,
            templates=templates,
            polar_chemistry=polar_chemistry,
            fixed_hydrogens=stationary_hydrogens,
            disulfide_bonded_residue_ids=disulfides.intersection(
                payload.residue_id for payload in payloads
            ),
        )
        for offset, (payload, template) in enumerate(
            zip(payloads, templates, strict=True)
        ):
            if payload.residue_id not in targets:
                continue
            if prepared.linked_peptide_cap(payload.residue_id) is not None:
                continue
            diagnosis = diagnose_component_support(payload.component_id, library)
            if template is None:
                issues.append(
                    missing_component_definition_issue(
                        payload.residue_site,
                        diagnosis=diagnosis,
                        action="leaving residue unchanged during hydrogenation",
                    )
                )
                continue
            if not template.can_add_hydrogens():
                issues.append(
                    unsupported_hydrogenation_issue(
                        payload.residue_site, diagnosis=diagnosis
                    )
                )
                continue
            isolated_template = template
            fixed_context = prepared.fixed_hydrogen_context(payload.residue_id)
            assert fixed_context is not None
            binding = fixed_context.glycosidic
            template = fixed_context.template
            issue = unresolved_fixed_hydrogen_issue(prepared, payload.residue_id)
            if issue is not None:
                issues.append(issue)
            site_targets = prepared.targets_for(payload.residue_id)
            controlled = frozenset(
                name
                for target in site_targets
                for name in target.controlled_parent_names()
            )
            fixed_template_names = frozenset(
                name
                for name, parent in template.template_hydrogen_anchor_by_name(
                    fixed_context.hydrogen_atom_names()
                ).items()
                if parent not in controlled
            )
            patch = OrderedAtomPatch.from_residue_payload(
                heavy[offset].residue_site,
                residue_geometry=heavy[offset].residue_geometry,
            )
            semantics = template.hydrogen_semantics
            assert semantics is not None
            static_names = fixed_template_names
            if binding is not None and binding.amide_partner is not None:
                static_names = static_names.difference(
                    name
                    for name, parent in template.template_hydrogen_anchor_by_name(
                        template.expected_polymer_hydrogen_atom_names()
                    ).items()
                    if parent == "ND2"
                )
            try:
                fixed_identities = prepared.fixed_hydrogen_atom_sites(
                    payload.residue_id
                )
                named = prepared.context.hydrogen_parents(
                    payload.residue_id,
                    PolymerMicrostateSite(
                        isolated_template, PolymerChemicalSite.SIDECHAIN
                    ),
                )
                if isinstance(semantics, IdealGeometryHydrogenSemantics):
                    generated = generate_component_hydrogen_patch(
                        residue=heavy[offset],
                        patch=patch,
                        semantics=semantics,
                        selected_hydrogen_names=static_names,
                    )
                    if generated is None:
                        raise GeometryPlacementError("insufficient heavy-atom anchors")
                else:
                    generated = generate_hydrogen_patch(
                        site=HydrogenResidueSite(
                            residue_index=ResidueIndex(offset),
                            environment=environment,
                        ),
                        patch=patch,
                        semantics=semantics,
                        selected_hydrogen_names=static_names,
                    )
                if binding is not None and binding.amide_partner is not None:
                    generated = _secondary_amide_patch(
                        structure, payload, binding, generated
                    )
            except (GeometryPlacementError, KeyError, ValueError) as error:
                issues.append(
                    skipped_geometry_placement_issue(
                        payload,
                        atom_names=tuple(sorted(fixed_template_names)),
                        reason=str(error),
                    )
                )
                continue

            candidate = heavy[offset].apply_patch(generated)
            anchors = template.template_hydrogen_anchor_by_name(candidate.atom_names())
            unknown = tuple(
                atom.name
                for atom in candidate.atom_sites
                if atom.is_hydrogen() and atom.name not in anchors
            )
            if unknown:
                issues.append(
                    skipped_geometry_placement_issue(
                        payload,
                        atom_names=unknown,
                        reason="template H placement lacks canonical parent bonds",
                    )
                )
                continue
            generated_by_parent = {}
            for atom in candidate.atom_sites:
                if atom.is_hydrogen() and anchors[atom.name] not in controlled:
                    generated_by_parent.setdefault(anchors[atom.name], []).append(
                        atom.name
                    )
            selected_names = {atom.name for atom, _ in fixed_identities}
            fixed_parents = {parent for _, parent in fixed_identities}
            required_counts = Counter(parent for _, parent in fixed_identities)
            if any(
                len(generated_by_parent.get(parent, ())) < count
                for parent, count in required_counts.items()
            ):
                issues.append(
                    skipped_geometry_placement_issue(
                        payload,
                        atom_names=tuple(sorted(selected_names)),
                        reason="fixed H placement omitted a selected parent inventory",
                    )
                )
                continue
            removable_alcohol_names = tuple(
                name
                for name in fixed_context.removable_alcohol_hydrogen_names
                if payload.has_atom_site(name)
            )
            updated = payload.without_atom_sites(
                {
                    name
                    for name, parent in named.items()
                    if parent in fixed_parents and name not in selected_names
                }
                | set(removable_alcohol_names)
            )
            added = []
            for atom, parent in fixed_identities:
                generated_names = generated_by_parent.get(parent, [])
                generated_name = (
                    atom.name if atom.name in generated_names else generated_names[0]
                )
                generated_names.remove(generated_name)
                fixed_bond_refs.append(
                    (
                        AtomRef(payload.residue_id, parent),
                        AtomRef(payload.residue_id, atom.name),
                    )
                )
                if payload.has_atom_site(atom.name):
                    if payload.residue_id not in rebuilding:
                        continue
                    original_atom = payload.atom_site(atom.name)
                    if not original_atom.is_hydrogen():
                        continue
                    atom = original_atom
                    geometry = payload.atom_geometry(atom.name).with_position(
                        candidate.position(generated_name)
                    )
                else:
                    geometry = candidate.atom_geometry(generated_name)
                    observation = structure.provenance.local_chemistry_observation(
                        payload.residue_id
                    )
                    if observation is not None:
                        source_index = observation.constitution.resolve_atom_index(
                            AtomRef(payload.residue_id, atom.name)
                        )
                        if source_index is not None:
                            geometry = observation.geometry.atom_geometry(
                                source_index
                            ).with_position(geometry.position)
                    added.append(atom.name)
                updated = updated.with_atom_payload(
                    atom,
                    atom_geometry=geometry,
                    formal_charge=payload.formal_charge(atom.name),
                )
            if updated != payload:
                updates.append(
                    (
                        updated.residue_site,
                        updated.residue_geometry,
                        updated.formal_charge_by_atom_name,
                    )
                )
            if added:
                repairs.append(
                    RepairEvent.for_residue(
                        kind=RepairEventKind.HYDROGENS_ADDED,
                        residue_id=payload.residue_id,
                        component_id=payload.component_id,
                        atom_names=tuple(added),
                    )
                )
            if removable_alcohol_names:
                repairs.append(
                    RepairEvent.for_residue(
                        kind=RepairEventKind.HYDROGENS_REMOVED,
                        residue_id=payload.residue_id,
                        component_id=payload.component_id,
                        atom_names=removable_alcohol_names,
                        details=(
                            "removed non-source hydroxyl H incompatible with "
                            "glycosidic alcohol substitution"
                        ),
                    )
                )
    result = (
        structure.with_updated_residue_facets_batch(updates) if updates else structure
    )
    added_bonds = tuple(
        TopologyBond(
            result.constitution.atom_index(parent),
            result.constitution.atom_index(hydrogen),
            relationship_type=BondRelationshipType.COVALENT,
            provenance=BondProvenance.TEMPLATE_RESOLVED,
        )
        for parent, hydrogen in fixed_bond_refs
        if result.topology.bond_between(
            result.constitution.atom_index(parent),
            result.constitution.atom_index(hydrogen),
        )
        is None
    )
    generated = {
        hydrogen
        for _, hydrogen in fixed_bond_refs
        if structure.constitution.resolve_atom_index(hydrogen) is None
    }
    provenance = result.provenance.with_generated_substitution_hydrogens(generated)
    if added_bonds:
        result = ProteinStructure.from_payload(
            constitution=result.constitution,
            geometry=result.geometry,
            topology=StructureTopology(
                constitution=result.constitution,
                atom_topologies=result.topology.atom_topologies,
                bonds=(*result.topology.bonds, *added_bonds),
            ),
            polymer_blueprint=result.polymer_blueprint,
            provenance=provenance,
        )
    elif provenance is not result.provenance:
        result = result.with_provenance(provenance)
    return TransformationResult(result, tuple(repairs), tuple(issues)), generated


def _payload(
    structure: ProteinStructure, residue_id: ResidueId
) -> CompletionResiduePayload:
    index = structure.constitution.residue_index(residue_id)
    return CompletionResiduePayload(
        structure.constitution.residue_site_at(index),
        structure.residue_geometry(index),
        structure.residue_formal_charge_by_atom_name(index),
    )


def incompatible_hydrogen_rebuilds(
    before: ProteinStructure,
    after: ProteinStructure,
    library: ComponentLibrary,
    repairs: tuple[RepairEvent, ...],
) -> dict[ResidueId, ValidationIssue]:
    """Identify staged heavy placements still incompatible with the rebuilt H.

    Parameters
    ----------
    before, after : ProteinStructure
        The input and the complete heavy plus H trial before refinement.
    library : ComponentLibrary
        Chemical definitions used by both stages.
    repairs : tuple of RepairEvent
        Heavy placements in the joint trial.

    Returns
    -------
    dict of ResidueId to ValidationIssue
        Local refusals to retain when discarding the trial.
    """
    failed = {}
    chemistry = None
    for event in repairs:
        rid = event.residue_id
        if event.kind is not RepairEventKind.HEAVY_ATOMS_ADDED or rid is None:
            continue
        original = _payload(before, rid)
        if not any(a.is_hydrogen() for a in original.atom_sites):
            continue
        if chemistry is None:
            chemistry = PolarContactChemistry(
                after.constitution, after.topology, library
            )
        placed = _payload(after, rid)
        changed = frozenset(
            atom.name
            for atom in placed.atom_sites
            if not atom.is_hydrogen()
            and (
                not original.has_atom(atom.name)
                or original.position(atom.name) != placed.position(atom.name)
            )
        )
        constraints = RetainedHydrogenConstraints.bind(
            library.require(placed.component_id), original, placed, chemistry, changed
        )
        regenerated = frozenset(
            name
            for frame in constraints.frames
            for name in frame.hydrogens
            if placed.atom_geometry(name).occupancy <= 0
            and original.position(name) != placed.position(name)
        )
        conflict = constraints.conflict(placed, modeled=regenerated)
        if conflict is not None:
            failed[rid] = skipped_geometry_placement_issue(
                original, atom_names=event.atom_names, reason=conflict
            )
    return failed


def _secondary_amide_patch(
    structure: ProteinStructure,
    payload: CompletionResiduePayload,
    binding: GlycosidicTemplateBinding,
    patch: OrderedAtomPatch,
) -> OrderedAtomPatch:
    partner = binding.amide_partner
    assert partner is not None
    center = payload.position("ND2").to_array()
    carbonyl = normalized_vector_or_none(payload.position("CG").to_array() - center)
    external = normalized_vector_or_none(
        structure.geometry.position(
            structure.constitution.atom_index(partner)
        ).to_array()
        - center
    )
    if carbonyl is None or external is None:
        raise GeometryPlacementError("secondary amide has a degenerate heavy bond")
    remaining = normalized_vector_or_none(-(carbonyl + external))
    if remaining is None:
        raise GeometryPlacementError(
            "secondary amide has no remaining planar direction"
        )
    position = Vec3.from_iterable(center + 1.01 * remaining)
    names = {
        name
        for name, anchor in binding.template.template_hydrogen_anchor_by_name(
            binding.template.expected_polymer_hydrogen_atom_names()
        ).items()
        if anchor == "ND2"
    }
    return patch.append_atoms(tuple(sorted(names)), tuple(position for _ in names))


def _heavy_anchors_changed(
    structure: ProteinStructure,
    before: ProteinStructure | None,
    residue_id: ResidueId,
) -> bool:
    if before is None or before is structure:
        return False
    current = _payload(structure, residue_id)
    original = before.constitution.residue_or_ligand(residue_id)
    if original is None:
        return True
    geometry = before.residue_geometry(before.constitution.residue_index(residue_id))
    return any(
        not original.has_atom_site(atom.name)
        or current.position(atom.name) != geometry.position(atom.name)
        for atom in current.atom_sites
        if not atom.is_hydrogen()
    )


def _site_failure(target: AminoAcidSitePreparation, reason: str) -> ValidationIssue:
    if (conflict := declared_thiolate_conflict(target)) is not None:
        return conflict
    message = f"polymer {target.site.kind.value} left unchanged: {reason}"
    if (
        pending := PendingCapLinkageIssue.for_unresolved_target(target, message)
    ) is not None:
        return pending
    return ValidationIssue.for_residue(
        kind=(
            ValidationIssueKind.CHEMISTRY_CONTRADICTION
            if target.resolution.status is MicrostateResolutionStatus.CONFLICT
            else ValidationIssueKind.UNSUPPORTED_HYDROGENATION
        ),
        severity=IssueSeverity.WARNING,
        residue_id=target.residue_id,
        component_id=target.site.template.component_id,
        atom_names=tuple(sorted(target.controlled_parent_names())),
        message=message,
    )


__all__ = ["materialize_hydrogens_core"]
