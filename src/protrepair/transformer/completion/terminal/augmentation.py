"""Terminal heavy-atom augmentation over canonical protein structures."""

from protrepair.chemistry import ComponentLibrary, build_default_component_library
from protrepair.chemistry.component.topology import (
    template_resolved_topology_bonds_for_new_atoms,
)
from protrepair.diagnostics.events import RepairEvent, ValidationIssue
from protrepair.diagnostics.kinds import RepairEventKind
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.labels import ResidueId
from protrepair.structure.slots import ChainIndex
from protrepair.structure.snapshot import ProteinStructureSnapshot
from protrepair.structure.topology import StructureTopology
from protrepair.transformer.completion.atom.terminal import (
    TerminalAtomPlacementTransformer,
)
from protrepair.transformer.completion.diagnostics import (
    skipped_geometry_placement_issue,
)
from protrepair.transformer.completion.heavy.policy import should_add_terminal_oxt
from protrepair.transformer.completion.shared.domain import (
    CompletionResiduePayload,
    ResidueCompletionSite,
)
from protrepair.transformer.context import ProteinTransformationContext
from protrepair.transformer.result import TransformationResult


def augment_c_terminal_oxt(
    structure: ProteinStructure,
    component_library: ComponentLibrary | None = None,
    *,
    target_residue_ids: frozenset[ResidueId] | None = None,
) -> TransformationResult:
    """Add terminal OXT to eligible C-terminal residues in the active scope."""

    library = (
        build_default_component_library()
        if component_library is None
        else component_library
    )
    augmented_structure = structure
    repairs: list[RepairEvent] = []
    issues: list[ValidationIssue] = []
    for chain_offset, chain_site in enumerate(structure.constitution.chains):
        if not chain_site.residues:
            continue

        chain_residue_indices = (
            augmented_structure.constitution.residue_indices_for_chain_index(
                ChainIndex(chain_offset)
            )
        )
        terminal_residue_index = chain_residue_indices[-1]
        terminal_residue_site = augmented_structure.constitution.residue_site_at(
            terminal_residue_index
        )
        terminal_residue_geometry = augmented_structure.residue_geometry(
            terminal_residue_index
        )
        terminal_residue = CompletionResiduePayload(
            residue_site=terminal_residue_site,
            residue_geometry=terminal_residue_geometry,
            formal_charge_by_atom_name=(
                augmented_structure.residue_formal_charge_by_atom_name(
                    terminal_residue_index
                )
            ),
        )
        if (
            target_residue_ids is not None
            and terminal_residue.residue_id not in target_residue_ids
        ) or not should_add_terminal_oxt(
            terminal_residue.residue_site,
            structure=augmented_structure,
            component_library=library,
        ):
            continue

        template = library.get(terminal_residue.component_id)
        assert template is not None
        terminal_site = ResidueCompletionSite(
            residue_index=terminal_residue_index,
            template=template,
            original_payload=terminal_residue,
        )
        terminal_snapshot = ProteinStructureSnapshot.from_structure(augmented_structure)
        placement_outcome = TerminalAtomPlacementTransformer(
            terminal_site, library
        ).placement_outcome(
            ProteinTransformationContext.from_snapshot_atom_input(
                terminal_snapshot,
                terminal_site.atom_input(terminal_snapshot),
            )
        )
        augmented_terminal_snapshot = placement_outcome.snapshot
        augmented_terminal_residue = terminal_site.payload(augmented_terminal_snapshot)
        assert augmented_terminal_residue is not None
        if placement_outcome.has_skipped_atoms():
            assert placement_outcome.failure_reason is not None
            issues.append(
                skipped_geometry_placement_issue(
                    augmented_terminal_residue,
                    atom_names=placement_outcome.skipped_atom_names,
                    reason=placement_outcome.failure_reason,
                )
            )
        if not augmented_terminal_residue.has_atom_site("OXT"):
            continue

        augmented_structure = augmented_terminal_snapshot.structure
        repairs.append(
            RepairEvent.for_residue(
                kind=RepairEventKind.C_TERMINAL_OXT_ADDED,
                residue_id=augmented_terminal_residue.residue_id,
                component_id=augmented_terminal_residue.component_id,
                atom_names=("OXT",),
            )
        )

    if not repairs and not issues:
        return TransformationResult(
            structure=structure,
            repairs=(),
            issues=(),
        )

    repaired_bonds = template_resolved_topology_bonds_for_new_atoms(
        source_constitution=structure.constitution,
        target_constitution=augmented_structure.constitution,
        component_library=library,
    )
    if repaired_bonds:
        augmented_structure = ProteinStructure.from_payload(
            constitution=augmented_structure.constitution,
            geometry=augmented_structure.geometry,
            topology=StructureTopology(
                constitution=augmented_structure.constitution,
                atom_topologies=augmented_structure.topology.atom_topologies,
                bonds=(*augmented_structure.topology.bonds, *repaired_bonds),
            ),
            polymer_blueprint=augmented_structure.polymer_blueprint,
            provenance=augmented_structure.provenance,
        )

    return TransformationResult(
        structure=augmented_structure,
        repairs=tuple(repairs),
        issues=tuple(issues),
    ).checked_against_stationary_waters(structure, library)
