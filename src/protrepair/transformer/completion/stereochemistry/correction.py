"""Localized side-chain stereochemistry correction over canonical residues."""

from dataclasses import replace

from protrepair.chemistry import (
    ComponentLibrary,
    build_default_component_library,
)
from protrepair.diagnostics import (
    detect_sidechain_stereochemistry,
)
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.backbone_availability import (
    eligible_geometry_targets,
    usable_backbone_targets,
)
from protrepair.structure.labels import ResidueId
from protrepair.transformer.completion.heavy.repair import repair_heavy_atoms
from protrepair.transformer.completion.hydrogen.repair import add_hydrogens
from protrepair.transformer.completion.stereochemistry.batch import (
    StereochemistryCorrectionBatch,
)
from protrepair.transformer.result import TransformationResult


def correct_sidechain_stereochemistry(
    structure: ProteinStructure,
    component_library: ComponentLibrary | None = None,
    *,
    target_residue_ids: frozenset[ResidueId] | None = None,
) -> TransformationResult:
    """Repair supported side-chain chirality inversions by local subtree rebuild."""

    library = (
        build_default_component_library()
        if component_library is None
        else component_library
    )
    eligible = eligible_geometry_targets(structure, target_residue_ids)
    if eligible is None or eligible == target_residue_ids:
        return _correct_eligible_residues(structure, library, eligible)

    # Check exclusions on the input: removing H can change backbone validity.
    requested = (
        target_residue_ids
        if target_residue_ids is not None
        else frozenset(
            site.residue_id for site in structure.constitution.iter_residues()
        )
    )
    withheld = detect_sidechain_stereochemistry(
        structure, component_library=library, residue_ids=requested - eligible
    )
    return _correct_eligible_residues(
        structure, library, eligible
    ).with_appended_issues(withheld.to_issues())


def _correct_eligible_residues(
    structure: ProteinStructure,
    library: ComponentLibrary,
    target_residue_ids: frozenset[ResidueId] | None,
) -> TransformationResult:
    if target_residue_ids == frozenset():
        return TransformationResult(structure=structure, repairs=(), issues=())

    heavy_structure = structure.without_hydrogens()
    initial_report = detect_sidechain_stereochemistry(
        heavy_structure,
        component_library=library,
        residue_ids=target_residue_ids,
    )
    if initial_report.is_empty():
        return TransformationResult(
            structure=structure,
            repairs=(),
            issues=(),
        )

    protected = usable_backbone_targets(structure)
    correction_batch = StereochemistryCorrectionBatch.from_violations(
        initial_report.violations
    )
    prepared_structure = correction_batch.prepared_structure(
        heavy_structure,
        component_library=library,
    )
    repair_result = repair_heavy_atoms(
        prepared_structure,
        component_library=library,
        target_residue_ids=correction_batch.corrected_residue_ids(),
    )
    completed_result, corrected_residue_ids = correction_batch.completed_result(
        original_structure=structure,
        heavy_repair_result=repair_result,
        component_library=library,
    )
    lost = protected - usable_backbone_targets(completed_result.structure)
    if not lost and _residue_subset_contains_hydrogens(
        structure,
        residue_ids=corrected_residue_ids,
    ):
        hydrogen_result = add_hydrogens(
            completed_result.structure,
            component_library=library,
            prepare_heavy_atoms=False,
            target_residue_ids=corrected_residue_ids,
        )
        completed_result = TransformationResult(
            structure=hydrogen_result.structure,
            repairs=(*completed_result.repairs, *hydrogen_result.repairs),
            issues=(*completed_result.issues, *hydrogen_result.issues),
        )
        lost = protected - usable_backbone_targets(completed_result.structure)
    if not lost:
        return completed_result

    targets = sorted(correction_batch.corrected_residue_ids())
    if len(targets) == 1:
        reason = f"correction would invalidate rebuilt backbone at {min(lost).display_token()}"
        return TransformationResult(
            structure=structure,
            repairs=(),
            issues=tuple(
                replace(issue, message=f"{issue.message}; {reason}")
                for issue in initial_report.to_issues()
            ),
        )

    # A lost placement identifies the affected backbone, not the edit that
    # caused it. Retry smaller batches, each on the last accepted structure.
    middle = len(targets) // 2
    first = correct_sidechain_stereochemistry(
        structure, library, target_residue_ids=frozenset(targets[:middle])
    )
    second = correct_sidechain_stereochemistry(
        first.structure, library, target_residue_ids=frozenset(targets[middle:])
    )
    return TransformationResult(
        structure=second.structure,
        repairs=(*first.repairs, *second.repairs),
        issues=(*first.issues, *second.issues),
    )


def _residue_subset_contains_hydrogens(
    structure: ProteinStructure,
    *,
    residue_ids: frozenset[ResidueId],
) -> bool:
    """Return whether any targeted residue currently carries explicit hydrogens."""

    for residue_id in residue_ids:
        residue = structure.constitution.residue_or_ligand(residue_id)
        if residue is None:
            continue
        if any(atom_site.is_hydrogen() for atom_site in residue.atom_sites):
            return True

    return False
