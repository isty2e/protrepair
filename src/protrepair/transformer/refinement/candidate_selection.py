"""Candidate policies for assessed refinement outputs."""

from collections.abc import Iterable
from dataclasses import replace

from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.slots import AtomIndex
from protrepair.transformer.artifacts import RegionTransformationResult
from protrepair.transformer.artifacts.patch import MovedAtomDelta, StructureDelta
from protrepair.transformer.refinement.acceptance import (
    AssessedRefinementResult,
    RefinementAcceptanceMetrics,
    refinement_metrics_order_key,
)


def shorter_step_fractions(assessment: AssessedRefinementResult) -> tuple[float, ...]:
    """Try decreasing displacements only after rejecting the guarded endpoint."""
    return () if assessment.is_accepted() else (0.5, 0.25, 0.125)


def admit_shorter_step(energy_change: float) -> bool:
    """Require a decrease from the solve's own start on its restrained model."""
    return energy_change < 0


def parser_repair_suffices(assessment: AssessedRefinementResult) -> bool:
    """Stop only on an admitted discrete repair of the parser witness."""
    before = assessment.before_metrics.parser_compatibility
    after = assessment.after_metrics.parser_compatibility
    return (
        assessment.is_accepted()
        and before.rdkit_sanitize_readable is False
        and (
            after.rdkit_sanitize_readable is True
            or (
                after.rdkit_sanitize_readable is False
                and after.extra_heavy_proximity_bond_count == 0
            )
        )
    )


def retry_from_parent(assessments: Iterable[AssessedRefinementResult]) -> bool:
    """Retry a stalled search, including ties with the checked parent."""
    return not any(
        a.is_accepted()
        and refinement_metrics_order_key(a.after_metrics)
        < refinement_metrics_order_key(a.before_metrics)
        for a in assessments
    )


def prefer_hydrogen_update(
    original: AssessedRefinementResult,
    updated: AssessedRefinementResult,
) -> AssessedRefinementResult:
    """Keep an independent acceptable trial if its optional refresh regressed."""
    if not original.is_accepted():
        # If neither qualifies, explain the failure of the repaired attempt.
        return updated
    if updated.is_accepted() and refinement_metrics_order_key(
        updated.after_metrics
    ) <= refinement_metrics_order_key(original.after_metrics):
        return updated
    return original


def needs_hydrogen_update(metrics: RefinementAcceptanceMetrics) -> bool:
    """Request another H pose only for a parser failure confined to H bonds."""
    parser = metrics.parser_compatibility
    return (
        parser.rdkit_sanitize_readable is False
        and parser.extra_proximity_bond_count > 0
        and parser.extra_heavy_proximity_bond_count == 0
    )


def materialize_assessed_refinement_candidate(
    assessment: AssessedRefinementResult,
    *,
    original_structure: ProteinStructure,
) -> RegionTransformationResult:
    """Keep all assessed moves on acceptance and none on rejection."""

    executed_result = assessment.executed_result
    if assessment.is_accepted():
        return executed_result

    issue = assessment.rejection_issue
    assert issue is not None
    return replace(
        executed_result,
        refined_structure=original_structure,
        delta=StructureDelta(
            before_constitution=original_structure.constitution,
            after_constitution=original_structure.constitution,
        ),
        issues=executed_result.issues
        if issue in executed_result.issues
        else (*executed_result.issues, issue),
    )


def include_preparation_moves(
    trial: RegionTransformationResult,
    indices: tuple[AtomIndex, ...],
) -> RegionTransformationResult:
    """Include the discrete coordinates on which dependent H proposals rely."""
    if not indices:
        return trial
    return replace(
        trial,
        delta=replace(
            trial.delta,
            moved_atoms=(
                *(MovedAtomDelta(i, i) for i in indices),
                *trial.delta.moved_atoms,
            ),
        ),
    )
