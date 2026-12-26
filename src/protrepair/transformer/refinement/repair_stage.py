"""Repair-stage local refinement orchestration."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum

from protrepair.chemistry import ComponentLibrary
from protrepair.chemistry.retained_non_polymer.evidence import (
    SelectedRetainedChemistry,
    evidence_by_residue_id,
)
from protrepair.diagnostics import (
    IssueSeverity,
    RepairEventKind,
    ValidationIssue,
    ValidationIssueKind,
)
from protrepair.diagnostics.events import EventScope
from protrepair.errors import RefinementError
from protrepair.state.chemistry_observation import StructureChemistryObservation
from protrepair.state.retained_non_polymer_chemistry import (
    RetainedNonPolymerChemistryEvidenceSource,
)
from protrepair.state.structure_residue import (
    RetainedNonPolymerChemistryReadinessFact,
)
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.labels import ResidueId
from protrepair.structure.snapshot import ProteinStructureSnapshot
from protrepair.transformer.context import ProteinTransformationContext
from protrepair.transformer.continuous.binding import ContinuousRelaxationBindingReason
from protrepair.transformer.continuous.readiness import (
    derive_atom_scope_continuous_relaxation_facts,
)
from protrepair.transformer.continuous.settings import ContinuousRelaxationForceField
from protrepair.transformer.refinement.directive import RepairLocalRefinementDirective
from protrepair.transformer.refinement.local_pipeline.runtime import (
    execute_local_transformation,
)
from protrepair.transformer.refinement.outcome import (
    RefinementStage,
    RefinementStageOutcome,
    merge_refinement_stage_outcome,
)
from protrepair.transformer.result import TransformationResult


@dataclass(frozen=True, slots=True)
class _LocalRefinementPrerequisiteTargets:
    """Chemical completion prerequisites for one local refinement directive."""

    heavy_residue_ids: tuple[ResidueId, ...] = ()
    terminal_residue_ids: tuple[ResidueId, ...] = ()
    hydrogen_residue_ids: tuple[ResidueId, ...] = ()
    retained_non_polymer_hydrogen_residue_ids: tuple[ResidueId, ...] = ()
    retained_non_polymer_topology_residue_ids: tuple[ResidueId, ...] = ()

    def is_empty(self) -> bool:
        """Return whether no prerequisite completion remains."""

        return (
            not self.heavy_residue_ids
            and not self.terminal_residue_ids
            and not self.hydrogen_residue_ids
            and not self.retained_non_polymer_hydrogen_residue_ids
            and not self.retained_non_polymer_topology_residue_ids
        )


class RepairStageRefinementPrerequisitePolicy(str, Enum):
    """How repair-stage refinement handles missing execution prerequisites."""

    STAGE_MISSING_PREREQUISITES = "stage_missing_prerequisites"
    REJECT_INCOMPLETE_DOMAIN = "reject_incomplete_domain"


def apply_repair_stage_local_refinement(
    result: TransformationResult,
    *,
    local_refinement: RepairLocalRefinementDirective | None,
    component_library: ComponentLibrary,
    allow_retained_non_polymer_rdkit_fallback: bool = True,
    retained_non_polymer_chemistry_evidence: tuple[
        SelectedRetainedChemistry,
        ...,
    ] = (),
    prerequisite_policy: RepairStageRefinementPrerequisitePolicy = (
        RepairStageRefinementPrerequisitePolicy.STAGE_MISSING_PREREQUISITES
    ),
) -> TransformationResult:
    """Apply the optional local-refinement stage after chemical completion."""

    if local_refinement is None:
        return result

    if not isinstance(
        prerequisite_policy,
        RepairStageRefinementPrerequisitePolicy,
    ):
        raise TypeError(
            "repair-stage local-refinement prerequisite_policy must be a "
            "RepairStageRefinementPrerequisitePolicy value"
        )

    staged_result = result
    observation: StructureChemistryObservation | None = None
    if (
        prerequisite_policy
        is RepairStageRefinementPrerequisitePolicy.STAGE_MISSING_PREREQUISITES
    ):
        try:
            staged_result, observation = _apply_local_refinement_prerequisites(
                result,
                local_refinement=local_refinement,
                component_library=component_library,
                allow_retained_non_polymer_rdkit_fallback=(
                    allow_retained_non_polymer_rdkit_fallback
                ),
                retained_non_polymer_chemistry_evidence=(
                    retained_non_polymer_chemistry_evidence
                ),
            )
        except (RefinementError, ValueError) as error:
            return _merge_rejected_refinement_outcome(
                result,
                local_refinement=local_refinement,
                message=str(error),
            )
        if _has_new_retained_non_polymer_fallback_blocker(result, staged_result):
            return staged_result
    snapshot = ProteinStructureSnapshot.from_structure(staged_result.structure)
    try:
        if observation is None:
            observation = StructureChemistryObservation(
                staged_result.structure,
                component_library=component_library,
                allow_retained_non_polymer_rdkit_fallback=allow_retained_non_polymer_rdkit_fallback,
                retained_non_polymer_chemistry_evidence=retained_non_polymer_chemistry_evidence,
            )
        bound_execution = local_refinement.bind_execution(
            snapshot,
            component_library=component_library,
            allow_retained_non_polymer_rdkit_fallback=(
                allow_retained_non_polymer_rdkit_fallback
            ),
            retained_non_polymer_chemistry_evidence=(
                retained_non_polymer_chemistry_evidence
            ),
            chemistry_observation=observation,
        )
    except (RefinementError, ValueError) as error:
        return _merge_rejected_refinement_outcome(
            staged_result,
            local_refinement=local_refinement,
            message=str(error),
        )

    if _should_retry_recommended_mmff_with_uff(bound_execution.binding_decision.reason):
        try:
            refinement_result = execute_local_transformation(
                ProteinTransformationContext.from_snapshot_atom_input(
                    snapshot,
                    bound_execution.atom_input,
                ),
                spec=bound_execution.binding_decision.settings,
                component_library=component_library,
                allow_retained_non_polymer_rdkit_fallback=(
                    allow_retained_non_polymer_rdkit_fallback
                ),
                retained_non_polymer_chemistry_evidence=(
                    retained_non_polymer_chemistry_evidence
                ),
                chemistry_observation=observation,
            )
        except RefinementError as error:
            if not _is_mmff_parameterization_failure(error):
                return _merge_rejected_refinement_outcome(
                    staged_result,
                    local_refinement=local_refinement,
                    message=str(error),
                )

            try:
                refinement_result = execute_local_transformation(
                    ProteinTransformationContext.from_snapshot_atom_input(
                        snapshot,
                        bound_execution.atom_input,
                    ),
                    spec=bound_execution.binding_decision.settings.__class__(
                        backend_name=bound_execution.binding_decision.settings.backend_name,
                        force_field=ContinuousRelaxationForceField.UFF,
                        context_radius_angstrom=(
                            bound_execution.binding_decision.settings.context_radius_angstrom
                        ),
                        max_iterations=(
                            bound_execution.binding_decision.settings.max_iterations
                        ),
                    ),
                    component_library=component_library,
                    allow_retained_non_polymer_rdkit_fallback=(
                        allow_retained_non_polymer_rdkit_fallback
                    ),
                    retained_non_polymer_chemistry_evidence=(
                        retained_non_polymer_chemistry_evidence
                    ),
                    chemistry_observation=observation,
                )
            except RefinementError as fallback_error:
                return _merge_rejected_refinement_outcome(
                    staged_result,
                    local_refinement=local_refinement,
                    message=str(fallback_error),
                )
    else:
        try:
            refinement_result = execute_local_transformation(
                ProteinTransformationContext.from_snapshot_atom_input(
                    snapshot,
                    bound_execution.atom_input,
                ),
                spec=bound_execution.binding_decision.settings,
                component_library=component_library,
                allow_retained_non_polymer_rdkit_fallback=(
                    allow_retained_non_polymer_rdkit_fallback
                ),
                retained_non_polymer_chemistry_evidence=(
                    retained_non_polymer_chemistry_evidence
                ),
                chemistry_observation=observation,
            )
        except RefinementError as error:
            return _merge_rejected_refinement_outcome(
                staged_result,
                local_refinement=local_refinement,
                message=str(error),
            )
    outcome = RefinementStageOutcome.from_result(
        refinement_result, stage=RefinementStage.REPAIR
    )
    dependent = tuple(
        e
        for e in staged_result.repairs[len(result.repairs) :]
        if e.kind is RepairEventKind.HYDROGEN_REPOSITIONED
    )
    if outcome.repairs and dependent:
        from protrepair.transformer.refinement.branch_preparation import (
            refinement_regression,
        )

        reason = refinement_regression(
            staged_result.structure, outcome.structure, dependent, component_library
        )
        if reason:
            focus = local_refinement.single_focus_residue_id()
            refusal = ValidationIssue(
                kind=ValidationIssueKind.REFINEMENT_REJECTED,
                severity=IssueSeverity.WARNING,
                scope=EventScope.for_residue(focus)
                if focus is not None
                else EventScope.for_structure(),
                message=f"local refinement result rejected; retained the prepared structure: {reason}",
            )
            outcome = replace(
                outcome,
                structure=staged_result.structure,
                repairs=(),
                issues=(*outcome.issues, refusal),
            )
    return merge_refinement_stage_outcome(staged_result, outcome)


def _merge_rejected_refinement_outcome(
    result: TransformationResult,
    *,
    local_refinement: RepairLocalRefinementDirective,
    message: str,
) -> TransformationResult:
    """Merge one rejected repair-stage refinement outcome into the workflow result."""

    return merge_refinement_stage_outcome(
        result,
        RefinementStageOutcome.rejected(
            result.structure,
            stage=RefinementStage.REPAIR,
            residue_id=local_refinement.single_focus_residue_id(),
            message=message,
        ),
    )


def _has_new_retained_non_polymer_fallback_blocker(
    before: TransformationResult,
    after: TransformationResult,
) -> bool:
    """Return whether prerequisite staging added a strict fallback blocker."""

    return any(
        issue.kind is ValidationIssueKind.RETAINED_NON_POLYMER_FALLBACK_BLOCKED
        for issue in after.issues[len(before.issues) :]
    )


def _apply_local_refinement_prerequisites(
    result: TransformationResult,
    *,
    local_refinement: RepairLocalRefinementDirective,
    component_library: ComponentLibrary,
    allow_retained_non_polymer_rdkit_fallback: bool,
    retained_non_polymer_chemistry_evidence: tuple[
        SelectedRetainedChemistry,
        ...,
    ],
    try_dependent_h: bool = True,
) -> tuple[TransformationResult, StructureChemistryObservation]:
    """Return staged prerequisites and observations bound to the resulting carrier."""

    staged_result = result
    observation = StructureChemistryObservation(
        result.structure,
        component_library=component_library,
        allow_retained_non_polymer_rdkit_fallback=allow_retained_non_polymer_rdkit_fallback,
        retained_non_polymer_chemistry_evidence=retained_non_polymer_chemistry_evidence,
    )
    attempted_heavy: set[ResidueId] = set()
    # Heavy, terminal, retained topology/H, then polymer H prerequisites.
    for _ in range(5):
        observation = observation.for_structure(staged_result.structure)
        prerequisite_targets = _local_refinement_prerequisite_targets(
            staged_result.structure,
            local_refinement=local_refinement,
            component_library=component_library,
            allow_retained_non_polymer_rdkit_fallback=(
                allow_retained_non_polymer_rdkit_fallback
            ),
            retained_non_polymer_chemistry_evidence=(
                retained_non_polymer_chemistry_evidence
            ),
            chemistry_observation=observation,
        )
        if prerequisite_targets.is_empty():
            return staged_result, observation

        remaining = tuple(
            r
            for r in prerequisite_targets.heavy_residue_ids
            if r not in attempted_heavy
        )
        if remaining:
            from protrepair.transformer.completion.heavy.core import (
                repair_heavy_atoms_core,
            )
            from protrepair.transformer.refinement.branch_preparation import (
                BranchSearchFailure,
                prepare_branches,
            )

            if try_dependent_h:

                def finish(
                    heavy: TransformationResult,
                    parent: TransformationResult = staged_result,
                ) -> tuple[TransformationResult, StructureChemistryObservation]:
                    return _apply_local_refinement_prerequisites(
                        _merge_completion_stage_result(parent, stage_result=heavy),
                        local_refinement=local_refinement,
                        component_library=component_library,
                        allow_retained_non_polymer_rdkit_fallback=allow_retained_non_polymer_rdkit_fallback,
                        retained_non_polymer_chemistry_evidence=retained_non_polymer_chemistry_evidence,
                        try_dependent_h=False,
                    )

                try:
                    prepared = prepare_branches(
                        staged_result.structure, remaining, component_library, finish
                    )
                except BranchSearchFailure as error:
                    staged_result = staged_result.with_appended_issues(
                        (
                            ValidationIssue(
                                kind=ValidationIssueKind.GEOMETRY_PLACEMENT_SKIPPED,
                                severity=IssueSeverity.WARNING,
                                message=str(error),
                            ),
                        )
                    )
                else:
                    if prepared is not None:
                        return prepared

            attempted_heavy.update(remaining)
            heavy_result = repair_heavy_atoms_core(
                staged_result.structure,
                component_library=component_library,
                reference_structure=None,
                augment_c_terminal_oxt=False,
                target_residue_ids=frozenset(remaining),
                local_refinement=None,
            )
            staged_result = _merge_completion_stage_result(
                staged_result,
                stage_result=heavy_result,
            )
            continue

        if prerequisite_targets.terminal_residue_ids:
            from protrepair.transformer.completion.terminal.augmentation import (
                augment_c_terminal_oxt,
            )

            terminal_result = augment_c_terminal_oxt(
                staged_result.structure,
                component_library,
                target_residue_ids=frozenset(prerequisite_targets.terminal_residue_ids),
            )
            staged_result = _merge_completion_stage_result(
                staged_result, stage_result=terminal_result
            )
            continue

        # A retained product establishes its polymer partner's valence.
        # Reobserve after any publication; a refused attempt must not starve
        # independent prerequisite work on this unchanged snapshot.
        if prerequisite_targets.retained_non_polymer_topology_residue_ids:
            from protrepair.transformer.completion.retained_non_polymer_hydrogen.repair import (
                resolve_retained_non_polymer_topology,
            )

            topology_result = resolve_retained_non_polymer_topology(
                staged_result.structure,
                component_library,
                target_residue_ids=frozenset(
                    prerequisite_targets.retained_non_polymer_topology_residue_ids
                ),
                chemistry_evidence=retained_non_polymer_chemistry_evidence,
                allow_retained_non_polymer_rdkit_fallback=allow_retained_non_polymer_rdkit_fallback,
            )
            previous_structure = staged_result.structure
            staged_result = _merge_completion_stage_result(
                staged_result, stage_result=topology_result
            )
            if staged_result.structure is not previous_structure:
                continue

        if prerequisite_targets.retained_non_polymer_hydrogen_residue_ids:
            from protrepair.transformer.completion.retained_non_polymer_hydrogen import (
                repair as retained_non_polymer_hydrogen_repair,
            )

            retained_non_polymer_result = (
                retained_non_polymer_hydrogen_repair.add_retained_non_polymer_hydrogens(
                    staged_result.structure,
                    component_library=component_library,
                    target_residue_ids=frozenset(
                        prerequisite_targets.retained_non_polymer_hydrogen_residue_ids
                    ),
                    allow_retained_non_polymer_rdkit_fallback=(
                        allow_retained_non_polymer_rdkit_fallback
                    ),
                    chemistry_evidence=retained_non_polymer_chemistry_evidence,
                )
            )
            previous_staged_result = staged_result
            staged_result = _merge_completion_stage_result(
                staged_result,
                stage_result=retained_non_polymer_result,
            )
            if _has_new_retained_non_polymer_fallback_blocker(
                previous_staged_result,
                staged_result,
            ):
                return staged_result, observation.for_structure(staged_result.structure)
            if staged_result.structure is not previous_staged_result.structure:
                continue

        if prerequisite_targets.hydrogen_residue_ids:
            from protrepair.transformer.completion.hydrogen.core import (
                materialize_hydrogens_core,
            )

            hydrogen_result = materialize_hydrogens_core(
                staged_result.structure,
                component_library=component_library,
                target_residue_ids=frozenset(prerequisite_targets.hydrogen_residue_ids),
                preparation=observation.hydrogen_expectation_model.polymer_preparation,
            )
            staged_result = _merge_completion_stage_result(
                staged_result,
                stage_result=hydrogen_result,
            )
            continue

        break

    return staged_result, observation.for_structure(staged_result.structure)


def _local_refinement_prerequisite_targets(
    structure: ProteinStructure,
    *,
    local_refinement: RepairLocalRefinementDirective,
    component_library: ComponentLibrary,
    allow_retained_non_polymer_rdkit_fallback: bool,
    retained_non_polymer_chemistry_evidence: tuple[
        SelectedRetainedChemistry,
        ...,
    ],
    chemistry_observation: StructureChemistryObservation,
) -> _LocalRefinementPrerequisiteTargets:
    """Return local completion prerequisite targets for one local directive."""

    snapshot = ProteinStructureSnapshot.from_structure(structure)
    atom_input = local_refinement.resolve_atom_input(snapshot)
    atom_scope = atom_input.observed_atom_scope(snapshot)
    atom_scope_facts = derive_atom_scope_continuous_relaxation_facts(
        snapshot,
        atom_scope,
        component_library=component_library,
        context_radius_angstrom=local_refinement.config.context_radius_angstrom,
        allow_retained_non_polymer_rdkit_fallback=(
            allow_retained_non_polymer_rdkit_fallback
        ),
        retained_non_polymer_chemistry_evidence=(
            retained_non_polymer_chemistry_evidence
        ),
        chemistry_observation=chemistry_observation,
    )
    continuous_region_readiness_facts = (
        atom_scope_facts.continuous_region_readiness_facts
    )
    region_chemistry = continuous_region_readiness_facts.chemistry_readiness_facts
    chemistry_by_residue_id = {
        residue_facts.residue_id: residue_facts
        for residue_facts in region_chemistry.residue_facts
    }
    heavy_residue_ids: list[ResidueId] = []
    terminal_residue_ids: list[ResidueId] = []
    hydrogen_residue_ids: list[ResidueId] = []
    retained_non_polymer_hydrogen_residue_ids: list[ResidueId] = []
    explicit_evidence_by_residue_id = evidence_by_residue_id(
        retained_non_polymer_chemistry_evidence
    )
    for (
        coverage_facts
    ) in continuous_region_readiness_facts.coverage_facts.residue_facts:
        chemistry_facts = chemistry_by_residue_id.get(coverage_facts.residue_id)
        if chemistry_facts is None or not chemistry_facts.is_supported():
            continue

        if (
            coverage_facts.requires_backbone_completion()
            or coverage_facts.requires_sidechain_completion()
        ):
            heavy_residue_ids.append(coverage_facts.residue_id)
            continue

        if any(
            target.requires_terminal_oxygen()
            for target in chemistry_facts.polymer_microstate_targets
        ):
            terminal_residue_ids.append(coverage_facts.residue_id)
            continue
        if (
            chemistry_facts.needs_hydrogenation()
            or chemistry_facts.requires_microstate_realization()
        ):
            hydrogen_residue_ids.append(coverage_facts.residue_id)

    retained_non_polymer_topology_residue_ids = []
    for retained_fact in region_chemistry.retained_non_polymer_facts:
        if retained_fact.requires_topology_resolution():
            retained_non_polymer_topology_residue_ids.append(retained_fact.residue_id)
            continue
        if not (
            retained_fact.requires_hydrogen_completion()
            or _strict_policy_blocks_retained_non_polymer_hydrogen_prerequisite(
                structure,
                retained_fact,
                component_library=component_library,
                explicit_evidence_by_residue_id=explicit_evidence_by_residue_id,
                allow_retained_non_polymer_rdkit_fallback=(
                    allow_retained_non_polymer_rdkit_fallback
                ),
            )
        ):
            continue
        retained_non_polymer_hydrogen_residue_ids.append(retained_fact.residue_id)

    return _LocalRefinementPrerequisiteTargets(
        retained_non_polymer_topology_residue_ids=tuple(
            retained_non_polymer_topology_residue_ids
        ),
        heavy_residue_ids=tuple(heavy_residue_ids),
        terminal_residue_ids=tuple(terminal_residue_ids),
        hydrogen_residue_ids=tuple(hydrogen_residue_ids),
        retained_non_polymer_hydrogen_residue_ids=tuple(
            retained_non_polymer_hydrogen_residue_ids
        ),
    )


def _strict_policy_blocks_retained_non_polymer_hydrogen_prerequisite(
    structure: ProteinStructure,
    retained_fact: RetainedNonPolymerChemistryReadinessFact,
    *,
    component_library: ComponentLibrary,
    explicit_evidence_by_residue_id: Mapping[
        ResidueId,
        SelectedRetainedChemistry,
    ],
    allow_retained_non_polymer_rdkit_fallback: bool,
) -> bool:
    """Return whether strict policy should emit the retained fallback blocker."""

    if allow_retained_non_polymer_rdkit_fallback:
        return False
    if component_library.get(retained_fact.component_id) is not None:
        return False
    if retained_fact.residue_id in explicit_evidence_by_residue_id:
        return False
    if (
        retained_fact.hydrogen_expectation_source
        is not RetainedNonPolymerChemistryEvidenceSource.UNRESOLVED
    ):
        return False

    residue_site = structure.constitution.residue_or_ligand(retained_fact.residue_id)
    if residue_site is None or not residue_site.is_hetero:
        return False

    heavy_atom_count = sum(
        1 for atom_site in residue_site.atom_sites if not atom_site.is_hydrogen()
    )
    return heavy_atom_count > 1


def _merge_completion_stage_result(
    result: TransformationResult,
    *,
    stage_result: TransformationResult,
) -> TransformationResult:
    """Return one process result with one local prerequisite stage merged in."""

    return replace(
        result,
        structure=stage_result.structure,
        repairs=result.repairs + stage_result.repairs,
        issues=result.issues + stage_result.issues,
    )


def _should_retry_recommended_mmff_with_uff(
    reason: ContinuousRelaxationBindingReason,
) -> bool:
    """Return whether one recommended binding should retry UFF after MMFF."""

    return reason is ContinuousRelaxationBindingReason.HYDROGENATED_DOMAIN_POLICY


def _is_mmff_parameterization_failure(error: RefinementError) -> bool:
    """Return whether one refinement error came from MMFF parameterization."""

    message = str(error)
    return (
        "RDKit MMFF could not parameterize" in message
        or "RDKit MMFF could not build a force field" in message
    )
