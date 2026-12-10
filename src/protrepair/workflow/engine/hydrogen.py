"""Current H-preparation diagnostics for workflow assessment and output."""

from protrepair.chemistry import ComponentLibrary
from protrepair.chemistry.microstate.bound_protonation import active_site_protonations
from protrepair.chemistry.microstate.context import input_declares_thiolate
from protrepair.chemistry.microstate.preparation import AminoAcidPreparation
from protrepair.chemistry.retained_non_polymer.definition import (
    NamedGraphAssignment,
)
from protrepair.chemistry.retained_non_polymer.evidence import RefusedSmiles
from protrepair.diagnostics.events import ValidationIssue
from protrepair.diagnostics.kinds import ValidationIssueKind
from protrepair.diagnostics.polymer_hydrogen import (
    PendingCapLinkageIssue,
    declared_thiolate_conflict,
    linked_cap_issue,
    unresolved_fixed_hydrogen_issue,
)
from protrepair.diagnostics.retained_hydrogen import (
    RetainedTemplateHandednessIssue,
    retained_hydrogen_fallback_blocked_issue,
    unresolved_retained_hydrogen_issue,
)
from protrepair.scope import WholeStructureScope
from protrepair.scope.observed_atom_scope_lowering import OBSERVED_ATOM_SCOPE_LOWERING
from protrepair.state import HydrogenCoverageState
from protrepair.state.chemistry_observation import StructureChemistryObservation
from protrepair.state.retained_non_polymer_chemistry import (
    RetainedNonPolymerChemistryFailureKind,
)
from protrepair.state.structure_residue import RetainedNonPolymerChemistryReadinessFact
from protrepair.structure.bound_peptide_ports import active_peptide_ports
from protrepair.structure.labels import ResidueId
from protrepair.structure.snapshot import ProteinStructureSnapshot
from protrepair.transformer.completion.terminal.cap_placement import (
    CapPortAssessment,
    PortCondition,
)
from protrepair.transformer.local.projection import (
    LocalContinuousExecutionResidueProjection,
)
from protrepair.transformer.refinement.spec import RepairRefinementSpec
from protrepair.transformer.result import TransformationResult
from protrepair.workflow.contracts.result import (
    RequestedGoalReport,
    RequestedGoalStatus,
)


def _retained_preparation_issue(
    fact: RetainedNonPolymerChemistryReadinessFact,
    *,
    allow_fallback: bool,
    for_hydrogen_goal: bool,
) -> ValidationIssue | None:
    if fact.has_complete_reference_hydrogens():
        return None
    failure = fact.chemistry_failure
    if failure is not None:
        if failure.kind is RetainedNonPolymerChemistryFailureKind.FALLBACK_DISABLED:
            return retained_hydrogen_fallback_blocked_issue(
                fact.residue_id, fact.component_id
            )
        return unresolved_retained_hydrogen_issue(
            fact.residue_id, fact.component_id, failure
        )

    if (
        not allow_fallback
        and fact.depends_on_rdkit_fallback_support()
        and (
            fact.requires_hydrogen_completion(for_hydrogen_goal=for_hydrogen_goal)
            or fact.requires_topology_resolution(for_hydrogen_goal=for_hydrogen_goal)
        )
    ):
        return retained_hydrogen_fallback_blocked_issue(
            fact.residue_id, fact.component_id
        )
    return None


def project_hydrogen_issues(
    result: TransformationResult,
    *,
    requested_goal_report: RequestedGoalReport | None,
    component_library: ComponentLibrary,
    repair_refinement: RepairRefinementSpec | None = None,
    preparation: AminoAcidPreparation | None = None,
    chemistry_observation: StructureChemistryObservation | None = None,
    allow_retained_non_polymer_rdkit_fallback: bool = True,
) -> tuple[ValidationIssue, ...]:
    """Replace H-preparation history with current requested-site warnings.

    Parameters
    ----------
    result : TransformationResult
        Current structure and accumulated diagnostics.
    requested_goal_report : RequestedGoalReport or None
        Current H goals. A complete inventory can still contain contradictory
        input chemistry.
    component_library : ComponentLibrary
        Active chemistry definitions.
    repair_refinement : RepairRefinementSpec or None
        Local request whose included region requires H preparation.
    preparation : AminoAcidPreparation or None
        Optional seed rebound to the current structure and library before use.
    chemistry_observation : StructureChemistryObservation or None
        Current observation with the active retained chemistry evidence.
    allow_retained_non_polymer_rdkit_fallback : bool
        Whether preparation may use fallback; verification remains independent.

    Returns
    -------
    tuple[ValidationIssue, ...]
        Unrelated issues in their original order and multiplicity, followed by
        at most one current unresolved-H warning per requested residue.
        Stale or out-of-scope unresolved-H warnings are omitted. An H-stage
        warning about a reserved cap linkage remains until that exact junction
        passes verification on this structure.

    Raises
    ------
    ValueError
        The supplied observation belongs to a different structure or library.
    """
    structure = result.structure
    ports = active_peptide_ports()
    retained = tuple(
        issue
        for issue in result.issues
        if issue.kind
        not in {
            ValidationIssueKind.UNRESOLVED_POLYMER_HYDROGEN,
            ValidationIssueKind.UNRESOLVED_RETAINED_HYDROGEN,
        }
        and not (
            ports is not None
            and isinstance(issue, PendingCapLinkageIssue)
            and ports.reserves(structure, issue.port)
            and CapPortAssessment.observe(ports, structure, issue.port).condition
            is PortCondition.COMPLETE
        )
    )
    selected: set[ResidueId] = set()
    assigned = (
        set()
        if chemistry_observation is None
        else {
            item.residue_id
            for item in chemistry_observation.retained_non_polymer_chemistry_evidence
            if isinstance(item, (NamedGraphAssignment, RefusedSmiles))
        }
    )
    snapshot: ProteinStructureSnapshot | None = None
    hydrogen_goals = (
        ()
        if requested_goal_report is None
        else tuple(
            outcome
            for outcome in requested_goal_report.outcomes
            if outcome.requested_goal.value is HydrogenCoverageState.COMPLETE
            and outcome.status is not RequestedGoalStatus.UNSUPPORTED
        )
    )
    retained_goal_requested = any(
        isinstance(outcome.requested_goal.scope, WholeStructureScope)
        for outcome in hydrogen_goals
    )
    check_template_hands = retained_goal_requested and bool(
        structure.constitution.ligands
    )
    check_when_complete = set(assigned)
    if retained_goal_requested and not allow_retained_non_polymer_rdkit_fallback:
        # A complete H inventory can still need separately requested graph work.
        check_when_complete.update(r.residue_id for r in structure.constitution.ligands)
    check_when_complete.update(
        issue.residue_id
        for issue in retained
        if issue.kind is ValidationIssueKind.RETAINED_NON_POLYMER_FALLBACK_BLOCKED
        and issue.residue_id is not None
    )
    if hydrogen_goals and (binding := active_site_protonations()) is not None:
        # A complete name count can still hide an incompatible fixed H/D inventory.
        check_when_complete.update(
            request.residue_id
            for request in binding.requests.values()
            if binding.identity_failure(structure, request) is None
        )
    thiolates = (
        {
            residue.residue_id
            for residue in structure.constitution.iter_residues()
            if residue.component_id == "CYS"
            and input_declares_thiolate(structure, residue.residue_id)
        }
        if hydrogen_goals or repair_refinement is not None
        else set()
    )
    check_thiolates: set[ResidueId] = set()
    for outcome in hydrogen_goals:
        if outcome.is_satisfied() and not (check_when_complete or thiolates):
            continue
        scope = outcome.requested_goal.scope
        if isinstance(scope, WholeStructureScope):
            in_scope = {
                r.residue_id
                for r in structure.constitution.iter_residues(include_ligands=True)
            }
        elif OBSERVED_ATOM_SCOPE_LOWERING.supports(scope):
            if snapshot is None:
                snapshot = ProteinStructureSnapshot.from_structure(structure)
            lowered = OBSERVED_ATOM_SCOPE_LOWERING.lower(scope, carrier=snapshot)
            in_scope = {ref.residue_id for ref in lowered.atom_refs}
        else:
            continue
        check_thiolates.update(thiolates.intersection(in_scope))
        selected.update(
            check_when_complete.intersection(in_scope)
            if outcome.is_satisfied()
            else in_scope
        )

    refinement_residues: set[ResidueId] = set()
    if repair_refinement is not None:
        if snapshot is None:
            snapshot = ProteinStructureSnapshot.from_structure(structure)
        scope_spec = repair_refinement.resolved_execution_scope_spec()
        try:
            projection = LocalContinuousExecutionResidueProjection.from_scope_spec(
                snapshot,
                scope_spec,
                context_radius_angstrom=repair_refinement.config.context_radius_angstrom,
                component_library=component_library,
            )
            selected.update(projection.included_polymer_residue_ids)
            refinement_residues.update(projection.included_retained_residue_ids)
        except ValueError:
            # Missing prerequisites can prevent region projection before H work.
            refinement_residues.update(scope_spec.referenced_residue_ids())
        selected.update(refinement_residues)
    check_thiolates.update(thiolates.intersection(selected))
    if not selected and not check_thiolates and not check_template_hands:
        return retained

    observation = (
        StructureChemistryObservation(structure, component_library=component_library)
        if chemistry_observation is None
        else chemistry_observation
    )
    observation.require_context(
        structure,
        component_library=component_library,
        retained_non_polymer_chemistry_evidence=(
            observation.retained_non_polymer_chemistry_evidence
        ),
        allow_retained_non_polymer_rdkit_fallback=(
            observation.allow_retained_non_polymer_rdkit_fallback
        ),
    )
    if check_template_hands:
        resolutions = observation.hydrogen_expectation_model.retained_non_polymer_resolution_by_residue_id
        retained = tuple(
            issue
            for issue in retained
            if not isinstance(issue, RetainedTemplateHandednessIssue)
        ) + tuple(
            RetainedTemplateHandednessIssue.at_centers(
                residue.residue_id,
                residue.component_id,
                resolution.opposite_reference_centers,
            )
            for residue in structure.constitution.ligands
            if (resolution := resolutions.get(residue.residue_id)) is not None
            and resolution.opposite_reference_centers
        )
        if not selected and not check_thiolates:
            return retained

    preparation = (
        observation.hydrogen_expectation_model.polymer_preparation
        if preparation is None
        else preparation.for_inputs(
            structure,
            component_library,
            retained_selections=observation.retained_non_polymer_evidence_by_residue_id,
        )
    )
    polymer_issues = tuple(
        issue
        for residue in structure.constitution.iter_residues()
        if residue.residue_id in selected
        for assessment in (
            observation.hydrogen_expectation_model.polymer_reference_assessments.get(
                residue.residue_id
            ),
        )
        for issue in (
            unresolved_fixed_hydrogen_issue(
                preparation,
                residue.residue_id,
                reference_failure_detail=(
                    assessment.failure.detail
                    if assessment is not None and assessment.failure is not None
                    else None
                ),
            ),
        )
        if issue is not None
    )
    selected_ligands = tuple(
        residue.residue_id
        for residue in structure.constitution.ligands
        if residue.residue_id in selected
        and (retained_goal_requested or residue.residue_id in refinement_residues)
    )
    _, selected_chemistry = observation.projected_facts(selected_ligands)
    retained_issues = tuple(
        issue
        for fact in selected_chemistry.retained_non_polymer_facts
        if (
            issue := _retained_preparation_issue(
                fact,
                allow_fallback=allow_retained_non_polymer_rdkit_fallback,
                for_hydrogen_goal=retained_goal_requested,
            )
        )
        is not None
    )
    if selected_ligands:
        selected_ligand_set = frozenset(selected_ligands)
        retained = tuple(
            issue
            for issue in retained
            if not (
                issue.kind is ValidationIssueKind.RETAINED_NON_POLYMER_FALLBACK_BLOCKED
                and issue.residue_id in selected_ligand_set
            )
        )
    refused_retained_caps = tuple(
        linked_cap_issue(cap, cap.refusal)
        for residue in structure.constitution.ligands
        if residue.residue_id in selected
        and (cap := preparation.linked_peptide_cap(residue.residue_id)) is not None
        and cap.refusal is not None
    )
    sulfur_issues = tuple(
        issue
        for residue_id in sorted(check_thiolates)
        for target in preparation.targets_for(residue_id)
        if (issue := declared_thiolate_conflict(target)) is not None
    )
    if sulfur_issues:
        current_sulfur = frozenset(sulfur_issues)
        retained = tuple(issue for issue in retained if issue not in current_sulfur)
    return (
        retained
        + polymer_issues
        + retained_issues
        + refused_retained_caps
        + sulfur_issues
    )
