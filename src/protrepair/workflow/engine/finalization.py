"""Retained workflow result selection and final diagnostics."""

from dataclasses import replace

from protrepair.analysis.kinds import AnalysisKind
from protrepair.analysis.runtime import build_analysis_bundle
from protrepair.chemistry import ComponentLibrary
from protrepair.chemistry.retained_non_polymer.evidence import (
    SelectedRetainedChemistry,
)
from protrepair.diagnostics.events import EventScope, ValidationIssue
from protrepair.diagnostics.geometry import assess_heavy_geometry
from protrepair.diagnostics.kinds import (
    IssueSeverity,
    RepairEventKind,
    ValidationIssueKind,
)
from protrepair.diagnostics.parser_readability import (
    probe_rdkit_no_conect_parser_readability,
)
from protrepair.diagnostics.parser_topology import (
    ambiguous_disulfide_parser_witness_blocker_issues,
)
from protrepair.diagnostics.source_coordination import (
    diagnose_source_coordination_omissions,
)
from protrepair.diagnostics.stereochemistry import (
    assess_standard_alpha_carbon_chirality,
    detect_sidechain_stereochemistry,
    sidechain_warnings,
    without_stereochemistry_warnings,
)
from protrepair.io.pdb_projection import prepare_rdkit_no_conect_pdb_block_projector
from protrepair.state.chemistry_observation import StructureChemistryObservation
from protrepair.state.structure_topology import (
    DisulfideEndpointMultiplicityContradiction,
    DisulfideTopologyConflict,
    DisulfideTopologyConflictReason,
    StructureDisulfideTopologyFacts,
)
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.backbone_availability import unresolved_atom_refs
from protrepair.transformer.refinement.spec import RepairRefinementSpec
from protrepair.transformer.refinement.speculative_planning import SpeculativeStopReason
from protrepair.workflow.contracts.planning import WorkflowPlanningContext
from protrepair.workflow.contracts.result import (
    ProcessResult,
    StructureValidationReport,
    WorkflowBranchReport,
    WorkflowBranchStatus,
)
from protrepair.workflow.engine.hydrogen import project_hydrogen_issues
from protrepair.workflow.engine.hydrogen_lengths import WorkflowHydrogenLengthPlan
from protrepair.workflow.engine.peptide_capping_reporting import PeptideCappingHistory
from protrepair.workflow.engine.runtime import WorkflowBranch
from protrepair.workflow.engine.site_protonation_reporting import SiteProtonationHistory
from protrepair.workflow.engine.span_reporting import SpanReconstructionEvidence


def finalize_workflow_result(
    *,
    branches: tuple[WorkflowBranch, ...],
    planning_context: WorkflowPlanningContext,
    component_library: ComponentLibrary,
    requested_analyses: frozenset[AnalysisKind],
    stop_reason: SpeculativeStopReason = SpeculativeStopReason.NO_PROPOSALS_AVAILABLE,
    preliminary_issues: tuple[ValidationIssue, ...] = (),
    repair_refinement: RepairRefinementSpec | None = None,
    hydrogen_length_plan: WorkflowHydrogenLengthPlan | None = None,
    span_reconstruction_evidence: SpanReconstructionEvidence | None = None,
    site_protonation_history: SiteProtonationHistory | None = None,
    peptide_capping_history: PeptideCappingHistory | None = None,
    retained_non_polymer_chemistry_evidence: tuple[SelectedRetainedChemistry, ...] = (),
    allow_retained_non_polymer_rdkit_fallback: bool = True,
) -> ProcessResult:
    """Select the preferred assessed branch and attach final diagnostics.

    Parameters
    ----------
    branches : tuple[WorkflowBranch, ...]
        Assessed terminal and frontier candidates.
    planning_context : WorkflowPlanningContext
        Selection policy and search limits for these candidates.
    component_library : ComponentLibrary
        Active chemistry for diagnostics and requested analyses.
    requested_analyses : frozenset[AnalysisKind]
        Analyses to compute on the selected structure.
    stop_reason : SpeculativeStopReason
        Why exploration ended.
    preliminary_issues : tuple[ValidationIssue, ...]
        Request-level issues to retain on the selected result.
    repair_refinement : RepairRefinementSpec or None
        Active local request whose included region requires H preparation,
        even without an explicit H-completion goal.
    hydrogen_length_plan : WorkflowHydrogenLengthPlan or None
        Input-bound observation and optional repair to run once on the
        selected candidate, before final diagnostics.
    span_reconstruction_evidence : SpanReconstructionEvidence or None
        Execution and ancestry evidence for explicit span requests.
    peptide_capping_history : PeptideCappingHistory or None
        Attempted peptide caps to reconcile against the final selected structure.
    retained_non_polymer_chemistry_evidence : tuple
        Explicit chemistry used for final current-state diagnostics.
    allow_retained_non_polymer_rdkit_fallback : bool
        Preparation policy used to report blocked H work.

    Returns
    -------
    ProcessResult
        Selected structure, branch assessment and current final diagnostics.
    """

    branch_report = _branch_report(
        branches=branches,
        planning_context=planning_context,
        stop_reason=stop_reason,
    )
    preferred_branch = branch_report.require_preferred_value(
        {branch.node_id: branch for branch in branches}
    )
    result = ProcessResult.from_transformation_result(
        preferred_branch.result,
        requested_goal_report=(branch_report.preferred_outcome().requested_goal_report),
        branch_report=branch_report,
    )
    if hydrogen_length_plan is not None:
        result = hydrogen_length_plan.complete(
            result, component_library=component_library
        )

    if branch_report.search_exhausted():
        retained_message = (
            "returning the preferred assessed retained candidate; "
            if result.structure is preferred_branch.result.structure
            else "applied the explicit terminal hydrogen length repair after selection; "
        )
        result = result.with_appended_issues(
            (
                ValidationIssue(
                    kind=ValidationIssueKind.WORKFLOW_SEARCH_EXHAUSTED,
                    severity=IssueSeverity.WARNING,
                    message=(
                        "workflow search reached "
                        "max_speculative_nodes="
                        f"{planning_context.max_speculative_nodes}; "
                        f"{retained_message}"
                        "requested goals and unresolved defects are reported separately"
                    ),
                ),
            )
        )
    parser_readability_issues = final_parser_readability_issues(
        result.structure,
        component_library=component_library,
    )
    if parser_readability_issues:
        result = result.with_appended_issues(parser_readability_issues)
    disulfide_topology_issues = _final_disulfide_topology_issues(result.structure)
    if disulfide_topology_issues:
        result = result.with_appended_issues(disulfide_topology_issues)
    source_coordination_issues = diagnose_source_coordination_omissions(
        result.structure
    )
    if source_coordination_issues:
        result = result.with_appended_issues(source_coordination_issues)
    validation = _final_validation(result.structure, component_library)
    result = replace(
        result,
        validation_report=validation,
        issues=(
            *without_stereochemistry_warnings(result.issues),
            *_final_geometry_issues(result, validation),
        ),
    )
    if preliminary_issues:
        result = result.with_appended_issues(preliminary_issues)
    result = replace(
        result,
        issues=project_hydrogen_issues(
            result,
            allow_retained_non_polymer_rdkit_fallback=allow_retained_non_polymer_rdkit_fallback,
            requested_goal_report=result.requested_goal_report,
            component_library=component_library,
            repair_refinement=repair_refinement,
            chemistry_observation=StructureChemistryObservation(
                result.structure,
                component_library=component_library,
                retained_non_polymer_chemistry_evidence=retained_non_polymer_chemistry_evidence,
            ),
        ),
    )
    if span_reconstruction_evidence is not None:
        result = replace(
            result,
            external_span_reconstruction_report=span_reconstruction_evidence.report_for(
                result.structure, selected_node=branch_report.preferred_node_id
            ),
        )
    if site_protonation_history is not None:
        result = replace(
            result,
            site_protonation_report=site_protonation_history.report(
                result.structure,
                branch_report.preferred_node_id,
                search_limited=branch_report.preferred_outcome().status
                is WorkflowBranchStatus.FRONTIER
                and branch_report.search_exhausted(),
            ),
        )
    if peptide_capping_history is not None:
        result = replace(
            result,
            peptide_capping_report=peptide_capping_history.report(
                result.structure,
                result.repairs,
                branch_report.preferred_node_id,
                limited=branch_report.preferred_outcome().status
                is WorkflowBranchStatus.FRONTIER
                and branch_report.search_exhausted(),
            ),
        )
    return _attach_requested_analyses(
        result,
        requested_analyses=requested_analyses,
    )


def _final_validation(
    structure: ProteinStructure, component_library: ComponentLibrary
) -> StructureValidationReport:
    """Measure before the run's backbone availability binding expires."""
    geometry, coverage = assess_heavy_geometry(
        structure, component_library=component_library
    )
    return StructureValidationReport(
        structure=structure,
        unavailable_atoms=unresolved_atom_refs(structure),
        heavy_geometry=geometry,
        reference_coverage=coverage,
        sidechain_stereochemistry=detect_sidechain_stereochemistry(
            structure, component_library=component_library
        ),
        alpha_carbon_chirality=assess_standard_alpha_carbon_chirality(structure),
    )


def _final_geometry_issues(
    result: ProcessResult,
    report: StructureValidationReport,
) -> tuple[ValidationIssue, ...]:
    """Report residual geometry once, preserving reconstructed span origins."""

    origins_by_residue = {
        residue_id: repair.provenance_origins
        for repair in result.repairs
        if repair.kind is RepairEventKind.ABSENT_RESIDUE_SPAN_RECONSTRUCTED
        for residue_id in repair.scope.residue_ids
    }
    stereo = sidechain_warnings(
        report.sidechain_stereochemistry.violations, history=result.issues
    )
    return tuple(
        replace(
            issue,
            provenance_origins=origins_by_residue.get(
                issue.scope.residue_ids[0], issue.provenance_origins
            ),
        )
        for issue in (*report.heavy_geometry.to_issues(), *stereo)
    )


def _final_disulfide_topology_issues(
    structure: ProteinStructure,
) -> tuple[ValidationIssue, ...]:
    """Return unresolved contradictions between S-S evidence and topology."""

    facts = StructureDisulfideTopologyFacts.from_structure(structure)
    return (
        *tuple(
            _disulfide_topology_conflict_issue(conflict) for conflict in facts.conflicts
        ),
        *tuple(
            _disulfide_endpoint_multiplicity_issue(contradiction)
            for contradiction in facts.endpoint_multiplicity_contradictions
        ),
    )


def _disulfide_endpoint_multiplicity_issue(
    contradiction: DisulfideEndpointMultiplicityContradiction,
) -> ValidationIssue:
    """Project one over-assigned disulfide sulfur into a terminal error."""

    partner_tokens = ", ".join(
        partner_atom_ref.display_token()
        for partner_atom_ref in contradiction.partner_atom_refs()
    )
    return ValidationIssue(
        kind=ValidationIssueKind.CHEMISTRY_CONTRADICTION,
        severity=IssueSeverity.ERROR,
        scope=EventScope.for_residue_set(contradiction.residue_ids()),
        message=(
            f"{contradiction.sulfur_atom_ref.display_token()} participates in multiple "
            f"canonical disulfide relationships "
            f"({len(contradiction.disulfide_atom_ref_pairs)}) with {partner_tokens}; "
            "canonical topology was preserved, "
            "but continuous refinement over the contradictory region was blocked "
            "rather than choosing a partner"
        ),
    )


def _disulfide_topology_conflict_issue(
    conflict: DisulfideTopologyConflict,
) -> ValidationIssue:
    """Project one typed disulfide topology conflict into a validation issue."""

    candidate = conflict.candidate
    if conflict.reason is DisulfideTopologyConflictReason.EXISTING_PAIR_RELATIONSHIP:
        reason = (
            "the candidate endpoint pair already has a noncovalent or unknown "
            "relationship"
        )
    else:
        reason = (
            "one candidate sulfur already has another inter-residue covalent partner"
        )
    return ValidationIssue(
        kind=ValidationIssueKind.CHEMISTRY_CONTRADICTION,
        severity=IssueSeverity.WARNING,
        scope=EventScope.for_residue_set(conflict.residue_ids()),
        message=(
            f"{candidate.left_residue_id.display_token()}-"
            f"{candidate.right_residue_id.display_token()} has unique SG-SG "
            f"evidence at {candidate.sg_distance_angstrom:.2f} A, but {reason}; "
            "canonical topology was preserved"
        ),
    )


def _branch_report(
    *,
    branches: tuple[WorkflowBranch, ...],
    planning_context: WorkflowPlanningContext,
    stop_reason: SpeculativeStopReason,
) -> WorkflowBranchReport:
    """Build the preference report for retained terminal and frontier candidates."""

    return WorkflowBranchReport.from_outcomes(
        tuple(branch.outcome for branch in branches),
        branch_preference_policy=planning_context.branch_preference_policy,
        stop_reason=stop_reason,
    )


def _attach_requested_analyses(
    result: ProcessResult,
    *,
    requested_analyses: frozenset[AnalysisKind],
) -> ProcessResult:
    """Attach structured analyses to one completed workflow result."""

    if not requested_analyses:
        return result

    return result.with_analyses(
        build_analysis_bundle(
            result.structure,
            requested_analyses=requested_analyses,
        )
    )


def final_parser_readability_issues(
    structure: ProteinStructure,
    *,
    component_library: ComponentLibrary,
) -> tuple[ValidationIssue, ...]:
    """Diagnose final parser readability from canonical output geometry.

    Parameters
    ----------
    structure : ProteinStructure
        Returned structure, including any partial completion.
    component_library : ComponentLibrary
        Definitions used to distinguish canonical and parser-inferred connections.

    Returns
    -------
    tuple[ValidationIssue, ...]
        Parser defects and topology blockers for final reporting.
    """

    pdb_block_projector = prepare_rdkit_no_conect_pdb_block_projector(structure)
    parser_probe = probe_rdkit_no_conect_parser_readability(
        structure,
        component_library=component_library,
        pdb_block_projector=pdb_block_projector,
    )
    parser_readability_issues = parser_probe.issues()
    if not parser_readability_issues:
        return ()

    parser_witness_clusters = parser_probe.extra_proximity_bond_clusters()
    ambiguous_disulfide_blockers = ambiguous_disulfide_parser_witness_blocker_issues(
        structure,
        clusters=parser_witness_clusters,
    )
    return (
        _linked_parser_readability_blocker_issues(
            parser_readability_issues,
            ambiguous_disulfide_blockers=ambiguous_disulfide_blockers,
        )
        + ambiguous_disulfide_blockers
    )


def _linked_parser_readability_blocker_issues(
    parser_readability_issues: tuple[ValidationIssue, ...],
    *,
    ambiguous_disulfide_blockers: tuple[ValidationIssue, ...],
) -> tuple[ValidationIssue, ...]:
    """Return parser-readability issues annotated with terminal blockers."""

    if not ambiguous_disulfide_blockers:
        return parser_readability_issues

    return tuple(
        (
            replace(
                issue,
                message=(
                    f"{issue.message}; parser-readability repair is blocked by "
                    "ambiguous disulfide topology, so ordinary parser-witness local "
                    "FF repair was not proposed"
                ),
            )
            if _issue_overlaps_any_blocker(
                issue,
                blockers=ambiguous_disulfide_blockers,
            )
            else issue
        )
        for issue in parser_readability_issues
    )


def _issue_overlaps_any_blocker(
    issue: ValidationIssue,
    *,
    blockers: tuple[ValidationIssue, ...],
) -> bool:
    """Return whether one issue shares structure/residue scope with blockers."""

    if not issue.scope.residue_ids:
        return True

    issue_residue_ids = frozenset(issue.scope.residue_ids)
    return any(
        not blocker.scope.residue_ids
        or bool(issue_residue_ids.intersection(blocker.scope.residue_ids))
        for blocker in blockers
    )
