"""Public workflow processing entrypoints over canonical structures."""

from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path

from protrepair.analysis.kinds import AnalysisKind, normalize_analysis_kinds
from protrepair.chemistry import build_default_component_library
from protrepair.chemistry.inference.retained_non_polymer_evidence import (
    retained_non_polymer_evidence_heavy_atom_elements,
)
from protrepair.chemistry.inference.smiles_correspondence import bind_smiles_assignment
from protrepair.chemistry.microstate.bound_protonation import (
    BoundSiteProtonations,
    site_protonation_run,
)
from protrepair.chemistry.retained_non_polymer.definition import (
    RetainedComponentAssignment,
)
from protrepair.chemistry.retained_non_polymer.evidence import (
    SelectedRetainedChemistry,
)
from protrepair.chemistry.retained_non_polymer.orthophosphate import (
    DepositedOrthophosphate,
)
from protrepair.diagnostics.events import ValidationIssue
from protrepair.diagnostics.kinds import IssueSeverity, ValidationIssueKind
from protrepair.diagnostics.source_microstate import (
    diagnose_ambiguous_charge_assignments,
    diagnose_source_microstate_contradictions,
)
from protrepair.diagnostics.water_contacts import stationary_water_run
from protrepair.errors import RdkitUnavailableError
from protrepair.io import read_structure
from protrepair.io.structure_ingress import apply_structure_normalization_policy
from protrepair.io.zero_occupancy import revisit_sidechain_omissions
from protrepair.sources.chemistry import RetainedChemistryOverride, SmilesAssignment
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.backbone_availability import backbone_repair_run
from protrepair.structure.bound_peptide_ports import BoundPeptidePorts, peptide_port_run
from protrepair.transformer.completion.backbone_rebuild import (
    rebuild_selected_backbones,
)
from protrepair.transformer.completion.terminal.cap_sequence import (
    qualified_peptide_neighbors,
)
from protrepair.workflow.contracts.hydrogen_lengths import HydrogenLengthRequest
from protrepair.workflow.contracts.planning import (
    WorkflowLigandContextMode,
    WorkflowPlanningContext,
    WorkflowSpanDonorAvailability,
)
from protrepair.workflow.contracts.policies import LigandPolicy
from protrepair.workflow.contracts.request import (
    RequestedGoalSet,
    StructureIngressOptions,
    WorkflowGoal,
    WorkflowTransformRequests,
)
from protrepair.workflow.contracts.result import ProcessResult
from protrepair.workflow.engine.finalization import finalize_workflow_result
from protrepair.workflow.engine.hydrogen_lengths import WorkflowHydrogenLengthPlan
from protrepair.workflow.engine.packing.reference import (
    prepare_workflow_packing_reference,
)
from protrepair.workflow.engine.runtime import execute_iterative_workflow


def process_canonical_structure(
    structure: ProteinStructure,
    *,
    ingress: StructureIngressOptions | None = None,
    requested_goals: Sequence[WorkflowGoal] = (),
    transform_requests: WorkflowTransformRequests | None = None,
    planning_context: WorkflowPlanningContext | None = None,
    analyses: Iterable[AnalysisKind] = frozenset(),
    hydrogen_lengths: HydrogenLengthRequest | None = None,
) -> ProcessResult:
    """Process a canonical structure through the current repair workflow."""

    active_ingress = StructureIngressOptions() if ingress is None else ingress
    normalized_structure = apply_structure_normalization_policy(
        structure, policy=active_ingress.structure_normalization_policy()
    )
    return run_normalized_workflow(
        normalized_structure,
        ingress=active_ingress,
        requested_goals=requested_goals,
        transform_requests=transform_requests,
        planning_context=planning_context,
        analyses=analyses,
        hydrogen_lengths=hydrogen_lengths,
    )


def run_normalized_workflow(
    normalized_structure: ProteinStructure,
    *,
    ingress: StructureIngressOptions,
    requested_goals: Sequence[WorkflowGoal] = (),
    transform_requests: WorkflowTransformRequests | None = None,
    planning_context: WorkflowPlanningContext | None = None,
    analyses: Iterable[AnalysisKind] = frozenset(),
    hydrogen_lengths: HydrogenLengthRequest | None = None,
) -> ProcessResult:
    """Run ordinary repairs and plan cap assessments on the same normalized input.

    Parameters
    ----------
    normalized_structure : ProteinStructure
        The input after retention, chain selection and any occupancy policy.
    ingress : StructureIngressOptions
        Already-applied ingress settings and the caller's retained chemistry.
    requested_goals : Sequence[WorkflowGoal]
        Independent repair goals, including H coverage or terminal OXT.
    transform_requests : WorkflowTransformRequests or None
        Requested transformations, including donor spans and peptide end caps.
    planning_context : WorkflowPlanningContext or None
        Explicit planning limits and policy, or the defaults for this input.
    analyses : Iterable[AnalysisKind]
        Analyses to evaluate on the selected structure.
    hydrogen_lengths : HydrogenLengthRequest or None
        Terminal hydrogen-length assessment or repair.

    Returns
    -------
    ProcessResult
        Selected structure and ordinary workflow reports.
    """
    requested_goal_set = RequestedGoalSet(tuple(requested_goals))
    active_transform_requests = (
        WorkflowTransformRequests()
        if transform_requests is None
        else transform_requests
    )
    normalized_analyses = normalize_analysis_kinds(analyses)
    component_library = build_default_component_library()
    availability = None
    initial_repairs = ()
    rebuild_issues = ()
    if active_transform_requests.rebuild_zero_occupancy_backbone:
        rebuilt, availability = rebuild_selected_backbones(
            normalized_structure, component_library
        )
        normalized_structure = rebuilt.structure
        initial_repairs = rebuilt.repairs
        rebuild_issues = rebuilt.issues
        if (
            availability is not None
            and ingress.omit_zero_occupancy_sidechain_heavy_atoms
        ):
            usable = frozenset(
                rid
                for rid, placements in availability.placements.items()
                if all(p.reason is None for p in placements)
            )
            normalized_structure, deferred_issues = revisit_sidechain_omissions(
                normalized_structure, usable
            )
            rebuild_issues += deferred_issues
            availability = replace(availability, source=normalized_structure)
    peptide_capping = active_transform_requests.peptide_capping
    peptide_ports = (
        None
        if peptide_capping is None
        else BoundPeptidePorts.bind(
            normalized_structure,
            qualified_gap_ports=qualified_peptide_neighbors(normalized_structure),
            only=None
            if peptide_capping.ports is None
            else tuple(p.atom_ref for p in peptide_capping.ports),
            graft_ids=frozenset(
                rid
                for request in active_transform_requests.external_span_reconstructions
                for rid in request.scope.absent_residue_ids
            ),
        )
    )

    active_planning_context = (
        _default_workflow_planning_context(
            ingress=ingress,
            transform_requests=active_transform_requests,
            has_retained_ligands=bool(normalized_structure.constitution.ligands),
        )
        if planning_context is None
        else planning_context
    )
    validated_retained_non_polymer_chemistry_evidence = (
        _validated_retained_non_polymer_chemistry_evidence(
            normalized_structure,
            ingress.retained_non_polymer_chemistry_overrides,
            use_ccd_orthophosphate_models=ingress.use_ccd_orthophosphate_models,
        )
    )
    with (
        backbone_repair_run(availability),
        peptide_port_run(peptide_ports),
        stationary_water_run(normalized_structure),
        site_protonation_run(
            BoundSiteProtonations.bind(
                normalized_structure, active_transform_requests.site_protonations
            )
        ),
    ):
        hydrogen_length_plan = WorkflowHydrogenLengthPlan.for_input(
            normalized_structure, hydrogen_lengths
        )
        initial_microstate_issues = diagnose_source_microstate_contradictions(
            normalized_structure, component_library=component_library
        )
        packing_reference = (
            None
            if active_transform_requests.reference_sidechain_packing is None
            else prepare_workflow_packing_reference(
                normalized_structure,
                active_transform_requests.reference_sidechain_packing,
            )
        )
        runtime_result = execute_iterative_workflow(
            normalized_structure,
            requested_goals=requested_goal_set,
            transform_requests=active_transform_requests,
            planning_context=active_planning_context,
            component_library=component_library,
            reference_structure=(
                None
                if packing_reference is None
                else packing_reference.reference_structure
            ),
            orphan_fragment_policy=active_transform_requests.orphan_fragment_policy,
            histidine_protonation=(
                active_transform_requests.histidine_protonation_request()
            ),
            retained_non_polymer_chemistry_evidence=(
                validated_retained_non_polymer_chemistry_evidence
            ),
            initial_repairs=initial_repairs,
            initial_issues=(*rebuild_issues, *initial_microstate_issues),
            terminal_repair_requested=(
                hydrogen_lengths is not None and hydrogen_lengths.repair
            ),
        )
        packing_reference_issues = (
            () if packing_reference is None else packing_reference.packing_result.issues
        )
        result = finalize_workflow_result(
            allow_retained_non_polymer_rdkit_fallback=active_transform_requests.allow_retained_non_polymer_rdkit_fallback,
            branches=runtime_result.branches,
            stop_reason=runtime_result.stop_reason,
            span_reconstruction_evidence=runtime_result.span_reconstruction_evidence,
            site_protonation_history=runtime_result.site_protonation_history,
            peptide_capping_history=runtime_result.peptide_capping_history,
            planning_context=active_planning_context,
            component_library=component_library,
            requested_analyses=normalized_analyses,
            preliminary_issues=packing_reference_issues,
            repair_refinement=active_transform_requests.repair_refinement,
            hydrogen_length_plan=hydrogen_length_plan,
            retained_non_polymer_chemistry_evidence=validated_retained_non_polymer_chemistry_evidence,
        )
        result = result.with_appended_issues(
            diagnose_ambiguous_charge_assignments(
                normalized_structure, result.structure
            )
        )
        if availability is None:
            return result
        return result.with_appended_issues(
            tuple(
                ValidationIssue.for_residue(
                    kind=ValidationIssueKind.BACKBONE_REBUILD_REFUSED,
                    severity=IssueSeverity.WARNING,
                    residue_id=rid,
                    component_id=placement.component,
                    atom_names=tuple(sorted(placement.targets)),
                    message=f"backbone placement no longer matches the selected structure: {reason}",
                )
                for rid, placements in availability.placements.items()
                for placement in placements
                if placement.reason is None
                and (
                    reason := availability.placement_refusal(
                        result.structure, placement
                    )
                )
                is not None
            )
        )


def process_structure_source(
    source: Path | str | ProteinStructure,
    *,
    ingress: StructureIngressOptions | None = None,
    selected_source_chain_ids: tuple[str, ...] | None = None,
    requested_goals: Sequence[WorkflowGoal] = (),
    transform_requests: WorkflowTransformRequests | None = None,
    planning_context: WorkflowPlanningContext | None = None,
    analyses: Iterable[AnalysisKind] = frozenset(),
    hydrogen_lengths: HydrogenLengthRequest | None = None,
) -> ProcessResult:
    """Normalize one supported source and process it through the workflow."""

    active_ingress = StructureIngressOptions() if ingress is None else ingress
    requested_goal_set = RequestedGoalSet(tuple(requested_goals))
    active_transform_requests = (
        WorkflowTransformRequests()
        if transform_requests is None
        else transform_requests
    )
    normalized_analyses = normalize_analysis_kinds(analyses)
    structure = normalize_source_structure(
        source,
        ingress=active_ingress,
        selected_source_chain_ids=selected_source_chain_ids,
    )
    return process_canonical_structure(
        structure,
        ingress=active_ingress,
        requested_goals=requested_goal_set.goals,
        transform_requests=active_transform_requests,
        planning_context=planning_context,
        analyses=normalized_analyses,
        hydrogen_lengths=hydrogen_lengths,
    )


def normalize_source_structure(
    source: Path | str | ProteinStructure,
    *,
    ingress: StructureIngressOptions,
    selected_source_chain_ids: tuple[str, ...] | None = None,
) -> ProteinStructure:
    """Normalize one supported source into the canonical structure model."""

    normalization_policy = ingress.structure_normalization_policy()
    if selected_source_chain_ids is not None:
        normalization_policy = replace(
            normalization_policy,
            selected_chain_ids=selected_source_chain_ids,
        )

    if isinstance(source, ProteinStructure):
        if selected_source_chain_ids is not None:
            raise ValueError(
                "selected_source_chain_ids applies only to raw source inputs"
            )
        return apply_structure_normalization_policy(
            source,
            policy=normalization_policy,
        )

    path = Path(source)
    return read_structure(
        path,
        policy=normalization_policy,
    )


def _default_workflow_planning_context(
    *,
    ingress: StructureIngressOptions,
    transform_requests: WorkflowTransformRequests,
    has_retained_ligands: bool,
) -> WorkflowPlanningContext:
    """Build the default explicit planning context from boundary inputs."""

    return WorkflowPlanningContext(
        ligand_context_mode=(
            WorkflowLigandContextMode.CONSIDER_IF_PRESENT
            if (
                has_retained_ligands
                if ingress.non_polymer_retention is not None
                else ingress.ligand_policy is LigandPolicy.KEEP
            )
            else WorkflowLigandContextMode.IGNORE
        ),
        span_donor_availability=(
            WorkflowSpanDonorAvailability.AVAILABLE
            if transform_requests.requests_external_span_reconstruction()
            else WorkflowSpanDonorAvailability.NONE
        ),
    )


def _validated_retained_non_polymer_chemistry_evidence(
    structure: ProteinStructure,
    overrides: tuple[RetainedChemistryOverride, ...],
    *,
    use_ccd_orthophosphate_models: bool,
) -> tuple[SelectedRetainedChemistry, ...]:
    """Bind explicit site overrides before selecting any deposited models."""

    if not overrides and not use_ccd_orthophosphate_models:
        return ()

    ligands_by_residue_id = {
        ligand.residue_id: ligand for ligand in structure.constitution.ligands
    }
    validated_evidence: list[SelectedRetainedChemistry] = []
    for override in overrides:
        ligand = ligands_by_residue_id.get(override.residue_id)
        if isinstance(override, SmilesAssignment):
            validated_evidence.append(
                bind_smiles_assignment(structure, override.residue_id, override.smiles)
            )
            continue
        if isinstance(override, RetainedComponentAssignment):
            expected = override.definition.component_id
            if ligand is None:
                target = structure.constitution.residue_or_ligand(override.residue_id)
                actual = (
                    "absent"
                    if target is None
                    else f"{structure.constitution.role_at(structure.constitution.residue_index(override.residue_id)).value} {target.component_id}"
                )
                raise ValueError(
                    f"{override.residue_id!r}: expected kept ligand {expected}, found {actual}; inspect structure.constitution.ligands"
                )
            if ligand.component_id != expected:
                raise ValueError(
                    f"{override.residue_id!r}: expected kept ligand {expected}, found {ligand.component_id}"
                )
            validated_evidence.append(override)
            continue

        evidence = override.to_evidence()
        if ligand is None:
            raise ValueError(
                "retained non-polymer chemistry override must target one kept "
                "retained non-polymer residue after ingress normalization: "
                f"{override.residue_id.display_token()}"
            )

        present_heavy_atom_names = tuple(
            atom_site.name
            for atom_site in ligand.atom_sites
            if not atom_site.is_hydrogen()
        )
        if set(present_heavy_atom_names) != set(evidence.heavy_atom_names):
            raise ValueError(
                "retained non-polymer chemistry override heavy_atom_names must "
                "match the kept residue heavy-atom set exactly for "
                f"{override.residue_id.display_token()}"
            )

        try:
            expected_heavy_atom_elements = (
                retained_non_polymer_evidence_heavy_atom_elements(evidence)
            )
        except RdkitUnavailableError as error:
            raise RdkitUnavailableError(
                "retained non-polymer chemistry override validation requires "
                "the required RDKit backend for "
                f"{override.residue_id.display_token()}"
            ) from error
        except (RuntimeError, ValueError) as error:
            raise ValueError(
                "invalid retained non-polymer chemistry override for "
                f"{override.residue_id.display_token()}: SMILES evidence could "
                "not be parsed or projected"
            ) from error
        for atom_name, expected_element in zip(
            evidence.heavy_atom_names,
            expected_heavy_atom_elements,
            strict=True,
        ):
            observed_element = ligand.atom_site(atom_name).element
            if observed_element != expected_element:
                raise ValueError(
                    "retained non-polymer chemistry override element mismatch for "
                    f"{override.residue_id.display_token()} atom {atom_name}: "
                    f"observed {observed_element}, expected {expected_element}"
                )

        validated_evidence.append(evidence)

    if use_ccd_orthophosphate_models:
        overridden = {item.residue_id for item in validated_evidence}
        for ligand in structure.constitution.ligands:
            if ligand.residue_id not in overridden:
                model = DepositedOrthophosphate.for_residue(ligand)
                if model is not None:
                    validated_evidence.append(model)

    return tuple(validated_evidence)
