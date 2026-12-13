"""Unit tests for workflow action domain admissibility."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from tests.support.canonical_builders import (
    atom_payload,
    chain_payload,
    residue_payload,
)
from tests.support.canonical_builders import (
    build_bonded_structure as build_structure,
)
from tests.support.refinement_benchmarks import resolve_fixture_path
from tests.support.refinement_cases import EXPLORATORY_REFINEMENT_FIXTURE_SOURCES
from tests.support.retained_non_polymer_components import (
    build_retained_non_polymer_component_library,
)

from protrepair.chemistry import build_default_component_library
from protrepair.chemistry.microstate.preparation import AminoAcidPreparation
from protrepair.geometry import Vec3
from protrepair.io import read_structure
from protrepair.scope import (
    AbsentResidueSpanScope,
    ResidueSetScope,
    WholeStructureScope,
)
from protrepair.state import (
    HydrogenCoverageState,
    SidechainHeavyAtomCompletenessState,
    StructureBoundaryStateFacts,
)
from protrepair.state.chemistry_observation import StructureChemistryObservation
from protrepair.state.structure_topology import (
    StructureDisulfideHydrogenFacts,
    StructureDisulfideTopologyFacts,
)
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.polymer_blueprint import (
    PolymerBlueprint,
    PolymerChainBlueprint,
    PolymerResidueSlot,
)
from protrepair.structure.provenance import FileFormat
from protrepair.structure.snapshot import ProteinStructureSnapshot
from protrepair.transformer.completion.terminal.augmentation import (
    augment_c_terminal_oxt,
)
from protrepair.transformer.continuous.binding_policy import (
    ManualContinuousRelaxationBinding,
)
from protrepair.transformer.continuous.settings import ContinuousRelaxationForceField
from protrepair.transformer.local import LocalScopeSpec
from protrepair.transformer.local.projection import (
    LocalContinuousExecutionResidueProjection,
)
from protrepair.transformer.refinement.spec import RepairRefinementSpec
from protrepair.workflow.actions.external_span_reconstruction import (
    ExternalSpanReconstructionTransformer,
)
from protrepair.workflow.actions.heavy_completion import HeavyAtomCompletionTransformer
from protrepair.workflow.actions.hydrogen_completion import (
    HydrogenCompletionTransformer,
)
from protrepair.workflow.actions.local_refinement import LocalRefinementTransformer
from protrepair.workflow.actions.retained_non_polymer_hydrogen_completion import (
    RetainedNonPolymerHydrogenCompletionTransformer,
)
from protrepair.workflow.actions.terminal_augmentation import (
    TerminalAugmentationTransformer,
)
from protrepair.workflow.contracts import (
    ExternalSpanReconstructionSpec,
    RequestedGoalSet,
    WorkflowPlanningContext,
    WorkflowSpanDonorAvailability,
    WorkflowTransformRequests,
    requested_process_goal,
)
from protrepair.workflow.planning.action.domain import WorkflowActionDomain
from protrepair.workflow.planning.action.registry import (
    action_adoption_for_registry,
    action_registry_entry_for_type,
)
from protrepair.workflow.planning.assessment.deficits import (
    WorkflowDeficitObservation,
    WorkflowStateDeficit,
)
from protrepair.workflow.planning.completion import transformer_candidates
from protrepair.workflow.planning.default_action_registry import (
    WORKFLOW_ACTION_REGISTRY,
)
from protrepair.workflow.planning.default_action_registry.completion_proposals import (
    hydrogen_completion_is_admissible,
    hydrogen_completion_proposals,
)
from protrepair.workflow.planning.default_action_registry.terminal_proposals import (
    terminal_augmentation_proposals,
)
from protrepair.workflow.planning.default_action_registry.topology_proposals import (
    polymer_hydrogen_topology_resolution_proposals,
)
from protrepair.workflow.planning.intrinsic_geometry import PlanningIntrinsicGeometry
from protrepair.workflow.planning.planner import plan_workflow_actions


def test_heavy_completion_domain_is_admissible_for_required_atom_coverage() -> None:
    """Heavy completion should be admissible when required atom coverage remains."""

    domain = _workflow_action_domain(
        _sidechain_incomplete_structure(),
        requested_goals=RequestedGoalSet(
            (
                requested_process_goal(
                    scope=WholeStructureScope(),
                    value=SidechainHeavyAtomCompletenessState.COMPLETE,
                ),
            )
        ),
    )

    assert _is_admissible(HeavyAtomCompletionTransformer, domain)
    assert not _is_admissible(HydrogenCompletionTransformer, domain)


def test_hydrogen_completion_domain_waits_for_atom_coverage_prerequisites() -> None:
    """Hydrogen completion should stay inadmissible until heavy coverage is clear."""

    missing_heavy_domain = _workflow_action_domain(
        _sidechain_incomplete_structure(),
        requested_goals=RequestedGoalSet(
            (
                requested_process_goal(
                    scope=WholeStructureScope(),
                    value=HydrogenCoverageState.COMPLETE,
                ),
            )
        ),
    )
    heavy_complete_domain = _workflow_action_domain(
        augment_c_terminal_oxt(_heavy_complete_structure()).structure,
        requested_goals=RequestedGoalSet(
            (
                requested_process_goal(
                    scope=WholeStructureScope(),
                    value=HydrogenCoverageState.COMPLETE,
                ),
            )
        ),
    )

    assert not _is_admissible(HydrogenCompletionTransformer, missing_heavy_domain)
    assert _is_admissible(HydrogenCompletionTransformer, heavy_complete_domain)


def test_hydrogen_completion_domain_does_not_treat_adoption_as_coverage() -> None:
    """A prior action does not establish its intended result on the current state."""

    domain = _workflow_action_domain(
        _sidechain_incomplete_structure(),
        requested_goals=RequestedGoalSet(
            (
                requested_process_goal(
                    scope=WholeStructureScope(),
                    value=HydrogenCoverageState.COMPLETE,
                ),
            )
        ),
        adopted_transformers=(
            HeavyAtomCompletionTransformer.from_completion_scope(
                scope=_whole_structure_residue_scope()
            ),
        ),
    )

    assert not _is_admissible(HydrogenCompletionTransformer, domain)


def test_retained_non_polymer_hydrogen_completion_domain_is_admissible() -> None:
    """Retained non-polymer hydrogen completion should be admissible."""

    domain = _workflow_action_domain(
        _retained_non_polymer_hydrogen_structure(),
        requested_goals=RequestedGoalSet(
            (
                requested_process_goal(
                    scope=WholeStructureScope(),
                    value=HydrogenCoverageState.COMPLETE,
                ),
            )
        ),
        component_library=build_retained_non_polymer_component_library(),
    )
    strict_domain = _workflow_action_domain(
        _retained_non_polymer_hydrogen_structure(),
        requested_goals=RequestedGoalSet(
            (
                requested_process_goal(
                    scope=WholeStructureScope(),
                    value=HydrogenCoverageState.COMPLETE,
                ),
            )
        ),
        transform_requests=WorkflowTransformRequests(
            allow_retained_non_polymer_rdkit_fallback=False,
        ),
        component_library=build_retained_non_polymer_component_library(),
    )

    assert not _is_admissible(HydrogenCompletionTransformer, domain)
    assert _is_admissible(RetainedNonPolymerHydrogenCompletionTransformer, domain)
    assert _is_admissible(
        RetainedNonPolymerHydrogenCompletionTransformer,
        strict_domain,
    )


def test_retained_non_polymer_domain_admits_strict_fallback_diagnostic() -> None:
    """Strict workflow policy should admit the action that reports fallback blocking."""

    pytest.importorskip("rdkit")
    structure = _template_less_retained_non_polymer_hydrogen_structure()
    requested_goals = RequestedGoalSet(
        (
            requested_process_goal(
                scope=WholeStructureScope(),
                value=HydrogenCoverageState.COMPLETE,
            ),
        )
    )
    permissive_domain = _workflow_action_domain(
        structure,
        requested_goals=requested_goals,
    )
    strict_domain = _workflow_action_domain(
        structure,
        requested_goals=requested_goals,
        transform_requests=WorkflowTransformRequests(
            allow_retained_non_polymer_rdkit_fallback=False,
        ),
    )

    assert any(
        fact.requires_hydrogen_completion() and fact.depends_on_rdkit_fallback_support()
        for fact in (
            permissive_domain.chemistry_readiness_facts.retained_non_polymer_facts
        )
    )
    assert _is_admissible(
        RetainedNonPolymerHydrogenCompletionTransformer,
        permissive_domain,
    )
    assert _is_admissible(
        RetainedNonPolymerHydrogenCompletionTransformer,
        strict_domain,
    )


def test_retained_non_polymer_hydrogen_domain_blocks_complete_strict_fallback() -> None:
    """Strict mode should not loop on an already-complete RDKit fallback surface."""

    pytest.importorskip("rdkit")
    structure = _template_less_retained_non_polymer_complete_hydrogen_structure()
    requested_goals = RequestedGoalSet(
        (
            requested_process_goal(
                scope=WholeStructureScope(),
                value=HydrogenCoverageState.COMPLETE,
            ),
        )
    )
    domain = _workflow_action_domain(
        structure,
        requested_goals=requested_goals,
        transform_requests=WorkflowTransformRequests(
            allow_retained_non_polymer_rdkit_fallback=False,
        ),
    )

    assert any(
        fact.depends_on_rdkit_fallback_support()
        and not fact.requires_hydrogen_completion()
        for fact in domain.chemistry_readiness_facts.retained_non_polymer_facts
    )
    assert not _is_admissible(
        RetainedNonPolymerHydrogenCompletionTransformer,
        domain,
    )


def test_retained_non_polymer_hydrogen_domain_accepts_partial_template_surface() -> (
    None
):
    """Linked glycans should not require full component topology to add Hs."""

    domain = _workflow_action_domain(
        read_structure(
            resolve_fixture_path(
                EXPLORATORY_REFINEMENT_FIXTURE_SOURCES[
                    "2h6o-glycan-problematic"
                ].output_path
            )
        ),
        requested_goals=RequestedGoalSet(
            (
                requested_process_goal(
                    scope=WholeStructureScope(),
                    value=HydrogenCoverageState.COMPLETE,
                ),
            )
        ),
    )

    assert any(
        fact.requires_hydrogen_completion()
        and fact.heavy_atom_topology_availability_state.value == "absent"
        for fact in domain.chemistry_readiness_facts.retained_non_polymer_facts
    )
    assert _is_admissible(RetainedNonPolymerHydrogenCompletionTransformer, domain)


def test_external_span_domain_requires_selected_gap_and_donor_context() -> None:
    """Donor span reconstruction should require both request and donor context."""

    transform_requests = WorkflowTransformRequests(
        external_span_reconstructions=(_internal_gap_reconstruction_spec(),),
    )
    blocked_domain = _workflow_action_domain(
        _gap_structure(),
        transform_requests=transform_requests,
        planning_context=WorkflowPlanningContext(
            span_donor_availability=WorkflowSpanDonorAvailability.NONE,
        ),
    )
    admissible_domain = _workflow_action_domain(
        _gap_structure(),
        transform_requests=transform_requests,
        planning_context=WorkflowPlanningContext(
            span_donor_availability=WorkflowSpanDonorAvailability.AVAILABLE,
        ),
    )

    assert not _is_admissible(ExternalSpanReconstructionTransformer, blocked_domain)
    assert _is_admissible(ExternalSpanReconstructionTransformer, admissible_domain)


def test_workflow_action_domain_exposes_cohesive_read_views() -> None:
    """Action-domain query families should be owned by focused read views."""

    domain = _workflow_action_domain(_heavy_complete_structure())

    assert domain.completion.requires_atom_completion() is False
    assert domain.explicit_repair.prerequisite_residue_ids() == ()
    assert domain.memory.has_prior_augmentation_adoption() is False
    assert domain.burden.has_intrinsic_geometry_burden() is False
    assert domain.span_reconstruction.allows_reconstruction() is False


@pytest.mark.parametrize("change", ["carrier", "library"])
def test_action_domain_rejects_geometry_from_a_different_context(change: str) -> None:
    domain = _workflow_action_domain(_heavy_complete_structure())
    other = _workflow_action_domain(
        _heavy_complete_structure() if change == "carrier" else domain.structure,
        component_library=(
            replace(domain.component_library)
            if change == "library"
            else domain.component_library
        ),
    )
    geometry = PlanningIntrinsicGeometry(
        other.structure, other.component_library, other.chemistry_readiness_facts
    )

    with pytest.raises(ValueError, match="geometry"):
        replace(domain, deficits=replace(domain.deficits, geometry=geometry))


def test_local_refinement_domain_can_use_prior_augmentation_memory() -> None:
    """Local refinement admissibility may come from prior augmentation memory."""

    residue_id = ResidueId("A", 1)
    domain = _workflow_action_domain(
        _heavy_complete_structure(),
        transform_requests=WorkflowTransformRequests(
            repair_refinement=RepairRefinementSpec(
                scope_spec=LocalScopeSpec.from_residues((residue_id,)),
                binding=ManualContinuousRelaxationBinding(
                    ContinuousRelaxationForceField.UFF
                ),
            )
        ),
        adopted_transformers=(
            HeavyAtomCompletionTransformer.from_completion_scope(
                scope=_whole_structure_residue_scope()
            ),
        ),
    )

    assert _is_admissible(LocalRefinementTransformer, domain)


def test_automatic_local_refinement_stays_blocked_after_prior_refinement() -> None:
    """Prior local refinement should block generic automatic re-entry."""

    residue_id = ResidueId("A", 1)
    adopted_refinement = LocalRefinementTransformer.from_repair_refinement(
        RepairRefinementSpec(
            scope_spec=LocalScopeSpec.from_residues((residue_id,)),
            binding=ManualContinuousRelaxationBinding(
                ContinuousRelaxationForceField.UFF
            ),
        )
    )
    structure = _heavy_complete_structure()
    domain = _workflow_action_domain(
        structure,
        adopted_transformers=(adopted_refinement,),
    )

    assert not _is_admissible(LocalRefinementTransformer, domain)


def test_explicit_repair_refinement_requires_local_atom_completion() -> None:
    """Explicit repair should make local heavy completion admissible without goals."""

    residue_id = ResidueId("A", 1)
    domain = _workflow_action_domain(
        _sidechain_incomplete_structure(),
        transform_requests=WorkflowTransformRequests(
            repair_refinement=RepairRefinementSpec(
                scope_spec=LocalScopeSpec.from_residues((residue_id,)),
                binding=ManualContinuousRelaxationBinding(
                    ContinuousRelaxationForceField.UFF
                ),
            )
        ),
    )

    assert domain.explicit_repair.atom_completion_residue_ids() == (residue_id,)
    assert _is_admissible(HeavyAtomCompletionTransformer, domain)
    assert not _is_admissible(HydrogenCompletionTransformer, domain)


def test_explicit_repair_refinement_requires_local_hydrogen_completion() -> None:
    """Explicit repair should make local hydrogen completion admissible."""

    residue_id = ResidueId("A", 1)
    domain = _workflow_action_domain(
        augment_c_terminal_oxt(_heavy_complete_structure()).structure,
        transform_requests=WorkflowTransformRequests(
            repair_refinement=RepairRefinementSpec(
                scope_spec=LocalScopeSpec.from_residues((residue_id,)),
                binding=ManualContinuousRelaxationBinding(
                    ContinuousRelaxationForceField.UFF
                ),
            )
        ),
    )

    assert domain.explicit_repair.hydrogen_missing_residue_ids() == (residue_id,)
    assert _is_admissible(HydrogenCompletionTransformer, domain)


@pytest.mark.parametrize("whole_h", (False, True))
@pytest.mark.parametrize("local_h", (False, True))
def test_hydrogen_preparation_activation_agrees_for_domain_and_cold_calls(
    whole_h, local_h
):
    source = _heavy_complete_structure()
    goals = RequestedGoalSet(
        (
            requested_process_goal(
                scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
            ),
        )
        if whole_h
        else ()
    )
    requests = WorkflowTransformRequests(
        repair_refinement=RepairRefinementSpec(
            scope_spec=LocalScopeSpec.from_residues((ResidueId("A", 1),)),
            binding=ManualContinuousRelaxationBinding(
                ContinuousRelaxationForceField.UFF
            ),
        )
        if local_h
        else None
    )
    domain = _workflow_action_domain(
        source, requested_goals=goals, transform_requests=requests
    )
    required = domain.explicit_repair.prerequisite_residue_ids()
    assert domain.hydrogen_preparation_is_requested() is (whole_h or local_h)
    assert goals.requests_hydrogen_preparation(required_residue_ids=required) is (
        whole_h or local_h
    )
    cold = transformer_candidates.plan_hydrogen_completion_transformers(
        source,
        requested_goals=goals,
        component_library=domain.component_library,
        required_residue_ids=required,
    )
    assert domain.hydrogen_planning_outcome == cold


@pytest.mark.parametrize("empty", (False, True))
def test_hydrogen_admissibility_and_proposals_share_one_complete_plan(empty):
    source = augment_c_terminal_oxt(_heavy_complete_structure()).structure
    if empty:
        source = build_structure(chains=(), source_format=FileFormat.PDB)
    domain = _workflow_action_domain(
        source,
        requested_goals=RequestedGoalSet(
            (
                requested_process_goal(
                    scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
                ),
            )
        ),
    )
    original = transformer_candidates.plan_hydrogen_completion_transformers
    with patch.object(
        transformer_candidates, "plan_hydrogen_completion_transformers", wraps=original
    ) as plan:
        admissible = hydrogen_completion_is_admissible(domain)
        first = hydrogen_completion_proposals(domain)
        second = hydrogen_completion_proposals(domain)
    assert admissible == bool(first)
    assert bool(first) is not empty
    assert first == second
    assert plan.call_count == 1
    assert plan.call_args.kwargs["observed_preparation"].context.source is source
    assert domain.hydrogen_planning_outcome is domain.hydrogen_planning_outcome


def test_local_hydrogen_activation_does_not_select_other_residues_or_termini():
    source = read_structure(Path("tests/fixtures/pdb/1aho.pdb")).without_hydrogens()
    terminal_id = ResidueId("A", 64)
    source = source.without_atom_refs((AtomRef(terminal_id, "OXT"),))
    selected = (ResidueId("A", 1),)
    library = build_default_component_library()
    planned = transformer_candidates.plan_hydrogen_completion_transformers(
        source,
        requested_goals=RequestedGoalSet(),
        component_library=library,
        required_residue_ids=selected,
    )
    assert len(planned.transformers) == 1
    assert planned.transformers[0].covered_residue_ids() == frozenset(selected)
    assert (
        TerminalAugmentationTransformer.planned_candidate(
            source,
            boundary_facts=StructureBoundaryStateFacts.from_structure(source),
            requested_goals=RequestedGoalSet(),
            component_library=library,
            required_residue_ids=selected,
        )
        is None
    )
    global_terminal = TerminalAugmentationTransformer.planned_candidate(
        source,
        boundary_facts=StructureBoundaryStateFacts.from_structure(source),
        requested_goals=RequestedGoalSet(
            (
                requested_process_goal(
                    scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
                ),
            )
        ),
        component_library=library,
    )
    assert global_terminal is not None
    assert global_terminal.covered_residue_ids() == frozenset((terminal_id,))


def test_single_planning_pass_derives_observed_polymer_targets_once():
    source = read_structure(Path("tests/fixtures/pdb/1aho.pdb"))
    initialize = AminoAcidPreparation.__init__
    with patch.object(
        AminoAcidPreparation, "__init__", autospec=True, side_effect=initialize
    ) as constructor:
        outcome = plan_workflow_actions(
            source,
            requested_goals=RequestedGoalSet(
                (
                    requested_process_goal(
                        scope=WholeStructureScope(),
                        value=HydrogenCoverageState.COMPLETE,
                    ),
                )
            ),
            transform_requests=WorkflowTransformRequests(),
        )
    assert outcome.proposals
    assert constructor.call_count == 1


def test_inactive_hydrogen_plan_never_acquires_preparation():
    domain = _workflow_action_domain(_heavy_complete_structure())
    with patch.object(
        AminoAcidPreparation,
        "__init__",
        side_effect=AssertionError("inactive preparation"),
    ):
        assert not hydrogen_completion_is_admissible(domain)
        assert not hydrogen_completion_proposals(domain)
        assert not terminal_augmentation_proposals(domain)
    assert domain.hydrogen_planning_outcome is domain.hydrogen_planning_outcome


def test_failed_hydrogen_plan_is_not_cached_as_an_empty_success():
    domain = _workflow_action_domain(
        _heavy_complete_structure(),
        requested_goals=RequestedGoalSet(
            (
                requested_process_goal(
                    scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
                ),
            )
        ),
    )
    with patch.object(
        transformer_candidates,
        "plan_hydrogen_completion_transformers",
        side_effect=ValueError("failed planning"),
    ) as plan:
        for _ in range(2):
            with pytest.raises(ValueError, match="failed planning"):
                hydrogen_completion_proposals(domain)
    assert plan.call_count == 2


@pytest.mark.parametrize("terminal_first", (False, True))
def test_domain_rebinds_old_count_preparation_only_once(terminal_first):
    source = read_structure(Path("tests/fixtures/pdb/1aho.pdb"))
    original = _workflow_action_domain(
        source,
        requested_goals=RequestedGoalSet(
            (
                requested_process_goal(
                    scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
                ),
            )
        ),
    )
    old_preparation = (
        original.chemistry_observation.hydrogen_expectation_model.polymer_preparation
    )
    current = source.with_provenance(source.provenance)
    observation = original.chemistry_observation.for_structure(current)
    assert observation.hydrogen_expectation_model.polymer_preparation is old_preparation
    domain = replace(
        original,
        chemistry_observation=observation,
        disulfide_topology_facts=StructureDisulfideTopologyFacts.from_structure(
            current
        ),
        disulfide_hydrogen_facts=StructureDisulfideHydrogenFacts.from_structure(
            current
        ),
    )
    initialize = AminoAcidPreparation.__init__
    with patch.object(
        AminoAcidPreparation, "__init__", autospec=True, side_effect=initialize
    ) as constructor:
        if terminal_first:
            terminal_augmentation_proposals(domain)
        assert polymer_hydrogen_topology_resolution_proposals(domain)
        rebound = domain.observed_preparation
        hydrogen_completion_proposals(domain)
        terminal_augmentation_proposals(domain)
        assert domain.observed_preparation is rebound
    assert constructor.call_count == 1
    assert rebound.context.source is current
    assert rebound is not old_preparation


def _workflow_action_domain(
    structure,
    *,
    requested_goals: RequestedGoalSet | None = None,
    transform_requests: WorkflowTransformRequests | None = None,
    planning_context: WorkflowPlanningContext | None = None,
    component_library=None,
    adopted_transformers=(),
) -> WorkflowActionDomain:
    active_component_library = (
        build_default_component_library()
        if component_library is None
        else component_library
    )
    active_requested_goals = (
        RequestedGoalSet() if requested_goals is None else requested_goals
    )
    active_transform_requests = (
        WorkflowTransformRequests()
        if transform_requests is None
        else transform_requests
    )
    active_planning_context = (
        WorkflowPlanningContext() if planning_context is None else planning_context
    )
    observation = StructureChemistryObservation(
        structure, component_library=active_component_library
    )
    coverage_facts, chemistry_readiness_facts = observation.whole_structure_facts()
    disulfide_topology_facts = StructureDisulfideTopologyFacts.from_structure(structure)
    disulfide_hydrogen_facts = StructureDisulfideHydrogenFacts.from_structure(structure)
    state_deficit = WorkflowStateDeficit.from_facts(
        coverage_facts=coverage_facts,
        chemistry_readiness_facts=chemistry_readiness_facts,
        disulfide_topology_facts=disulfide_topology_facts,
        disulfide_hydrogen_facts=disulfide_hydrogen_facts,
        requested_goals=active_requested_goals,
        planning_context=active_planning_context,
    )
    explicit_repair_refinement_execution_projection = None
    if active_transform_requests.repair_refinement is not None:
        project_execution_residues = (
            LocalContinuousExecutionResidueProjection.from_scope_spec
        )
        explicit_repair_refinement_execution_projection = project_execution_residues(
            ProteinStructureSnapshot.from_structure(structure),
            active_transform_requests.repair_refinement.resolved_execution_scope_spec(),
            context_radius_angstrom=(
                active_transform_requests.repair_refinement.config.context_radius_angstrom
            ),
            component_library=active_component_library,
        )
    return WorkflowActionDomain(
        chemistry_observation=observation,
        requested_goals=active_requested_goals,
        transform_requests=active_transform_requests,
        planning_context=active_planning_context,
        deficits=WorkflowDeficitObservation(
            non_geometry=state_deficit,
            geometry=None,
            requested_goals=active_requested_goals,
            planning_context=active_planning_context,
        ),
        boundary_facts=StructureBoundaryStateFacts.from_structure(structure),
        disulfide_topology_facts=disulfide_topology_facts,
        disulfide_hydrogen_facts=disulfide_hydrogen_facts,
        explicit_repair_refinement_execution_projection=(
            explicit_repair_refinement_execution_projection
        ),
        adopted_actions=tuple(
            adoption
            for adopted_transformer in adopted_transformers
            if (
                adoption := action_adoption_for_registry(
                    adopted_transformer,
                    registry=WORKFLOW_ACTION_REGISTRY,
                )
            )
            is not None
        ),
    )


def _is_admissible(action_type, domain: WorkflowActionDomain) -> bool:
    entry = action_registry_entry_for_type(
        action_type,
        registry=WORKFLOW_ACTION_REGISTRY,
    )
    assert entry is not None
    return entry.is_admissible(domain)


def _sidechain_incomplete_structure():
    return build_structure(
        chains=(
            chain_payload(
                "A",
                (
                    residue_payload(
                        component_id="ALA",
                        residue_id=ResidueId("A", 1),
                        atoms=(
                            atom_payload("N", "N", Vec3(0.0, 0.0, 0.0)),
                            atom_payload("CA", "C", Vec3(1.0, 0.0, 0.0)),
                            atom_payload("C", "C", Vec3(2.0, 0.0, 0.0)),
                            atom_payload("O", "O", Vec3(3.0, 0.0, 0.0)),
                        ),
                    ),
                ),
            ),
        ),
        source_format=FileFormat.PDB,
        source_name="workflow-action-domain-sidechain-incomplete",
    )


def _heavy_complete_structure():
    return build_structure(
        chains=(
            chain_payload(
                "A",
                (
                    residue_payload(
                        component_id="ALA",
                        residue_id=ResidueId("A", 1),
                        atoms=(
                            atom_payload("N", "N", Vec3(0.0, 0.0, 0.0)),
                            atom_payload("CA", "C", Vec3(1.0, 0.0, 0.0)),
                            atom_payload("C", "C", Vec3(2.0, 0.0, 0.0)),
                            atom_payload("O", "O", Vec3(3.0, 0.0, 0.0)),
                            atom_payload("CB", "C", Vec3(1.0, 1.0, 0.0)),
                        ),
                    ),
                ),
            ),
        ),
        source_format=FileFormat.PDB,
        source_name="workflow-action-domain-heavy-complete",
    )


def _retained_non_polymer_hydrogen_structure():
    return build_structure(
        chains=(),
        ligands=(
            residue_payload(
                component_id="LIG",
                residue_id=ResidueId("L", 1),
                atoms=(
                    atom_payload("C1", "C", Vec3(4.0, 0.0, 0.0)),
                    atom_payload("O1", "O", Vec3(5.2, 0.0, 0.0)),
                    atom_payload("N1", "N", Vec3(4.0, 1.2, 0.0)),
                ),
                is_hetero=True,
            ),
        ),
        source_format=FileFormat.PDB,
        source_name="workflow-action-domain-retained-non-polymer-hydrogen",
    )


def _template_less_retained_non_polymer_hydrogen_structure():
    return build_structure(
        chains=(),
        ligands=(
            residue_payload(
                component_id="UNK",
                residue_id=ResidueId("L", 1),
                atoms=(
                    atom_payload("C1", "C", Vec3(4.0, 0.0, 0.0)),
                    atom_payload("O1", "O", Vec3(5.4, 0.0, 0.0)),
                ),
                is_hetero=True,
            ),
        ),
        source_format=FileFormat.PDB,
        source_name="workflow-action-domain-template-less-retained-non-polymer",
    )


def _template_less_retained_non_polymer_complete_hydrogen_structure():
    return build_structure(
        chains=(),
        ligands=(
            residue_payload(
                component_id="UNK",
                residue_id=ResidueId("L", 1),
                atoms=(
                    atom_payload("C1", "C", Vec3(4.0, 0.0, 0.0)),
                    atom_payload("O1", "O", Vec3(5.4, 0.0, 0.0)),
                    atom_payload("H001", "H", Vec3(3.6, 0.9, 0.0)),
                    atom_payload("H002", "H", Vec3(3.6, -0.9, 0.0)),
                    atom_payload("H003", "H", Vec3(3.8, 0.0, 0.9)),
                    atom_payload("H004", "H", Vec3(5.7, 0.8, 0.0)),
                ),
                is_hetero=True,
            ),
        ),
        source_format=FileFormat.PDB,
        source_name=(
            "workflow-action-domain-template-less-retained-non-polymer-complete-h"
        ),
    )


def _gap_structure():
    return build_structure(
        chains=(
            chain_payload(
                "A",
                (
                    residue_payload(
                        component_id="ALA",
                        residue_id=ResidueId("A", 1),
                        atoms=(
                            atom_payload("N", "N", Vec3(0.0, 0.0, 0.0)),
                            atom_payload("CA", "C", Vec3(1.0, 0.0, 0.0)),
                            atom_payload("C", "C", Vec3(2.0, 0.0, 0.0)),
                            atom_payload("O", "O", Vec3(3.0, 0.0, 0.0)),
                            atom_payload("CB", "C", Vec3(1.0, 1.0, 0.0)),
                        ),
                    ),
                    residue_payload(
                        component_id="GLY",
                        residue_id=ResidueId("A", 4),
                        atoms=(
                            atom_payload("N", "N", Vec3(4.0, 0.0, 0.0)),
                            atom_payload("CA", "C", Vec3(5.0, 0.0, 0.0)),
                            atom_payload("C", "C", Vec3(6.0, 0.0, 0.0)),
                            atom_payload("O", "O", Vec3(7.0, 0.0, 0.0)),
                        ),
                    ),
                ),
            ),
        ),
        source_format=FileFormat.PDB,
        source_name="workflow-action-domain-gap",
        polymer_blueprint=PolymerBlueprint(
            chains=(
                PolymerChainBlueprint(
                    chain_id="A",
                    residue_slots=(
                        PolymerResidueSlot(sequence_position=1, token="A"),
                        PolymerResidueSlot(sequence_position=2, token="D"),
                        PolymerResidueSlot(sequence_position=3, token="E"),
                        PolymerResidueSlot(sequence_position=4, token="G"),
                    ),
                ),
            )
        ),
    )


def _internal_gap_reconstruction_spec() -> ExternalSpanReconstructionSpec:
    donor_structure = build_structure(
        chains=(
            chain_payload(
                "X",
                (
                    residue_payload(
                        component_id="ALA",
                        residue_id=ResidueId("X", 1),
                        atoms=(
                            atom_payload("N", "N", Vec3(-4.0, 0.0, 0.0)),
                            atom_payload("CA", "C", Vec3(-3.0, 0.0, 0.0)),
                            atom_payload("C", "C", Vec3(-2.0, 0.0, 0.0)),
                            atom_payload("O", "O", Vec3(-1.0, 0.0, 0.0)),
                            atom_payload("CB", "C", Vec3(-3.0, 1.0, 0.0)),
                        ),
                    ),
                    residue_payload(
                        component_id="ASP",
                        residue_id=ResidueId("X", 2),
                        atoms=(
                            atom_payload("N", "N", Vec3(0.0, 0.0, 0.0)),
                            atom_payload("CA", "C", Vec3(1.0, 0.0, 0.0)),
                            atom_payload("C", "C", Vec3(2.0, 0.0, 0.0)),
                            atom_payload("O", "O", Vec3(3.0, 0.0, 0.0)),
                            atom_payload("CB", "C", Vec3(1.0, 1.0, 0.0)),
                        ),
                    ),
                    residue_payload(
                        component_id="GLU",
                        residue_id=ResidueId("X", 3),
                        atoms=(
                            atom_payload("N", "N", Vec3(4.0, 0.0, 0.0)),
                            atom_payload("CA", "C", Vec3(5.0, 0.0, 0.0)),
                            atom_payload("C", "C", Vec3(6.0, 0.0, 0.0)),
                            atom_payload("O", "O", Vec3(7.0, 0.0, 0.0)),
                            atom_payload("CB", "C", Vec3(5.0, 1.0, 0.0)),
                        ),
                    ),
                    residue_payload(
                        component_id="GLY",
                        residue_id=ResidueId("X", 4),
                        atoms=(
                            atom_payload("N", "N", Vec3(8.0, 0.0, 0.0)),
                            atom_payload("CA", "C", Vec3(9.0, 0.0, 0.0)),
                            atom_payload("C", "C", Vec3(10.0, 0.0, 0.0)),
                            atom_payload("O", "O", Vec3(11.0, 0.0, 0.0)),
                        ),
                    ),
                ),
            ),
        ),
        source_format=FileFormat.PDB,
        source_name="workflow-action-domain-donor",
    )
    return ExternalSpanReconstructionSpec(
        scope=AbsentResidueSpanScope(
            absent_residue_ids=(ResidueId("A", 2), ResidueId("A", 3)),
            preceding_residue_id=ResidueId("A", 1),
            following_residue_id=ResidueId("A", 4),
        ),
        donor_structure=donor_structure,
        donor_residue_ids=(ResidueId("X", 2), ResidueId("X", 3)),
    )


def _whole_structure_residue_scope() -> ResidueSetScope:
    return ResidueSetScope(residue_ids=(ResidueId("A", 1),))
