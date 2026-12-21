"""Explicit refinement requests in the workflow planner."""

import pytest
from tests.support.canonical_builders import atom_payload, residue_payload
from tests.support.correction_state_fixtures import (
    build_serine_window_structure,
    load_refinement_fixture,
)
from tests.support.refinement_benchmarks import load_case_structure
from tests.support.refinement_cases import REFINEMENT_BENCHMARK_CASES

from protrepair.scope import ResidueSetScope
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.transformer.completion.hydrogen import add_hydrogens
from protrepair.transformer.continuous.binding_policy import (
    ManualContinuousRelaxationBinding,
)
from protrepair.transformer.continuous.settings import ContinuousRelaxationForceField
from protrepair.transformer.local import LocalScopeSpec
from protrepair.transformer.refinement.spec import RepairRefinementSpec
from protrepair.workflow.actions import (
    HydrogenCompletionTransformer,
    LocalRefinementTransformer,
)
from protrepair.workflow.contracts import (
    RequestedGoalSet,
    WorkflowLigandContextMode,
    WorkflowPlanningContext,
    WorkflowTransformRequests,
)
from protrepair.workflow.planning.planner import plan_workflow_actions


def _repair_refinement(residue_id: ResidueId) -> RepairRefinementSpec:
    """Return one canonical repair-refinement spec for local planning tests."""

    return RepairRefinementSpec(
        scope_spec=LocalScopeSpec.from_residues((residue_id,)),
        binding=ManualContinuousRelaxationBinding(ContinuousRelaxationForceField.UFF),
    )


@pytest.mark.parametrize(
    ("case", "residue", "mode"),
    [
        ("3g8l-asn182", 182, WorkflowLigandContextMode.IGNORE),
        ("1jd0-gln92", 92, WorkflowLigandContextMode.IGNORE),
        ("1jd0-gln92", 92, WorkflowLigandContextMode.CONSIDER_IF_PRESENT),
    ],
)
def test_explicit_refinement_waits_for_hydrogens_regardless_of_ligand_mode(
    case: str, residue: int, mode: WorkflowLigandContextMode
) -> None:
    if case == "1jd0-gln92":
        structure = load_refinement_fixture("1jd0_gln92_local.pdb")
        assert structure.constitution.ligands
    else:
        structure = load_case_structure(REFINEMENT_BENCHMARK_CASES[case])

    target = ResidueId("A", residue)
    request = _repair_refinement(target)
    transforms = WorkflowTransformRequests(repair_refinement=request)
    context = WorkflowPlanningContext(ligand_context_mode=mode)
    initial = plan_workflow_actions(
        structure,
        requested_goals=RequestedGoalSet(),
        transform_requests=transforms,
        planning_context=context,
    )
    (first,) = initial.transformers
    assert isinstance(first, HydrogenCompletionTransformer)
    assert target in first.scope.residue_ids

    prepared = plan_workflow_actions(
        add_hydrogens(structure).structure,
        requested_goals=RequestedGoalSet(),
        transform_requests=transforms,
        planning_context=context,
    )
    assert any(
        proposal.explicitly_requested
        and isinstance(proposal.transformer, LocalRefinementTransformer)
        and proposal.transformer.repair_refinement == request
        for proposal in prepared.proposals
    )


@pytest.mark.parametrize(
    "mode",
    [WorkflowLigandContextMode.IGNORE, WorkflowLigandContextMode.CONSIDER_IF_PRESENT],
)
def test_ligand_mode_changes_joint_scope_without_losing_the_requested_scope(
    mode: WorkflowLigandContextMode,
) -> None:
    protein = add_hydrogens(build_serine_window_structure()).structure
    serine = ResidueId("A", 17)
    ligand = ResidueId("L", 1)
    hg = protein.geometry.atom_geometry(
        protein.constitution.atom_index(AtomRef(serine, "HG"))
    )
    site, geometry, charges = residue_payload(
        component_id="LIG",
        residue_id=ligand,
        is_hetero=True,
        atoms=(atom_payload("C1", "C", hg.position.with_offset(0.05, 0.0, 0.0)),),
    )
    structure = protein.with_ligand_facets(
        ligand_sites=(site,),
        ligand_geometries=(geometry,),
        ligand_formal_charge_payloads=(charges,),
    )
    outcome = plan_workflow_actions(
        structure,
        requested_goals=RequestedGoalSet(),
        transform_requests=WorkflowTransformRequests(
            repair_refinement=_repair_refinement(serine)
        ),
        planning_context=WorkflowPlanningContext(ligand_context_mode=mode),
    )
    scopes = {
        proposal.transformer.scope
        for proposal in outcome.proposals
        if proposal.explicitly_requested
        and isinstance(proposal.transformer, LocalRefinementTransformer)
    }
    assert ResidueSetScope(residue_ids=(serine,)) in scopes
    assert (ResidueSetScope(residue_ids=(serine, ligand)) in scopes) is (
        mode is WorkflowLigandContextMode.CONSIDER_IF_PRESENT
    )
