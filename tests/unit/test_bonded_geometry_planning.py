"""Bonded-geometry coverage, motion custody, and scope advancement."""

from dataclasses import replace
from pathlib import Path

import pytest
from tests.support.correction_state_fixtures import (
    build_chain,
    build_residue,
    build_structure,
    residue_bond_specs,
    with_topology_bonds,
)

from protrepair.chemistry import build_default_component_library
from protrepair.geometry import Vec3
from protrepair.io import FileFormat, read_structure, read_structure_string
from protrepair.scope import ChainSetScope, ResidueSetScope, WholeStructureScope
from protrepair.state import BondedGeometryState, bonded_geometry
from protrepair.state.bonded_geometry import BondedGeometryObservation
from protrepair.state.chemistry_observation import StructureChemistryObservation
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.transformer.completion.hydrogen import add_hydrogens
from protrepair.transformer.continuous.shared import apply_position_updates
from protrepair.workflow.actions.bonded_geometry import (
    BondedGeometryFeedback,
    BondedGeometryRepairTransformer,
)
from protrepair.workflow.actions.bonded_geometry_motion import BondedGeometryMotion
from protrepair.workflow.contracts import (
    RequestedGoalSet,
    RequestedGoalStatus,
    WorkflowTransformRequests,
    requested_process_goal,
)
from protrepair.workflow.engine.reporting import evaluate_requested_goal_report
from protrepair.workflow.planning.action.attempt import WorkflowActionAttempt
from protrepair.workflow.planning.default_action_registry.bonded_geometry_proposals import (
    next_bonded_geometry_transformer,
)
from protrepair.workflow.planning.planner import (
    WorkflowPlannerMemory,
    plan_workflow_actions,
)

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "pdb"


@pytest.mark.parametrize(
    ("carbonyl_bond", "custom_component", "expected_terms", "expected_state"),
    [
        pytest.param(
            True, False, 4, BondedGeometryState.OUTLIERS, id="undefined-angle"
        ),
        pytest.param(False, False, 3, None, id="unrealized-bond"),
        pytest.param(True, True, 0, None, id="nonstock-component"),
    ],
)
def test_zero_length_is_measurable_but_does_not_define_an_angle(
    carbonyl_bond: bool,
    custom_component: bool,
    expected_terms: int,
    expected_state: BondedGeometryState | None,
) -> None:
    rid = ResidueId("A", 10)
    gly = build_residue("GLY", "A", 10, ("N", "CA", "C", "O"))
    source = build_structure("glycine", (build_chain("A", (gly,)),))
    bonds = (("N", "CA"), ("CA", "C"))
    if carbonyl_bond:
        bonds = (*bonds, ("C", "O"))
    source = with_topology_bonds(source, *residue_bond_specs(rid, bonds))
    carbon = source.constitution.atom_index(AtomRef(rid, "C"))
    oxygen = source.constitution.atom_index(AtomRef(rid, "O"))
    source = apply_position_updates(
        source, moved_positions={oxygen: source.geometry.atom_geometry(carbon).position}
    )
    library = build_default_component_library()
    if custom_component:
        stock = library.require("GLY")
        library = library.with_template(
            replace(stock, definition=replace(stock.definition, aliases=("CUSTOM",)))
        )

    observation = StructureChemistryObservation(source, component_library=library)
    report = observation.bonded_geometry.report
    (outlier,) = report.bond_length_outliers
    assert outlier.observed_distance_angstrom == 0.0
    assert not report.bond_angle_outliers

    scope = ResidueSetScope((rid,))
    geometry = observation.bonded_geometry_for_scopes((scope,))
    assert geometry.assessed_term_count == expected_terms
    assert geometry.unassessed_residue_ids == (rid,)
    missing, excess = geometry.branch_preference()
    assert missing == 1
    assert (excess > 0) is (expected_state is BondedGeometryState.OUTLIERS)

    goal = requested_process_goal(
        scope=scope, value=BondedGeometryState.WITHIN_TOLERANCE
    )
    plan = plan_workflow_actions(
        source,
        requested_goals=RequestedGoalSet((goal,)),
        transform_requests=WorkflowTransformRequests(),
        component_library=library,
    )
    assert not plan.transformers
    outcome = evaluate_requested_goal_report(
        source, requested_goals=(goal,), component_library=library
    ).outcome_for(goal)
    assert outcome is not None and outcome.status is RequestedGoalStatus.UNMET
    assert outcome.observed_state is expected_state
    assert outcome.blocking_scopes == (scope,)


def test_measured_ungraded_term_does_not_complete_an_otherwise_qualified_residue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rid = ResidueId("A", 10)
    gly = build_residue("GLY", "A", 10, ("N", "CA", "C", "O"))
    source = build_structure("glycine", (build_chain("A", (gly,)),))
    bonds = (("N", "CA"), ("CA", "C"), ("C", "O"))
    source = with_topology_bonds(source, *residue_bond_specs(rid, bonds))

    def observe():
        observation = StructureChemistryObservation(
            source, component_library=build_default_component_library()
        )
        return observation.bonded_geometry_for_scopes((ResidueSetScope((rid,)),))

    complete = observe()
    assert complete.observed_state() is BondedGeometryState.WITHIN_TOLERANCE

    stock = bonded_geometry.build_standard_restraint_library()
    glycine = stock.get("GLY")
    assert glycine is not None
    first, *others = glycine.bond_targets
    mixed = stock.with_template(
        replace(glycine, bond_targets=(replace(first, esd_angstrom=None), *others))
    )
    monkeypatch.setattr(
        bonded_geometry, "build_standard_restraint_library", lambda: mixed
    )
    monkeypatch.setattr(
        bonded_geometry, "build_default_restraint_library", lambda: mixed
    )

    partial = observe()
    assert partial.assessed_term_count == complete.assessed_term_count - 1
    assert partial.unassessed_residue_ids == (rid,)
    assert partial.observed_state() is None


def test_unresolved_histidine_is_not_complete_bonded_geometry() -> None:
    source = (_FIXTURES / "1aho.pdb").read_text()
    structure = read_structure_string(
        "\n".join(
            line
            for line in source.splitlines()
            if line.startswith("ATOM")
            and line[17:26] == "HIS A  54"
            and line[76:78].strip() not in {"H", "D", "T"}
        )
        + "\nEND\n",
        FileFormat.PDB,
    )
    histidine = ResidueId("A", 54)
    observation = StructureChemistryObservation(
        structure, component_library=build_default_component_library()
    )
    geometry = observation.bonded_geometry_for_scopes((ResidueSetScope((histidine,)),))
    assert geometry.assessed_term_count > 0
    assert geometry.unassessed_residue_ids == (histidine,)
    assert geometry.observed_state() is not BondedGeometryState.WITHIN_TOLERANCE


def test_retry_uses_bond_frontier_and_can_extend_past_first_shell() -> None:
    structure = read_structure(_FIXTURES / "span-reconstruction" / "1ubq.pdb")
    rid = ResidueId("A", 8)
    geometry = BondedGeometryObservation.from_structure(
        structure, component_library=build_default_component_library()
    )
    motion = BondedGeometryMotion(structure, geometry.qualified_residue_ids)
    focus = (AtomRef(rid, "C"), AtomRef(rid, "O"))
    seed = next_bonded_geometry_transformer(focus, (), motion)
    assert seed is not None
    rejected = BondedGeometryFeedback(failure="focus residual", residual_focus=True)
    first = WorkflowActionAttempt(seed, structure, rejected)
    plus_one = next_bonded_geometry_transformer(focus, (first,), motion)
    assert plus_one is not None
    assert set(plus_one.scope.atom_refs) - set(seed.scope.atom_refs) == {
        AtomRef(rid, "CA")
    }
    second = WorkflowActionAttempt(plus_one, structure, rejected)
    plus_two = next_bonded_geometry_transformer(focus, (first, second), motion)
    assert plus_two is not None
    assert AtomRef(rid, "CB") in plus_two.scope.atom_refs
    assert AtomRef(rid, "CB") not in motion.covalent_frontier(
        frozenset(seed.scope.atom_refs)
    )


def test_scope_stops_at_a_chain_break_but_can_consider_a_contact() -> None:
    structure = read_structure(_FIXTURES / "span-reconstruction" / "1ubq.pdb")
    geometry = BondedGeometryObservation.from_structure(
        structure, component_library=build_default_component_library()
    )
    motion = BondedGeometryMotion(structure, geometry.qualified_residue_ids)
    rid = ResidueId("A", 13)
    focus = (AtomRef(rid, "C"), AtomRef(rid, "O"))
    possible_contact = AtomRef(ResidueId("A", 34), "N")
    seed = next_bonded_geometry_transformer(focus, (), motion)
    assert seed is not None
    assert possible_contact not in motion.covalent_frontier(
        frozenset(seed.scope.atom_refs)
    )
    unavailable = WorkflowActionAttempt(
        seed, structure, BondedGeometryFeedback(failure="readiness unavailable")
    )
    assert next_bonded_geometry_transformer(focus, (unavailable,), motion) is None

    observed_contact = WorkflowActionAttempt(
        seed,
        structure,
        BondedGeometryFeedback("new crossing clash", (possible_contact,)),
    )
    expanded = next_bonded_geometry_transformer(focus, (observed_contact,), motion)
    assert expanded is not None
    assert possible_contact in expanded.scope.atom_refs
    partner_index = structure.constitution.atom_index(possible_contact)
    partner_position = structure.geometry.atom_geometry(partner_index).position
    other_parent = apply_position_updates(
        structure,
        moved_positions={
            partner_index: Vec3(
                partner_position.x + 0.05, partner_position.y, partner_position.z
            )
        },
    )
    assert (
        next_bonded_geometry_transformer(
            focus,
            (observed_contact,),
            BondedGeometryMotion(other_parent, geometry.qualified_residue_ids),
        )
        == seed
    )


def test_same_parent_followup_precedes_a_different_untried_defect() -> None:
    structure = read_structure(_FIXTURES / "span-reconstruction" / "1ubq.pdb")
    rid = ResidueId("A", 8)
    focus = (AtomRef(rid, "C"), AtomRef(rid, "O"))
    carbon, oxygen = (structure.constitution.atom_index(ref) for ref in focus)
    c = structure.geometry.atom_geometry(carbon).position
    o = structure.geometry.atom_geometry(oxygen).position
    shortened = Vec3.from_iterable(a + 0.8 * (b - a) for a, b in zip(c, o, strict=True))
    parent = apply_position_updates(structure, moved_positions={oxygen: shortened})
    goals = RequestedGoalSet(
        (
            requested_process_goal(
                scope=WholeStructureScope(),
                value=BondedGeometryState.WITHIN_TOLERANCE,
            ),
        )
    )

    requests = WorkflowTransformRequests()
    (first,) = plan_workflow_actions(
        parent, requested_goals=goals, transform_requests=requests
    ).transformers
    assert isinstance(first, BondedGeometryRepairTransformer)
    assert first.focus == focus
    report = BondedGeometryObservation.from_structure(
        parent, component_library=build_default_component_library()
    )
    assert any(term != focus for term, _ in report.residual_excesses)
    rejected = WorkflowPlannerMemory().with_attempted_transformer(
        first,
        input_structure=parent,
        bonded_geometry_feedback=BondedGeometryFeedback(
            "boundary remained", residual_focus=True
        ),
    )
    (followup,) = plan_workflow_actions(
        parent,
        requested_goals=goals,
        transform_requests=requests,
        planner_memory=rejected,
    ).transformers
    assert isinstance(followup, BondedGeometryRepairTransformer)
    assert followup.focus == focus
    assert set(first.scope.atom_refs) < set(followup.scope.atom_refs)


def test_chain_goal_can_include_a_coupled_partner_on_another_chain() -> None:
    source = (_FIXTURES / "span-reconstruction" / "1ubq.pdb").read_text()
    lines = (
        line[:21] + "B" + line[22:]
        if line.startswith("ATOM") and int(line[22:26]) >= 34
        else line
        for line in source.splitlines()
    )
    structure = read_structure_string("\n".join(lines) + "\n", FileFormat.PDB)
    rid = ResidueId("A", 8)
    focus = (AtomRef(rid, "C"), AtomRef(rid, "O"))
    carbon, oxygen = (structure.constitution.atom_index(ref) for ref in focus)
    c = structure.geometry.atom_geometry(carbon).position
    o = structure.geometry.atom_geometry(oxygen).position
    shortened = Vec3.from_iterable(a + 0.8 * (b - a) for a, b in zip(c, o, strict=True))
    parent = apply_position_updates(structure, moved_positions={oxygen: shortened})
    goal = requested_process_goal(
        scope=ChainSetScope(("A",)), value=BondedGeometryState.WITHIN_TOLERANCE
    )
    goals = RequestedGoalSet((goal,))
    requests = WorkflowTransformRequests()
    (first,) = plan_workflow_actions(
        parent, requested_goals=goals, transform_requests=requests
    ).transformers
    assert isinstance(first, BondedGeometryRepairTransformer)
    assert first.focus == focus
    assert {ref.residue_id for ref in first.scope.atom_refs} == {rid}

    partner = AtomRef(ResidueId("B", 34), "N")
    rejected = WorkflowPlannerMemory().with_attempted_transformer(
        first,
        input_structure=parent,
        bonded_geometry_feedback=BondedGeometryFeedback(
            "new crossing clash", coupled_atoms=(partner,)
        ),
    )
    (followup,) = plan_workflow_actions(
        parent,
        requested_goals=goals,
        transform_requests=requests,
        planner_memory=rejected,
    ).transformers
    assert isinstance(followup, BondedGeometryRepairTransformer)
    assert followup.focus == focus
    assert set(followup.scope.atom_refs) == {*first.scope.atom_refs, partner}


def test_source_hydrogen_and_its_parent_are_never_nominated() -> None:
    structure = read_structure(_FIXTURES / "1aho.pdb")
    rid = ResidueId("A", 27)
    motion = BondedGeometryMotion(structure, frozenset((rid,)))
    assert not motion.group_for(AtomRef(rid, "C"))
    prepared = add_hydrogens(structure, build_default_component_library()).structure
    motion = BondedGeometryMotion(prepared, frozenset((rid,)))
    assert not motion.group_for(AtomRef(rid, "CA"))
    assert motion.heavy_contact_partner(AtomRef(rid, "HA")) is None
    assert motion.group_for(AtomRef(rid, "C")) == frozenset((AtomRef(rid, "C"),))


def test_rebinding_checks_coverage_on_the_current_snapshot() -> None:
    path = _FIXTURES / "span-reconstruction" / "1ubq.pdb"
    rid = ResidueId("A", 34)
    scope = ResidueSetScope((rid,))
    partial = read_structure_string(
        "\n".join(
            line
            for line in path.read_text().splitlines()
            if not (line.startswith("ATOM") and int(line[22:26]) == rid.seq_num)
        )
        + "\n",
        FileFormat.PDB,
    )
    observation = StructureChemistryObservation(partial)
    before = observation.bonded_geometry_for_scopes((scope,))
    assert before.observed_state() is None
    assert before.unassessed_residue_ids == (rid,)
    assert before.branch_preference() == (1, 0.0)

    rebound = observation.for_structure(read_structure(path))
    empty = rebound.bonded_geometry_for_scopes(())
    assert empty.assessed_term_count == 0
    assert empty.observed_state() is None
    assert empty.branch_preference() == (0, 0.0)

    after = rebound.bonded_geometry_for_scopes((scope,))
    assert after.observed_state() is BondedGeometryState.WITHIN_TOLERANCE
    assert after.branch_preference() == (0, 0.0)
