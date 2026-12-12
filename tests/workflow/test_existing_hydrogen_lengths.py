"""X-H length reporting and explicit terminal workflow repair tests."""

from pathlib import Path

import pytest
from tests.support.hydrogen_lengths import (
    HG,
    REFERENCE_CIF,
    THIOL,
    reference,
    structure_with_thiol,
    with_position,
)

from protrepair import process_structure
from protrepair.analysis import HydrogenLengthConvention, HydrogenLengthStatus
from protrepair.chemistry import build_default_component_library
from protrepair.diagnostics.kinds import RepairEventKind, ValidationIssueKind
from protrepair.diagnostics.parser_readability import (
    probe_rdkit_no_conect_parser_readability,
)
from protrepair.geometry import Vec3
from protrepair.io import (
    NonPolymerRetentionPolicy,
    RetentionAction,
    read_structure,
    read_structure_string,
    write_structure_string,
)
from protrepair.io.ingress_policy import StructureNormalizationPolicy
from protrepair.scope import AtomSetScope, WholeStructureScope
from protrepair.state import ClashPresenceState, ClashState, HydrogenCoverageState
from protrepair.structure import AtomRef, FileFormat, ResidueId
from protrepair.workflow.contracts import (
    HydrogenLengthRepairStatus,
    HydrogenLengthRequest,
    LigandPolicy,
    ProcessResult,
    RequestedGoalStatus,
    StructureIngressOptions,
    WorkflowPlanningContext,
    WorkflowTransformRequests,
    requested_process_goal,
)
from protrepair.workflow.engine.hydrogen_lengths import WorkflowHydrogenLengthPlan

pytestmark = pytest.mark.workflow


def nuclear_repair(*, supplied=None, scope=None):
    return HydrogenLengthRequest(
        (reference() if supplied is None else supplied,),
        convention=HydrogenLengthConvention.NUCLEAR,
        scope=scope,
        repair=True,
    )


def repair_row(result: ProcessResult):
    report = result.hydrogen_length_report
    assert report is not None and report.repair_outcomes is not None
    (row,) = report.repair_outcomes
    return row


def test_workflow_measures_by_default_and_grades_with_a_reference(tmp_path):
    path = tmp_path / "short-thiol.pdb"
    path.write_text(write_structure_string(structure_with_thiol(1.0), FileFormat.PDB))
    measured = process_structure(path)
    checked = process_structure(
        path, hydrogen_lengths=HydrogenLengthRequest((reference(),))
    )

    report = measured.hydrogen_length_report
    assert report is not None and report.repair_outcomes is None
    (row,) = report.observations
    assert row.hydrogen == HG and row.parent == THIOL
    assert row.distance_angstrom == pytest.approx(1.0)
    assert row.status is HydrogenLengthStatus.UNASSESSED
    assert row.comparison is None

    assert checked.hydrogen_length_report is not None
    assert (
        checked.hydrogen_length_report.observations[0].status
        is HydrogenLengthStatus.TOO_SHORT
    )
    assert checked.hydrogen_length_report.repair_outcomes is None
    assert checked.structure == measured.structure
    assert measured.structure.geometry == read_structure(path).geometry
    assert checked.repairs == measured.repairs
    assert checked.branch_report == measured.branch_report
    assert checked.requested_goal_report == measured.requested_goal_report
    assert (
        tuple(
            i
            for i in checked.issues
            if i.kind is not ValidationIssueKind.HYDROGEN_LENGTH_OUTLIER
        )
        == measured.issues
    )
    (issue,) = tuple(
        i
        for i in checked.issues
        if i.kind is ValidationIssueKind.HYDROGEN_LENGTH_OUTLIER
    )
    assert issue.residue_impacts[0].atom_names == ("HG", "SG")


@pytest.mark.parametrize(
    "water_x, expected",
    (
        (2.88, HydrogenLengthRepairStatus.REJECTED),
        (12.0, HydrogenLengthRepairStatus.REPAIRED),
    ),
)
def test_terminal_radial_repair_compares_retained_water(water_x, expected):
    dry = structure_with_thiol(1.0)
    source_rows = [
        r
        for r in write_structure_string(dry, FileFormat.PDB).splitlines()
        if r.startswith("ATOM  ")
    ]
    water = f"HETATM    8  O   HOH W   1    {water_x:8.3f}   0.000   0.000  1.00 12.00           O"
    policy = NonPolymerRetentionPolicy(RetentionAction.KEEP, RetentionAction.DROP)
    wet = read_structure_string(
        "\n".join((*source_rows, "TER", water, "END", "")),
        FileFormat.PDB,
        policy=StructureNormalizationPolicy(non_polymer_retention=policy),
    )
    result = process_structure(
        wet,
        ingress=StructureIngressOptions(non_polymer_retention=policy),
        hydrogen_lengths=nuclear_repair(),
    )
    row = repair_row(result)
    assert row.status is expected
    if expected is HydrogenLengthRepairStatus.REJECTED:
        assert result.structure.geometry == wet.geometry
        assert not any(
            event.kind is RepairEventKind.HYDROGEN_LENGTH_ADJUSTED
            for event in result.repairs
        )
        assert row.detail and "water" in row.detail


def test_default_workflow_reports_parent_conflict_without_rebinding_or_moving():
    source = structure_with_thiol(-1.3)
    measured = process_structure(source)
    scoped = process_structure(
        source, hydrogen_lengths=HydrogenLengthRequest(scope=AtomSetScope((THIOL,)))
    )

    report = measured.hydrogen_length_report
    assert report is not None and report.repair_outcomes is None
    (row,) = report.observations
    assert row.hydrogen == HG and row.parent == THIOL
    assert row.status is HydrogenLengthStatus.PARENT_POSITION_CONFLICT
    assert row.position_conflict is not None
    assert THIOL not in row.position_conflict.nearest
    assert measured.structure == scoped.structure
    assert measured.structure.geometry == source.geometry
    assert measured.branch_report == scoped.branch_report
    assert measured.repairs == scoped.repairs

    assert scoped.hydrogen_length_report is not None
    assert scoped.hydrogen_length_report.observations == ()
    assert (
        tuple(
            issue
            for issue in measured.issues
            if issue.kind is not ValidationIssueKind.HYDROGEN_PARENT_POSITION_CONFLICT
        )
        == scoped.issues
    )
    assert (
        sum(
            issue.kind is ValidationIssueKind.HYDROGEN_PARENT_POSITION_CONFLICT
            for issue in measured.issues
        )
        == 1
    )


def test_unknown_convention_is_not_a_repair_profile():
    with pytest.raises(ValueError, match="declared convention"):
        HydrogenLengthRequest((reference(),), repair=True)


def test_repair_still_requires_an_explicit_reference():
    with pytest.raises(ValueError, match="at least one hydrogen length reference"):
        HydrogenLengthRequest(convention=HydrogenLengthConvention.NUCLEAR, repair=True)


def test_explicit_measurement_without_input_hydrogens_has_an_empty_report():
    source = structure_with_thiol(1.0).without_hydrogens()
    result = process_structure(source, hydrogen_lengths=HydrogenLengthRequest())

    report = result.hydrogen_length_report
    assert report is not None
    assert report.observations == ()
    assert report.repair_outcomes is None


@pytest.mark.parametrize(
    ("convention", "target"),
    [
        (HydrogenLengthConvention.ELECTRON_CLOUD, 1.2),
        (HydrogenLengthConvention.NUCLEAR, 1.338),
    ],
)
def test_opt_in_repair_preserves_the_ray_and_all_nonposition_fields(convention, target):
    dg = AtomRef(THIOL.residue_id, "DG")
    raw = structure_with_thiol(1.0, name="DG", element="D")
    c = raw.constitution
    source = with_position(raw, c.atom_index(dg), Vec3(0.6, 0.8, 0.0))
    supplied = reference(REFERENCE_CIF.replace("1.34 0.01", "1.338 0.01"))
    legacy = process_structure(source)
    fixed = process_structure(
        source,
        hydrogen_lengths=HydrogenLengthRequest(
            (supplied,), convention=convention, scope=AtomSetScope((dg,)), repair=True
        ),
    )
    assert repair_row(fixed).status is HydrogenLengthRepairStatus.REPAIRED
    assert fixed.hydrogen_length_report is not None
    assert (
        fixed.hydrogen_length_report.observations[0].status
        is HydrogenLengthStatus.WITHIN_REFERENCE
    )

    structure = fixed.structure
    assert structure.constitution == legacy.structure.constitution
    assert structure.topology == legacy.structure.topology
    assert structure.provenance == legacy.structure.provenance
    assert structure.polymer_blueprint == legacy.structure.polymer_blueprint
    index = structure.constitution.atom_index(dg)
    assert tuple(structure.geometry.position(index)) == pytest.approx(
        (0.6 * target, 0.8 * target, 0.0)
    )
    for i, expected in enumerate(legacy.structure.geometry.atom_geometries):
        actual = structure.geometry.atom_geometries[i]
        assert actual == (
            expected.with_position(structure.geometry.position(index))
            if i == index.value
            else expected
        )
    assert fixed.repairs[-1].kind is RepairEventKind.HYDROGEN_LENGTH_ADJUSTED
    assert fixed.repairs[-1].residue_impacts[0].atom_names == ("DG",)
    assert ValidationIssueKind.HYDROGEN_LENGTH_OUTLIER not in {
        i.kind for i in fixed.issues
    }

    probe = probe_rdkit_no_conect_parser_readability(
        structure, assigned_hydrogen_parents={dg: THIOL}
    )
    (attachment,) = probe.projected_hydrogen_attachments
    assert attachment.neighbors == (THIOL,)
    assert attachment.parent_distance_angstrom == pytest.approx(target, abs=0.001)


@pytest.mark.parametrize(
    ("distance", "state"),
    [
        (0.0, HydrogenLengthRepairStatus.UNAVAILABLE),
        (-1.30, HydrogenLengthRepairStatus.UNAVAILABLE),
        (1.33, HydrogenLengthRepairStatus.IN_WINDOW),
    ],
)
def test_unavailable_and_in_window_hydrogens_are_never_moved(distance, state):
    source = structure_with_thiol(distance)
    fixed = process_structure(source, hydrogen_lengths=nuclear_repair())
    assert repair_row(fixed).status is state
    assert fixed.structure.geometry == source.geometry
    assert RepairEventKind.HYDROGEN_LENGTH_ADJUSTED not in {
        ev.kind for ev in fixed.repairs
    }
    if distance < 0:
        assert ValidationIssueKind.HYDROGEN_PARENT_POSITION_CONFLICT in {
            i.kind for i in fixed.issues
        }


@pytest.mark.parametrize("exhausted", [False, True])
def test_repair_does_not_stage_preparation_or_consume_search_nodes(exhausted):
    source = structure_with_thiol(1.0)
    goals = (
        (
            requested_process_goal(
                scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
            ),
        )
        if exhausted
        else ()
    )
    context = WorkflowPlanningContext(max_speculative_nodes=1)
    legacy = process_structure(source, requested_goals=goals, planning_context=context)
    fixed = process_structure(
        source,
        requested_goals=goals,
        planning_context=context,
        hydrogen_lengths=nuclear_repair(),
    )
    assert legacy.branch_report is not None and fixed.branch_report is not None
    assert fixed.branch_report.search_exhausted() is exhausted
    assert (
        fixed.branch_report.preferred_node_id == legacy.branch_report.preferred_node_id
    )
    assert fixed.requested_goal_report == legacy.requested_goal_report
    assert repair_row(fixed).status is HydrogenLengthRepairStatus.REPAIRED
    assert fixed.repairs[:-1] == legacy.repairs
    assert fixed.relaxation_executions == legacy.relaxation_executions == ()


@pytest.mark.parametrize(
    ("scope", "value"),
    [
        (WholeStructureScope(), ClashPresenceState.NONE),
        (AtomSetScope((HG,)), ClashState.NONE),
    ],
)
def test_clash_goal_stays_unsupported_in_the_terminal_workflow(scope, value):
    goal = requested_process_goal(scope=scope, value=value)
    result = process_structure(
        structure_with_thiol(1.0),
        requested_goals=(goal,),
        hydrogen_lengths=nuclear_repair(),
    )
    assert repair_row(result).status is HydrogenLengthRepairStatus.REPAIRED
    assert result.requested_goal_report is not None
    outcome = result.requested_goal_report.outcome_for(goal)
    assert outcome is not None and outcome.status is RequestedGoalStatus.UNSUPPORTED


@pytest.mark.parametrize("ref", [HG, THIOL])
def test_changed_source_positions_are_unavailable_even_if_currently_in_window(ref):
    source = structure_with_thiol(1.33)
    index = source.constitution.atom_index(ref)
    previous = source.geometry.position(index)
    changed = with_position(source, index, previous.with_offset(0.01, 0.0, 0.0))
    retained = WorkflowHydrogenLengthPlan(source, nuclear_repair()).complete(
        ProcessResult(structure=changed, repairs=(), issues=()),
        component_library=build_default_component_library(),
    )
    assert retained.hydrogen_length_report is not None
    assert (
        retained.hydrogen_length_report.observations[0].status
        is HydrogenLengthStatus.WITHIN_REFERENCE
    )
    assert repair_row(retained).status is HydrogenLengthRepairStatus.UNAVAILABLE
    assert repair_row(retained).detail == "input hydrogen or parent evidence changed"
    assert retained.structure is changed


@pytest.mark.parametrize("explicit_repair", [False, True])
def test_hydrogens_added_by_another_request_are_not_in_the_length_batch(
    explicit_repair,
):
    source = read_structure(
        Path(__file__).parents[1] / "fixtures/pdb/span-reconstruction/1crn.pdb"
    ).without_hydrogens()
    goal = requested_process_goal(
        scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
    )
    checked = process_structure(
        source,
        requested_goals=(goal,),
        hydrogen_lengths=nuclear_repair() if explicit_repair else None,
    )
    assert checked.structure.geometry.atom_count() > source.geometry.atom_count()
    report = checked.hydrogen_length_report
    if explicit_repair:
        assert (
            report is not None and report.observations == report.repair_outcomes == ()
        )
    else:
        assert report is None


def test_an_input_hydrogen_removed_during_other_work_is_reported_unavailable():
    source = structure_with_thiol(1.0)
    removed = source.without_hydrogens()
    final = WorkflowHydrogenLengthPlan(source, nuclear_repair()).complete(
        ProcessResult(structure=removed, repairs=(), issues=()),
        component_library=build_default_component_library(),
    )
    assert final.structure is removed
    assert repair_row(final).status is HydrogenLengthRepairStatus.UNAVAILABLE
    assert repair_row(final).detail == "selected input hydrogen is no longer present"


def test_shorten_a_long_bond_and_recover_its_assigned_parent_in_the_parser():
    source = structure_with_thiol(1.85)
    (before,) = probe_rdkit_no_conect_parser_readability(
        source, assigned_hydrogen_parents={HG: THIOL}
    ).projected_hydrogen_attachments
    assert before.neighbors == ()
    result = process_structure(source, hydrogen_lengths=nuclear_repair())
    assert repair_row(result).status is HydrogenLengthRepairStatus.REPAIRED
    assert result.validation_report is not None
    assert result.validation_report.structure is result.structure
    assert result.with_structure(source).validation_report is None
    (after,) = probe_rdkit_no_conect_parser_readability(
        result.structure, assigned_hydrogen_parents={HG: THIOL}
    ).projected_hydrogen_attachments
    assert after.neighbors == (THIOL,)


def test_rounded_input_inside_the_window_is_not_moved():
    raw = structure_with_thiol(1.30)
    source = with_position(raw, raw.constitution.atom_index(HG), Vec3(1.2999, 0, 0))
    fixed = process_structure(source, hydrogen_lengths=nuclear_repair())
    assert repair_row(fixed).status is HydrogenLengthRepairStatus.UNAVAILABLE
    assert (
        repair_row(fixed).detail == "input length grade changes at PDB output precision"
    )
    assert fixed.structure.geometry == source.geometry


@pytest.mark.parametrize(
    ("target_row", "refusal"),
    [
        ("1.3384 0.000025", "endpoint length outside"),
        ("2.0 0.02", "did not retain only the assigned parent"),
    ],
)
def test_wire_precision_or_missing_native_attachment_rejects_the_endpoint(
    target_row, refusal
):
    source = structure_with_thiol(1.0)
    supplied = reference(REFERENCE_CIF.replace("1.34 0.01", target_row))
    fixed = process_structure(
        source, hydrogen_lengths=nuclear_repair(supplied=supplied)
    )
    row = repair_row(fixed)
    assert row.status is HydrogenLengthRepairStatus.REJECTED
    assert row.detail is not None and refusal in row.detail
    assert fixed.structure.geometry == source.geometry
    assert RepairEventKind.HYDROGEN_LENGTH_ADJUSTED not in {
        ev.kind for ev in fixed.repairs
    }


@pytest.mark.parametrize(
    "obstacle",
    [
        "HETATM    8  C1  UNL B   1       3.180   0.000   0.000  1.00 20.00           C\n",
        "ATOM      8  H   GLY B   1       2.760   0.000   0.000  1.00 20.00           H\n",
    ],
)
def test_new_ligand_or_hydrogen_clash_rejects_a_length_improvement(obstacle):
    source = structure_with_thiol(1.0, suffix=obstacle)
    fixed = process_structure(
        source,
        ingress=StructureIngressOptions(ligand_policy=LigandPolicy.KEEP),
        hydrogen_lengths=nuclear_repair(scope=AtomSetScope((HG,))),
    )
    row = repair_row(fixed)
    assert row.status is HydrogenLengthRepairStatus.REJECTED
    assert row.detail is not None and "new or worsened steric clash" in row.detail
    assert fixed.structure.geometry == source.geometry


def test_length_repair_cannot_hide_a_clash_by_invalidating_a_rebuilt_neighbor():
    # The carbon fits at (3.20, 0, 0). Extending HG from 1.00 to 1.34 A
    # puts it inside the carbon's contact cutoff on the other chain.
    source = structure_with_thiol(
        1.0,
        suffix="""TER
ATOM     60  N   ALA B   8       3.257  -2.469  -0.342  1.00  9.84           N
ATOM     61  CA  ALA B   8       2.732  -1.358   0.483  1.00 14.15           C
ATOM     62  C   ALA B   8      13.200  10.000  10.000  0.00 17.37           C
ATOM     63  O   ALA B   8       2.711   1.032   0.499  1.00 17.01           O
ATOM     64  CB  ALA B   8       3.044  -1.648   1.954  1.00 16.63           C
ATOM     68  N   GLY B   9       4.116   0.033  -0.986  1.00 18.33           N
ATOM     69  CA  GLY B   9       4.547   1.402  -1.431  1.00 19.24           C
TER
""",
    )
    result = process_structure(
        source,
        transform_requests=WorkflowTransformRequests(
            rebuild_zero_occupancy_backbone=True
        ),
        hydrogen_lengths=nuclear_repair(scope=AtomSetScope((HG,))),
    )
    carbon = AtomRef(ResidueId("B", 8), "C")
    structure = result.structure
    position = structure.geometry.position(structure.constitution.atom_index(carbon))
    assert position.distance_to(Vec3(3.2, 0, 0)) < 0.02
    row = repair_row(result)
    assert row.status is HydrogenLengthRepairStatus.REJECTED
    assert row.detail is not None and carbon.display_token() in row.detail
    assert structure.geometry.position(structure.constitution.atom_index(HG)) == Vec3(
        1, 0, 0
    )
    assert not any(
        issue.kind is ValidationIssueKind.BACKBONE_REBUILD_REFUSED
        for issue in result.issues
    )


def test_only_selected_atoms_move_and_a_refused_batch_is_atomic():
    single = structure_with_thiol(1.0)
    other = "".join(
        f"{line[:6]}{int(line[6:11]) + 7:5d}{line[11:21]}B{line[22:38]}"
        f"{float(line[38:46]) + 10:8.3f}{line[46:]}\n"
        for line in write_structure_string(single, FileFormat.PDB).splitlines()
        if line.startswith("ATOM  ")
    )
    source = structure_with_thiol(
        1.0,
        suffix=other
        + "HETATM   15  C1  UNL C   1       3.180  10.000   0.000  1.00 20.00           C\n",
    )
    second = AtomRef(ResidueId("B", 1), "HG")
    ingress = StructureIngressOptions(ligand_policy=LigandPolicy.KEEP)
    scoped = process_structure(
        source,
        ingress=ingress,
        hydrogen_lengths=nuclear_repair(scope=AtomSetScope((HG,))),
    )
    assert repair_row(scoped).status is HydrogenLengthRepairStatus.REPAIRED
    index = source.constitution.atom_index(second)
    assert scoped.structure.geometry.position(index) == source.geometry.position(index)

    batch = process_structure(
        source,
        ingress=ingress,
        hydrogen_lengths=nuclear_repair(scope=AtomSetScope((HG, second))),
    )
    report = batch.hydrogen_length_report
    assert report is not None and report.repair_outcomes is not None
    assert tuple(row.hydrogen for row in report.repair_outcomes) == (HG, second)
    assert all(
        row.status is HydrogenLengthRepairStatus.REJECTED
        for row in report.repair_outcomes
    )
    assert batch.structure.geometry == source.geometry
    assert RepairEventKind.HYDROGEN_LENGTH_ADJUSTED not in {
        ev.kind for ev in batch.repairs
    }
