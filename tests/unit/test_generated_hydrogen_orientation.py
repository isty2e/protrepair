"""Contact admission and conditional ranking for newly generated H groups."""

from itertools import combinations
from math import isfinite
from pathlib import Path

import pytest

from protrepair import (
    WorkflowTransformRequests,
    process_structure,
    requested_process_goal,
)
from protrepair.chemistry import build_default_component_library
from protrepair.diagnostics.kinds import ValidationIssueKind
from protrepair.diagnostics.water_contacts import stationary_water_refusal
from protrepair.errors import RefinementError
from protrepair.geometry import Vec3
from protrepair.io import (
    FileFormat,
    NonPolymerRetentionPolicy,
    RetentionAction,
    read_structure_string,
)
from protrepair.io.ingress_policy import StructureNormalizationPolicy
from protrepair.scope import WholeStructureScope
from protrepair.state import HydrogenCoverageState
from protrepair.state.chemistry_observation import StructureChemistryObservation
from protrepair.structure import AtomRef, ProteinStructure, ResidueId
from protrepair.transformer.completion.hydrogen import add_hydrogens, group_orientation
from protrepair.transformer.continuous import rdkit
from protrepair.transformer.continuous.pose_energy import local_mmff_energies
from protrepair.transformer.continuous.shared import apply_position_updates
from protrepair.workflow.contracts import StructureIngressOptions

_ALA = ResidueId("A", 3)
_CB = AtomRef(_ALA, "CB")
_METHYL = tuple(AtomRef(_ALA, name) for name in ("HB1", "HB2", "HB3"))
_WATER = AtomRef(ResidueId("W", 1), "O")
_KEEP = StructureNormalizationPolicy(
    non_polymer_retention=NonPolymerRetentionPolicy(
        RetentionAction.KEEP, RetentionAction.KEEP
    )
)


def _peptide_text(
    water: Vec3 | None = None,
    *,
    copies: int = 1,
    supplied: str | None = None,
) -> str:
    fixture = Path(__file__).parents[1] / "fixtures/pdb/linked-caps/openmm-heavy.pdb"
    atoms = [
        line for line in fixture.read_text().splitlines() if line.startswith("ATOM")
    ]
    rows = []
    for i, chain in enumerate("AB"[:copies]):
        for line in atoms:
            x = float(line[30:38]) + i * 25
            rows.append(f"{line[:21]}{chain}{line[22:30]}{x:8.3f}{line[38:]}")
        if supplied:
            rows.append(
                f"ATOM     25  {supplied}B1 ALA A   3      -2.823  -1.405  -1.147  0.50 29.00           {supplied}"
            )
        rows.append("TER")
    if water is not None:
        for i in range(copies):
            rows.append(
                f"HETATM{51 + i:5d}  O   HOH W{i + 1:4d}    "
                + "".join(f"{x:8.3f}" for x in water.with_offset(25 * i, 0, 0))
                + "  1.00  4.00           O"
            )

    return "\n".join((*rows, "END", ""))


def _peptide(
    water: Vec3 | None = None, *, copies: int = 1, supplied: str | None = None
) -> ProteinStructure:
    return read_structure_string(
        _peptide_text(water, copies=copies, supplied=supplied),
        FileFormat.PDB,
        policy=_KEEP,
    )


def _position(structure: ProteinStructure, ref: AtomRef) -> Vec3:
    return structure.geometry.position(structure.constitution.atom_index(ref))


def _obstructed(
    center: AtomRef = _CB,
    hydrogen: AtomRef = _METHYL[0],
    *,
    scale: float = 2.5,
) -> tuple[ProteinStructure, ProteinStructure]:
    dry = add_hydrogens(_peptide()).structure
    anchor = _position(dry, center)
    h = _position(dry, hydrogen)
    water = Vec3.from_iterable(
        a + scale * (b - a) for a, b in zip(anchor, h, strict=True)
    )
    return dry, _peptide(water)


def test_new_methyl_turns_as_a_unit_before_the_water_guard() -> None:
    dry, source = _obstructed()
    water = _position(source, _WATER)
    assert _position(dry, _METHYL[0]).distance_to(water) < 1.8

    result = add_hydrogens(source)
    wet = result.structure
    assert not result.issues
    assert stationary_water_refusal(source, wet) is None
    assert _position(wet, _WATER) == water
    assert wet.without_waters().constitution == dry.constitution
    assert wet.without_waters().topology == dry.topology
    for index, point in dry.geometry.iter_positions():
        ref = dry.constitution.atom_ref_at(index)
        if ref not in _METHYL:
            assert _position(wet, ref) == point

    for left, right in combinations((*_METHYL, _CB, AtomRef(_ALA, "CA")), 2):
        initial = _position(dry, left).distance_to(_position(dry, right))
        final = _position(wet, left).distance_to(_position(wet, right))
        assert final == pytest.approx(initial, abs=1e-10)

    assert add_hydrogens(wet).structure == wet


def test_ammonium_group_turns_without_reassigning_its_hydrogens() -> None:
    gly = ResidueId("A", 2)
    n = AtomRef(gly, "N")
    hs = tuple(AtomRef(gly, name) for name in ("H1", "H2", "H3"))
    dry, source = _obstructed(n, hs[0], scale=2.55)
    result = add_hydrogens(source)
    assert not result.issues
    wet = result.structure
    assert wet.without_waters().topology == dry.topology
    assert _position(wet, n) == _position(dry, n)
    assert all(_position(wet, h) != _position(dry, h) for h in hs)
    assert stationary_water_refusal(source, wet) is None


def test_turn_must_keep_the_same_hydrogen_on_an_existing_polar_contact() -> None:
    gly = ResidueId("A", 2)
    n = AtomRef(gly, "N")
    dry, wet = _obstructed(n, AtomRef(gly, "H1"), scale=2.48)
    source = _peptide(_position(wet, _WATER), copies=2)
    acceptor = source.constitution.atom_index(AtomRef(ResidueId("B", 2), "O"))

    # Probe only the acceptor position. Turning H1 clear of water also
    # turns H2 away from the oxygen on its N-H ray.
    def pocket(scale: float) -> ProteinStructure:
        h2 = _position(dry, AtomRef(gly, "H2"))
        point = Vec3.from_iterable(
            a + scale * (b - a) for a, b in zip(_position(dry, n), h2, strict=True)
        )
        return apply_position_updates(source, moved_positions={acceptor: point})

    far = pocket(3.4)
    assert add_hydrogens(far, prepare_heavy_atoms=False).structure != far
    bonded = pocket(3.3)
    refused = add_hydrogens(bonded, prepare_heavy_atoms=False)
    assert refused.structure == bonded
    assert any(
        issue.kind is ValidationIssueKind.RETAINED_WATER_REPAIR_REFUSED
        for issue in refused.issues
    )


def test_first_turn_can_clear_both_sides_of_an_h_h_contact() -> None:
    reference = add_hydrogens(_peptide()).structure
    left = _position(reference, _METHYL[0])

    # Rotate the second copy 180 degrees about Y so the HB1 atoms face
    # one another and the initial H-H distance is 1.42 angstroms.
    def facing(p: Vec3) -> Vec3:
        return Vec3(2 * left.x - 1.42 - p.x, p.y, 2 * left.z - p.z)

    source = _peptide(copies=2)
    source = apply_position_updates(
        source,
        moved_positions={
            i: facing(p.with_offset(-25, 0, 0))
            for i, p in source.geometry.iter_positions()
            if source.constitution.atom_ref_at(i).residue_id.chain_id == "B"
        },
    )
    result = add_hydrogens(source)
    assert not result.issues
    turned = _position(result.structure, _METHYL[0])
    assert turned.distance_to(facing(left)) >= 1.5
    for ref in _METHYL:
        second = AtomRef(ResidueId("B", 3), ref.atom_name)
        expected = facing(_position(reference, ref))
        assert _position(result.structure, second).distance_to(expected) < 1e-10


def test_a_blocked_rotation_cannot_bypass_the_water_guard() -> None:
    dry = add_hydrogens(_peptide()).structure
    source = _peptide(_position(dry, _CB))
    result = add_hydrogens(source, prepare_heavy_atoms=False)
    assert result.structure == source
    assert not result.repairs
    assert any(
        issue.kind is ValidationIssueKind.RETAINED_WATER_REPAIR_REFUSED
        for issue in result.issues
    )


def test_water_rollback_keeps_an_accepted_heavy_prefix() -> None:
    water = _position(_peptide(), _CB)
    text = (
        "\n".join(
            line
            for line in _peptide_text(water, copies=2).splitlines()
            if not (
                line.startswith("ATOM")
                and line[21] == "B"
                and line[12:16].strip() == "CB"
            )
            and not (line.startswith("HETATM") and int(line[22:26]) == 2)
        )
        + "\n"
    )
    source = read_structure_string(text, FileFormat.PDB, policy=_KEEP)
    result = add_hydrogens(source)
    cb = AtomRef(ResidueId("B", 3), "CB")
    assert source.constitution.resolve_atom_index(cb) is None
    index = result.structure.constitution.atom_index(cb)
    assert result.structure.geometry.atom_geometry(index).occupancy is None
    assert result.structure.constitution.resolve_atom_index(_METHYL[0]) is None
    assert any(
        issue.kind is ValidationIssueKind.RETAINED_WATER_REPAIR_REFUSED
        for issue in result.issues
    )


@pytest.mark.parametrize("symbol", ("H", "D", "T"))
def test_one_supplied_atom_prevents_group_rotation(symbol: str) -> None:
    _, wet = _obstructed(hydrogen=_METHYL[2])
    source = _peptide(_position(wet, _WATER), supplied=symbol)
    supplied = AtomRef(_ALA, symbol + "B1")
    assert source.constitution.resolve_atom_index(supplied) is not None
    result = add_hydrogens(source, prepare_heavy_atoms=False)
    assert any(
        issue.kind is ValidationIssueKind.RETAINED_WATER_REPAIR_REFUSED
        for issue in result.issues
    )
    assert result.structure == source


def test_lost_comparison_withdraws_only_its_turn_and_rechecks_survivors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dry, wet = _obstructed()
    water = _position(wet, _WATER)
    source = _peptide(water, copies=2)
    assert len(source.constitution.waters) == 2
    calls: list[tuple[str, Vec3, Vec3]] = []
    first = _METHYL[0]
    second = AtomRef(ResidueId("B", 3), "HB1")

    def score(observation, atoms, poses):
        trial = observation.context_structure
        chain = atoms[0].residue_id.chain_id
        calls.append((chain, _position(trial, first), _position(trial, second)))
        assert all(
            point.distance_to(water.with_offset(25 if chain == "B" else 0, 0, 0)) >= 1.8
            for pose in poses
            for point in pose
        )
        if len(calls) == 3:
            raise RefinementError("new shell includes an incomplete residue")
        return tuple(-float(i) for i in range(len(poses)))

    monkeypatch.setattr(group_orientation, "local_mmff_energies", score)
    result = add_hydrogens(source, prefer_mmff_hydrogen_orientations=True)
    assert not result.issues
    assert [row[0] for row in calls] == ["A", "B", "A", "B", "B"]
    _, base_a, base_b = calls[0]
    _, turned_a, turned_b = calls[2]
    assert base_a != _position(dry, first)
    assert turned_a != base_a and turned_b != base_b
    assert calls[-1] == ("B", base_a, turned_b)
    assert _position(result.structure, first) == base_a
    assert _position(result.structure, second) == turned_b


def test_equal_and_missing_scores_both_keep_the_first_clear_pose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dry, source = _obstructed()
    comparisons = []

    def tied(observation, atoms, poses):
        assert tuple(atoms) == _METHYL and len(poses) > 1
        comparisons.append(poses[0])
        return (1.0,) * len(poses)

    def unsupported(observation, atoms, poses):
        comparisons.append(poses[0])
        raise RefinementError("no comparable MMFF model")

    monkeypatch.setattr(group_orientation, "local_mmff_energies", tied)
    default = add_hydrogens(source)
    assert not comparisons
    tie = add_hydrogens(source, prefer_mmff_hydrogen_orientations=True)
    monkeypatch.setattr(group_orientation, "local_mmff_energies", unsupported)
    missing = add_hydrogens(source, prefer_mmff_hydrogen_orientations=True)
    assert not tie.issues and missing == tie == default
    assert len(comparisons) == 2
    assert (
        comparisons[0]
        == comparisons[1]
        == tuple(_position(tie.structure, ref) for ref in _METHYL)
    )
    assert _position(tie.structure, _METHYL[0]) != _position(dry, _METHYL[0])


def test_mmff_preference_uses_the_assembled_pocket_without_requesting_completion() -> (
    None
):
    _, source = _obstructed()
    ingress = StructureIngressOptions(
        non_polymer_retention=NonPolymerRetentionPolicy(
            RetentionAction.KEEP, RetentionAction.KEEP
        )
    )
    request = WorkflowTransformRequests(prefer_mmff_hydrogen_orientations=True)
    untouched = process_structure(
        source, ingress=ingress, transform_requests=request, requested_goals=()
    )
    assert untouched.structure.constitution == source.constitution

    goal = requested_process_goal(
        scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
    )
    first = process_structure(source, ingress=ingress, requested_goals=(goal,))
    ranked = process_structure(
        source, ingress=ingress, transform_requests=request, requested_goals=(goal,)
    )
    for result in (first, ranked):
        assert result.requested_goal_report is not None
        outcome = result.requested_goal_report.outcome_for(goal)
        assert outcome is not None and outcome.is_satisfied()
        assert stationary_water_refusal(source, result.structure) is None

    assert first.structure.constitution == ranked.structure.constitution
    assert first.structure.topology == ranked.structure.topology
    for i, point in first.structure.geometry.iter_positions():
        if first.structure.constitution.atom_ref_at(i) not in _METHYL:
            assert ranked.structure.geometry.position(i) == point

    baseline, chosen = (
        tuple(_position(s, h) for h in _METHYL)
        for s in (first.structure, ranked.structure)
    )
    observation = StructureChemistryObservation(
        ranked.structure, component_library=build_default_component_library()
    )
    before, after, repeated = local_mmff_energies(
        observation, _METHYL, (baseline, chosen, baseline)
    )
    assert isfinite(after) and after < before
    assert repeated == pytest.approx(before)


def test_nonfinite_mmff_cannot_discard_a_contact_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, source = _obstructed()
    expected = add_hydrogens(source)
    calls = []

    class NonfiniteField:
        def Initialize(self) -> None:
            pass

        def CalcEnergy(self, coordinates: list[float]) -> float:
            calls.append(len(coordinates))
            return float("nan")

    monkeypatch.setattr(rdkit, "build_mmff_force_field", lambda _: NonfiniteField())
    actual = add_hydrogens(source, prefer_mmff_hydrogen_orientations=True)
    assert calls
    assert not actual.issues and actual == expected
