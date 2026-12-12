"""Partial publication of a coupled zero-occupancy backbone fit through public paths."""

from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import pytest

from protrepair import process_structure
from protrepair.chemistry import build_default_component_library
from protrepair.diagnostics.kinds import RepairEventKind, ValidationIssueKind
from protrepair.errors import RefinementError
from protrepair.geometry import Vec3
from protrepair.io import read_structure_string, write_structure_string
from protrepair.scope import AtomSetScope, ResidueSetScope, WholeStructureScope
from protrepair.state import (
    BackboneHeavyAtomCompletenessState,
    BondedGeometryState,
    ClashState,
    HydrogenCoverageState,
    SidechainHeavyAtomCompletenessState,
)
from protrepair.state.bonded_geometry import BondedGeometryObservation
from protrepair.structure import AtomRef, FileFormat, ResidueId
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.backbone_availability import (
    BackboneAvailability,
    backbone_repair_run,
    unresolved_atom_names,
    unresolved_backbone,
)
from protrepair.structure.geometry import AtomGeometry
from protrepair.structure.snapshot import ProteinStructureSnapshot
from protrepair.structure.topology import BondRelationshipType
from protrepair.transformer.completion.backbone_rebuild import (
    rebuild_selected_backbones,
)
from protrepair.transformer.continuous.readiness import (
    derive_atom_scope_continuous_relaxation_facts,
)
from protrepair.transformer.packing import PackingSpec
from protrepair.transformer.packing.faspr import backend as faspr_backend
from protrepair.workflow.contracts import (
    RequestedGoalStatus,
    WorkflowTransformRequests,
    requested_process_goal,
)
from protrepair.workflow.engine.reporting import evaluate_requested_goal_report

pytestmark = pytest.mark.workflow

_PDB = Path(__file__).parents[1] / "fixtures/pdb/span-reconstruction/1ubq.pdb"
_RESIDUES = range(3, 14)
_REMOTE = (80.0, 0.0, 0.0)
_REMOTE_GAP = AtomRef(ResidueId("B", 8), "CD1")
_OBSTACLE = AtomRef(ResidueId("A", 12), "OG1")
_TRUSTED = AtomRef(ResidueId("A", 3), "CD1")
_REQUEST = WorkflowTransformRequests(rebuild_zero_occupancy_backbone=True)
_FULL_PACKING = WorkflowTransformRequests(
    rebuild_zero_occupancy_backbone=True,
    committed_sidechain_packing=PackingSpec("faspr"),
)
_HYDROGENS = requested_process_goal(
    scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
)
_LIBRARY = build_default_component_library()
_BRANCHES = ("anchor", "pocket", "peer")


@dataclass(frozen=True, slots=True)
class _Case:
    """A selected pair whose second atom has no measurable placement."""

    selected: AtomRef
    unknown: AtomRef
    blank_residue: int
    anchor: AtomRef
    side_chain_gap: frozenset[str]
    hydroxyl_hydrogen: AtomRef


def _ref(number: int, atom: str) -> AtomRef:
    return AtomRef(ResidueId("A", number), atom)


# Lys6 C/O before an all-zero Thr7; Gly10 CA/N after an all-zero Thr9.
_CARBONYL = _Case(
    _ref(6, "C"), _ref(6, "O"), 7, _ref(6, "CA"), frozenset({"NZ"}), _ref(12, "HG1")
)
_GLYCINE = _Case(
    _ref(10, "CA"), _ref(10, "N"), 9, _ref(10, "C"), frozenset(), _ref(7, "HG1")
)
_CASES = (
    pytest.param(_CARBONYL, id="carbonyl"),
    pytest.param(_GLYCINE, id="glycine"),
)


def _rows(
    chain: str,
    offset: tuple[float, float, float],
    drop: frozenset[AtomRef] = frozenset(),
) -> list[str]:
    rows = []
    for row in _PDB.read_text().splitlines():
        if not row.startswith("ATOM  ") or int(row[22:26]) not in _RESIDUES:
            continue
        if AtomRef(ResidueId(chain, int(row[22:26])), row[12:16].strip()) in drop:
            continue
        xyz = "".join(
            f"{float(row[i : i + 8]) + d:8.3f}"
            for i, d in zip((30, 38, 46), offset, strict=True)
        )
        rows.append(f"{row[:21]}{chain}{row[22:30]}{xyz}{row[54:]}")
    return [*rows, "TER"]


def _zeroed(row: str, shift: float) -> str:
    xyz = "".join(f"{float(row[i : i + 8]) + shift:8.3f}" for i in (30, 38, 46))
    return f"{row[:30]}{xyz}  0.00{row[60:]}"


def _source(
    case: _Case,
    shift: float = 9.0,
    *,
    blank_shift: float = 9.0,
    remote: bool = False,
    drop: frozenset[AtomRef] = frozenset(),
) -> ProteinStructure:
    """Zero the pair at dummy offset ``shift`` and the neighbor at ``blank_shift``."""
    masked = {case.selected.atom_name, case.unknown.atom_name}
    rows = []
    for row in _rows("A", (0.0, 0.0, 0.0), drop):
        if row.startswith("ATOM"):
            number, atom = int(row[22:26]), row[12:16].strip()
            if number == case.blank_residue:
                row = _zeroed(row, blank_shift)
            elif number == case.selected.residue_id.seq_num and atom in masked:
                row = _zeroed(row, shift)
        rows.append(row)
    if remote:
        rows.extend(_rows("B", _REMOTE, drop))
    return read_structure_string("\n".join([*rows, "END", ""]), FileFormat.PDB)


@cache
def _native() -> ProteinStructure:
    text = "\n".join([*_rows("A", (0.0, 0.0, 0.0)), "END", ""])
    return read_structure_string(text, FileFormat.PDB)


def _geometry(structure: ProteinStructure, ref: AtomRef) -> AtomGeometry:
    return structure.geometry.atom_geometry(structure.constitution.atom_index(ref))


def _atoms(structure: ProteinStructure) -> dict[AtomRef, AtomGeometry]:
    refs = (
        AtomRef(site.residue_id, atom.name)
        for site in structure.constitution.iter_residues()
        for atom in site.atom_sites
    )
    return {ref: _geometry(structure, ref) for ref in refs}


def _hydrogen_parents(structure: ProteinStructure) -> frozenset[AtomRef]:
    c = structure.constitution
    parents = set()
    for bond in structure.topology.bonds:
        if bond.relationship_type is not BondRelationshipType.COVALENT:
            continue
        left, right = bond.endpoint_pair()
        for h, parent in ((left, right), (right, left)):
            if c.atom_site_at(h).is_hydrogen():
                parents.add(c.atom_ref_at(parent))
    return frozenset(parents)


def _rebuilt(result) -> dict[ResidueId, set[str]]:
    return {
        e.residue_id: set(e.atom_names)
        for e in result.repairs
        if e.kind is RepairEventKind.BACKBONE_ATOMS_REBUILT
    }


def _refused(result) -> dict[ResidueId, set[tuple[str, ...]]]:
    refused: dict[ResidueId, set[tuple[str, ...]]] = {}
    for issue in result.issues:
        if issue.kind is ValidationIssueKind.BACKBONE_REBUILD_REFUSED:
            refused.setdefault(issue.residue_id, set()).add(tuple(issue.atom_names))
    return refused


def _with_atom(
    structure: ProteinStructure, ref: AtomRef, geometry: AtomGeometry
) -> ProteinStructure:
    rid = ref.residue_id
    g = structure.residue_geometry(structure.constitution.residue_index(rid))
    return structure.with_updated_residue_geometries(
        ((rid, g.with_atom_geometry(ref.atom_name, geometry)),)
    )


def _moved_to(
    structure: ProteinStructure, ref: AtomRef, point: Vec3
) -> ProteinStructure:
    return _with_atom(structure, ref, _geometry(structure, ref).with_position(point))


def _rigidly_moved(structure: ProteinStructure) -> ProteinStructure:
    moved = []
    for site in structure.constitution.iter_residues():
        rid = site.residue_id
        g = structure.residue_geometry(structure.constitution.residue_index(rid))
        rotated = []
        for atom in site.atom_sites:
            old = g.atom_geometry(atom.name)
            x, y, z = old.position
            rotated.append((atom.name, old.with_position(Vec3(-y + 3, x + 5, z - 4))))
        moved.append((rid, g.with_atom_geometries(rotated)))
    return structure.with_updated_residue_geometries(moved)


def _staged(source: ProteinStructure) -> tuple[ProteinStructure, BackboneAvailability]:
    staged, binding = rebuild_selected_backbones(source, _LIBRARY)
    assert binding is not None
    return staged.structure, binding


def _unresolved(
    binding: BackboneAvailability, structure: ProteinStructure, rid: ResidueId
) -> frozenset[str]:
    with backbone_repair_run(binding):
        return unresolved_atom_names(structure, rid)


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("fmt", (FileFormat.PDB, FileFormat.MMCIF))
def test_reread_preserves_the_partial_placement(case, fmt):
    first = process_structure(_source(case), transform_requests=_REQUEST)
    reread = read_structure_string(write_structure_string(first.structure, fmt), fmt)
    repeated = process_structure(reread, transform_requests=_REQUEST)

    assert not _rebuilt(repeated)
    assert _refused(repeated) == {case.selected.residue_id: {(case.unknown.atom_name,)}}
    published = _geometry(repeated.structure, case.selected)
    assert published.occupancy == 0
    assert (
        published.position.distance_to(
            _geometry(first.structure, case.selected).position
        )
        <= 0.002
    )
    assert _geometry(repeated.structure, case.unknown) == _geometry(
        reread, case.unknown
    )


@pytest.mark.parametrize("hide_preceding_plane", (False, True))
def test_alpha_hydrogens_need_a_supported_nitrogen(hide_preceding_plane):
    rows = []
    for row in _rows("A", (0, 0, 0)):
        if row.startswith("ATOM"):
            number, name = int(row[22:26]), row[12:16].strip()
            if (hide_preceding_plane and number == 9) or (
                number == 10 and name in {"CA", "N"}
            ):
                row = _zeroed(row, 9)
            if (number, name) == (10, "CA"):
                for serial, h in enumerate(("HA2", "HA3"), 900):
                    rows.append(
                        f"{row[:6]}{serial:5d} {h:>4}{row[16:30]}  90.000  80.000 -70.000  0.00{row[60:76]} H"
                    )
        rows.append(row)
    src = read_structure_string("\n".join([*rows, "END", ""]), FileFormat.PDB)
    result = process_structure(src, transform_requests=_REQUEST)

    rid = ResidueId("A", 10)
    if not hide_preceding_plane:
        assert _rebuilt(result) == {rid: {"CA", "N", "HA2", "HA3"}}
        return
    assert _rebuilt(result) == {rid: {"CA"}}
    assert _refused(result) == {rid: {("N",)}}
    held = result.structure.provenance.withheld_backbone_hydrogens
    assert {h.original.source_identity.atom_ref for h in held} == {
        _ref(10, "HA2"),
        _ref(10, "HA3"),
    }
    assert all(
        result.structure.constitution.resolve_atom_index(
            h.original.source_identity.atom_ref
        )
        is None
        for h in held
    )


@pytest.mark.parametrize("case", _CASES)
def test_only_the_locatable_atom_of_an_underdetermined_group_is_published(case):
    source = _source(case)
    rid = case.selected.residue_id
    complete = requested_process_goal(
        scope=WholeStructureScope(), value=BackboneHeavyAtomCompletenessState.COMPLETE
    )
    result = process_structure(
        source, requested_goals=(complete,), transform_requests=_REQUEST
    )

    assert _rebuilt(result) == {rid: {case.selected.atom_name}}
    assert _refused(result) == {rid: {(case.unknown.atom_name,)}}
    before = _geometry(source, case.selected)
    after = _geometry(result.structure, case.selected)
    assert after == before.with_position(after.position)
    native = _geometry(_native(), case.selected).position
    assert after.position.distance_to(native) < 0.30
    blank = ResidueId("A", case.blank_residue)
    for ref, geometry in _atoms(source).items():
        if ref == case.unknown or ref.residue_id == blank:
            assert _geometry(result.structure, ref) == geometry
    records = result.structure.provenance.original_backbone_coordinates
    assert {(r.source_identity.atom_ref, r.geometry) for r in records} == {
        (case.selected, before)
    }

    # Without the rebuild request the same goal is satisfied on this source.
    ordinary = process_structure(source, requested_goals=(complete,))
    assert ordinary.requested_goal_report is not None
    assert ordinary.requested_goal_report.outcomes[0].is_satisfied()
    assert result.requested_goal_report is not None
    assert not result.requested_goal_report.outcomes[0].is_satisfied()

    carrier, binding = _staged(source)
    assert _geometry(carrier, case.selected) == after
    with backbone_repair_run(binding):
        assert unresolved_backbone(carrier, rid)
    names = _unresolved(binding, carrier, rid)
    assert case.unknown.atom_name in names
    assert case.selected.atom_name not in names


@pytest.mark.parametrize("case", _CASES)
def test_scoped_goal_does_not_abort_a_partial_repair(case):
    rid = case.selected.residue_id
    complete = BackboneHeavyAtomCompletenessState.COMPLETE
    result = process_structure(
        _source(case),
        requested_goals=(
            requested_process_goal(scope=ResidueSetScope((rid,)), value=complete),
            requested_process_goal(scope=WholeStructureScope(), value=complete),
        ),
        transform_requests=_REQUEST,
    )

    assert result.requested_goal_report is not None
    scoped, whole = result.requested_goal_report.outcomes
    assert scoped.status is RequestedGoalStatus.UNSUPPORTED
    assert scoped.observed_state is None
    assert whole.status is RequestedGoalStatus.UNMET
    assert whole.observed_state is BackboneHeavyAtomCompletenessState.INCOMPLETE
    assert _rebuilt(result) == {rid: {case.selected.atom_name}}
    assert _refused(result) == {rid: {(case.unknown.atom_name,)}}


@pytest.mark.parametrize(
    ("case", "distort_sidechain"),
    [
        pytest.param(_CARBONYL, False, id="carbonyl"),
        pytest.param(_GLYCINE, False, id="glycine"),
        pytest.param(_CARBONYL, True, id="visible-lysine-outlier"),
    ],
)
def test_bonded_goal_uses_only_measured_terms_on_a_partial_backbone(
    case: _Case, distort_sidechain: bool
) -> None:
    rid = case.selected.residue_id
    scope = ResidueSetScope((rid,))
    goal = requested_process_goal(
        scope=scope, value=BondedGeometryState.WITHIN_TOLERANCE
    )
    source = _source(case)
    if distort_sidechain:
        nz = _ref(6, "NZ")
        p = _geometry(source, nz).position
        source = _moved_to(source, nz, Vec3(p.x + 0.85, p.y, p.z))

    staged, binding = _staged(source)
    with backbone_repair_run(binding):
        geometry = BondedGeometryObservation.from_structure(
            staged, component_library=_LIBRARY
        )
    assert any(case.selected in term for term, _ in geometry.assessed_references)
    assert all(case.unknown not in term for term, _ in geometry.assessed_references)

    coincident = _moved_to(
        source, case.unknown, _geometry(staged, case.selected).position
    )
    expected_state = BondedGeometryState.OUTLIERS if distort_sidechain else None
    preferences = []
    for carrier in (source, coincident):
        result = process_structure(
            carrier, requested_goals=(goal,), transform_requests=_REQUEST
        )
        assert _rebuilt(result) == {rid: {case.selected.atom_name}}
        assert _refused(result) == {rid: {(case.unknown.atom_name,)}}
        assert result.requested_goal_report is not None
        outcome = result.requested_goal_report.outcome_for(goal)
        assert outcome is not None and outcome.status is RequestedGoalStatus.UNMET
        assert outcome.observed_state is expected_state
        assert outcome.blocking_scopes == (scope,)
        assert outcome.details and "0 bonded-geometry attempt(s)" in outcome.details

        assert result.branch_report is not None
        score = result.branch_report.preferred_outcome().branch_quality_score
        preference = score.bonded_geometry_preference
        assert preference is not None and preference[0] == 1
        assert (preference[1] > 0) is distort_sidechain
        preferences.append(preference)
        assert (
            any(
                issue.kind is ValidationIssueKind.INVALID_GEOMETRY
                and issue.scope.residue_ids == (rid,)
                for issue in result.issues
            )
            is distort_sidechain
        )

    assert preferences[0] == preferences[1]


@pytest.mark.parametrize("case", _CASES)
def test_partial_backbone_is_observable_but_not_relaxable(case):
    carrier, binding = _staged(_source(case))
    scope = AtomSetScope((case.selected,))
    goals = tuple(
        requested_process_goal(scope=scope, value=value)
        for value in (
            BackboneHeavyAtomCompletenessState.COMPLETE,
            SidechainHeavyAtomCompletenessState.COMPLETE,
            HydrogenCoverageState.COMPLETE,
            ClashState.NONE,
        )
    )

    with backbone_repair_run(binding):
        report = evaluate_requested_goal_report(carrier, requested_goals=goals)
        backbone, sidechain, hydrogen, clash = report.outcomes
        assert backbone.status is RequestedGoalStatus.UNMET
        assert backbone.observed_state is BackboneHeavyAtomCompletenessState.INCOMPLETE
        assert sidechain.observed_state is SidechainHeavyAtomCompletenessState.COMPLETE
        assert hydrogen.observed_state is HydrogenCoverageState.NONE
        assert clash.observed_state is ClashState.NONE

        with pytest.raises(RefinementError, match="unresolved zero-occupancy backbone"):
            derive_atom_scope_continuous_relaxation_facts(
                ProteinStructureSnapshot.from_structure(carrier), scope
            )


@pytest.mark.parametrize("case", _CASES)
def test_unknown_dummies_reach_neither_full_packing_nor_hydrogens(case, monkeypatch):
    rid = case.selected.residue_id
    gap = frozenset(AtomRef(rid, name) for name in case.side_chain_gap)
    far = _source(case, 14.0, remote=True, drop=gap | {_REMOTE_GAP})

    def prepared(source: ProteinStructure) -> ProteinStructure:
        return process_structure(
            source, requested_goals=(_HYDROGENS,), transform_requests=_FULL_PACKING
        ).structure

    # A trusted atom at the hydroxyl hydrogen reorients it; the unknown must not.
    hydrogen = _geometry(prepared(far), case.hydroxyl_hydrogen)
    trusted = prepared(_moved_to(far, _TRUSTED, hydrogen.position))
    assert _geometry(trusted, case.hydroxyl_hydrogen) != hydrogen

    real_run = faspr_backend.run_faspr
    submitted: list[frozenset[ResidueId]] = []

    def recording_run(execution_input, *args, **kwargs):
        residues = execution_input.structure.constitution.iter_residues()
        submitted.append(frozenset(site.residue_id for site in residues))
        return real_run(execution_input, *args, **kwargs)

    monkeypatch.setattr(faspr_backend, "run_faspr", recording_run)
    outputs = []
    for source in (far, _moved_to(far, case.unknown, hydrogen.position)):
        # Without the H goal, heavy-atom completion leaves the gaps to FASPR.
        submitted.clear()
        packed = process_structure(source, transform_requests=_FULL_PACKING)
        assert any(r.chain_id == "B" for residues in submitted for r in residues)
        assert not any(rid in residues for residues in submitted)
        assert _REMOTE_GAP in _atoms(packed.structure)

        result = process_structure(
            source, requested_goals=(_HYDROGENS,), transform_requests=_FULL_PACKING
        )
        atoms = _atoms(result.structure)
        parents = _hydrogen_parents(result.structure)

        assert _rebuilt(result).get(rid) == {case.selected.atom_name}
        assert atoms[case.unknown] == _geometry(source, case.unknown)
        assert not any(ref.residue_id == rid for ref in parents)

        # Packing withholds the incomplete residue but still serves the remote one.
        assert not gap & atoms.keys()
        assert _REMOTE_GAP in atoms
        assert any(ref.residue_id.chain_id == "B" for ref in parents)
        outputs.append({ref: g for ref, g in atoms.items() if ref != case.unknown})

    left, right = outputs
    assert left.keys() == right.keys()
    assert {ref for ref in left if left[ref] != right[ref]} == set()


@pytest.mark.parametrize("case", _CASES)
def test_a_rigidly_moved_carrier_keeps_partial_credit(case):
    carrier, binding = _staged(_source(case))
    rid = case.selected.residue_id

    for structure in (carrier, _rigidly_moved(carrier)):
        names = _unresolved(binding, structure, rid)
        assert case.unknown.atom_name in names
        assert case.selected.atom_name not in names


@pytest.mark.parametrize("branch", _BRANCHES)
@pytest.mark.parametrize("case", _CASES)
def test_a_changed_carrier_does_not_inherit_stale_partial_credit(case, branch):
    carrier, binding = _staged(_source(case))
    rid = case.selected.residue_id
    assert case.selected.atom_name not in _unresolved(binding, carrier, rid)

    placed = _geometry(carrier, case.selected).position
    anchor = _geometry(carrier, case.anchor)
    changes = {
        "anchor": (
            case.anchor,
            anchor.with_position(anchor.position.with_offset(0.5, 0, 0)),
        ),
        "pocket": (_OBSTACLE, _geometry(carrier, _OBSTACLE).with_position(placed)),
        # The missing peer is newly observed 0.6 A from the published atom.
        "peer": (
            case.unknown,
            replace(
                _geometry(carrier, case.unknown),
                position=placed.with_offset(0.6, 0, 0),
                occupancy=1.0,
            ),
        ),
    }
    ref, geometry = changes[branch]
    changed = _with_atom(carrier, ref, geometry)
    assert case.selected.atom_name in _unresolved(binding, changed, rid)
