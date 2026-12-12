"""Compare junction-first measurements with an outer-pair census."""

from dataclasses import replace
from itertools import combinations, product
from math import inf, nan, sqrt

import pytest
from tests.support.canonical_builders import (
    atom_payload,
    build_structure,
    chain_payload,
    residue_payload,
)
from tests.support.glycosidic_links import (
    ASN,
    ROOT,
    SER,
    THR,
    TIP,
    Site,
    bond,
    deposited_glycan,
    prepare_glycan,
    with_bonds,
)

from protrepair.chemistry import (
    build_default_component_library,
    build_default_restraint_library,
)
from protrepair.diagnostics import clashes
from protrepair.diagnostics.geometry import GEOMETRY_DEGENERATE_NORM_EPSILON
from protrepair.diagnostics.junction_geometry import (
    AngleGap,
    BondAngle,
    BondedGeometryAssessment,
    BondRole,
    Contact,
    ContactAssessment,
    ContactDisposition,
    ContactPath,
    Direct,
    LengthGap,
    LinkCause,
    Via,
    assess_junction_contacts,
    assess_junction_geometry,
)
from protrepair.diagnostics.kinds import ValidationIssueKind
from protrepair.geometry import Vec3
from protrepair.io import read_structure_string
from protrepair.io.ingress_policy import (
    NonPolymerRetentionPolicy,
    RetentionAction,
    StructureNormalizationPolicy,
)
from protrepair.structure import AtomRef, ProteinStructure, ResidueId
from protrepair.structure.backbone_availability import backbone_repair_run
from protrepair.structure.provenance import FileFormat
from protrepair.structure.topology import (
    BondProvenance,
    BondRelationshipType,
    TopologyBond,
)
from protrepair.transformer.completion.backbone_rebuild import (
    rebuild_selected_backbones,
)
from protrepair.transformer.refinement.acceptance import (
    measure_refinement_with_contacts,
)
from protrepair.workflow.contracts import RequestedGoalStatus

_LIBRARY = build_default_component_library()
_A = AtomRef(ResidueId("P", 1), "CA")
_B = AtomRef(_A.residue_id, "CB")
_C = AtomRef(ResidueId("L", 2), "X")
_D = AtomRef(ResidueId("L", 2, "A"), "Y")
_REFS = (_A, _B, _C, _D)
_Pair = tuple[AtomRef, AtomRef]
_LEFT = Vec3(0.0, 1.0, 0.0)
_RIGHT = Vec3(1.0, 0.0, 0.0)


def _pair(a: AtomRef, b: AtomRef) -> _Pair:
    return min(a, b), max(a, b)


_DIAGONALS = (_pair(_A, _D), _pair(_B, _C))


def _square_distance(pair: _Pair, unavailable: frozenset[AtomRef]) -> float | LengthGap:
    if unavailable.intersection(pair):
        return LengthGap.UNAVAILABLE_ENDPOINT
    return sqrt(2.0) if pair in _DIAGONALS else 1.0


def _graph(
    *,
    left: Vec3 = _LEFT,
    right: Vec3 = _RIGHT,
    isotope: str = "C",
    cap: str = "LIG",
    name: str = "X",
    reverse: bool = False,
    ca_occupancy: float = 1.0,
) -> ProteinStructure:
    atoms = (
        atom_payload("CB", isotope, left),
        atom_payload("CA", "C", Vec3(0.0, 0.0, 0.0), occupancy=ca_occupancy),
    )
    polymer = residue_payload(
        component_id="ALA",
        residue_id=_A.residue_id,
        atoms=atoms[::-1] if reverse else atoms,
    )
    ligands = (
        residue_payload(
            component_id=cap,
            residue_id=_C.residue_id,
            atoms=(atom_payload(name, "C", right),),
            is_hetero=True,
        ),
        residue_payload(
            component_id="LIG",
            residue_id=_D.residue_id,
            atoms=(atom_payload("Y", "C", Vec3(1.0, 1.0, 0.0)),),
            is_hetero=True,
        ),
    )
    return build_structure(
        chains=(chain_payload("P", (polymer,)),),
        ligands=ligands[::-1] if reverse else ligands,
        source_format=FileFormat.PDB,
    )


def _bond(
    source: ProteinStructure,
    a: AtomRef,
    b: AtomRef,
    *,
    kind: BondRelationshipType = BondRelationshipType.COVALENT,
    order: int | None = 1,
) -> TopologyBond:
    slot = source.constitution.atom_index
    return TopologyBond(slot(b), slot(a), order=order, relationship_type=kind)


def _observe(source: ProteinStructure) -> BondedGeometryAssessment:
    return assess_junction_geometry(source, component_library=_LIBRARY)


def _between(report: ContactAssessment, a: AtomRef, b: AtomRef) -> Contact:
    (found,) = (
        row
        for row in report.contacts
        if {
            AtomRef(row.hit.left_residue_id, row.hit.left_atom_name),
            AtomRef(row.hit.right_residue_id, row.hit.right_atom_name),
        }
        == {a, b}
    )
    return found


def _angle_key(row: BondAngle) -> tuple[AtomRef, AtomRef, AtomRef]:
    (center,) = set(row.left.ends).intersection(row.right.ends)
    (first,) = set(row.left.ends) - {center}
    (second,) = set(row.right.ends) - {center}
    return center, first, second


def _check_census(
    result: BondedGeometryAssessment,
    contacts: ContactAssessment,
    known: set[_Pair],
    unknown: set[_Pair],
    unavailable: frozenset[AtomRef],
) -> None:
    # All residues except P:1 are ligands. Start from every possible pair of
    # outer atoms, not from junctions or the topology's adjacency index.
    junctions = {pair for pair in known if pair[0].residue_id != pair[1].residue_id}
    direct = {pair for pair in unknown if pair[0].residue_id != pair[1].residue_id}
    lengths = set(junctions)
    angles = []
    via_by_pair: dict[_Pair, list[tuple[_Pair, _Pair]]] = {}
    for x, y in combinations(sorted(_REFS), 2):
        for middle in set(_REFS) - {x, y}:
            lhs, rhs = _pair(middle, x), _pair(middle, y)
            if not {lhs, rhs} & junctions:
                continue
            if lhs in known and rhs in known:
                lengths.update((lhs, rhs))
                angles.append((middle, x, y))
            elif lhs in unknown:
                via_by_pair.setdefault((x, y), []).append((rhs, lhs))
            elif rhs in unknown:
                via_by_pair.setdefault((x, y), []).append((lhs, rhs))

    assert result.unavailable == unavailable
    assert [row.ends for row in result.lengths] == sorted(lengths)
    rows = {row.ends: row for row in result.lengths}
    for length in result.lengths:
        assert length.role is (
            BondRole.JUNCTION if length.ends in junctions else BondRole.SUPPORT_ONLY
        )
        assert length.order is None
        assert length.distance == _square_distance(length.ends, unavailable)
    assert [_angle_key(row) for row in result.angles] == sorted(angles)
    for angle in result.angles:
        assert angle.left is rows[angle.left.ends]
        assert angle.right is rows[angle.right.ends]
        center, x, y = _angle_key(angle)
        if unavailable.intersection((center, x, y)):
            assert angle.angle is AngleGap.BLOCKED_BY_ARMS
        else:
            assert angle.angle == pytest.approx(90.0 if (x, y) in _DIAGONALS else 45.0)

    paths = result.uncertain
    via = sorted(path for group in via_by_pair.values() for path in group)
    assert [type(path) for path in paths] == [Direct] * len(direct) + [Via] * len(via)
    assert [p.edge.ends for p in paths if isinstance(p, Direct)] == sorted(direct)
    assert [(p.junction.ends, p.edge.ends) for p in paths if isinstance(p, Via)] == via
    for path in paths:
        assert path.edge.reason is LinkCause.UNKNOWN_RELATIONSHIP
        assert path.edge.order == 4
        assert path.edge.distance == _square_distance(path.edge.ends, unavailable)
        if isinstance(path, Via):
            assert path.junction is rows[path.junction.ends]

    # Project the outer-pair census back to the raw hits independently of the
    # producer's junction-first path index. Compare the actual witness objects.
    assert contacts.unavailable is result.unavailable
    angle_rows = dict(zip(sorted(angles), result.angles, strict=True))
    direct_rows = {p.edge.ends: p for p in paths if isinstance(p, Direct)}
    via_rows = {(p.junction.ends, p.edge.ends): p for p in paths if isinstance(p, Via)}
    for contact in contacts.contacts:
        hit = contact.hit
        x, y = _pair(
            AtomRef(hit.left_residue_id, hit.left_atom_name),
            AtomRef(hit.right_residue_id, hit.right_atom_name),
        )
        pair = (x, y)
        witnesses: list[ContactPath] = [rows[pair]] if pair in junctions else []
        centers = sorted(m for m, a, b in angles if (a, b) == pair)
        witnesses.extend(angle_rows[(m, x, y)] for m in centers)
        if pair in direct:
            witnesses.append(direct_rows[pair])
        witnesses.extend(via_rows[key] for key in sorted(via_by_pair.get(pair, [])))
        assert list(map(id, contact.paths)) == list(map(id, witnesses))

        if pair in junctions or any(m not in unavailable for m in centers):
            expected = ContactDisposition.BONDED_NEIGHBOR
        elif centers:
            expected = ContactDisposition.UNUSABLE_PATH_WITNESS
        elif witnesses:
            expected = ContactDisposition.UNRESOLVED_PATH
        else:
            expected = ContactDisposition.UNEXPLAINED
        assert contact.disposition is expected


@pytest.mark.parametrize("missing", [False, True])
def test_all_four_atom_graphs_against_outer_pair_census(
    monkeypatch: pytest.MonkeyPatch, missing: bool
) -> None:
    source = _graph(reverse=missing)
    unavailable = frozenset((_A, _C)) if missing else frozenset()
    monkeypatch.setattr(
        clashes,
        "unresolved_atom_names",
        lambda _, rid: frozenset(
            ref.atom_name for ref in unavailable if ref.residue_id == rid
        ),
    )
    pairs = tuple(combinations(sorted(_REFS), 2))
    for states in product(range(3), repeat=len(pairs)):
        edges = dict(zip(pairs, states, strict=True))
        known = {p for p, state in edges.items() if state == 1}
        unknown = {p for p, state in edges.items() if state == 2}
        bonds = tuple(_bond(source, *p, order=None) for p in known) + tuple(
            _bond(source, *p, kind=BondRelationshipType.UNKNOWN, order=4)
            for p in unknown
        )
        geometry, contacts = assess_junction_contacts(
            with_bonds(source, bonds), component_library=_LIBRARY
        )
        _check_census(geometry, contacts, known, unknown, unavailable)


def test_three_bonds_do_not_explain_a_hit_and_contact_focus_excludes_its_center() -> (
    None
):
    source = _graph()
    # B--A--C--D is folded inside the search radius.
    source = with_bonds(
        source, tuple(_bond(source, a, b) for a, b in ((_B, _A), (_A, _C), (_C, _D)))
    )
    geometry, contacts = assess_junction_contacts(source, component_library=_LIBRARY)
    distant = _between(contacts, _B, _D)
    assert not distant.paths
    assert distant.disposition is ContactDisposition.UNEXPLAINED

    near = _between(contacts, _A, _D)
    (angle,) = near.paths
    assert isinstance(angle, BondAngle) and _angle_key(angle)[0] == _C
    for focus in (
        frozenset({_C.residue_id}),
        frozenset({_A.residue_id, _D.residue_id}),
    ):
        assert angle in geometry.touching(focus).angles
        assert (near in contacts.touching(focus).contacts) == (
            _C.residue_id not in focus
        )


def test_stretch_keeps_measurements_without_a_spatial_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_search(*args: object, **kwargs: object) -> None:
        pytest.fail("bonded measurements must not depend on a contact search")

    monkeypatch.setattr(clashes, "iter_candidate_atom_site_pairs", reject_search)
    deposit = deposited_glycan(SER)
    original = _observe(deposit.read())
    first = AtomRef(ROOT, "C1")
    axis = deposit.position(first) - deposit.position(SER.ref)
    for ref in deposit.atoms:
        if ref.residue_id.chain_id == ROOT.chain_id:
            deposit.move(ref, deposit.position(ref) + 3.0 * axis / sum(axis**2) ** 0.5)
    stretched = _observe(deposit.read())

    assert [row.ends for row in original.lengths] == [
        row.ends for row in stretched.lengths
    ]
    assert list(map(_angle_key, original.angles)) == list(
        map(_angle_key, stretched.angles)
    )
    for result, distance in ((original, 1.453), (stretched, 4.453)):
        lengths = {
            row.ends: row for row in result.lengths if row.role is BondRole.JUNCTION
        }
        assert len(lengths) == 2
        assert lengths[_pair(SER.ref, first)].distance == pytest.approx(
            distance, abs=0.001
        )
        assert len(result.angles) == 6


def test_visible_ring_path_and_blocked_and_uncertain_paths_coexist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _graph()
    ring = tuple(
        _bond(source, a, b) for a, b in ((_A, _B), (_B, _D), (_A, _C), (_C, _D))
    )
    source = with_bonds(
        source, (*ring, _bond(source, _A, _D, kind=BondRelationshipType.UNKNOWN))
    )
    monkeypatch.setattr(
        clashes,
        "unresolved_atom_names",
        lambda _, rid: (
            frozenset({_B.atom_name}) if rid == _B.residue_id else frozenset()
        ),
    )
    geometry, contacts = assess_junction_contacts(source, component_library=_LIBRARY)
    contact = _between(contacts, _A, _D)
    first, second, direct = contact.paths
    assert isinstance(first, BondAngle) and isinstance(second, BondAngle)
    assert {_angle_key(row)[0]: row.angle for row in (first, second)} == {
        _B: AngleGap.BLOCKED_BY_ARMS,
        _C: 90.0,
    }
    assert isinstance(direct, Direct) and direct in geometry.uncertain
    assert contact.disposition is ContactDisposition.BONDED_NEIGHBOR


def _stretch_glycan(
    source: ProteinStructure, anchor: AtomRef, extension: float = 3.0
) -> ProteinStructure:
    index = source.constitution.atom_index
    start = source.geometry.position(index(anchor))
    end = source.geometry.position(index(AtomRef(ROOT, "C1")))
    offset = (end.to_array() - start.to_array()) * (extension / start.distance_to(end))
    updates = []
    for rid in (ROOT, TIP):
        geometry = source.residue_geometry(source.constitution.residue_index(rid))
        shifted = geometry.with_atom_geometries(
            (name, atom.with_position(atom.position.with_offset(*offset)))
            for name, atom in geometry.atoms_by_name.items()
        )
        updates.append((rid, shifted))
    return source.with_updated_residue_geometries(updates)


def test_refinement_retains_link_evidence_beyond_the_contact_cutoff() -> None:
    source = deposited_glycan(SER).read()
    first = _stretch_glycan(source, SER.ref)
    second = _stretch_glycan(source, SER.ref, 4.0)
    edge = bond(first, SER.ref, AtomRef(ROOT, "C1"))
    assert edge is not None
    detached = with_bonds(first, tuple(b for b in first.topology.bonds if b != edge))

    (initial, short), (later, long), (disconnected, absent) = (
        measure_refinement_with_contacts(
            pose,
            component_library=_LIBRARY,
            restraint_library=build_default_restraint_library(),
            focus_residue_ids=frozenset({SER.residue_id}),
        )
        for pose in (first, second, detached)
    )
    assert initial == later == disconnected
    assert short.steric == long.steric == absent.steric
    assert not short.steric.contacts
    for view, expected in ((short, 4.453), (long, 5.453)):
        (link,) = (b for b in view.junctions.lengths if b.role is BondRole.JUNCTION)
        assert link.ends == _pair(SER.ref, AtomRef(ROOT, "C1"))
        assert link.distance == pytest.approx(expected, abs=0.001)
    assert not absent.junctions.lengths


@pytest.mark.parametrize(
    ("site", "expected_h_centers"),
    [
        (SER, (AtomRef(ROOT, "C1"),)),
        (THR, (AtomRef(ROOT, "C1"),)),
        (ASN, (ASN.ref, AtomRef(ROOT, "C1"))),
    ],
    ids=["ser", "thr", "asn"],
)
def test_prepared_junction_keeps_hydrogen_angles_when_stretched(
    site: Site,
    expected_h_centers: tuple[AtomRef, ...],
) -> None:
    prepared = prepare_glycan(deposited_glycan(site).read())
    assert prepared.requested_goal_report is not None
    (outcome,) = prepared.requested_goal_report.outcomes
    assert outcome.status is RequestedGoalStatus.SATISFIED

    source = prepared.structure
    other_pose = _stretch_glycan(source, site.ref)
    assert other_pose.topology is source.topology
    original, intact_hits = assess_junction_contacts(source, component_library=_LIBRARY)
    stretched, stretched_hits = assess_junction_contacts(
        other_pose, component_library=_LIBRARY
    )
    link = _pair(site.ref, AtomRef(ROOT, "C1"))

    intact = _between(intact_hits, *link)
    assert intact.disposition is ContactDisposition.BONDED_NEIGHBOR
    assert not any(
        {row.hit.left_residue_id, row.hit.right_residue_id} == {site.residue_id, ROOT}
        for row in stretched_hits.contacts
    )
    for before, after in zip(original.lengths, stretched.lengths, strict=True):
        assert before.ends == after.ends
        assert isinstance(before.distance, float)
        if before.ends != link:
            assert after.distance == pytest.approx(before.distance)
    for initial, final in zip(original.angles, stretched.angles, strict=True):
        assert _angle_key(initial) == _angle_key(final)
        assert isinstance(initial.angle, float)
        assert final.angle == pytest.approx(initial.angle)

    con = source.constitution
    for result, distance in ((original, 1.453), (stretched, 4.453)):
        assert not result.uncertain
        (junction,) = (row for row in result.lengths if row.ends == link)
        assert junction.role is BondRole.JUNCTION
        assert junction.distance == pytest.approx(distance, abs=0.001)
        angles = [row for row in result.angles if junction in (row.left, row.right)]
        assert len(angles) == 3 + len(expected_h_centers)
        h_centers = [
            center
            for center, left, right in map(_angle_key, angles)
            if any(
                con.atom_site_at(con.atom_index(ref)).is_hydrogen()
                for ref in (left, right)
            )
        ]
        assert sorted(h_centers) == sorted(expected_h_centers)


def test_polymer_bond_can_support_a_ligand_angle_but_is_not_a_junction() -> None:
    source = deposited_glycan(SER).read()
    carbon = AtomRef(ResidueId("A", 206), "C")
    nitrogen = AtomRef(SER.residue_id, "N")
    ligand = AtomRef(ROOT, "C1")
    peptide = _bond(source, carbon, nitrogen)
    crossing = _bond(source, nitrogen, ligand)
    assert _observe(with_bonds(source, (peptide,))) == _observe(with_bonds(source, ()))

    result = _observe(with_bonds(source, (peptide, crossing)))
    assert {row.ends: row.role for row in result.lengths} == {
        _pair(carbon, nitrogen): BondRole.SUPPORT_ONLY,
        _pair(nitrogen, ligand): BondRole.JUNCTION,
    }
    (angle,) = result.angles
    assert _angle_key(angle) == (nitrogen, carbon, ligand)
    assert isinstance(angle.angle, float)
    assert not result.uncertain

    untyped = replace(peptide, relationship_type=BondRelationshipType.UNKNOWN)
    blocked = _observe(with_bonds(source, (untyped, crossing)))
    (junction,) = blocked.lengths
    assert junction.ends == _pair(nitrogen, ligand)
    assert not blocked.angles
    (path,) = blocked.uncertain
    assert isinstance(path, Via)
    assert path.junction == junction
    assert path.edge.ends == _pair(carbon, nitrogen)
    assert path.edge.reason is LinkCause.UNKNOWN_RELATIONSHIP


def test_measured_support_length_alone_does_not_explain_a_direct_hit() -> None:
    deposit = deposited_glycan(SER)
    a = AtomRef(ResidueId("A", 206), "CA")
    b = AtomRef(ResidueId("A", 208), "CA")
    deposit.move(a, deposit.position(b) + (1.0, 0.0, 0.0))
    source = deposit.read()
    source = with_bonds(
        source, (_bond(source, a, b), _bond(source, b, AtomRef(ROOT, "C1")))
    )
    geometry, contacts = assess_junction_contacts(source, component_library=_LIBRARY)
    (support,) = (row for row in geometry.lengths if row.ends == _pair(a, b))
    assert support.role is BondRole.SUPPORT_ONLY and support.distance == pytest.approx(
        1.0
    )
    contact = _between(contacts, a, b)
    assert not contact.paths
    assert contact.disposition is ContactDisposition.UNEXPLAINED


def test_refused_backbone_blocks_measurement_only_inside_the_repair_run() -> None:
    source = _graph(ca_occupancy=0.0)
    source = with_bonds(source, (_bond(source, _A, _B), _bond(source, _A, _C)))
    stage, binding = rebuild_selected_backbones(source, _LIBRARY)
    assert binding is not None
    assert any(
        issue.kind is ValidationIssueKind.BACKBONE_REBUILD_REFUSED
        for issue in stage.issues
    )

    outside, before = assess_junction_contacts(
        stage.structure, component_library=_LIBRARY
    )
    assert not outside.unavailable
    assert [row.distance for row in outside.lengths] == [1.0, 1.0]
    with backbone_repair_run(binding):
        blocked, during = assess_junction_contacts(
            stage.structure, component_library=_LIBRARY
        )
    assert assess_junction_contacts(stage.structure, component_library=_LIBRARY) == (
        outside,
        before,
    )
    assert _between(before, _B, _C).disposition is ContactDisposition.BONDED_NEIGHBOR
    assert (
        _between(during, _B, _C).disposition is ContactDisposition.UNUSABLE_PATH_WITNESS
    )
    assert during.unavailable is blocked.unavailable
    assert blocked.unavailable == frozenset({_A})
    assert [row.ends for row in blocked.lengths] == [
        row.ends for row in outside.lengths
    ]
    assert all(
        row.distance is LengthGap.UNAVAILABLE_ENDPOINT for row in blocked.lengths
    )
    (angle,) = blocked.angles
    assert angle.angle is AngleGap.BLOCKED_BY_ARMS


def test_no_template_arm_without_a_realized_bond() -> None:
    source = _graph()
    crossing = _bond(source, _A, _C, order=4)
    result = _observe(with_bonds(source, (crossing,)))
    (length,) = result.lengths
    assert length.ends == _pair(_A, _C)
    assert length.order == 4
    assert not result.angles and not result.uncertain
    assert _observe(
        with_bonds(source, (_bond(source, _A, _B),))
    ) == BondedGeometryAssessment(frozenset(), (), (), ())


@pytest.mark.parametrize("element", ["H", "D", "T"])
def test_hydrogen_arm_requires_the_topology_parent(element: str) -> None:
    source = _graph(isotope=element)
    crossing = _bond(source, _A, _C)
    local = _bond(source, _A, _B)
    for parent in (
        local,
        replace(local, order=None, provenance=BondProvenance.SOURCE_EXPLICIT),
    ):
        supported = _observe(with_bonds(source, (crossing, parent)))
        (angle,) = supported.angles
        assert angle.angle == 90.0
    invalid = _observe(with_bonds(source, (crossing, replace(local, order=2))))
    (question,) = invalid.uncertain
    assert isinstance(question, Via)
    assert question.edge.reason is LinkCause.UNVERIFIED_HYDROGEN_PARENT
    assert not invalid.angles

    ambiguous = _observe(with_bonds(source, (crossing, local, _bond(source, _B, _D))))
    direct, via = ambiguous.uncertain
    assert isinstance(direct, Direct) and isinstance(via, Via)
    assert direct.edge.ends == _pair(_B, _D)
    assert via.edge.ends == _pair(_A, _B)
    assert direct.edge.reason is via.edge.reason is LinkCause.UNVERIFIED_HYDROGEN_PARENT
    assert not ambiguous.angles

    untyped = replace(
        local,
        provenance=BondProvenance.SOURCE_EXPLICIT,
        relationship_type=BondRelationshipType.UNKNOWN,
    )
    result = _observe(with_bonds(source, (crossing, untyped)))
    (arm,) = result.uncertain
    assert isinstance(arm, Via)
    assert arm.edge.reason is LinkCause.UNKNOWN_RELATIONSHIP


@pytest.mark.parametrize("cap", ["ACE", "NME"])
@pytest.mark.parametrize(
    "kind", [BondRelationshipType.UNKNOWN, BondRelationshipType.COVALENT]
)
def test_cap_cannot_seed_or_extend_a_junction(
    cap: str, kind: BondRelationshipType
) -> None:
    source = _graph(cap=cap)
    other = _bond(source, _A, _D)
    assert _observe(
        with_bonds(source, (other, _bond(source, _A, _C, kind=kind)))
    ) == _observe(with_bonds(source, (other,)))


@pytest.mark.parametrize(
    "kind",
    [
        BondRelationshipType.DISULFIDE,
        BondRelationshipType.METAL_COORDINATION,
        BondRelationshipType.HYDROGEN_BOND,
    ],
)
def test_special_relationships_are_neither_junctions_nor_arms(
    kind: BondRelationshipType,
) -> None:
    source = _graph()
    crossing = _bond(source, _A, _C)
    bonds = (
        crossing,
        _bond(source, _A, _B, kind=kind),
        _bond(source, _C, _D, kind=kind),
    )
    assert _observe(with_bonds(source, bonds)) == _observe(
        with_bonds(source, (crossing,))
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("name", ["X", "C1", "CB"])
def test_endpoints_follow_the_current_names_not_the_atom_slots(
    name: str, reverse: bool
) -> None:
    source = _graph(name=name, reverse=reverse)
    renamed = AtomRef(_C.residue_id, name)
    bonds = (
        _bond(source, _A, _B),
        _bond(source, _A, renamed),
        _bond(source, renamed, _D),
    )
    result = _observe(with_bonds(source, bonds[::-1] if reverse else bonds))
    assert [_angle_key(row) for row in result.angles] == [
        (renamed, _D, _A),
        (_A, renamed, _B),
    ]
    assert [row.angle for row in result.angles] == [90.0, 90.0]


@pytest.mark.parametrize(
    ("x", "length", "angle"),
    [
        (0.0, 0.0, AngleGap.BLOCKED_BY_ARMS),
        (
            GEOMETRY_DEGENERATE_NORM_EPSILON,
            GEOMETRY_DEGENERATE_NORM_EPSILON,
            AngleGap.BLOCKED_BY_ARMS,
        ),
        (
            2 * GEOMETRY_DEGENERATE_NORM_EPSILON,
            2 * GEOMETRY_DEGENERATE_NORM_EPSILON,
            0.0,
        ),
        (-1.0, 1.0, 180.0),
        (1e200, 1e200, 0.0),
    ],
)
def test_distance_and_direction_are_separate_readings(
    x: float,
    length: float,
    angle: float | AngleGap,
) -> None:
    source = _graph(left=_RIGHT, right=Vec3(x, 0.0, 0.0))
    report = _observe(
        with_bonds(source, (_bond(source, _A, _B), _bond(source, _A, _C)))
    )
    (row,) = report.angles
    assert row.left.distance == length
    assert row.right.distance == 1.0
    assert row.angle == angle


@pytest.mark.parametrize(("value", "error"), [(inf, OverflowError), (nan, ValueError)])
def test_rebinding_distinguishes_an_unavailable_site_from_a_grid_failure(
    monkeypatch: pytest.MonkeyPatch,
    value: float,
    error: type[Exception],
) -> None:
    source = _graph(left=Vec3(1.5e308, 1.5e308, 0.0), right=Vec3(value, 0.0, 0.0))
    structure = with_bonds(source, (_bond(source, _A, _B), _bond(source, _A, _C)))
    with monkeypatch.context() as unavailable:
        unavailable.setattr(
            clashes,
            "unresolved_atom_names",
            lambda _, rid: frozenset({"X"}) if rid == _C.residue_id else frozenset(),
        )
        blocked = _observe(structure)
    (row,) = blocked.angles
    assert row.angle is AngleGap.BLOCKED_BY_ARMS
    assert row.left.distance is LengthGap.UNAVAILABLE_ENDPOINT
    assert row.right.distance is LengthGap.NONFINITE_DISTANCE

    with pytest.raises(error):
        _observe(structure)


def test_retained_water_is_outside_the_measurement_domain() -> None:
    pdb = """ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 12.00           C
HETATM    2  CX  LIG L   1       1.000   0.000   0.000  1.00 14.00           C
HETATM    3  O   HOH W   1       2.000   0.000   0.000  0.75 18.00           O
END
"""
    keep = NonPolymerRetentionPolicy(RetentionAction.KEEP, RetentionAction.KEEP)
    source = read_structure_string(
        pdb,
        FileFormat.PDB,
        policy=StructureNormalizationPolicy(non_polymer_retention=keep),
    )
    assert len(source.constitution.waters) == 1
    polymer = AtomRef(ResidueId("A", 1), "CA")
    ligand = AtomRef(ResidueId("L", 1), "CX")
    water = AtomRef(ResidueId("W", 1), "O")
    result = _observe(
        with_bonds(
            source, (_bond(source, polymer, ligand), _bond(source, ligand, water))
        )
    )
    (junction,) = result.lengths
    assert junction.ends == (polymer, ligand)
    assert not result.unavailable and not result.angles and not result.uncertain
