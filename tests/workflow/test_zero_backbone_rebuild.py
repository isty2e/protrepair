"""Opt-in backbone coordinate replacement through the public workflow."""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import gemmi
import pytest
from tests.support.request_builders import c_terminal_oxt_requested_goals

from protrepair import process_structure
from protrepair.chemistry import build_default_component_library
from protrepair.chemistry.polar_contacts import PolarContactChemistry
from protrepair.diagnostics.kinds import RepairEventKind, ValidationIssueKind
from protrepair.geometry import TetrahedralCenter, Vec3
from protrepair.io import read_structure_string, write_structure_string
from protrepair.io.gemmi_ingress import read_with_atom_declarations
from protrepair.io.ingress_policy import OccupancyPolicy, StructureNormalizationPolicy
from protrepair.io.zero_occupancy import declarations_after_omissions
from protrepair.scope import WholeStructureScope
from protrepair.state import BackboneHeavyAtomCompletenessState, HydrogenCoverageState
from protrepair.structure import AtomRef, FileFormat, ResidueId
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.backbone_availability import (
    backbone_repair_run,
    current_positions,
    unresolved_atom_names,
)
from protrepair.structure.provenance import StructureIngress
from protrepair.structure.topology import BondProvenance, StructureTopology
from protrepair.transformer.completion.backbone_rebuild import (
    rebuild_selected_backbones,
)
from protrepair.transformer.completion.hydrogen.core import (
    materialize_hydrogens_core,
)
from protrepair.transformer.completion.hydrogen.scoring import RotatableHydrogenSearch
from protrepair.transformer.completion.hydrogen.stationary import stationary_hydrogens
from protrepair.transformer.packing import PackingScope, PackingSpec
from protrepair.workflow.contracts import (
    LigandPolicy,
    PolymerChemicalSite,
    SiteProtonation,
    SiteProtonationReason,
    StructureIngressOptions,
    WorkflowTransformRequests,
    requested_process_goal,
)
from protrepair.workflow.contracts.peptide_capping import (
    PeptideCappingRequest,
    PeptideCapStatus,
    PeptideEnd,
    PeptidePort,
)

pytestmark = pytest.mark.workflow
_PDB = Path(__file__).parents[1] / "fixtures/pdb/span-reconstruction/1ubq.pdb"
_REQUEST = WorkflowTransformRequests(rebuild_zero_occupancy_backbone=True)
_MASK = MappingProxyType(
    {
        3: frozenset(("N", "CA")),
        5: frozenset(("C",)),
        8: frozenset(("CA", "C")),
        10: frozenset(("C",)),
    }
)


def _input(
    shift: float,
    *,
    break_after: int | None = None,
    mask: Mapping[int, frozenset[str]] = _MASK,
    absent: frozenset[tuple[int, str]] = frozenset(),
) -> str:
    rows: list[str] = []
    for row in _PDB.read_text().splitlines():
        if not row.startswith("ATOM  "):
            continue
        n = int(row[22:26])
        if not 3 <= n <= 13:
            continue
        if n == break_after and rows and rows[-1][22:26] != row[22:26]:
            rows.append("TER")
        atom = row[12:16].strip()
        if (n, atom) in absent:
            continue
        if atom in mask.get(n, ()):
            xyz = "".join(f"{float(row[i : i + 8]) + shift:8.3f}" for i in (30, 38, 46))
            row = row[:30] + xyz + "  0.00" + row[60:]
        rows.append(row)
    return "\n".join([*rows, "TER", "END", ""])


def _ref(n: int, atom: str) -> AtomRef:
    return AtomRef(ResidueId("A", n), atom)


def _events(result):
    return {
        e.residue_id: set(e.atom_names)
        for e in result.repairs
        if e.kind is RepairEventKind.BACKBONE_ATOMS_REBUILT
    }


def _geometry(structure, ref):
    return structure.geometry.atom_geometry(structure.constitution.atom_index(ref))


@pytest.mark.parametrize("fmt", (FileFormat.PDB, FileFormat.MMCIF))
def test_amide_nitrogen_uses_the_preceding_link_and_survives_reread(fmt):
    rows = [
        r
        for r in _PDB.read_text().splitlines()
        if r.startswith("ATOM  ") and 3 <= int(r[22:26]) <= 13
    ]
    nitrogen = _ref(7, "N")
    native = read_structure_string("\n".join(rows) + "\nEND\n", FileFormat.PDB)
    reference = _geometry(native, nitrogen)
    for i, row in enumerate(rows):
        if int(row[22:26]) == 7 and row[12:16].strip() == "N":
            rows[i] = row[:30] + "  80.000 -80.000 120.000  0.00" + row[60:]
    source = read_structure_string("\n".join(rows) + "\nEND\n", FileFormat.PDB)
    before = _geometry(source, nitrogen)
    assert not _events(process_structure(source))
    result = process_structure(source, transform_requests=_REQUEST)
    assert _events(result) == {nitrogen.residue_id: {"N"}}
    after = _geometry(result.structure, nitrogen)
    assert after.position.distance_to(reference.position) < 0.30
    assert after == before.with_position(after.position)
    assert result.structure.topology == source.topology
    (record,) = result.structure.provenance.original_backbone_coordinates
    assert record.source_identity.atom_ref == nitrogen and record.geometry == before
    reread = read_structure_string(write_structure_string(result.structure, fmt), fmt)
    repeated = process_structure(reread, transform_requests=_REQUEST)
    assert not _events(repeated)
    assert not any(
        i.kind is ValidationIssueKind.BACKBONE_REBUILD_REFUSED for i in repeated.issues
    )

    split = next(i for i, row in enumerate(rows) if int(row[22:26]) == 7)
    broken = read_structure_string(
        "\n".join((*rows[:split], "TER", *rows[split:], "END", "")), FileFormat.PDB
    )
    refused = process_structure(broken, transform_requests=_REQUEST)
    assert not _events(refused)
    assert any(
        i.kind is ValidationIssueKind.BACKBONE_REBUILD_REFUSED
        and i.residue_id == nitrogen.residue_id
        for i in refused.issues
    )
    assert _geometry(refused.structure, nitrogen) == before

    # A break after the residue does not remove the peptide plane containing its N.
    end = read_structure_string(
        "\n".join(r for r in rows if int(r[22:26]) <= 7) + "\nTER\nEND\n",
        FileFormat.PDB,
    )
    at_end = process_structure(end, transform_requests=_REQUEST)
    assert _events(at_end) == {nitrogen.residue_id: {"N"}}
    assert _geometry(at_end.structure, nitrogen) == after


@pytest.mark.parametrize("fmt", (FileFormat.PDB, FileFormat.MMCIF))
def test_rebuild_replaces_selected_coordinates_only_and_survives_reread(fmt):
    source = read_structure_string(_input(6), FileFormat.PDB)
    ordinary = process_structure(source)
    assert not _events(ordinary)
    assert ordinary.structure.geometry == source.geometry

    result = process_structure(source, transform_requests=_REQUEST)
    expected = {ResidueId("A", n): names for n, names in _MASK.items() if n != 3}
    assert _events(result) == expected
    assert {
        i.residue_id
        for i in result.issues
        if i.kind is ValidationIssueKind.BACKBONE_REBUILD_REFUSED
    } == {ResidueId("A", 3)}
    assert result.structure.constitution == source.constitution
    assert result.structure.topology == source.topology
    moved = {AtomRef(rid, k) for rid, names in expected.items() for k in names}
    for site in source.constitution.iter_residues():
        for atom in site.atom_sites:
            ref = AtomRef(site.residue_id, atom.name)
            before, after = _geometry(source, ref), _geometry(result.structure, ref)
            if ref in moved:
                assert before.position.distance_to(after.position) > 5
                assert after == before.with_position(after.position)
            else:
                assert before == after
    assert {
        o.source_identity.atom_ref
        for o in result.structure.provenance.original_backbone_coordinates
    } == moved
    restored = read_structure_string(write_structure_string(result.structure, fmt), fmt)
    repeated = process_structure(restored, transform_requests=_REQUEST)
    assert not _events(repeated)
    assert not any(
        i.kind is ValidationIssueKind.BACKBONE_REBUILD_REFUSED
        and i.residue_id in expected
        for i in repeated.issues
    )
    for ref in moved:
        assert _geometry(restored, ref).occupancy == 0
        assert (
            _geometry(restored, ref).position.distance_to(
                _geometry(result.structure, ref).position
            )
            <= 0.002
        )


def test_placeholder_coordinates_supply_neither_anchor_nor_completion_credit():
    goal = requested_process_goal(
        scope=WholeStructureScope(), value=BackboneHeavyAtomCompletenessState.COMPLETE
    )
    a, b = (read_structure_string(_input(x), FileFormat.PDB) for x in (-8, 14))
    ordinary = process_structure(a, requested_goals=(goal,)).requested_goal_report
    assert ordinary is not None and ordinary.outcomes[0].is_satisfied()
    left, right = (
        process_structure(s, requested_goals=(goal,), transform_requests=_REQUEST)
        for s in (a, b)
    )
    assert left.requested_goal_report is not None
    assert not left.requested_goal_report.outcomes[0].is_satisfied()
    assert _events(left) == _events(right)
    for rid, names in _events(left).items():
        for name in names:
            ref = AtomRef(rid, name)
            assert _geometry(left.structure, ref) == _geometry(right.structure, ref)


def test_chain_break_withholds_only_the_carbonyl_that_needed_its_neighbor():
    source = read_structure_string(_input(9, break_after=6), FileFormat.PDB)
    result = process_structure(source, transform_requests=_REQUEST)
    assert ResidueId("A", 5) not in _events(result)
    assert _geometry(result.structure, _ref(5, "C")) == _geometry(source, _ref(5, "C"))
    assert _events(result)[ResidueId("A", 8)] == {"C", "CA"}


def test_carbonyl_fit_responds_to_the_alpha_carbon_template():
    source = read_structure_string(_input(9), FileFormat.PDB)
    rid = ResidueId("A", 5)
    g = source.residue_geometry(source.constitution.residue_index(rid))
    cb = g.atom_geometry("CB")
    x, y, z = cb.position
    moved = source.with_updated_residue_geometries(
        [(rid, g.with_atom_geometry("CB", cb.with_position(Vec3(x + 0.12, y, z))))]
    )
    outputs = [
        process_structure(s, transform_requests=_REQUEST) for s in (source, moved)
    ]
    assert all(_events(r)[rid] == {"C"} for r in outputs)
    ref = AtomRef(rid, "C")
    shift = _geometry(outputs[0].structure, ref).position.distance_to(
        _geometry(outputs[1].structure, ref).position
    )
    # All carbonyl-plane anchors are identical; a fit using only that plane cannot respond.
    assert 0.001 < shift < 0.10


def test_rebuilt_coordinates_follow_a_rigid_frame_but_not_a_displaced_anchor():
    source = read_structure_string(_input(9), FileFormat.PDB)
    # This measured CA-CB bond is long, but neither endpoint was rebuilt at A:5.
    anchor = _ref(5, "CB")
    g = source.residue_geometry(source.constitution.residue_index(anchor.residue_id))
    ca, cb = g.position("CA"), g.atom_geometry("CB")
    stretched = ca.to_array() + (cb.position.to_array() - ca.to_array()) * (
        1.64 / ca.distance_to(cb.position)
    )
    source = source.with_updated_residue_geometries(
        (
            (
                anchor.residue_id,
                g.with_atom_geometry("CB", cb.with_position(Vec3.coerce(stretched))),
            ),
        )
    )
    result, availability = rebuild_selected_backbones(
        source, build_default_component_library()
    )
    assert availability is not None
    s = result.structure
    rid = ResidueId("A", 8)
    transformed = []
    for site in s.constitution.iter_residues():
        geo = s.residue_geometry(s.constitution.residue_index(site.residue_id))
        rotated = []
        for atom in site.atom_sites:
            old = geo.atom_geometry(atom.name)
            x, y, z = old.position
            rotated.append((atom.name, old.with_position(Vec3(-y + 3, x + 5, z - 4))))
        transformed.append((site.residue_id, geo.with_atom_geometries(rotated)))
    same = s.with_updated_residue_geometries(transformed)
    assert not availability.unresolved(same, rid)
    assert not availability.unresolved(same, anchor.residue_id)
    assert not availability.unresolved(s, anchor.residue_id)
    neighbor = _ref(9, "N")
    geo = same.residue_geometry(same.constitution.residue_index(neighbor.residue_id))
    n = geo.atom_geometry("N")
    x, y, z = n.position
    changed = same.with_updated_residue_geometries(
        (
            (
                neighbor.residue_id,
                geo.with_atom_geometry("N", n.with_position(Vec3(x + 1, y, z))),
            ),
        )
    )
    assert availability.unresolved(changed, rid)
    assert not availability.unresolved(changed, ResidueId("A", 5))


def test_committed_packing_rechecks_the_original_pose_in_the_packed_pocket():
    names = frozenset({"CA", "C"})
    source = read_structure_string(_input(6, mask={8: names}), FileFormat.PDB)
    initial, binding = rebuild_selected_backbones(
        source, build_default_component_library()
    )
    assert binding is not None
    rid = ResidueId("A", 8)
    packed = process_structure(
        source,
        transform_requests=WorkflowTransformRequests(
            rebuild_zero_occupancy_backbone=True,
            committed_sidechain_packing=PackingSpec(
                "faspr", scope=PackingScope.LOCAL, mutable_residue_ids=(rid,)
            ),
        ),
    )
    assert _events(packed) == {rid: names}
    assert not any(
        i.kind is ValidationIssueKind.BACKBONE_REBUILD_REFUSED for i in packed.issues
    )
    for name in names:
        assert _geometry(packed.structure, _ref(8, name)) == _geometry(
            initial.structure, _ref(8, name)
        )
    cb = _geometry(packed.structure, _ref(8, "CB"))
    assert (
        cb.position.distance_to(_geometry(initial.structure, _ref(8, "CB")).position)
        > 0.05
    )
    assert not binding.unresolved(packed.structure, rid)

    # An idealized side chain is not a new observation of the fitted backbone.
    geo = packed.structure.residue_geometry(
        packed.structure.constitution.residue_index(rid)
    )
    moved = {}
    for name in ("CA", "CB"):
        atom = geo.atom_geometry(name)
        x, y, z = atom.position
        moved[name] = atom.with_position(Vec3(x + 0.3, y, z))
    shifted = packed.structure.with_updated_residue_geometries(
        ((rid, geo.with_atom_geometries(moved.items())),)
    )
    assert binding.unresolved(shifted, rid)

    # Only the new pocket changes here; the stored frame still matches exactly.
    obstacle = _ref(11, "NZ")
    g = initial.structure.residue_geometry(
        initial.structure.constitution.residue_index(obstacle.residue_id)
    )
    blocked = initial.structure.with_updated_residue_geometries(
        (
            (
                obstacle.residue_id,
                g.with_atom_geometry(
                    "NZ",
                    g.atom_geometry("NZ").with_position(
                        _geometry(initial.structure, _ref(8, "CA")).position
                    ),
                ),
            ),
        )
    )
    (placement,) = binding.placements[rid]
    assert "steric clash with A:11.NZ" in (
        binding.placement_refusal(blocked, placement) or ""
    )
    assert not binding.unresolved(packed.structure, rid)


@pytest.mark.parametrize("occupancy", [0.0, 1.0])
def test_packing_can_invalidate_an_alpha_h_without_invalidating_the_backbone(occupancy):
    rows = _input(6, mask={8: frozenset({"CA", "C"})}).splitlines()
    after = next(
        i
        for i, row in enumerate(rows)
        if row.startswith("ATOM") and int(row[22:26]) == 9
    )
    # The positive HA occupies the fourth tetrahedral vertex of native Leu8.
    xyz = (28.519, 41.148, 19.403) if occupancy else (80.0, -80.0, 60.0)
    rows.insert(
        after,
        "ATOM   9000  HA  LEU A   8    "
        + "".join(f"{v:8.3f}" for v in xyz)
        + f"{occupancy:6.2f} 10.00           H",
    )
    source = read_structure_string("\n".join(rows) + "\n", FileFormat.PDB)
    rid = ResidueId("A", 8)
    initial, binding = rebuild_selected_backbones(
        source, build_default_component_library()
    )
    assert binding is not None and not binding.unresolved(initial.structure, rid)
    packed = process_structure(
        source,
        transform_requests=WorkflowTransformRequests(
            rebuild_zero_occupancy_backbone=True,
            committed_sidechain_packing=PackingSpec(
                "faspr", scope=PackingScope.LOCAL, mutable_residue_ids=(rid,)
            ),
        ),
    )
    assert any(
        i.kind is ValidationIssueKind.PACKING_INVALIDATED_HYDROGENS
        and i.residue_id == rid
        for i in packed.issues
    )
    assert packed.structure.constitution.resolve_atom_index(_ref(8, "HA")) is None
    assert not any(
        i.kind is ValidationIssueKind.BACKBONE_REBUILD_REFUSED for i in packed.issues
    )
    for ref in (_ref(8, "C"), _ref(8, "CA")):
        assert _geometry(packed.structure, ref) == _geometry(initial.structure, ref)


def _with_alpha_h():
    rows = _input(6, mask={9: frozenset({"CA", "C"})}).splitlines()
    i = next(
        i
        for i, line in enumerate(rows)
        if line.startswith("ATOM") and int(line[22:26]) == 9
    )
    rows.insert(
        i + 1,
        "ATOM   9000  HA  THR A   9      80.000 -80.000  60.000  0.00 10.00           H",
    )
    return "\n".join(rows) + "\n"


def test_only_a_current_stationary_alpha_h_model_is_an_orientation_obstacle(
    monkeypatch,
):
    source = read_structure_string(_with_alpha_h(), FileFormat.PDB)
    lib = build_default_component_library()
    result, binding = rebuild_selected_backbones(source, lib)
    rid = ResidueId("A", 9)
    targets = frozenset((rid,))
    ha = _geometry(result.structure, _ref(9, "HA"))
    assert binding is not None and ha.occupancy == 0
    assert ha.position != _geometry(source, _ref(9, "HA")).position

    scored = []
    optimize = RotatableHydrogenSearch.optimized_coordinate

    def watch(search, environment):
        scored.extend(environment.fixed_hydrogens)
        return optimize(search, environment)

    monkeypatch.setattr(RotatableHydrogenSearch, "optimized_coordinate", watch)

    def obstacles(s, *, rebuild=False):
        scored.clear()
        materialize_hydrogens_core(
            s, lib, target_residue_ids=targets, rebuild_existing=rebuild
        )
        return tuple(scored)

    assert ha.position in obstacles(result.structure)
    filled = materialize_hydrogens_core(
        result.structure, lib, target_residue_ids=targets
    ).structure
    hb = _geometry(filled, _ref(9, "HB"))
    assert hb.occupancy is None
    partial = filled.without_atom_refs((_ref(9, "HG1"),))
    assert hb.position in obstacles(partial)
    assert hb.position not in obstacles(partial, rebuild=True)
    with backbone_repair_run(binding):
        assert ha.position in obstacles(result.structure)
        assert ha.position not in obstacles(result.structure, rebuild=True)
        g = result.structure.residue_geometry(
            result.structure.constitution.residue_index(rid)
        )
        changed = g.with_atom_geometry(
            "CA",
            g.atom_geometry("CA").with_position(
                g.position("CA").with_offset(0.5, 0, 0)
            ),
        )
        stale = result.structure.with_updated_residue_geometries(((rid, changed),))
        assert ha.position not in obstacles(stale)


def test_backbone_fit_with_no_reportable_displacement_uses_the_fitted_point():
    text = _input(6, mask={7: frozenset({"N"})})
    n = _ref(7, "N")
    lib = build_default_component_library()
    first, _ = rebuild_selected_backbones(
        read_structure_string(text, FileFormat.PDB), lib
    )
    position = _geometry(first.structure, n).position
    row = next(
        line
        for line in text.splitlines()
        if line[22:26].strip() == "7" and line[12:16].strip() == "N"
    )
    rounded = row[:30] + "".join(f"{v:8.3f}" for v in position) + row[54:]
    source = read_structure_string(text.replace(row, rounded), FileFormat.PDB)
    fitted, _ = rebuild_selected_backbones(source, lib)
    assert not fitted.repairs and not fitted.issues
    assert tuple(source.geometry.iter_positions()) == tuple(
        fitted.structure.geometry.iter_positions()
    )
    assert not current_positions(source, n.residue_id).read("N").can_check_position()
    assert (
        current_positions(fitted.structure, n.residue_id).read("N").can_check_position()
    )


@pytest.mark.parametrize(
    ("tokens", "stationary", "direction"),
    [
        (("0.43",), True, True),
        (("0.00",), False, False),
        (("0.00", "0.00"), False, False),
        (("1e-60",), True, True),
        (("",), True, False),
        (("0.bad",), True, False),
        (("0.43", "0.00"), True, True),
        (("0.00", "0.43"), True, True),
        (("1e-60", "2e-60"), True, True),
        (("1e-60", "0.00"), True, False),
    ],
)
def test_stationary_h_is_not_an_observed_direction_by_default(
    tokens, stationary, direction
):
    rows = _input(6, mask={7: frozenset({"N"})}).splitlines()
    index = next(i for i, row in enumerate(rows) if row[22:26].strip() == "7")
    rows[index + 1 : index + 1] = [
        f"ATOM  {serial:5d}  DB  THR A   7      32.438  38.741  17.128{token:>6} 10.00           D"
        for serial, token in enumerate(tokens, start=9000)
    ]
    db = _ref(7, "DB")
    source = read_structure_string("\n".join(rows) + "\n", FileFormat.PDB)
    lib = build_default_component_library()
    fitted, binding = rebuild_selected_backbones(source, lib)
    s = fitted.structure
    with backbone_repair_run(binding):
        points = current_positions(s, db.residue_id)
        held = stationary_hydrogens(
            s,
            PolarContactChemistry(s.constitution, s.topology, lib),
            frozenset((db.residue_id,)),
            frozenset(),
            {},
        )
        assert (_geometry(s, db).position in held) is stationary
        assert (
            points.read("DB").shares_observed_direction(points.read("CB")) is direction
        )


def test_recheck_validates_new_amide_h_on_a_modeled_n_without_removing_it():
    source = read_structure_string(
        _input(12, mask={7: frozenset({"N"})}), FileFormat.PDB
    )
    initial, binding = rebuild_selected_backbones(
        source, build_default_component_library()
    )
    assert binding is not None
    goal = requested_process_goal(
        scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
    )
    ready = process_structure(initial.structure, requested_goals=(goal,)).structure
    ref = _ref(7, "H")
    h = _geometry(ready, ref)
    assert (
        h.occupancy is None
        and ready.topology.formal_charge(ready.constitution.atom_index(ref)) == 0
    )
    assert not binding.unresolved(ready, ref.residue_id)
    g = ready.residue_geometry(ready.constitution.residue_index(ref.residue_id))
    n = g.position("N")
    x, y, z = h.position.to_array() - n.to_array()
    wrong = ready.with_updated_residue_geometries(
        (
            (
                ref.residue_id,
                g.with_atom_geometry(
                    "H", h.with_position(Vec3(n.x - x, n.y - y, n.z - z))
                ),
            ),
        )
    )
    assert binding.unresolved(wrong, ref.residue_id)
    assert _geometry(ready, ref) == h

    # Clash with H at one N-H length, clear of N at twice that distance.
    peer = _ref(11, "HA")
    other = ready.residue_geometry(ready.constitution.residue_index(peer.residue_id))
    clash = other.atom_geometry("HA").with_position(h.position.with_offset(x, y, z))
    for occupancy in (None, 0.0, 1.0):
        trial = ready.with_updated_residue_geometries(
            [
                (peer.residue_id, other.with_atom_geometry("HA", clash)),
                (
                    ref.residue_id,
                    g.with_atom_geometry("H", replace(h, occupancy=occupancy)),
                ),
            ]
        )
        with backbone_repair_run(binding):
            assert {"N", "H"} <= unresolved_atom_names(trial, ref.residue_id)
        assert not binding.unresolved(ready, ref.residue_id)


def test_labeled_peptide_link_does_not_depend_on_the_distance_to_a_zero_carbon():
    fitted = []
    for shift in (0.0, 12.0):
        text = (
            "SEQRES   1 A   11  ILE PHE VAL LYS THR LEU THR GLY LYS THR ILE\n"
            + _input(shift)
        )
        raw = gemmi.read_pdb_string(text)
        raw.setup_entities()
        raw.assign_label_seq_id()
        doc = raw.make_mmcif_document()
        auth = doc.sole_block().find_loop("_atom_site.auth_seq_id")
        for i in range(len(auth)):
            if int(auth[i]) >= 6:
                auth[i] = str(int(auth[i]) + 20)
        source = read_structure_string(doc.as_string(), FileFormat.MMCIF)
        carbon, nitrogen = _ref(5, "C"), _ref(26, "N")
        bond = source.topology.bond_between(
            source.constitution.atom_index(carbon),
            source.constitution.atom_index(nitrogen),
        )
        assert (bond is not None) == (not shift)
        result = process_structure(source, transform_requests=_REQUEST)
        assert not any(
            i.kind is ValidationIssueKind.BACKBONE_REBUILD_REFUSED
            and i.residue_id == carbon.residue_id
            for i in result.issues
        )
        fitted.append(_geometry(result.structure, carbon).position)
    assert fitted[0].distance_to(fitted[1]) <= 0.002


def test_programmatic_carrier_needs_an_explicit_bond_if_it_has_no_source_path():
    s = read_structure_string(_input(7), FileFormat.PDB)
    bare = s.with_provenance(
        replace(s.provenance, ingress=StructureIngress(FileFormat.PDB))
    )
    assert not _events(process_structure(bare, transform_requests=_REQUEST))
    edge = bare.topology.bond_between(
        bare.constitution.atom_index(_ref(5, "C")),
        bare.constitution.atom_index(_ref(6, "N")),
    )
    assert edge is not None
    topology = StructureTopology(
        constitution=bare.constitution,
        atom_topologies=bare.topology.atom_topologies,
        bonds=tuple(
            replace(b, provenance=BondProvenance.SOURCE_EXPLICIT) if b == edge else b
            for b in bare.topology.bonds
        ),
    )
    explicit = ProteinStructure.from_payload(
        constitution=bare.constitution,
        geometry=bare.geometry,
        topology=topology,
        provenance=bare.provenance,
    )
    assert _events(process_structure(explicit, transform_requests=_REQUEST)) == {
        ResidueId("A", 5): {"C"}
    }


def test_uncertain_conect_without_seqres_and_retained_ligand_each_veto_a_single_fit():
    text = _input(6)
    line = next(
        row
        for row in _PDB.read_text().splitlines()
        if row.startswith("ATOM") and int(row[22:26]) == 5 and row[12:16].strip() == "C"
    )
    ligand = "HETATM 9000 ZN    ZN Z 501    " + line[30:54] + "  1.00 20.00          ZN"
    for record in (
        f"CONECT{int(line[6:11]):5d} 9999",
        ligand,
        ligand.replace("  1.00 20.00", "  0.00 20.00"),
    ):
        source = read_structure_string(
            text.replace("END\n", record + "\nEND\n"), FileFormat.PDB
        )
        result = process_structure(
            source,
            ingress=StructureIngressOptions(ligand_policy=LigandPolicy.KEEP),
            transform_requests=_REQUEST,
        )
        assert ResidueId("A", 5) not in _events(result)
        assert ResidueId("A", 8) in _events(result)


def test_only_the_selected_alternate_is_a_rebuild_target():
    rows = _input(6).splitlines()
    idx = next(
        i
        for i, row in enumerate(rows)
        if row.startswith("ATOM") and int(row[22:26]) == 5 and row[12:16].strip() == "C"
    )
    row = rows[idx]
    positive = next(
        r
        for r in _PDB.read_text().splitlines()
        if r.startswith("ATOM") and r[6:11] == row[6:11]
    )
    rows[idx : idx + 1] = [
        row[:16] + "A" + row[17:],
        positive[:6] + " 9000" + positive[11:16] + "B" + positive[17:],
    ]
    text = "\n".join(rows) + "\n"
    for policy in (OccupancyPolicy.HIGHEST, OccupancyPolicy.LOWEST):
        source = read_structure_string(
            text,
            FileFormat.PDB,
            policy=StructureNormalizationPolicy(occupancy_policy=policy),
        )
        result = process_structure(source, transform_requests=_REQUEST)
        chosen = _geometry(result.structure, _ref(5, "C"))
        assert (ResidueId("A", 5) in _events(result)) == (
            policy is OccupancyPolicy.LOWEST
        )
        assert chosen.altloc == ("A" if policy is OccupancyPolicy.LOWEST else "B")


@pytest.mark.parametrize("atom", ("O", "CA"))
def test_observed_peptide_geometry_can_locate_a_single_backbone_atom(atom):
    text = _input(6)
    rows = text.splitlines()
    i = next(
        i
        for i, row in enumerate(rows)
        if row.startswith("ATOM")
        and int(row[22:26]) == 12
        and row[12:16].strip() == atom
    )
    native = Vec3(*(float(rows[i][j : j + 8]) for j in (30, 38, 46)))
    rows[i] = rows[i][:30] + "  99.000" * 3 + "  0.00" + rows[i][60:]
    source = read_structure_string("\n".join(rows) + "\n", FileFormat.PDB)
    result = process_structure(source, transform_requests=_REQUEST)
    assert ResidueId("A", 8) in _events(result)
    assert _events(result)[ResidueId("A", 12)] == {atom}
    before = _geometry(source, _ref(12, atom))
    after = _geometry(result.structure, _ref(12, atom))
    assert after.position.distance_to(native) < 0.30
    assert after == before.with_position(after.position)
    assert result.structure.topology == source.topology


def test_fixed_neighbors_can_constrain_all_four_backbone_atoms():
    rid = ResidueId("A", 6)
    names = frozenset(("N", "CA", "C", "O"))
    native = read_structure_string(_input(0, mask={}), FileFormat.PDB)
    source = read_structure_string(_input(80, mask={6: names}), FileFormat.PDB)
    placed = process_structure(source, transform_requests=_REQUEST)
    assert _events(placed) == {rid: names}
    for name in names:
        ref = AtomRef(rid, name)
        assert (
            _geometry(placed.structure, ref).position.distance_to(
                _geometry(native, ref).position
            )
            < 0.30
        )

    # Keep the same fit anchors but put the end of the Lys side chain in its way.
    before = source.residue_geometry(source.constitution.residue_index(rid))
    nz = before.atom_geometry("NZ").with_position(
        _geometry(native, _ref(6, "CA")).position
    )
    blocked = source.with_updated_residue_geometries(
        ((rid, before.with_atom_geometries((("NZ", nz),))),)
    )
    refused = process_structure(blocked, transform_requests=_REQUEST)
    assert not _events(refused)
    assert refused.structure.geometry == blocked.geometry
    assert any(
        issue.kind is ValidationIssueKind.BACKBONE_REBUILD_REFUSED
        and set(issue.atom_names) == names
        and "A:6.NZ" in issue.message
        for issue in refused.issues
    )


@pytest.mark.parametrize("fmt", (FileFormat.PDB, FileFormat.MMCIF))
def test_a_shared_peptide_plane_is_fitted_and_committed_together(fmt):
    mask = {6: frozenset(("C", "O")), 7: frozenset(("N",))}
    native = read_structure_string(_input(0, mask={}), FileFormat.PDB)
    outputs = []
    for shift in (-40, 88):
        source = read_structure_string(_input(shift, mask=mask), FileFormat.PDB)
        result = process_structure(source, transform_requests=_REQUEST)
        assert _events(result) == {
            ResidueId("A", n): set(names) for n, names in mask.items()
        }
        assert result.structure.topology == source.topology
        targets = {_ref(n, k) for n, ks in mask.items() for k in ks}
        assert {
            (r.source_identity.atom_ref, r.geometry)
            for r in result.structure.provenance.original_backbone_coordinates
        } == {(ref, _geometry(source, ref)) for ref in targets}
        for site in source.constitution.iter_residues():
            for atom in site.atom_sites:
                ref = AtomRef(site.residue_id, atom.name)
                g = _geometry(result.structure, ref)
                if ref in targets:
                    assert (
                        g.position.distance_to(_geometry(native, ref).position) < 0.30
                    )
                    assert g == _geometry(source, ref).with_position(g.position)
                else:
                    assert g == _geometry(source, ref)
        outputs.append(result.structure.geometry)
    assert outputs[0] == outputs[1]
    reread = read_structure_string(write_structure_string(result.structure, fmt), fmt)
    repeat = process_structure(reread, transform_requests=_REQUEST)
    assert not _events(repeat)
    assert not any(
        i.kind is ValidationIssueKind.BACKBONE_REBUILD_REFUSED for i in repeat.issues
    )


def test_three_observed_atoms_locate_carbonyl_oxygen_without_a_full_residue():
    ref = _ref(7, "O")
    absent = frozenset(((7, "N"), (7, "CB"), (8, "CA")))
    source = read_structure_string(
        _input(80, mask={7: frozenset({"O"})}, absent=absent), FileFormat.PDB
    )
    native = read_structure_string(_input(0, mask={}, absent=absent), FileFormat.PDB)
    result = process_structure(source, transform_requests=_REQUEST)
    assert _events(result) == {ref.residue_id: {"O"}}
    assert (
        _geometry(result.structure, ref).position.distance_to(
            _geometry(native, ref).position
        )
        < 0.20
    )
    assert result.structure.constitution == source.constitution

    no_plane = read_structure_string(
        _input(80, mask={7: frozenset({"O"})}, absent=absent | {(7, "CA")}),
        FileFormat.PDB,
    )
    refused = process_structure(no_plane, transform_requests=_REQUEST)
    assert not _events(refused)
    assert _geometry(refused.structure, ref) == _geometry(no_plane, ref)
    assert any(
        i.residue_id == ref.residue_id and "anchors" in i.message
        for i in refused.issues
    )

    # Three anchors on the other side (C, next N, next CA) still leave a
    # cis/trans ambiguity for O when the carbonyl-side CA is unobserved.
    ambiguous = read_structure_string(
        _input(80, mask={7: frozenset({"O"})}, absent=frozenset({(7, "CA")})),
        FileFormat.PDB,
    )
    refused = process_structure(ambiguous, transform_requests=_REQUEST)
    assert _geometry(refused.structure, ref) == _geometry(ambiguous, ref)
    assert any(
        i.residue_id == ref.residue_id and "competing" in i.message
        for i in refused.issues
    )


def test_one_incompatible_attachment_refuses_the_entire_shared_plane():
    mask = {6: frozenset({"C", "O"}), 7: frozenset({"N"}), 10: frozenset({"C"})}
    rows = _input(88, mask=mask).splitlines()
    i = next(
        i
        for i, r in enumerate(rows)
        if r.startswith("ATOM") and int(r[22:26]) == 6 and r[12:16].strip() == "O"
    )
    rows[i] = rows[i][:78] + "1-"
    source = read_structure_string("\n".join(rows) + "\n", FileFormat.PDB)
    result = process_structure(source, transform_requests=_REQUEST)
    assert _events(result) == {ResidueId("A", 10): {"C"}}
    assert {
        (i.residue_id, frozenset(i.atom_names))
        for i in result.issues
        if i.kind is ValidationIssueKind.BACKBONE_REBUILD_REFUSED
        and "carbonyl oxygen chemistry" in i.message
    } == {(ResidueId("A", n), mask[n]) for n in (6, 7)}
    for n in (6, 7):
        for k in mask[n]:
            assert _geometry(result.structure, _ref(n, k)) == _geometry(
                source, _ref(n, k)
            )
    assert result.structure.topology == source.topology


def test_two_targets_sharing_only_fixed_anchors_can_have_different_outcomes():
    # A TER before residue 7 removes its amide-N frame, but not its carbonyl plane.
    source = read_structure_string(
        _input(80, break_after=7, mask={7: frozenset({"N", "O"})}), FileFormat.PDB
    )
    result = process_structure(source, transform_requests=_REQUEST)
    assert _events(result) == {ResidueId("A", 7): {"O"}}
    assert _geometry(result.structure, _ref(7, "N")) == _geometry(source, _ref(7, "N"))
    assert [
        (i.atom_names, i.message)
        for i in result.issues
        if i.kind is ValidationIssueKind.BACKBONE_REBUILD_REFUSED
    ] == [(("N",), "unverified peptide link for A:7.N")]
    repaired, availability = rebuild_selected_backbones(
        source, build_default_component_library()
    )
    assert availability is not None
    with backbone_repair_run(availability):
        assert unresolved_atom_names(repaired.structure, ResidueId("A", 7)) == {"N"}


@pytest.mark.parametrize("charge", ["  ", "1+"])
def test_solitary_zero_glycine_isotope_is_not_replaced_by_an_invented_hydrogen(charge):
    rows = _input(6).splitlines()
    idx = next(
        i
        for i, row in enumerate(rows)
        if row.startswith("ATOM")
        and int(row[22:26]) == 10
        and row[12:16].strip() == "CA"
    )
    row = rows[idx]
    rows[idx] = row[:30] + "  55.000" * 3 + "  0.00" + row[60:]
    rows.insert(
        idx + 1,
        "ATOM   9001  DA2"
        + row[16:30]
        + "  88.000" * 3
        + "  0.00"
        + row[60:76]
        + " D"
        + charge,
    )
    source = read_structure_string("\n".join(rows) + "\n", FileFormat.PDB)
    goal = requested_process_goal(
        scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
    )
    result = process_structure(
        source, transform_requests=_REQUEST, requested_goals=(goal,)
    )
    ref = _ref(10, "DA2")
    if charge.strip():
        assert ResidueId("A", 10) not in _events(result)
        assert _geometry(result.structure, ref) == _geometry(source, ref)
        assert (
            result.structure.topology.formal_charge(
                result.structure.constitution.atom_index(ref)
            )
            == 1
        )
    else:
        assert ResidueId("A", 10) in _events(result)
        (held,) = result.structure.provenance.withheld_backbone_hydrogens
        assert held.original.source_identity.atom_ref == ref and held.parent == _ref(
            10, "CA"
        )
        assert held.original.geometry == _geometry(source, ref)
        site = result.structure.constitution.residue_or_ligand(ref.residue_id)
        assert site is not None and not any(a.is_hydrogen() for a in site.atom_sites)


def test_refused_rows_are_not_anchors_for_requested_hydrogens():
    source = read_structure_string(_input(-14), FileFormat.PDB)
    goal = requested_process_goal(
        scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
    )
    result = process_structure(
        source, requested_goals=(goal,), transform_requests=_REQUEST
    )
    refused = result.structure.constitution.residue_or_ligand(ResidueId("A", 3))
    repaired = result.structure.constitution.residue_or_ligand(ResidueId("A", 8))
    assert refused is not None and repaired is not None
    assert not any(atom.is_hydrogen() for atom in refused.atom_sites)
    assert any(atom.is_hydrogen() for atom in repaired.atom_sites)
    assert result.requested_goal_report is not None
    assert not result.requested_goal_report.outcomes[0].is_satisfied()


def test_an_unresolved_nitrogen_does_not_rotate_a_neighboring_hydroxyl():
    s = read_structure_string(_input(40), FileFormat.PDB)
    goal = requested_process_goal(
        scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
    )

    def hydroxyl(structure):
        result = process_structure(
            structure, requested_goals=(goal,), transform_requests=_REQUEST
        )
        return _geometry(result.structure, _ref(7, "HG1")).position

    position = hydroxyl(s)
    rid = ResidueId("A", 3)
    geo = s.residue_geometry(s.constitution.residue_index(rid))
    nitrogen = geo.atom_geometry("N")
    overlapping = s.with_updated_residue_geometries(
        ((rid, geo.with_atom_geometry("N", nitrogen.with_position(position))),)
    )
    assert hydroxyl(overlapping) == position


def test_unresolved_terminal_anchors_do_not_authorize_oxt_protonation_or_caps():
    n_end, c_end = ResidueId("A", 3), ResidueId("A", 13)
    rows = _input(7).splitlines()
    for i, row in enumerate(rows):
        if (
            row.startswith("ATOM")
            and int(row[22:26]) == 13
            and row[12:16].strip() == "O"
        ):
            rows[i] = row[:30] + "  85.000" * 3 + "  0.00" + row[60:]
    text = "\n".join(rows) + "\n"
    source = read_structure_string(text, FileFormat.PDB)
    result = process_structure(
        source,
        requested_goals=c_terminal_oxt_requested_goals(c_end),
        transform_requests=WorkflowTransformRequests(
            rebuild_zero_occupancy_backbone=True,
            site_protonations=(
                SiteProtonation(n_end, PolymerChemicalSite.BACKBONE_N, site_charge=1),
            ),
        ),
    )
    assert result.requested_goal_report is not None
    assert not result.requested_goal_report.outcomes[0].is_satisfied()
    assert (
        result.structure.constitution.resolve_atom_site(AtomRef(c_end, "OXT")) is None
    )
    assert result.site_protonation_report is not None
    (outcome,) = result.site_protonation_report.outcomes
    assert outcome.reason is SiteProtonationReason.PHYSICAL_CONSTRAINT
    assert ResidueId("A", 8) in _events(result)

    seq = "SEQRES   1 A   13  ALA ILE PHE VAL LYS THR LEU THR GLY LYS THR ILE MET\n"
    capped = process_structure(
        read_structure_string(seq + text, FileFormat.PDB),
        transform_requests=WorkflowTransformRequests(
            rebuild_zero_occupancy_backbone=True,
            peptide_capping=PeptideCappingRequest.only(
                (PeptidePort(n_end, PeptideEnd.N), PeptidePort(c_end, PeptideEnd.C))
            ),
        ),
    )
    assert capped.peptide_capping_report is not None
    assert {out.port for out in capped.peptide_capping_report.outcomes} == {
        PeptidePort(n_end, PeptideEnd.N),
        PeptidePort(c_end, PeptideEnd.C),
    }
    assert all(
        out.status is PeptideCapStatus.REFUSED
        and out.attachment is None
        and out.reason == "unoccupied_anchor"
        for out in capped.peptide_capping_report.outcomes
    )
    assert not capped.structure.constitution.ligands
    assert ResidueId("A", 8) in _events(capped)


@pytest.mark.parametrize("element", ["D", "T"])
@pytest.mark.parametrize("occupied", [False, True])
def test_dependent_isotope_moves_only_if_it_was_zero(element, occupied):
    rows = _input(6).splitlines()
    index = next(
        i
        for i, row in enumerate(rows)
        if row.startswith("ATOM")
        and int(row[22:26]) == 8
        and row[12:16].strip() == "CA"
    )
    anchor = rows[index]
    isotope = (
        anchor[:6]
        + " 9000"
        + f" {element + 'A':>3} "
        + anchor[16:30]
        + f"{99.0:8.3f}" * 3
        + ("  1.00" if occupied else "  0.00")
        + anchor[60:76]
        + f"{element:>2}"
    )
    rows.insert(index + 1, isotope)
    source = read_structure_string("\n".join(rows) + "\n", FileFormat.PDB)
    result = process_structure(source, transform_requests=_REQUEST)
    ref = _ref(8, element + "A")
    before, after = _geometry(source, ref), _geometry(result.structure, ref)
    if occupied:
        assert after == before
        assert ref.residue_id not in _events(result)
    else:
        assert _events(result)[ref.residue_id] == {"CA", "C", ref.atom_name}
        assert before.with_position(after.position) == after
        assert after.position.distance_to(
            _geometry(result.structure, _ref(8, "CA")).position
        ) == pytest.approx(1.09)
    assert ResidueId("A", 5) in _events(result)


@pytest.mark.parametrize("names", [("DA2", "TA3"), ("1DA", "2TA"), ("DA1", "TA2")])
def test_glycine_pair_keeps_its_names_isotopes_and_handedness(names):
    rows = _input(6).splitlines()
    idx = next(
        i
        for i, row in enumerate(rows)
        if row.startswith("ATOM")
        and int(row[22:26]) == 10
        and row[12:16].strip() == "CA"
    )
    row = rows[idx]
    rows[idx] = row[:30] + "  55.000" * 3 + "  0.00" + row[60:]
    additions = []
    for serial, (name, element) in enumerate(zip(names, ("D", "T"), strict=True), 9001):
        additions.append(
            f"ATOM  {serial:5d} {name:>4}"
            + row[16:30]
            + "  88.000" * 3
            + "  0.00"
            + row[60:76]
            + f"{element:>2}"
        )
    rows[idx + 1 : idx + 1] = additions
    source = read_structure_string("\n".join(rows) + "\n", FileFormat.PDB)
    result = process_structure(source, transform_requests=_REQUEST)
    assert _events(result)[ResidueId("A", 10)] == {"C", "CA", *names}

    def position(name):
        return _geometry(result.structure, _ref(10, name)).position

    pair = TetrahedralCenter(position("C"), position("N"), position("CA")).pair()
    for name, vertex, element in zip(names, pair, ("D", "T"), strict=True):
        ref = _ref(10, name)
        assert _geometry(result.structure, ref) == _geometry(source, ref).with_position(
            vertex
        )
        atom = result.structure.constitution.resolve_atom_site(ref)
        assert atom is not None and atom.element == element


def test_deferred_omission_reindexes_declarations_without_replacing_the_source_pose():
    text = _input(6, mask={5: frozenset(("C", "CG2"))})
    policy = StructureNormalizationPolicy(
        omit_zero_occupancy_sidechain_heavy_atoms=True
    )
    source, declarations = read_with_atom_declarations(
        text, FileFormat.PDB, policy=policy
    )
    result = process_structure(
        source,
        ingress=StructureIngressOptions(omit_zero_occupancy_sidechain_heavy_atoms=True),
        transform_requests=_REQUEST,
    )
    retained = result.structure.provenance.ingress.observation
    assert retained is not None
    assert retained.constitution.resolve_atom_index(_ref(5, "CG2")) is None
    projected = declarations_after_omissions(declarations, retained)
    neighbor = _ref(6, "N")
    before = declarations.observation.constitution.atom_index(neighbor)
    after = retained.constitution.atom_index(neighbor)
    assert before.value == after.value + 1
    assert projected[neighbor] == declarations[neighbor]
    assert projected.before_omissions[_ref(5, "CG2")].occupancy == 0
    assert projected.population == declarations.population
    rebuilt = _ref(5, "C")
    assert projected[rebuilt].occupancy == 0
    assert (
        retained.geometry.position(retained.constitution.atom_index(rebuilt))
        != _geometry(result.structure, rebuilt).position
    )

    _, independent = read_with_atom_declarations(text, FileFormat.PDB, policy=policy)
    with pytest.raises(ValueError, match="same source"):
        declarations_after_omissions(independent, retained)


@pytest.mark.parametrize("use_sidechains", [False, True])
def test_deferred_omission_refuses_charge_locally_without_undoing_a_backbone(
    tmp_path, use_sidechains
):
    rows = _input(6).splitlines()
    for i, row in enumerate(rows):
        if not row.startswith("ATOM"):
            continue
        key = (int(row[22:26]), row[12:16].strip())
        if key in {(5, "CG2"), (8, "CD1")}:
            rows[i] = row[:54] + "  0.00" + row[60:]
        elif key == (8, "CD2"):
            rows[i] = row[:78] + "1+"
    path = tmp_path / "mixed.pdb"
    path.write_text("\n".join(rows) + "\n")
    ingress = StructureIngressOptions(
        omit_zero_occupancy_sidechain_heavy_atoms=use_sidechains
    )
    result = process_structure(path, ingress=ingress, transform_requests=_REQUEST)
    assert {ResidueId("A", 5), ResidueId("A", 8)} <= _events(result).keys()
    assert result.structure.constitution.resolve_atom_site(_ref(8, "CD1")) is not None
    assert (
        result.structure.constitution.resolve_atom_site(_ref(5, "CG2")) is None
    ) == use_sidechains
    retained = [
        i
        for i in result.issues
        if i.kind is ValidationIssueKind.ZERO_OCCUPANCY_SIDECHAIN_RETAINED
    ]
    assert [i.residue_id for i in retained] == (
        [ResidueId("A", 8)] if use_sidechains else []
    )
    if use_sidechains:
        assert "formal charge" in retained[0].message
        omissions = result.structure.provenance.ingress.zero_occupancy_omissions
        assert omissions is not None
        assert _ref(5, "CG2") in {r.source_identity.atom_ref for r in omissions}
        observed = result.structure.provenance.ingress.observation
        assert observed is not None
        i = observed.constitution.atom_index(_ref(5, "C"))
        assert (
            observed.geometry.position(i)
            != _geometry(result.structure, _ref(5, "C")).position
        )
