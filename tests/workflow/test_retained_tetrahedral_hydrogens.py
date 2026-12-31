"""Retained template C-H placement on observed three-neighbor frames."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from protrepair.api import process_structure
from protrepair.diagnostics.kinds import RepairEventKind, ValidationIssueKind
from protrepair.geometry import Vec3
from protrepair.io import FileFormat, read_structure_string
from protrepair.scope import WholeStructureScope
from protrepair.state import HydrogenCoverageState
from protrepair.structure import AtomRef, ResidueId
from protrepair.transformer.continuous.binding_policy import (
    ManualContinuousRelaxationBinding,
)
from protrepair.transformer.continuous.settings import ContinuousRelaxationForceField
from protrepair.transformer.local import LocalScopeSpec
from protrepair.transformer.refinement.spec import RepairRefinementSpec
from protrepair.workflow.contracts import (
    LigandPolicy,
    StructureIngressOptions,
    WorkflowTransformRequests,
    requested_process_goal,
)

SOURCE = Path(__file__).parents[1] / "fixtures/corpus/pdb1vbo.ent"
KEEP = StructureIngressOptions(ligand_policy=LigandPolicy.KEEP)
GOAL = requested_process_goal(
    scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
)
OPPOSITE = ResidueId("F", 2405)
MATCHING = ResidueId("D", 1405)


def _source(*, isotope=None, h_x=-14.17):
    lines = [
        line
        for line in SOURCE.read_text().splitlines()
        if line.startswith("HETATM")
        and line[17:20] == "MAN"
        and (line[21], int(line[22:26])) in {("F", 2405), ("D", 1405)}
    ]
    if isotope is not None:
        lines += [
            f"HETATM 9999  XH  MAN F2405    {h_x:8.3f}  69.935  30.369  0.69 47.25          {isotope:>2}  ",
            "CONECT 9353 9999",
        ]
    return read_structure_string(
        "\n".join([*lines, "END", ""]),
        FileFormat.PDB,
        policy=KEEP.structure_normalization_policy(),
    )


def _geometry(structure, rid):
    return structure.residue_geometry(structure.constitution.residue_index(rid))


def _run(source):
    return process_structure(source, ingress=KEEP, requested_goals=(GOAL,))


def _satisfied(result):
    assert result.requested_goal_report is not None
    (outcome,) = result.requested_goal_report.outcomes
    return outcome.is_satisfied()


def test_missing_h_follows_three_observed_bonds_and_reports_opposite_hand():
    source = _source()
    result = _run(source)
    assert _satisfied(result)
    for rid in (OPPOSITE, MATCHING):
        before, after = _geometry(source, rid), _geometry(result.structure, rid)
        assert all(
            before.atom_geometry(n) == after.atom_geometry(n)
            for n in before.atom_names()
        )
        residue = result.structure.constitution.residue_or_ligand(rid)
        assert residue is not None and residue.component_id == "MAN"
        center = after.position("C1").to_array()
        h = after.position("H1").to_array() - center
        assert 1.0 < np.linalg.norm(h) < 1.2
        bonds = (after.position(n).to_array() - center for n in ("O1", "C2", "O5"))
        cosines = [
            np.dot(h, v) / (np.linalg.norm(h) * np.linalg.norm(v)) for v in bonds
        ]
        assert max(cosines) < -0.2
        assert np.ptp(cosines) < 1e-8
        assert after.position("H1").distance_to(after.position("O5")) > 2.0
        constitution = result.structure.constitution
        assert (
            result.structure.topology.bond_between(
                constitution.atom_index(AtomRef(rid, "H1")),
                constitution.atom_index(AtomRef(rid, "C1")),
            )
            is not None
        )
    repeat = _run(result.structure)
    assert not repeat.repairs
    for observed in (result, repeat):
        contradictions = [
            (issue.residue_id, issue.atom_names)
            for issue in observed.issues
            if issue.kind is ValidationIssueKind.CHEMISTRY_CONTRADICTION
        ]
        assert contradictions == [(OPPOSITE, ("C1",))]


def _flatten(source, height=0.0):
    geometry = _geometry(source, OPPOSITE)
    c = geometry.position("C1").to_array()
    a, b, o = (geometry.position(n).to_array() - c for n in ("C2", "O5", "O1"))
    normal = np.cross(a, b)
    normal /= np.linalg.norm(normal)
    in_plane = o - np.dot(o, normal) * normal
    xyz = c + in_plane * np.linalg.norm(o) / np.linalg.norm(in_plane) + height * normal
    residue = source.constitution.residue_or_ligand(OPPOSITE)
    assert residue is not None
    return source.with_updated_residue_facets(
        residue,
        residue_geometry=geometry.with_atom_geometry(
            "O1", geometry.atom_geometry("O1").with_position(Vec3.from_iterable(xyz))
        ),
    )


@pytest.mark.parametrize("height", (0.0, -0.001, 0.001))
def test_flat_frame_does_not_guess_or_block_another_residue(height):
    source = _flatten(_source(), height)
    result = _run(source)
    assert not _satisfied(result)
    before, after = _geometry(source, OPPOSITE), _geometry(result.structure, OPPOSITE)
    neighbor = _geometry(result.structure, MATCHING)
    assert neighbor.has_atom("H1")
    assert set(after.atom_names()) == set(neighbor.atom_names()) - {"H1"}
    assert all(
        before.atom_geometry(n) == after.atom_geometry(n) for n in before.atom_names()
    )
    repeat = _run(result.structure)
    assert not _satisfied(repeat)
    assert not repeat.repairs
    assert _geometry(repeat.structure, OPPOSITE) == after
    assert all(
        any(
            i.residue_id == OPPOSITE and "C1" in i.message and "H1" in i.message
            for i in observed.issues
        )
        for observed in (result, repeat)
    )


@pytest.mark.parametrize("isotope", ("H", "D", "T"))
@pytest.mark.parametrize("flat", (False, True))
def test_supplied_hydrogen_is_not_replaced(isotope, flat):
    source = _source(isotope=isotope)
    if flat:
        source = _flatten(source)
    result = _run(source)
    assert _satisfied(result)
    geometry = _geometry(result.structure, OPPOSITE)
    assert not geometry.has_atom("H1")
    assert geometry.atom_geometry("XH") == _geometry(source, OPPOSITE).atom_geometry(
        "XH"
    )
    atoms = result.structure.constitution
    h = atoms.atom_index(AtomRef(OPPOSITE, "XH"))
    assert atoms.atom_site_at(h).element == isotope
    assert result.structure.topology.bond_between(
        h, atoms.atom_index(AtomRef(OPPOSITE, "C1"))
    )


def test_displaced_source_deuterium_cannot_supply_a_flat_site():
    source = _flatten(_source(isotope="D", h_x=-20))
    result = _run(source)
    assert not _satisfied(result)
    assert _geometry(result.structure, OPPOSITE) == _geometry(source, OPPOSITE)


def test_full_h_count_does_not_hide_an_unusable_attachment():
    complete = _run(_flatten(_source(isotope="D")))
    assert _satisfied(complete)
    source = complete.structure
    residue = source.constitution.residue_or_ligand(OPPOSITE)
    assert residue is not None
    geometry = _geometry(source, OPPOSITE)
    bad = geometry.atom_geometry("XH").with_position(geometry.position("C1"))
    source = source.with_updated_residue_facets(
        residue, residue_geometry=geometry.with_atom_geometry("XH", bad)
    )
    result = _run(source)
    assert not _satisfied(result)
    assert not result.repairs
    assert _geometry(result.structure, OPPOSITE) == _geometry(source, OPPOSITE)
    assert any(
        i.residue_id == OPPOSITE
        and i.kind is ValidationIssueKind.UNRESOLVED_RETAINED_HYDROGEN
        for i in result.issues
    )


@pytest.mark.parametrize("occupancy", (1.0, None))
def test_carried_fields_cannot_replace_missing_input_evidence(occupancy):
    source = _source()
    bare = source.with_provenance(
        replace(
            source.provenance,
            ingress=replace(source.provenance.ingress, observation=None),
        )
    )
    geometry = _geometry(bare, MATCHING)
    c2 = replace(geometry.atom_geometry("C2"), occupancy=occupancy)
    geometry = geometry.with_atom_geometry("C2", c2)
    result = _run(bare.with_updated_residue_geometries([(MATCHING, geometry)]))
    assert not _satisfied(result)
    assert {"H1", "H2", "H3"}.isdisjoint(
        _geometry(result.structure, MATCHING).atom_names()
    )
    assert any(
        i.kind is ValidationIssueKind.UNRESOLVED_RETAINED_HYDROGEN
        and i.residue_id == MATCHING
        for i in result.issues
    )

    supplied = geometry.with_atom_geometries(
        (name, replace(geometry.atom_geometry(name), position_basis="supplied"))
        for name in geometry.atom_names()
    )
    direct = _run(bare.with_updated_residue_geometries([(MATCHING, supplied)]))
    placed = set(_geometry(direct.structure, MATCHING).atom_names())
    expected = {"H1", "H2", "H3"} if occupancy == 1.0 else set()
    assert placed & {"H1", "H2", "H3"} == expected


@pytest.mark.parametrize("withdrawn", (0.0, None))
def test_reobserved_anchor_unlocks_only_the_previously_withheld_hydrogens(withdrawn):
    source = _source()
    geometry = _geometry(source, MATCHING)
    c2 = geometry.atom_geometry("C2")
    residue = source.constitution.residue_or_ligand(MATCHING)
    assert residue is not None
    unobserved = source.with_updated_residue_facets(
        residue,
        residue_geometry=geometry.with_atom_geometry(
            "C2", replace(c2, occupancy=withdrawn)
        ),
    )
    partial = _run(unobserved)
    assert not _satisfied(partial)
    missing = {"H1", "H2", "H3"}
    before = _geometry(partial.structure, MATCHING)
    assert missing.isdisjoint(before.atom_names())
    assert len(before.atom_names()) == len(geometry.atom_names()) + 9
    assert not _run(partial.structure).repairs

    residue = partial.structure.constitution.residue_or_ligand(MATCHING)
    assert residue is not None
    updated = before.with_atom_geometry("C2", c2)
    observed = partial.structure.with_updated_residue_facets(
        residue, residue_geometry=updated
    )
    complete = _run(observed)
    assert _satisfied(complete)
    after = _geometry(complete.structure, MATCHING)
    assert set(after.atom_names()) - set(updated.atom_names()) == missing
    assert all(
        after.atom_geometry(n) == updated.atom_geometry(n) for n in updated.atom_names()
    )
    assert not any(i.residue_id == MATCHING for i in complete.issues)


def test_held_isotope_without_occupancy_can_still_be_checked_on_a_flat_site():
    source = _flatten(_source(isotope="D"))
    geometry = _geometry(source, OPPOSITE)
    d = replace(geometry.atom_geometry("XH"), occupancy=None)
    for point, expected in (
        (d, True),
        (d.with_position(geometry.position("C1")), False),
    ):
        candidate = source.with_updated_residue_geometries(
            [(OPPOSITE, geometry.with_atom_geometry("XH", point))]
        )
        result = _run(candidate)
        assert _satisfied(result) is expected
        assert _geometry(result.structure, OPPOSITE).atom_geometry("XH") == point


@pytest.mark.parametrize(
    "family", (ContinuousRelaxationForceField.UFF, ContinuousRelaxationForceField.MMFF)
)
def test_partial_cyclic_amp_cannot_bind_a_force_field(family):
    lines = (SOURCE.parent / "pdb1hw5.ent").read_text().splitlines()
    source = read_structure_string(
        "\n".join(
            line for line in lines if line.startswith("HETATM") and line[17:20] == "CMP"
        )
        + "\nEND\n",
        FileFormat.PDB,
        policy=KEEP.structure_normalization_policy(),
    )
    scope = LocalScopeSpec.from_residues((source.constitution.ligands[0].residue_id,))
    result = process_structure(
        source,
        ingress=KEEP,
        requested_goals=(GOAL,),
        transform_requests=WorkflowTransformRequests(
            repair_refinement=RepairRefinementSpec(
                scope_spec=scope, binding=ManualContinuousRelaxationBinding(family)
            )
        ),
    )
    assert not _satisfied(result)
    assert any(
        i.kind is ValidationIssueKind.REFINEMENT_REJECTED and "hydrogens" in i.message
        for i in result.issues
    )
    assert all(
        r.kind is not RepairEventKind.LOCAL_REFINEMENT_APPLIED for r in result.repairs
    )
    assert all(
        sum(a.is_hydrogen() for a in residue.atom_sites) == 11
        and not residue.has_atom_site("H1'")
        for residue in result.structure.constitution.ligands
    )
