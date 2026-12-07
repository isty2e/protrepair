"""Fixed observations define the frame for every admitted backbone fit."""

from pathlib import Path

import numpy as np
import pytest

from protrepair.geometry import GeometryPlacementError, Vec3
from protrepair.io import read_structure_string
from protrepair.structure import AtomRef, FileFormat, ResidueId
from protrepair.transformer.completion.backbone_fit import BackboneFit


@pytest.mark.parametrize("targets", ({"C"}, {"CA", "C"}, {"N"}, {"O"}, {"CA"}))
def test_joint_fit_is_equivariant_and_requires_a_frame(targets):
    path = Path(__file__).parents[1] / "fixtures/pdb/span-reconstruction/1ubq.pdb"
    structure = read_structure_string(path.read_text(), FileFormat.PDB)
    c = structure.constitution
    left, site, right = [
        c.residue_site_at(c.residue_index(ResidueId("A", i))) for i in (6, 7, 8)
    ]
    hidden = frozenset(AtomRef(site.residue_id, k) for k in targets)
    (fit,) = BackboneFit.connected(
        hidden, (left, site, right), {left.residue_id: site, site.residue_id: right}
    )
    anchors = {
        k: structure.geometry.position(c.atom_index(k)) for k in fit.anchor_refs()
    }
    positions = fit.place(anchors)
    assert set(positions) == hidden
    assert all(
        p.distance_to(structure.geometry.position(c.atom_index(k))) < 0.30
        for k, p in positions.items()
    )

    def move(p):
        x, y, z = p
        return Vec3(z + 23, x - 7, y + 4)

    rotated = fit.place({k: move(p) for k, p in anchors.items()})
    assert all(rotated[k].distance_to(move(p)) < 1e-7 for k, p in positions.items())
    with pytest.raises(GeometryPlacementError, match="collinear"):
        fit.place({k: Vec3(i, 0, 0) for i, k in enumerate(anchors)})


@pytest.fixture
def carbonyl_pair():
    path = Path(__file__).parents[1] / "fixtures/pdb/span-reconstruction/1ubq.pdb"
    structure = read_structure_string(path.read_text(), FileFormat.PDB)
    c = structure.constitution
    site, right = (
        c.residue_site_at(c.residue_index(ResidueId("A", i))) for i in (6, 7)
    )
    carbon, oxygen = (AtomRef(site.residue_id, name) for name in ("C", "O"))
    (fit,) = BackboneFit.connected(
        frozenset((carbon, oxygen)), (site, right), {site.residue_id: right}
    )
    truth = {
        ref: structure.geometry.position(c.atom_index(ref))
        for ref in (*fit.targets, *fit.anchor_refs())
    }
    anchors = {
        ref: truth[ref]
        for ref in fit.anchor_refs()
        if ref.residue_id == site.residue_id
    }
    return fit, anchors, truth, carbon, oxygen, AtomRef(right.residue_id, "CA")


def test_carbon_is_fixed_while_oxygen_rotates_in_the_same_template(carbonyl_pair):
    fit, anchors, truth, carbon, oxygen, _ = carbonyl_pair
    variants = fit.placements(anchors, locked={})
    first, supported = next(variants)
    assert supported == {carbon}
    assert first[carbon].distance_to(truth[carbon]) < 0.15
    # With no O row, the same positive observations still locate the carbon.
    carbon_alone = BackboneFit((carbon,), fit.planes, fit.alphas).place(anchors)
    assert carbon_alone[carbon].distance_to(first[carbon]) < 0.01
    assert any(
        subset == {carbon}
        and trial[oxygen].distance_to(first[oxygen]) > 1.0
        and trial[carbon].distance_to(first[carbon]) < 1e-8
        for trial, subset in variants
    )
    with pytest.raises(GeometryPlacementError):
        fit.place(anchors)


def test_a_far_side_observation_can_rule_out_the_entire_pair(carbonyl_pair):
    fit, anchors, truth, carbon, _, following_ca = carbonyl_pair
    anchors[following_ca] = truth[following_ca]
    pose, supported = next(fit.placements(anchors, locked={}))
    assert carbon in supported
    assert pose[carbon].distance_to(truth[carbon]) < 0.15

    ca = anchors[AtomRef(carbon.residue_id, "CA")].to_array()
    direction = truth[following_ca].to_array() - ca
    anchors[following_ca] = Vec3.coerce(
        ca + 5.0 * direction / np.linalg.norm(direction)
    )
    with pytest.raises(GeometryPlacementError, match="observed anchors"):
        next(fit.placements(anchors, locked={}))


def test_a_newly_measured_peer_must_fit_without_moving_the_placed_atom(carbonyl_pair):
    fit, anchors, _, carbon, oxygen, _ = carbonyl_pair
    pose, _ = next(fit.placements(anchors, locked={}))
    checked, supported = next(fit.placements(anchors, locked=pose))
    assert checked == pose
    assert supported == {carbon}

    clashing = {carbon: pose[carbon], oxygen: pose[carbon]}
    assert list(fit.placements(anchors, locked=clashing)) == []
