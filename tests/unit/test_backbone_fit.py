"""Fixed observations define the frame for every admitted backbone fit."""

from pathlib import Path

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
