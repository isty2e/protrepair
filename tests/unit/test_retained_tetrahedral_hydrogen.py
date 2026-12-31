"""Local carbon-H geometry independent of component naming or coordinate frame."""

from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest

from protrepair.chemistry.component.graph import BondDefinition
from protrepair.chemistry.component.idealized import (
    IdealizedComponent,
    IdealizedComponentAtom,
)
from protrepair.chemistry.retained_non_polymer.tetrahedral_hydrogen import (
    retained_tetrahedral_hydrogens,
)
from protrepair.geometry import Vec3
from protrepair.structure.geometry import AtomGeometry, ResidueGeometry


def _component(stereo):
    points = np.array(
        ((0, 0, 0), (1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
    ) / np.sqrt(3)
    points[-1] *= 1.08
    names = ("Q", "X", "Y", "Z", "V")
    atoms = tuple(
        IdealizedComponentAtom(
            n, element, 0, stereo if n == "Q" else None, tuple(point)
        )
        for n, element, point in zip(
            names, ("C", "F", "Cl", "Br", "H"), points, strict=True
        )
    )
    bonds = tuple(BondDefinition("Q", n) for n in names[1:])
    return IdealizedComponent("LIG", None, atoms, bonds), points


@pytest.mark.parametrize("reflected", (False, True))
@pytest.mark.parametrize("declared", (False, True))
def test_named_neighbors_and_bond_order_do_not_choose_a_direction(reflected, declared):
    component, points = _component("S" if declared else None)
    rotation = np.array(((0, 1, 0), (0, 0, -1), (-1, 0, 0)))
    if reflected:
        rotation[1] *= -1
    xyz = points @ rotation + (8, -4, 3)
    geometry = ResidueGeometry(
        {
            atom.atom_name: AtomGeometry(Vec3.from_iterable(point))
            for atom, point in zip(component.heavy_atoms(), xyz[:4], strict=True)
        }
    )
    for bonds in permutations(component.bonds[:3]):
        permuted = replace(component, bonds=(*bonds, component.bonds[-1]))
        (slot,) = retained_tetrahedral_hydrogens(
            permuted, geometry, anchors=frozenset(geometry.atom_names())
        )
        assert slot.position is not None
        np.testing.assert_allclose(
            slot.position.to_array(), xyz[-1], atol=1e-12, rtol=0
        )
        assert slot.opposite_reference == (reflected and declared)


def test_unequal_heavy_bond_lengths_do_not_tilt_the_hydrogen():
    component, points = _component(None)
    observed = points[:4].copy()
    observed[1:] *= np.array([1.3, 1.3, 1.4])[:, None]
    geometry = ResidueGeometry(
        {
            atom.atom_name: AtomGeometry(Vec3.from_iterable(point))
            for atom, point in zip(component.heavy_atoms(), observed, strict=True)
        }
    )

    (slot,) = retained_tetrahedral_hydrogens(
        component, geometry, anchors=frozenset(geometry.atom_names())
    )
    assert slot.position is not None
    np.testing.assert_allclose(slot.position.to_array(), points[-1], rtol=0, atol=1e-12)


def test_unqualified_neighbors_and_mixed_alternates_do_not_supply_a_frame():
    component, points = _component(None)
    geometry = ResidueGeometry(
        {
            atom.atom_name: AtomGeometry(Vec3.from_iterable(point), altloc="A")
            for atom, point in zip(component.heavy_atoms(), points[:4], strict=True)
        }
    )
    atom = geometry.atom_geometry("X")
    all_names = frozenset(geometry.atom_names())
    for anchors, neighbor in (
        (all_names - {"X"}, atom),
        (all_names, replace(atom, altloc="B")),
    ):
        altered = geometry.with_atom_geometry("X", neighbor)
        (slot,) = retained_tetrahedral_hydrogens(component, altered, anchors=anchors)
        assert slot.position is None
