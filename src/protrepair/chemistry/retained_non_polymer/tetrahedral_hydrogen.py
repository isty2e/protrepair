"""Missing C-H directions from the three named bonds of a retained component."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from protrepair.chemistry.component.idealized import IdealizedComponent
from protrepair.chemistry.retained_non_polymer.hydrogen_correspondence import (
    source_hydrogen_bond_length_is_compatible,
)
from protrepair.geometry import Vec3
from protrepair.structure.constitution import ResidueSite
from protrepair.structure.geometry import ResidueGeometry


@dataclass(frozen=True, slots=True)
class TetrahedralHydrogen:
    """One template H slot, its observed-frame position and mapped handedness."""

    name: str
    parent: str
    length: float
    position: Vec3 | None
    opposite_reference: bool = False
    supplied_name: str | None = None

    def with_supplied_hydrogen(
        self,
        residue: ResidueSite,
        geometry: ResidueGeometry,
        parents: Mapping[str, str],
        *,
        held: frozenset[str],
    ) -> "TetrahedralHydrogen":
        """Carry a unique compatible source H when no new direction can be chosen."""
        if self.position is not None:
            return self
        names = [
            atom.name
            for atom in residue.atom_sites
            if atom.is_hydrogen() and parents.get(atom.name) == self.parent
        ]
        if len(names) != 1:
            return self
        atom = geometry.atom_geometry(names[0])
        parent = geometry.atom_geometry(self.parent)
        if (
            names[0] not in held
            or self.parent not in held
            or (atom.altloc and parent.altloc and atom.altloc != parent.altloc)
            or not source_hydrogen_bond_length_is_compatible(
                atom.distance_to(parent), self.length
            )
        ):
            return self
        return replace(self, position=atom.position, supplied_name=names[0])


def retained_tetrahedral_hydrogens(
    component: IdealizedComponent,
    geometry: ResidueGeometry,
    *,
    anchors: frozenset[str],
) -> tuple[TetrahedralHydrogen, ...]:
    """Locate methine H from complete, residue-local single-bond frames.

    Parameters
    ----------
    component : IdealizedComponent
        Named atoms and bonds of the already selected product template.
    geometry : ResidueGeometry
        Observed coordinates of the selected occurrence.
    anchors : frozenset of str
        Current heavy sites admitted to define a direction on this occurrence.

    Returns
    -------
    tuple[TetrahedralHydrogen, ...]
        One entry per applicable C-H. An indeterminate frame has no position;
        a missing heavy neighbor is outside this three-neighbor construction.
    """
    atoms = {atom.atom_name: atom for atom in component.atoms}
    neighbors: dict[str, list[str]] = {name: [] for name in atoms}
    unsaturated = set()
    for bond in component.bonds:
        a, b = bond.atom_name_1, bond.atom_name_2
        neighbors[a].append(b)
        neighbors[b].append(a)
        if bond.order != 1 or bond.aromatic:
            unsaturated.update((a, b))

    slots = []
    for name, attached in neighbors.items():
        center = atoms[name]
        if (
            center.element != "C"
            or center.formal_charge != 0
            or len(attached) != 4
            or len(set(attached)) != 4
            or name in unsaturated
        ):
            continue
        heavy = [n for n in attached if not atoms[n].is_hydrogen()]
        if len(heavy) != 3 or not all(geometry.has_atom(n) for n in (name, *heavy)):
            continue
        h = next(n for n in attached if n not in heavy)
        ideal = np.asarray(
            [atoms[n].ideal_position or (np.nan,) * 3 for n in (name, *heavy, h)],
            dtype=np.float64,
        )
        length = float(np.linalg.norm(ideal[4] - ideal[0]))
        rows = [geometry.atom_geometry(n) for n in (name, *heavy)]
        position = None
        opposite = False
        if (
            anchors.issuperset((name, *heavy))
            and len({r.altloc for r in rows if r.altloc}) <= 1
        ):
            position, mirrored = _fourth_bond(
                np.array([tuple(row.position) for row in rows]), ideal, length
            )
            opposite = (
                position is not None and mirrored and center.stereo_config is not None
            )
        slots.append(TetrahedralHydrogen(h, name, length, position, opposite))
    return tuple(slots)


def _fourth_bond(
    observed: NDArray[np.float64], reference: NDArray[np.float64], h_length: float
) -> tuple[Vec3 | None, bool]:
    bonds = observed[1:] - observed[0]
    ref_bonds = reference[1:4] - reference[0]
    lengths, ref_lengths = (np.linalg.norm(b, axis=1) for b in (bonds, ref_bonds))
    if not (
        np.isfinite(observed).all()
        and np.isfinite(reference).all()
        and lengths.min() > 0
        and ref_lengths.min() > 0
        and h_length > 0
    ):
        return None, False
    unit = bonds / lengths[:, None]
    ideal = ref_bonds / ref_lengths[:, None]

    # Fit the named directions allowing either hand. The least singular value
    # is the distance to the nearest planar frame in the same Frobenius norm.
    u, _, vt = np.linalg.svd(ideal.T @ unit)
    alignment = u @ vt
    mismatch = float(np.linalg.norm(ideal @ alignment - unit))
    distance_to_plane = np.linalg.svd(unit, compute_uv=False)[-1]
    if distance_to_plane <= max(mismatch, 16 * float(np.finfo(float).eps)):
        return None, False

    normal = np.cross(unit[1] - unit[0], unit[2] - unit[0])
    normal *= -np.sign(normal @ unit[0]) / np.linalg.norm(normal)
    return Vec3.from_iterable(observed[0] + h_length * normal), bool(
        np.linalg.det(alignment) < 0
    )
