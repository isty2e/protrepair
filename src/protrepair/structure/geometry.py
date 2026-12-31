"""Structure geometry facets for the redesigned ProtRepair package."""

from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np

from protrepair.errors import ModelInvariantError
from protrepair.geometry import Vec3
from protrepair.geometry.rigid import RigidTransform
from protrepair.structure.address_space import (
    StructureAddressSpaceKey,
    address_space_key_without_atoms,
    atom_count_in_address_space,
)
from protrepair.structure.constitution import StructureConstitution
from protrepair.structure.slots import AtomIndex, ResidueIndex


@dataclass(frozen=True, slots=True)
class InputFrame:
    """Net rigid motion of a retained input point, using row vectors."""

    rotation: tuple[Vec3, ...]
    translation: Vec3

    @classmethod
    def from_transform(cls, transform: RigidTransform) -> "InputFrame":
        """Express a centroid-based alignment in the input frame."""
        return cls(
            tuple(Vec3.from_iterable(v) for v in transform.rotation_matrix),
            Vec3.from_iterable(
                transform.target_centroid
                - transform.moving_centroid @ transform.rotation_matrix
            ),
        )

    def followed_by(self, step: "InputFrame") -> "InputFrame":
        """Compose the frame evidence without recalculating the published XYZ."""
        if self == ORIGINAL_FRAME:
            return step
        right = np.stack([v.to_array() for v in step.rotation])
        return InputFrame(
            tuple(Vec3.from_iterable(row.to_array() @ right) for row in self.rotation),
            Vec3.from_iterable(
                self.translation.to_array() @ right + step.translation.to_array()
            ),
        )


ORIGINAL_FRAME = InputFrame(
    (Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1)), Vec3(0, 0, 0)
)


@dataclass(frozen=True, slots=True)
class AtomGeometry:
    """Position and optional fields for one atom site.

    Occupancy is unspecified when None. Zero is a supplied value. Neither
    identifies how the atom or its coordinates were obtained. Direct callers
    omitting occupancy still request 1.0; use `unmeasured` for a position alone.
    A supplied point has no file-frame claim. An input frame is usable only
    with the matching observation. A placement replaces the basis, not the
    scalar fields.
    """

    position: Vec3
    occupancy: float | None = 1.0
    b_factor: float | None = None
    altloc: str | None = None
    position_basis: InputFrame | Literal["supplied", "placed"] = field(
        default="supplied", kw_only=True
    )

    def __post_init__(self) -> None:
        altloc = self.altloc
        if altloc is not None:
            altloc = altloc.strip() or None

        object.__setattr__(self, "altloc", altloc)

    @classmethod
    def unmeasured(cls, position: Vec3) -> "AtomGeometry":
        """Build a position without assigning occupancy, B factor or altloc."""
        return cls(position=position, occupancy=None, position_basis="placed")

    def has_positive_occupancy(self) -> bool:
        """Return whether a positive occupancy in the unit interval is present."""
        return self.occupancy is not None and 0 < self.occupancy <= 1

    def occupancy_for_numeric_output(self) -> float:
        """Project occupancy to a required PDB or native RDKit number."""
        return 1.0 if self.occupancy is None else self.occupancy

    def distance_to(self, other: "AtomGeometry") -> float:
        """Return the Euclidean distance to another atom geometry payload."""

        return self.position.distance_to(other.position)

    def with_position(self, position: Vec3) -> "AtomGeometry":
        """Place this atom anew, even when the resulting XYZ are unchanged."""

        return type(self)(
            position=Vec3.coerce(position),
            occupancy=self.occupancy,
            b_factor=self.b_factor,
            altloc=self.altloc,
            position_basis="placed",
        )

    def transported(self, transform: RigidTransform) -> "AtomGeometry":
        """Move a point rigidly without conferring input support on a fitted point."""
        basis = self.position_basis
        if isinstance(basis, InputFrame):
            basis = basis.followed_by(InputFrame.from_transform(transform))
        return replace(
            self,
            position=Vec3.coerce(transform.apply(self.position)),
            position_basis=basis,
        )

    def same_fields(self, other: "AtomGeometry") -> bool:
        """Compare the carried fields independently of coordinates and their basis."""
        return (
            self.occupancy == other.occupancy
            and self.b_factor == other.b_factor
            and self.altloc == other.altloc
        )


@dataclass(frozen=True, slots=True)
class ResidueGeometry:
    """Residue-local geometry keyed by atom name."""

    atoms_by_name: dict[str, AtomGeometry]

    def __post_init__(self) -> None:
        object.__setattr__(self, "atoms_by_name", dict(self.atoms_by_name))

    def __hash__(self) -> int:
        """Hash atom names and geometry independently of input row order."""

        return hash(frozenset(self.atoms_by_name.items()))

    def atom_names(self) -> tuple[str, ...]:
        """Return atom names in stored order."""

        return tuple(self.atoms_by_name)

    def has_atom(self, atom_name: str) -> bool:
        """Return whether geometry exists for one residue-local atom name."""

        return atom_name.strip().upper() in self.atoms_by_name

    def atom_geometry(self, atom_name: str) -> AtomGeometry:
        """Return geometry for one residue-local atom name."""

        return self.atoms_by_name[atom_name.strip().upper()]

    def position(self, atom_name: str) -> Vec3:
        """Return the position for one residue-local atom name."""

        return self.atom_geometry(atom_name).position

    def with_atom_geometry(
        self,
        atom_name: str,
        atom_geometry: AtomGeometry,
    ) -> "ResidueGeometry":
        """Return a copy with one atom geometry added or replaced by name."""

        updated_atoms_by_name = dict(self.atoms_by_name)
        updated_atoms_by_name[atom_name.strip().upper()] = atom_geometry
        return type(self)(
            atoms_by_name=updated_atoms_by_name,
        )

    def with_atom_geometries(
        self,
        atom_geometries: Iterable[tuple[str, AtomGeometry]],
    ) -> "ResidueGeometry":
        """Return a copy with multiple atom geometries added or replaced by name."""

        updated_atoms_by_name: dict[str, AtomGeometry] | None = None
        for atom_name, atom_geometry in atom_geometries:
            if updated_atoms_by_name is None:
                updated_atoms_by_name = dict(self.atoms_by_name)

            updated_atoms_by_name[atom_name.strip().upper()] = atom_geometry

        if updated_atoms_by_name is None:
            return self

        return type(self)(atoms_by_name=updated_atoms_by_name)

    def without_atoms(self, atom_names: Collection[str]) -> "ResidueGeometry":
        """Return a copy without the requested residue-local atom names."""

        names_to_remove = {atom_name.strip().upper() for atom_name in atom_names}
        return type(self)(
            atoms_by_name={
                atom_name: atom_geometry
                for atom_name, atom_geometry in self.atoms_by_name.items()
                if atom_name not in names_to_remove
            },
        )


@dataclass(frozen=True, slots=True, init=False)
class StructureGeometry:
    """Structure-level geometry aligned to constitution-owned atom slots."""

    atom_geometries: tuple[AtomGeometry, ...]
    _address_space_key: StructureAddressSpaceKey

    def __init__(
        self,
        *,
        constitution: StructureConstitution,
        atom_geometries: Iterable[AtomGeometry],
    ) -> None:
        structure_geometry = type(self)._from_address_space_key(
            atom_geometries=tuple(atom_geometries),
            address_space_key=constitution.address_space_key,
        )
        object.__setattr__(self, "atom_geometries", structure_geometry.atom_geometries)
        object.__setattr__(
            self,
            "_address_space_key",
            structure_geometry._address_space_key,
        )

    @classmethod
    def _from_address_space_key(
        cls,
        *,
        atom_geometries: tuple[AtomGeometry, ...],
        address_space_key: StructureAddressSpaceKey,
    ) -> "StructureGeometry":
        structure_geometry = object.__new__(cls)
        object.__setattr__(
            structure_geometry,
            "atom_geometries",
            tuple(atom_geometries),
        )
        object.__setattr__(
            structure_geometry,
            "_address_space_key",
            tuple(address_space_key),
        )
        if len(structure_geometry.atom_geometries) != atom_count_in_address_space(
            structure_geometry._address_space_key
        ):
            raise ModelInvariantError(
                "structure geometry atom slots must align with the constitution "
                "address space"
            )
        return structure_geometry

    def is_aligned_to(self, constitution: StructureConstitution) -> bool:
        """Return whether this geometry payload matches one constitution."""

        return self._address_space_key == constitution.address_space_key

    def __hash__(self) -> int:
        """Return a stable hash over structure-level geometry payload."""

        return hash((self.atom_geometries, self._address_space_key))

    def atom_count(self) -> int:
        """Return the number of stored atom geometries."""

        return len(self.atom_geometries)

    def atom_geometry(self, atom_index: AtomIndex) -> AtomGeometry:
        """Return geometry for the requested atom slot index."""

        return self.atom_geometries[atom_index.value]

    def residue_geometry(
        self,
        *,
        constitution: StructureConstitution,
        residue_index: ResidueIndex,
    ) -> ResidueGeometry:
        """Return residue-local geometry for one residue slot index."""

        if not self.is_aligned_to(constitution):
            raise ModelInvariantError(
                "structure geometry residue projection requires the matching "
                "constitution address space"
            )

        residue_site = constitution.residue_site_at(residue_index)
        return ResidueGeometry(
            atoms_by_name={
                atom_site.name: self.atom_geometry(atom_index)
                for atom_site, atom_index in zip(
                    residue_site.atom_sites,
                    constitution.atom_indices_for_residue_index(residue_index),
                    strict=True,
                )
            },
        )

    def position(self, atom_index: AtomIndex) -> Vec3:
        """Return the position for the requested atom slot index."""

        return self.atom_geometry(atom_index).position

    def iter_positions(self) -> Iterator[tuple[AtomIndex, Vec3]]:
        """Iterate over atom slot indices and positions in stored order."""

        for atom_index, atom_geometry in enumerate(self.atom_geometries):
            yield AtomIndex(atom_index), atom_geometry.position

    def with_atom_geometry(
        self,
        atom_index: AtomIndex,
        atom_geometry: AtomGeometry,
    ) -> "StructureGeometry":
        """Return a copy with one atom geometry replaced by slot index."""

        updated_atom_geometries = list(self.atom_geometries)
        updated_atom_geometries[atom_index.value] = atom_geometry
        return type(self)._from_address_space_key(
            atom_geometries=tuple(updated_atom_geometries),
            address_space_key=self._address_space_key,
        )

    def with_residue_geometries(
        self,
        *,
        constitution: StructureConstitution,
        residue_geometries_by_index: Mapping[ResidueIndex, ResidueGeometry],
    ) -> "StructureGeometry":
        """Return a copy with residue-local geometries replaced by slot index."""

        if not residue_geometries_by_index:
            return self

        if not self.is_aligned_to(constitution):
            raise ModelInvariantError(
                "structure geometry residue update requires the matching "
                "constitution address space"
            )

        updated_atom_geometries = list(self.atom_geometries)
        for residue_index, residue_geometry in residue_geometries_by_index.items():
            residue_site = constitution.residue_site_at(residue_index)
            expected_atom_names = set(residue_site.atom_site_names())
            updated_atom_names = set(residue_geometry.atom_names())
            if updated_atom_names != expected_atom_names:
                raise ModelInvariantError(
                    "residue geometry update must preserve atom names for "
                    f"{residue_site.residue_id.display_token()}"
                )

            for atom_site, atom_index in zip(
                residue_site.atom_sites,
                constitution.atom_indices_for_residue_index(residue_index),
                strict=True,
            ):
                updated_atom_geometries[atom_index.value] = (
                    residue_geometry.atom_geometry(atom_site.name)
                )

        return type(self)._from_address_space_key(
            atom_geometries=tuple(updated_atom_geometries),
            address_space_key=self._address_space_key,
        )

    def without_atoms(self, atom_indices: Collection[AtomIndex]) -> "StructureGeometry":
        """Return a copy without the requested atom slot indices."""

        removed_atom_index_values = {atom_index.value for atom_index in atom_indices}
        return type(self)._from_address_space_key(
            atom_geometries=tuple(
                atom_geometry
                for atom_index, atom_geometry in enumerate(self.atom_geometries)
                if atom_index not in removed_atom_index_values
            ),
            address_space_key=address_space_key_without_atoms(
                self._address_space_key,
                removed_atom_indices=set(atom_indices),
            ),
        )
