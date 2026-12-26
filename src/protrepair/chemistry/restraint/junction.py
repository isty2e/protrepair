"""Occurrence-specific bond and angle references for a single product."""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum, auto
from itertools import pairwise
from math import isfinite

from protrepair.chemistry.component.library import ComponentLibrary
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.labels import AtomRef
from protrepair.structure.topology import is_covalent_like_relationship

JunctionTerm = tuple[AtomRef, AtomRef] | tuple[AtomRef, AtomRef, AtomRef]


def _canonical(atoms: JunctionTerm) -> JunctionTerm:
    if len(atoms) not in (2, 3) or len(set(atoms)) != len(atoms):
        raise ValueError("expected a bond or angle with distinct sites")
    if atoms[0] < atoms[-1]:
        return atoms
    if len(atoms) == 2:
        return atoms[1], atoms[0]
    return atoms[2], atoms[1], atoms[0]


class ReferenceGap(Enum):
    """Why a realized path has no usable product restraint."""

    NO_REFERENCE = auto()
    UNRESOLVED_ORDER = auto()
    UNRESOLVED_ROLES = auto()
    CONFLICTING_TARGETS = auto()


@dataclass(frozen=True, slots=True)
class JunctionTarget:
    """A product definition mapped to specific sites, in angstroms or degrees.

    Parameters
    ----------
    atoms : JunctionTerm
        Endpoints of a bond or sites of an angle with its center second.
    roles : tuple of str
        Product roles in path order. Reversing the path reverses the roles.
    source, version : str
        Origin and revision of the definition.
    value : float
        Target length in angstroms or angle in degrees.
    esd : float or None
        Estimated standard deviation in the same units, when supplied.

    Raises
    ------
    ValueError
        Sites, role mapping, source or numeric parameters are invalid.
    """

    atoms: JunctionTerm
    roles: tuple[str, ...]
    source: str
    version: str
    value: float
    esd: float | None = None

    def __post_init__(self) -> None:
        canonical = _canonical(self.atoms)
        if len(self.roles) != len(canonical) or not all(
            label.strip() for label in (*self.roles, self.source, self.version)
        ):
            raise ValueError(
                "a junction target needs a source, version and role per site"
            )
        if (
            not isfinite(self.value)
            or self.value <= 0
            or (len(canonical) == 3 and self.value > 180)
        ):
            raise ValueError("invalid junction target")
        if self.esd is not None and (not isfinite(self.esd) or self.esd <= 0):
            raise ValueError("invalid junction standard deviation")
        if canonical != self.atoms:
            object.__setattr__(self, "atoms", canonical)
            object.__setattr__(self, "roles", self.roles[::-1])


class JunctionRestraints:
    """Bind prequalified product references without consulting coordinates.

    Parameters
    ----------
    structure : ProteinStructure
        Exact candidate on which the product roles were established.
    component_library : ComponentLibrary
        Definitions used to qualify the product.
    matches : iterable of JunctionTarget
        Applicable definitions, including both orientations if matched.
        The caller establishes role chemistry and required substitutions.
    unresolved_roles : iterable of JunctionTerm
        Terms for which available evidence could not resolve the mapping.
    """

    def __init__(
        self,
        structure: ProteinStructure,
        *,
        component_library: ComponentLibrary,
        matches: Iterable[JunctionTarget] = (),
        unresolved_roles: Iterable[JunctionTerm] = (),
    ) -> None:
        self._structure = structure
        self._library = component_library
        self._terms: dict[JunctionTerm, JunctionTarget | ReferenceGap] = {}
        for target in matches:
            current = self._terms.setdefault(target.atoms, target)
            if current != target:
                self._terms[target.atoms] = ReferenceGap.CONFLICTING_TARGETS
        for term in unresolved_roles:
            self._terms[_canonical(term)] = ReferenceGap.UNRESOLVED_ROLES

    def require_snapshot(
        self, structure: ProteinStructure, component_library: ComponentLibrary
    ) -> None:
        """Check the inputs against the product that supplied the matches.

        Parameters
        ----------
        structure : ProteinStructure
            Candidate to measure.
        component_library : ComponentLibrary
            Definitions in use for this candidate.

        Raises
        ------
        ValueError
            Either input has been replaced since binding.
        """
        if structure is not self._structure or component_library is not self._library:
            raise ValueError(
                "junction references belong to a different snapshot or library"
            )

    def for_term(self, atoms: JunctionTerm) -> JunctionTarget | ReferenceGap:
        """Look up one realized covalent path in either direction.

        Parameters
        ----------
        atoms : JunctionTerm
            Existing atom references in path order.

        Returns
        -------
        JunctionTarget or ReferenceGap
            The applicable reference or the reason it cannot be used.

        Raises
        ------
        ValueError
            The path is not a covalent bond or angle.
        """
        key = _canonical(atoms)
        slot = self._structure.constitution.atom_index
        unresolved_order = False
        for a, b in pairwise(key):
            bond = self._structure.topology.bond_between(slot(a), slot(b))
            if bond is None or not is_covalent_like_relationship(bond):
                raise ValueError("junction term requires a realized covalent path")
            if bond.order is None:
                unresolved_order = True
        if unresolved_order:
            return ReferenceGap.UNRESOLVED_ORDER
        return self._terms.get(key, ReferenceGap.NO_REFERENCE)
