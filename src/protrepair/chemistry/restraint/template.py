"""Canonical geometry-restraint templates for residue-level diagnostics."""

from dataclasses import dataclass, replace
from math import isfinite

from protrepair.chemistry.microstate.graph import MicrostateGraph


def restraint_half_width(
    esd: float | None, *, multiplier: float, minimum: float
) -> float | None:
    """Scale a reported uncertainty using the caller's window policy.

    Parameters
    ----------
    esd : float or None
        The target's estimated standard deviation, if supplied.
    multiplier : float
        Number of standard deviations on either side of the target.
    minimum : float
        Lower bound on the half-width in the same units as the ESD.

    Returns
    -------
    float or None
        The half-width, or None when the target has no uncertainty estimate.
    """
    return None if esd is None else max(minimum, multiplier * esd)


@dataclass(frozen=True, slots=True)
class BondRestraintTarget:
    """Expected bond-length target for one residue-local atom pair."""

    atom_name_1: str
    atom_name_2: str
    target_distance_angstrom: float
    esd_angstrom: float | None = None

    def __post_init__(self) -> None:
        atom_name_1 = self.atom_name_1.strip().upper()
        atom_name_2 = self.atom_name_2.strip().upper()
        if not atom_name_1 or not atom_name_2:
            raise ValueError("bond-restraint atom names must not be blank")

        if self.target_distance_angstrom <= 0.0:
            raise ValueError("bond-restraint distance must be positive")

        if self.esd_angstrom is not None and (
            not isfinite(self.esd_angstrom) or self.esd_angstrom <= 0.0
        ):
            raise ValueError(
                "bond-restraint esd must be finite and positive when provided"
            )

        object.__setattr__(self, "atom_name_1", atom_name_1)
        object.__setattr__(self, "atom_name_2", atom_name_2)

    def matches(self, atom_name_1: str, atom_name_2: str) -> bool:
        """Return whether this target matches one unordered atom-name pair."""

        left = atom_name_1.strip().upper()
        right = atom_name_2.strip().upper()
        return {left, right} == {self.atom_name_1, self.atom_name_2}


@dataclass(frozen=True, slots=True)
class AngleRestraintTarget:
    """Expected bond-angle target for one residue-local atom triplet."""

    atom_name_1: str
    center_atom_name: str
    atom_name_2: str
    target_angle_degrees: float
    esd_degrees: float | None = None

    def __post_init__(self) -> None:
        atom_name_1 = self.atom_name_1.strip().upper()
        center_atom_name = self.center_atom_name.strip().upper()
        atom_name_2 = self.atom_name_2.strip().upper()
        if not atom_name_1 or not center_atom_name or not atom_name_2:
            raise ValueError("angle-restraint atom names must not be blank")

        if len({atom_name_1, center_atom_name, atom_name_2}) != 3:
            raise ValueError("angle-restraint atom names must be unique")

        if not 0.0 < self.target_angle_degrees <= 180.0:
            raise ValueError("angle-restraint target must be between 0 and 180")

        if self.esd_degrees is not None and (
            not isfinite(self.esd_degrees) or self.esd_degrees <= 0.0
        ):
            raise ValueError(
                "angle-restraint esd must be finite and positive when provided"
            )

        object.__setattr__(self, "atom_name_1", atom_name_1)
        object.__setattr__(self, "center_atom_name", center_atom_name)
        object.__setattr__(self, "atom_name_2", atom_name_2)

    def canonical_triplet(self) -> tuple[str, str, str]:
        """Return the center followed by the unordered endpoints in sorted order.

        Returns
        -------
        tuple[str, str, str]
            Canonical identity for angle matching, independent of target values.
        """
        left, right = sorted((self.atom_name_1, self.atom_name_2))
        return self.center_atom_name, left, right

    def matches(
        self,
        *,
        atom_name_1: str,
        center_atom_name: str,
        atom_name_2: str,
    ) -> bool:
        """Return whether this target matches one residue-local angle."""

        normalized_center = center_atom_name.strip().upper()
        if normalized_center != self.center_atom_name:
            return False

        left = atom_name_1.strip().upper()
        right = atom_name_2.strip().upper()
        left, right = sorted((left, right))
        return self.canonical_triplet() == (normalized_center, left, right)


@dataclass(frozen=True, slots=True)
class ChiralityRestraintTarget:
    """Expected tetrahedral orientation target for one residue-local center."""

    center_atom_name: str
    ordered_neighbor_atom_names: tuple[str, str, str]
    expected_orientation_sign: int

    def __post_init__(self) -> None:
        center_atom_name = self.center_atom_name.strip().upper()
        ordered_neighbor_atom_names = tuple(
            atom_name.strip().upper() for atom_name in self.ordered_neighbor_atom_names
        )
        if not center_atom_name:
            raise ValueError("chirality-restraint center atom name must not be blank")

        if len(ordered_neighbor_atom_names) != 3:
            raise ValueError(
                "chirality-restraint centers require exactly three neighbors"
            )

        if len(set(ordered_neighbor_atom_names)) != 3:
            raise ValueError("chirality-restraint neighbors must be unique")

        if any(not atom_name for atom_name in ordered_neighbor_atom_names):
            raise ValueError("chirality-restraint neighbors must not be blank")

        if self.expected_orientation_sign not in (-1, 1):
            raise ValueError("chirality-restraint expected sign must be -1 or 1")

        object.__setattr__(self, "center_atom_name", center_atom_name)
        object.__setattr__(
            self,
            "ordered_neighbor_atom_names",
            ordered_neighbor_atom_names,
        )


@dataclass(frozen=True, slots=True)
class PlaneRestraintTarget:
    """Expected planar heavy-atom set for one residue-local conjugated system."""

    atom_names: tuple[str, ...]

    def __post_init__(self) -> None:
        atom_names = tuple(atom_name.strip().upper() for atom_name in self.atom_names)
        if len(atom_names) < 4:
            raise ValueError("plane-restraint targets require at least four atoms")

        if len(atom_names) != len(set(atom_names)):
            raise ValueError("plane-restraint atom names must be unique")

        if any(not atom_name for atom_name in atom_names):
            raise ValueError("plane-restraint atom names must not be blank")

        object.__setattr__(self, "atom_names", atom_names)


@dataclass(frozen=True, slots=True)
class SidechainRestraintVariant:
    """Own conditional targets for one standard sidechain protonation state.

    Parameters
    ----------
    graph : MicrostateGraph
        Reference chemical site; equivalent resonance forms share its targets.
    bond_targets : tuple[BondRestraintTarget, ...]
        State-dependent distances in angstroms.
    angle_targets : tuple[AngleRestraintTarget, ...]
        State-dependent angles in degrees.

    Raises
    ------
    TypeError
        The reference graph is not a canonical microstate graph.
    """

    graph: MicrostateGraph
    bond_targets: tuple[BondRestraintTarget, ...]
    angle_targets: tuple[AngleRestraintTarget, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.graph, MicrostateGraph):
            raise TypeError("sidechain restraint variants require a canonical graph")
        object.__setattr__(self, "bond_targets", tuple(self.bond_targets))
        object.__setattr__(self, "angle_targets", tuple(self.angle_targets))

    def matches(self, graph: MicrostateGraph) -> bool:
        """Match one chemical site and protonation state, not its Kekule form.

        Parameters
        ----------
        graph : MicrostateGraph
            Current supported chemical site.

        Returns
        -------
        bool
            Whether atom identity, boundary valence, skeleton and protonation agree.
        """
        return (
            self.graph.protonation_key() == graph.protonation_key()
            and tuple((a.name, a.element, a.boundary_order) for a in self.graph.atoms)
            == tuple((a.name, a.element, a.boundary_order) for a in graph.atoms)
            and tuple((b.atom_name_1, b.atom_name_2) for b in self.graph.bonds)
            == tuple((b.atom_name_1, b.atom_name_2) for b in graph.bonds)
        )


@dataclass(frozen=True, slots=True)
class ResidueRestraintTemplate:
    """Canonical static and conditional geometry targets for one residue.

    Parameters
    ----------
    component_id : str
        Canonical dictionary identity.
    bond_targets : tuple[BondRestraintTarget, ...]
        Static distances; explicit entries supersede matching variant targets.
    angle_targets : tuple[AngleRestraintTarget, ...]
        Static angles with the same precedence.
    chirality_targets : tuple[ChiralityRestraintTarget, ...]
        State-independent stereochemical orientation targets.
    plane_targets : tuple[PlaneRestraintTarget, ...]
        State-independent planar groups.
    sidechain_variants : tuple[SidechainRestraintVariant, ...]
        Conditional targets, selected only after binding chemical evidence.

    Raises
    ------
    ValueError
        Component identity is blank or two variants describe the same state.
    TypeError
        A conditional variant has a noncanonical type.
    """

    component_id: str
    bond_targets: tuple[BondRestraintTarget, ...]
    angle_targets: tuple[AngleRestraintTarget, ...]
    chirality_targets: tuple[ChiralityRestraintTarget, ...] = ()
    plane_targets: tuple[PlaneRestraintTarget, ...] = ()
    sidechain_variants: tuple[SidechainRestraintVariant, ...] = ()

    def __post_init__(self) -> None:
        component_id = self.component_id.strip().upper()
        if not component_id:
            raise ValueError("restraint template component id must not be blank")

        object.__setattr__(self, "component_id", component_id)
        object.__setattr__(self, "bond_targets", tuple(self.bond_targets))
        object.__setattr__(self, "angle_targets", tuple(self.angle_targets))
        object.__setattr__(self, "chirality_targets", tuple(self.chirality_targets))
        object.__setattr__(self, "plane_targets", tuple(self.plane_targets))
        variants = tuple(self.sidechain_variants)
        for index, variant in enumerate(variants):
            if not isinstance(variant, SidechainRestraintVariant):
                raise TypeError("sidechain restraints require canonical variants")
            if any(previous.matches(variant.graph) for previous in variants[:index]):
                raise ValueError("sidechain restraint states must not repeat")
        object.__setattr__(self, "sidechain_variants", variants)

    def resolve_sidechain_graph(
        self, graph: MicrostateGraph | None
    ) -> tuple["ResidueRestraintTemplate", frozenset[str]]:
        """Resolve conditional targets without overriding explicit static targets.

        Parameters
        ----------
        graph : MicrostateGraph or None
            Supported current heavy chemistry, or None when unresolved/inapplicable.

        Returns
        -------
        tuple
            Flat targets and atoms covered by unresolved conditional targets.
        """
        if not self.sidechain_variants:
            return self, frozenset()
        variant = next(
            (
                v
                for v in self.sidechain_variants
                if graph is not None and v.matches(graph)
            ),
            None,
        )
        bonds = self.bond_targets
        angles = self.angle_targets
        unresolved: frozenset[str] = frozenset()
        if variant is not None:
            bonds += tuple(
                t
                for t in variant.bond_targets
                if self.bond_target(t.atom_name_1, t.atom_name_2) is None
            )
            angles += tuple(
                t
                for t in variant.angle_targets
                if not any(
                    s.matches(
                        atom_name_1=t.atom_name_1,
                        center_atom_name=t.center_atom_name,
                        atom_name_2=t.atom_name_2,
                    )
                    for s in angles
                )
            )
        else:
            unresolved = frozenset(
                name
                for alternative in self.sidechain_variants
                for names in (
                    *((t.atom_name_1, t.atom_name_2) for t in alternative.bond_targets),
                    *(t.canonical_triplet() for t in alternative.angle_targets),
                )
                for name in names
            )
        return (
            replace(
                self, bond_targets=bonds, angle_targets=angles, sidechain_variants=()
            ),
            unresolved,
        )

    def bond_target(
        self,
        atom_name_1: str,
        atom_name_2: str,
    ) -> BondRestraintTarget | None:
        """Return the target for one unordered bond pair if present."""

        for target in self.bond_targets:
            if target.matches(atom_name_1, atom_name_2):
                return target

        return None

    def angle_targets_for_center(
        self,
        center_atom_name: str,
    ) -> tuple[AngleRestraintTarget, ...]:
        """Return all angle targets centered on one atom name."""

        normalized_center = center_atom_name.strip().upper()
        return tuple(
            target
            for target in self.angle_targets
            if target.center_atom_name == normalized_center
        )
