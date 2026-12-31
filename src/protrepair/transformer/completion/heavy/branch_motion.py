"""Internal coordinates for a missing tree with a retained tetrahedral H."""

from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np
from numpy.typing import NDArray

from protrepair.chemistry import ResidueTemplate
from protrepair.chemistry.restraint.template import ResidueRestraintTemplate
from protrepair.geometry import Vec3
from protrepair.structure import AtomRef, ProteinStructure, ResidueId
from protrepair.transformer.completion.shared.domain import CompletionResiduePayload
from protrepair.transformer.completion.shared.peptide_attachment import (
    XH_ANGLE_TOLERANCE_DEGREES,
    XH_LENGTH,
    HydrogenFrame,
    RetainedHydrogenConstraints,
)

_Float = NDArray[np.float64]


def _unit(v: _Float) -> _Float:
    # A degenerate trial has no direction and must fail the frame check.
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _rotate(x: _Float, origin: _Float, axis: _Float, degrees: _Float) -> _Float:
    """Rotate (pose, atom, xyz) rows around a common unit axis."""
    v = x - origin
    a = np.deg2rad(degrees[:, None, None])
    return (
        origin
        + v * np.cos(a)
        + np.cross(axis, v) * np.sin(a)
        + np.sum(v * axis, axis=-1, keepdims=True) * axis * (1 - np.cos(a))
    )


@dataclass(frozen=True, slots=True)
class BranchFrame:
    """One fixed parent whose retained isotope depends on a newly added arm.

    Attributes
    ----------
    residue_id : ResidueId
        Occurrence in the preparation input.
    frame : HydrogenFrame
        Parent and all heavy and hydrogen neighbors after completion.
    anchor : str
        Fixed heavy atom defining the root rotation axis.
    heavy : tuple of str
        Newly placed heavy atoms of the branch.
    isotope : str
        Supplied H/D/T atom with zero occupancy.
    angle : float
        Known parent angle in degrees.
    """

    residue_id: ResidueId
    frame: HydrogenFrame
    anchor: str
    heavy: tuple[str, ...]
    isotope: str
    angle: float

    @classmethod
    def bind(
        cls,
        source: ProteinStructure,
        seed: CompletionResiduePayload,
        constraints: RetainedHydrogenConstraints,
        *,
        placeholders: frozenset[str],
    ) -> "BranchFrame | None":
        """Require a complete, unambiguous frame without reading the placeholder."""
        if constraints.uncertain or len(constraints.frames) != 1:
            return None
        f = constraints.frames[0]
        new = constraints.trial_atoms
        zero = tuple(n for n in f.hydrogens if n in placeholders)
        fixed = set(f.arms).difference(new, f.hydrogens)
        if (
            len(zero) != 1
            or len(fixed) != 1
            or len(f.arms) != 4
            or f.angle_degrees is None
            or seed.atom_site(f.parent).element != "C"
            or f.parent in new
            or new.isdisjoint(f.arms)
            or not f.has_only_local_single_bonds(source, seed)
            or any(
                constraints.unavailable(seed, n)
                for n in (f.parent, *f.arms, *new)
                if n not in zero
            )
        ):
            return None
        retained = tuple(n for n in f.hydrogens if n not in zero)
        anchor = fixed.pop()
        fixed_frame = replace(f, hydrogens=retained, arms=(anchor, *retained))
        # The fourth vertex uses every retained arm, unlike a fixed-H turn.
        if constraints.direction_names(fixed_frame) != retained or fixed_frame.conflict(
            seed, positions=constraints.positions
        ):
            return None
        return cls(
            seed.residue_id, f, anchor, tuple(sorted(new)), zero[0], f.angle_degrees
        )

    @property
    def arms(self) -> tuple[str, ...]:
        """The three directions that determine the fourth vertex."""
        return tuple(n for n in self.frame.arms if n != self.isotope)

    def initial_position(self, seed: CompletionResiduePayload) -> Vec3:
        """Position the isotope for provisional assembly of the other H."""
        root = seed.position(self.frame.parent).to_array()
        arms = np.stack([seed.position(n).to_array() - root for n in self.arms])
        return Vec3.from_iterable(
            root - XH_LENGTH["C"] * _unit(_unit(arms).sum(axis=0))
        )


@dataclass(frozen=True, slots=True)
class _Pivot:
    parent: str
    center: str
    distal: tuple[int, ...]
    riders: tuple[int, ...]
    # One downstream arm: index, initial angle, restraint target and ESD in degrees.
    bend: tuple[int, float, float, float] | None


class UnsupportedBranch(ValueError):
    """An attachment cannot be represented as a rotatable tree."""


class BranchMotion:
    """Predict poses of a singly attached tree for search only.

    Parameters
    ----------
    branch : BranchFrame
        Input identities and the editable subtree.
    seed : CompletionResiduePayload
        Provisional assembled residue with hydrogens.
    template : ResidueTemplate
        Defines heavy connectivity and rotatable single bonds.
    restraints : ResidueRestraintTemplate or None
        Applicable angle targets. Without them only torsions can vary.
    riders : dict
        Generated hydrogens indexed by name with their parent names.

    Raises
    ------
    UnsupportedBranch
        The branch is disconnected, ring-closing or has an unsupported pivot.
    """

    def __init__(
        self,
        branch: BranchFrame,
        seed: CompletionResiduePayload,
        template: ResidueTemplate,
        restraints: ResidueRestraintTemplate | None,
        riders: dict[str, str],
    ) -> None:
        self.branch = branch
        self.names = (*branch.heavy, *sorted(riders), branch.isotope)
        self.refs = tuple(AtomRef(branch.residue_id, n) for n in self.names)
        self.points = {n: seed.position(n).to_array() for n in seed.atom_names()}
        self.base = np.stack([self.points[n] for n in self.names])
        root = branch.frame.parent
        self.center = self.points[root]
        graph = template.definition
        seen = set()
        pivots = []
        distances = {root: 0.0}

        def visit(parent: str, name: str) -> list[int]:
            if name in seen:
                raise UnsupportedBranch("branch closes a ring")
            seen.add(name)
            neighbors = graph.bonded_atom_names(name) - {parent}
            children = sorted(neighbors.intersection(branch.heavy))
            if name != root and any(
                seed.has_atom(n)
                and not seed.atom_site(n).is_hydrogen()
                and n not in children
                for n in neighbors
            ):
                raise UnsupportedBranch("branch has another heavy attachment")
            local = tuple(self.names.index(n) for n, p in riders.items() if p == name)
            distal = []
            for child in children:
                distances[child] = distances[name] + float(
                    np.linalg.norm(self.points[child] - self.points[name])
                )
                distal.extend(visit(name, child))
            if children:
                edge = next(
                    (
                        b
                        for b in graph.bonds
                        if {b.atom_name_1, b.atom_name_2} == {parent, name}
                    ),
                    None,
                )
                if edge is None or edge.order != 1 or edge.aromatic:
                    raise UnsupportedBranch("branch pivot is not a single bond")
                bend = None
                if (
                    restraints is not None
                    and len(children) == 1
                    and (name == root or len(local) == 2)
                ):
                    tip = children[0]
                    terms = [
                        a
                        for a in restraints.angle_targets_for_center(name)
                        if {a.atom_name_1, a.atom_name_2} == {parent, tip}
                    ]
                    if (
                        len(terms) == 1
                        and (sd := terms[0].esd_degrees) is not None
                        and sd > 0
                    ):
                        a = _unit(self.points[parent] - self.points[name])
                        b = _unit(self.points[tip] - self.points[name])
                        initial = float(np.rad2deg(np.arccos(np.clip(a @ b, -1, 1))))
                        bend = (
                            self.names.index(tip),
                            initial,
                            terms[0].target_angle_degrees,
                            sd,
                        )
                pivots.append(_Pivot(parent, name, tuple(distal), local, bend))
            return (
                distal
                + list(local)
                + ([] if name == root else [self.names.index(name)])
            )

        visit(branch.anchor, root)
        if seen != {root, *branch.heavy}:
            raise UnsupportedBranch("branch has disconnected atoms")
        for h, parent in riders.items():
            distances[h] = distances[parent] + float(
                np.linalg.norm(self.points[h] - self.points[parent])
            )
        distances[branch.isotope] = XH_LENGTH["C"]
        self.reach = np.array([distances[n] for n in self.names])
        self.pivots = tuple(reversed(pivots))
        self.turns = len(pivots)
        self.seed = np.array(
            [0.0] * self.turns
            + [(p.bend[1] - p.bend[2]) / p.bend[3] for p in self.pivots if p.bend]
        )
        self._arms = tuple(
            self.names.index(n) if n in self.names else self.points[n]
            for n in branch.arms
        )

    def pose(
        self, q: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Generate poses without using the input isotope coordinates.

        Parameters
        ----------
        q : ndarray
            One row per trial, torsion offsets in degrees then angles in ESD units.

        Returns
        -------
        tuple
            XYZ by (trial, atom, axis) and angle slack in degrees by (trial, term).
        """
        x = np.broadcast_to(self.base, (len(q), *self.base.shape)).copy()
        k = q.shape[1]
        # Tip first, so each remaining pivot is still in its original frame.
        for j in reversed(range(self.turns)):
            p = self.pivots[j]
            origin = self.points[p.center]
            back = self.points[p.parent] - origin
            if p.bend:
                k -= 1
                tip, initial, target, sd = p.bend
                axis = _unit(np.cross(back, self.base[tip] - origin))
                delta = q[:, k] * sd + target - initial
                x[:, p.distal] = _rotate(x[:, p.distal], origin, axis, delta)
                if p.riders:
                    # The bisector carries the pair during search. The H builder
                    # recomputes exact coordinates before any admission decision.
                    x[:, p.riders] = _rotate(x[:, p.riders], origin, axis, delta / 2)
            moving = p.distal + p.riders
            x[:, moving] = _rotate(x[:, moving], origin, _unit(-back), q[:, j])

        arms = [
            _unit((x[:, i] if isinstance(i, int) else i) - self.center)
            for i in self._arms
        ]
        h = -_unit(arms[0] + arms[1] + arms[2])
        x[:, -1] = self.center + XH_LENGTH["C"] * h
        cosines = [np.sum(a * h, axis=-1) for a in arms]
        for i, j in combinations(range(3), 2):
            if self.branch.anchor not in (
                self.branch.arms[i],
                self.branch.arms[j],
            ) and (isinstance(self._arms[i], int) != isinstance(self._arms[j], int)):
                cosines.append(np.sum(arms[i] * arms[j], axis=-1))
        angles = np.rad2deg(np.arccos(np.clip(np.column_stack(cosines), -1, 1)))
        return x, XH_ANGLE_TOLERANCE_DEGREES - np.abs(angles - self.branch.angle)
