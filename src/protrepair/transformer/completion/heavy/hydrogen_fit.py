"""Fit a newly built branch to retained hydrogen directions."""

from collections.abc import Iterator
from dataclasses import replace
from itertools import pairwise
from math import acos, atan2, cos, hypot, radians, remainder, tau

import numpy as np

from protrepair.chemistry.component.template import ResidueTemplate
from protrepair.geometry.placement_vector import normalized_vector_or_none
from protrepair.geometry.rotation import AxisRotation
from protrepair.transformer.completion.shared.domain import CompletionResiduePayload
from protrepair.transformer.completion.shared.peptide_attachment import (
    XH_ANGLE_TOLERANCE_DEGREES,
    HydrogenFrame,
    RetainedHydrogenConstraints,
)


def _terminal_branch(
    template: ResidueTemplate, parent: str, tips: set[str]
) -> frozenset[str]:
    """Follow every heavy arm beyond the pivot, including ring closures."""
    graph = template.definition
    heavy = frozenset(template.expected_polymer_heavy_atom_names())
    branch: set[str] = set()
    pending = tips.copy()
    while pending:
        atom = pending.pop()
        branch.add(atom)
        pending.update((graph.bonded_atom_names(atom) & heavy) - branch - {parent})
    return frozenset(branch)


def _turns(
    residue: CompletionResiduePayload,
    frame: HydrogenFrame,
    anchor: str,
    tips: set[str],
    directions: tuple[str, ...],
) -> Iterator[float]:
    """Solve the H-X-Y angle bounds along the rotation circle, in radians."""
    if frame.angle_degrees is None:
        return
    center = residue.position(frame.parent).to_array()
    axis = normalized_vector_or_none(residue.position(anchor).to_array() - center)
    if axis is None:
        return

    boundaries = {0.0}
    ideal = set()
    for name in frame.hydrogens:
        h = normalized_vector_or_none(residue.position(name).to_array() - center)
        if h is None:
            return
        for tip in sorted(tips):
            y = normalized_vector_or_none(residue.position(tip).to_array() - center)
            if y is None:
                return
            # Row-vector rotation: h dot R(t)y = offset + a cos(t) + b sin(t).
            offset = float((h @ axis) * (axis @ y))
            a = float(h @ y) - offset
            b = float(h @ np.cross(y, axis))
            amplitude = hypot(a, b)
            if not amplitude:
                continue
            phase = atan2(b, a)
            for delta in (0.0, -XH_ANGLE_TOLERANCE_DEGREES, XH_ANGLE_TOLERANCE_DEGREES):
                # Every fixed arm cuts the feasible intervals. Only a supported
                # direction can also propose the ideal angle inside an interval.
                if delta == 0 and name not in directions:
                    continue
                ratio = (cos(radians(frame.angle_degrees + delta)) - offset) / amplitude
                if abs(ratio) > 1:
                    continue
                width = acos(ratio)
                roots = {(phase - width) % tau, (phase + width) % tau}
                (ideal if delta == 0 else boundaries).update(roots)

    # Each open interval has a constant set of satisfied inequalities.
    cuts = sorted(boundaries) + [tau]
    midpoints = {(a + b) / 2 for a, b in pairwise(cuts)}
    for angles in (ideal, midpoints - ideal):
        yield from sorted(
            (remainder(t, tau) for t in angles), key=lambda t: (abs(t), t)
        )


def hydrogen_guided_placements(
    template: ResidueTemplate,
    residue: CompletionResiduePayload,
    constraints: RetainedHydrogenConstraints,
) -> Iterator[CompletionResiduePayload]:
    """Turn only a complete new branch with one fixed heavy attachment.

    Parameters
    ----------
    template : ResidueTemplate
        Bond graph including the missing branch.
    residue : CompletionResiduePayload
        Assembled seed with all retained atoms present.
    constraints : RetainedHydrogenConstraints
        Hydrogen geometry bound to this inventory.

    Yields
    ------
    CompletionResiduePayload
        Alternative coordinates requiring the usual placement checks.
    """
    if constraints.uncertain is not None or len(constraints.frames) != 1:
        return
    frame = constraints.frames[0]
    parent = frame.parent
    tips = set(frame.arms).intersection(constraints.trial_atoms)
    fixed = set(frame.arms).difference(tips, frame.hydrogens)
    if (
        not tips
        or parent in constraints.trial_atoms
        or len(fixed) != 1
        or residue.atom_site(parent).element != "C"
        or frame.angle_degrees is None
        or any(
            bond.order != 1 or bond.aromatic
            for bond in template.definition.bonds
            if parent in (bond.atom_name_1, bond.atom_name_2)
        )
    ):
        return
    anchor = fixed.pop()
    branch = _terminal_branch(template, parent, tips)
    observed_frame = replace(frame, arms=(anchor, *frame.hydrogens))
    directions = constraints.direction_names(frame)
    if (
        not directions
        or not branch <= constraints.trial_atoms
        or len(frame.arms) > 4
        or any(constraints.unavailable(residue, n) for n in (anchor, parent, *branch))
        or observed_frame.conflict(residue, positions=constraints.positions) is not None
    ):
        return
    names = sorted(branch)
    center = residue.position(parent)
    rotation = AxisRotation.from_points(center, residue.position(anchor))
    for turn in _turns(residue, frame, anchor, tips, directions):
        positions = rotation.rotate_points(
            (residue.position(name) for name in names),
            origin=center,
            theta_radians=turn,
        )
        geometry = residue.residue_geometry.with_atom_geometries(
            (name, residue.atom_geometry(name).with_position(point))
            for name, point in zip(names, positions, strict=True)
        )
        yield replace(residue, residue_geometry=geometry)
