"""Compare sparse observations of a preparation or coordinate-only trial."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple

from protrepair.chemistry.restraint.template import (
    AngleRestraintTarget,
    BondRestraintTarget,
)
from protrepair.diagnostics.geometry import BondAngleOutlier, BondLengthOutlier
from protrepair.diagnostics.junction_geometry import AtomPair
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.transformer.refinement.observations import ProductEvidence

GeometryFinding = BondLengthOutlier | BondAngleOutlier
GeometryTarget = BondRestraintTarget | AngleRestraintTarget


def geometry_term_names(
    term: GeometryFinding | GeometryTarget,
) -> tuple[str, str] | tuple[str, str, str]:
    """Identify the atoms of a geometry term independently of its limits.

    Parameters
    ----------
    term : GeometryFinding or GeometryTarget
        Reported finding or bound reference.

    Returns
    -------
    tuple of str
        Endpoints in reporting order, with the center between them for angles.
    """
    if isinstance(term, (BondAngleOutlier, AngleRestraintTarget)):
        return term.atom_name_1, term.center_atom_name, term.atom_name_2
    return term.atom_name_1, term.atom_name_2


class GeometryTerm(NamedTuple):
    """A polymer geometry key, independent of a distance or angle window.

    Parameters
    ----------
    residue_id, component_id : ResidueId, str
        Residue occurrence and component on the compared poses.
    names : tuple of str
        Endpoints in canonical order, with the center between them for angles.
    """

    residue_id: ResidueId
    component_id: str
    names: tuple[str, str] | tuple[str, str, str]


def _term(
    residue_id: ResidueId,
    component_id: str,
    names: tuple[str, str] | tuple[str, str, str],
) -> GeometryTerm:
    return GeometryTerm(
        residue_id, component_id, names if names[0] <= names[-1] else names[::-1]
    )


def _finding_term(finding: GeometryFinding) -> GeometryTerm:
    return _term(finding.residue_id, finding.component_id, geometry_term_names(finding))


def _limits(finding: GeometryFinding) -> tuple[float, float, bool]:
    if isinstance(finding, BondAngleOutlier):
        return (
            finding.minimum_angle_degrees,
            finding.maximum_angle_degrees,
            finding.restraint_backed,
        )
    return (
        finding.expected_distance_angstrom,
        finding.tolerance_angstrom,
        finding.restraint_backed,
    )


def grading_key(
    finding: GeometryFinding,
) -> tuple[GeometryTerm, tuple[float, float, bool]]:
    """Match both a physical term and its effective grading rule.

    Parameters
    ----------
    finding : BondLengthOutlier or BondAngleOutlier
        A geometry finding on either snapshot.

    Returns
    -------
    tuple
        Term identity plus numeric limits and reference basis.
    """
    return _finding_term(finding), _limits(finding)


@dataclass(frozen=True, slots=True)
class GeometryChange:
    """One trial finding and all parent findings on its physical term.

    Parameters
    ----------
    term : GeometryTerm
        Residue, component and atom names with canonical outer endpoints.
    prior : tuple of BondLengthOutlier or BondAngleOutlier
        All previous findings, including those with different limits.
    current : BondLengthOutlier, BondAngleOutlier or None
        Trial finding, or None for a parent-only term. Neither an empty
        prior nor an absent current finding establishes a passing grade.
    """

    term: GeometryTerm
    prior: tuple[GeometryFinding, ...]
    current: GeometryFinding | None

    @property
    def comparable(self) -> GeometryFinding | None:
        """Return the last prior finding with the same limits and grading basis."""
        if self.current is None:
            return None
        limits = _limits(self.current)
        return next(
            (old for old in reversed(self.prior) if _limits(old) == limits), None
        )


class ContactChange(NamedTuple):
    """One pair in the union of the sparse contact reports.

    Parameters
    ----------
    pair : AtomPair
        Ordered endpoints.
    before, after : float or None
        Overlap depth in angstroms. None denotes no reported hit on that side.
    """

    pair: AtomPair
    before: float | None
    after: float | None


@dataclass(frozen=True, slots=True)
class ProductTransitionFacts:
    """Repeatable queries over two observations of the same product domain.

    Parameters
    ----------
    before, after : ProductEvidence
        Parent and trial with matching observation paths. The caller
        establishes continuity of retained sites before comparing them.

    Raises
    ------
    ValueError
        Only one observation delegates coverage checks to the caller.
    """

    before: ProductEvidence
    after: ProductEvidence

    def __post_init__(self) -> None:
        if (self.before.coverage is None) != (self.after.coverage is None):
            raise ValueError("cannot compare recorded and omitted geometry coverage")

    @property
    def lost_centers(self) -> frozenset[AtomRef]:
        """Previously assessed stereocenters not assessed on the trial."""
        return self.before.assessed - self.after.assessed

    @property
    def new_violations(self) -> frozenset[AtomRef]:
        """Stereocenters with a newly reported violation."""
        return self.after.violations - self.before.violations

    @property
    def newly_unavailable(self) -> frozenset[AtomRef]:
        """Sites that became unavailable to the contact search."""
        return self.after.unavailable - self.before.unavailable

    def lost_measurements(self) -> Iterator[tuple[GeometryTerm, GeometryTarget]]:
        """Find previous reference measurements absent under that exact target.

        Yields
        ------
        tuple of GeometryTerm and GeometryTarget
            Term and old target in parent order. Skip delegated coverage.
            Reverse the two snapshots to query gains.
        """
        if self.before.coverage is None or self.after.coverage is None:
            return
        current = {row.residue_id: row for row in self.after.coverage}
        for row in self.before.coverage:
            other = current.get(row.residue_id)
            measured = (
                other.measured_targets
                if other and other.component_id == row.component_id
                else ()
            )
            if not row.measured_targets or row.measured_targets == measured:
                continue
            remaining = set(measured)
            for target in row.measured_targets:
                if target not in remaining:
                    yield (
                        _term(
                            row.residue_id,
                            row.component_id,
                            geometry_term_names(target),
                        ),
                        target,
                    )

    def contacts(self, *, changed_depths_only: bool = False) -> Iterator[ContactChange]:
        """Compare reported clashes without rereading positions or inferring clearance.

        Parameters
        ----------
        changed_depths_only : bool
            Omit identical reported depths, regardless of distance or eligibility.

        Yields
        ------
        ContactChange
            Trial pairs in report order, then parent-only pairs. Use
            each snapshot's contact_geometry for endpoint evidence.
        """
        before, after = self.before.overlaps, self.after.overlaps
        unmatched = len(before)
        for pair, depth in after.items():
            old = before.get(pair)
            if old is not None:
                unmatched -= 1
            if not changed_depths_only or depth != old:
                yield ContactChange(pair, old, depth)
        if not unmatched:
            return
        for pair, depth in before.items():
            if pair not in after:
                yield ContactChange(pair, depth, None)

    def geometry(self) -> Iterator[GeometryChange]:
        """Match physical terms before comparing grading limits.

        Yields
        ------
        GeometryChange
            One row per trial outlier, followed by terms reported only
            on the parent, within each family. Query the snapshots for
            raw measurements and bound targets only when needed.
        """
        before, after = self.before.geometry, self.after.geometry
        for parent, trial in (
            (before.bond_angle_outliers, after.bond_angle_outliers),
            (before.bond_length_outliers, after.bond_length_outliers),
        ):
            if not parent and not trial:
                continue
            previous: dict[GeometryTerm, list[GeometryFinding]] = defaultdict(list)
            for old in parent:
                previous[_finding_term(old)].append(old)
            reported: set[GeometryTerm] = set()
            for finding in trial:
                key = _finding_term(finding)
                reported.add(key)
                yield GeometryChange(key, tuple(previous.get(key, ())), finding)
            for key, findings in previous.items():
                if key not in reported:
                    yield GeometryChange(key, tuple(findings), None)
