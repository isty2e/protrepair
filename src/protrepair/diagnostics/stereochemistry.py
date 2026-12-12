"""Tetrahedral stereochemistry diagnostics over canonical structures."""

from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from math import isfinite

from typing_extensions import Self

from protrepair.chemistry import (
    ComponentLibrary,
    ResidueTemplate,
    TetrahedralCenterSemantics,
)
from protrepair.chemistry.standard.components import (
    build_standard_component_library,
)
from protrepair.diagnostics.events import ValidationIssue
from protrepair.diagnostics.kinds import IssueSeverity, ValidationIssueKind
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.backbone_availability import unresolved_atom_names
from protrepair.structure.constitution import ResidueRole, ResidueSite
from protrepair.structure.geometry import ResidueGeometry
from protrepair.structure.labels import AtomRef, ResidueId

STEREOCHEMISTRY_DEGENERACY_EPSILON = 1.0e-6
_STANDARD_ALPHA_CARBON_SEMANTICS = TetrahedralCenterSemantics(
    center_atom_name="CA",
    ordered_neighbor_atom_names=("N", "C", "CB"),
    expected_orientation_sign=1,
)


@dataclass(frozen=True, slots=True)
class TetrahedralViolation:
    """A measured center with inverted or degenerate orientation.

    Parameters
    ----------
    residue_id : ResidueId
        Occurrence containing the center.
    component_id : str
        Component on this occurrence.
    center_atom_name : str
        Atom at the origin of the three bond vectors.
    ordered_neighbor_atom_names : tuple[str, str, str]
        Neighbors in the order defining the reference sign.
    expected_orientation_sign : int
        Sign of the expected scalar triple product.
    observed_signed_volume : float
        Scalar triple product in cubic angstroms.
    """

    residue_id: ResidueId
    component_id: str
    center_atom_name: str
    ordered_neighbor_atom_names: tuple[str, str, str]
    expected_orientation_sign: int
    observed_signed_volume: float

    def orientation_label(self) -> str:
        """Return a human-readable orientation label for the observed volume."""

        if abs(self.observed_signed_volume) <= STEREOCHEMISTRY_DEGENERACY_EPSILON:
            return "degenerate"

        if self.observed_signed_volume > 0:
            return "positive"

        return "negative"


@dataclass(frozen=True, slots=True)
class TetrahedralCenterReport:
    """Center observations in residue and reference order.

    Parameters
    ----------
    violations : tuple[TetrahedralViolation, ...]
        Centers that failed the orientation check.
    consistent_centers : tuple[AtomRef, ...]
        Centers with a measured orientation matching the template.
    unassessed_centers : tuple[AtomRef, ...]
        Declared centers missing at least one usable atom, possibly the center itself.
    """

    violations: tuple[TetrahedralViolation, ...]
    consistent_centers: tuple[AtomRef, ...] = ()
    unassessed_centers: tuple[AtomRef, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "violations", tuple(self.violations))
        object.__setattr__(self, "consistent_centers", tuple(self.consistent_centers))
        object.__setattr__(self, "unassessed_centers", tuple(self.unassessed_centers))

    def is_empty(self) -> bool:
        """Return whether no violations were found, even with incomplete coverage."""

        return not self.violations

    @classmethod
    def from_centers(
        cls,
        centers: Iterable[
            tuple[ResidueSite, ResidueGeometry, TetrahedralCenterSemantics]
        ],
    ) -> Self:
        """Check each supplied orientation independently.

        Parameters
        ----------
        centers : iterable of (ResidueSite, ResidueGeometry, TetrahedralCenterSemantics)
            Residue with usable sites only, its coordinates and one expectation.

        Returns
        -------
        Self
            Each applicable center in exactly one of the three collections.
        """
        violations: list[TetrahedralViolation] = []
        consistent: list[AtomRef] = []
        unassessed: list[AtomRef] = []
        for residue, geometry, center in centers:
            ref = AtomRef(residue.residue_id, center.center_atom_name)
            if not residue_has_tetrahedral_center(residue, center):
                unassessed.append(ref)
                continue

            volume = tetrahedral_signed_volume(geometry, center_semantics=center)
            oriented = volume * center.expected_orientation_sign
            if isfinite(volume) and oriented > STEREOCHEMISTRY_DEGENERACY_EPSILON:
                consistent.append(ref)
                continue

            violations.append(
                TetrahedralViolation(
                    residue_id=residue.residue_id,
                    component_id=residue.component_id,
                    center_atom_name=center.center_atom_name,
                    ordered_neighbor_atom_names=center.ordered_neighbor_atom_names,
                    expected_orientation_sign=center.expected_orientation_sign,
                    observed_signed_volume=volume,
                )
            )

        return cls(tuple(violations), tuple(consistent), tuple(unassessed))


@dataclass(frozen=True, slots=True)
class StereochemistryReport(TetrahedralCenterReport):
    """Declared side-chain centers with the workflow's warning projection."""

    def to_issues(self) -> tuple[ValidationIssue, ...]:
        """Project stereochemistry violations into validation issues."""

        return sidechain_warnings(self.violations)

    def correction_refusals(self, reason: str) -> tuple[ValidationIssue, ...]:
        """Keep the evidence for a refused correction in the branch history.

        Parameters
        ----------
        reason : str
            Why the attempted edit could not be retained.

        Returns
        -------
        tuple[ValidationIssue, ...]
            Refusals keyed by the measurements that prompted the attempt.
        """
        refusals = []
        for violation in self.violations:
            warning = _sidechain_warning(violation)
            refusals.append(
                _SidechainCorrectionRefusal(
                    violation=violation,
                    kind=warning.kind,
                    severity=warning.severity,
                    message=f"{warning.message}; {reason}",
                    scope=warning.scope,
                    residue_impacts=warning.residue_impacts,
                )
            )
        return tuple(refusals)


@dataclass(frozen=True, slots=True, kw_only=True)
class _SidechainCorrectionRefusal(ValidationIssue):
    """Bind a correction's explanation to the measurement that prompted it."""

    violation: TetrahedralViolation


def _is_stereochemistry_warning(issue: ValidationIssue) -> bool:
    return (
        issue.kind is ValidationIssueKind.INVALID_STEREOCHEMISTRY and issue.is_warning()
    )


def without_stereochemistry_warnings(
    issues: tuple[ValidationIssue, ...],
) -> tuple[ValidationIssue, ...]:
    """Separate side-chain orientation warnings from other diagnostics.

    Parameters
    ----------
    issues : tuple[ValidationIssue, ...]
        Accumulated diagnostics, possibly from earlier poses.

    Returns
    -------
    tuple[ValidationIssue, ...]
        All other issues in input order, including errors of any kind.
    """
    return tuple(issue for issue in issues if not _is_stereochemistry_warning(issue))


def sidechain_warnings(
    violations: tuple[TetrahedralViolation, ...],
    *,
    history: tuple[ValidationIssue, ...] = (),
) -> tuple[ValidationIssue, ...]:
    """Report each measured side-chain violation once in assessment order.

    Parameters
    ----------
    violations : tuple[TetrahedralViolation, ...]
        Side-chain measurements on the structure being reported.
    history : tuple[ValidationIssue, ...]
        Earlier corrections may explain why a matching violation remains.

    Returns
    -------
    tuple[ValidationIssue, ...]
        Current warnings, retaining the last refusal for an exact match.
    """
    refusals = {
        issue.violation: issue
        for issue in history
        if isinstance(issue, _SidechainCorrectionRefusal)
        and _is_stereochemistry_warning(issue)
    }
    return tuple(
        _sidechain_warning(violation, refusals.get(violation))
        for violation in violations
    )


def _sidechain_warning(
    violation: TetrahedralViolation,
    refusal: _SidechainCorrectionRefusal | None = None,
) -> ValidationIssue:
    return ValidationIssue.for_residue(
        kind=ValidationIssueKind.INVALID_STEREOCHEMISTRY,
        severity=IssueSeverity.WARNING,
        message=refusal.message
        if refusal is not None
        else (
            f"{violation.residue_id.display_token()} has inverted or "
            f"degenerate side-chain stereochemistry at "
            f"{violation.center_atom_name} "
            f"({violation.orientation_label()} orientation observed)"
        ),
        residue_id=violation.residue_id,
        component_id=violation.component_id,
        atom_names=(violation.center_atom_name,),
        provenance_origins=refusal.provenance_origins if refusal is not None else (),
    )


def detect_sidechain_stereochemistry(
    structure: ProteinStructure,
    *,
    component_library: ComponentLibrary,
    residue_ids: Collection[ResidueId] | None = None,
) -> StereochemistryReport:
    """Assess side-chain centers for all or selected canonical polymer residues.

    Selected residue identifiers are deduplicated and evaluated in canonical
    structure order. Missing identifiers and retained non-polymer slots are
    ignored, matching a filtered whole-structure report.
    """

    violations: list[TetrahedralViolation] = []
    consistent: list[AtomRef] = []
    unassessed: list[AtomRef] = []
    for report in residue_stereochemistry_reports(
        structure,
        residues=_polymer_residues(structure, residue_ids),
        component_library=component_library,
    ):
        violations.extend(report.violations)
        consistent.extend(report.consistent_centers)
        unassessed.extend(report.unassessed_centers)

    return StereochemistryReport(
        tuple(violations), tuple(consistent), tuple(unassessed)
    )


def residue_stereochemistry_reports(
    structure: ProteinStructure,
    *,
    residues: Iterable[ResidueSite],
    component_library: ComponentLibrary,
) -> Iterator[StereochemistryReport]:
    """Assess declared centers on the coordinates usable in this branch.

    Parameters
    ----------
    structure : ProteinStructure
        Carrier for the selected sites and their backbone placements.
    residues : Iterable[ResidueSite]
        Polymer sites from the carrier, in evaluation order.
    component_library : ComponentLibrary
        Source of the ordered neighbors for each center.

    Yields
    ------
    StereochemistryReport
        One report per residue with at least one declared center, including
        residues for which no center could be measured.
    """
    for residue in residues:
        template = component_library.get(residue.component_id)
        if template is None or not template.has_tetrahedral_stereochemistry():
            continue

        usable, geometry = _usable_sites_and_geometry(structure, residue)
        yield assess_residue_stereochemistry(
            usable,
            residue_geometry=geometry,
            template=template,
        )


def detect_standard_alpha_carbon_chirality_violations(
    structure: ProteinStructure,
    *,
    residue_ids: Collection[ResidueId],
) -> tuple[ResidueId, ...]:
    """Return selected standard L residues with invalid alpha chirality.

    The fixed ``(N, C, CB)`` ordering expresses geometric handedness rather
    than CIP labels, so CYS follows the same positive-volume convention as
    the other standard L amino acids. GLY and incomplete centers are outside
    this diagnostic.

    Parameters
    ----------
    structure : ProteinStructure
        Canonical structure containing the selected residues.
    residue_ids : Collection[ResidueId]
        Residues to inspect; missing and retained non-polymer identifiers are
        ignored.

    Returns
    -------
    tuple[ResidueId, ...]
        Invalid standard L residues in canonical structure order.
    """

    report = assess_standard_alpha_carbon_chirality(structure, residue_ids=residue_ids)
    return tuple(violation.residue_id for violation in report.violations)


def assess_standard_alpha_carbon_chirality(
    structure: ProteinStructure,
    *,
    residue_ids: Collection[ResidueId] | None = None,
) -> TetrahedralCenterReport:
    """Check standard L alpha centers using the ordered neighbors N, C and CB.

    Parameters
    ----------
    structure : ProteinStructure
        Structure under the current coordinate availability rules.
    residue_ids : Collection[ResidueId] or None
        Polymer residues to inspect, or all when omitted.

    Returns
    -------
    TetrahedralCenterReport
        All qualifying centers, including those with unavailable atoms.
        Glycine and components outside the standard library have no entry.
    """
    standard = build_standard_component_library()
    return TetrahedralCenterReport.from_centers(
        (
            *_usable_sites_and_geometry(structure, residue),
            _STANDARD_ALPHA_CARBON_SEMANTICS,
        )
        for residue in _polymer_residues(structure, residue_ids)
        if standard.normalize_component_id(residue.component_id) != "GLY"
        and standard.has(residue.component_id)
    )


def _usable_sites_and_geometry(
    structure: ProteinStructure, residue: ResidueSite
) -> tuple[ResidueSite, ResidueGeometry]:
    unknown = unresolved_atom_names(structure, residue.residue_id)
    index = structure.constitution.residue_index(residue.residue_id)
    return (
        residue.without_atom_sites(unknown) if unknown else residue,
        structure.residue_geometry(index),
    )


def _polymer_residues(
    structure: ProteinStructure,
    residue_ids: Collection[ResidueId] | None,
) -> Iterator[ResidueSite]:
    """Return selected polymer residues in canonical structure order."""

    constitution = structure.constitution
    if residue_ids is None:
        yield from constitution.iter_residues()
        return

    indexed_residues = []
    for residue_id in frozenset(residue_ids):
        residue = constitution.residue_or_ligand(residue_id)
        if residue is None:
            continue

        residue_index = constitution.residue_index(residue_id)
        if constitution.role_at(residue_index) is not ResidueRole.POLYMER:
            continue

        indexed_residues.append((residue_index, residue))

    indexed_residues.sort(key=lambda indexed_residue: indexed_residue[0])
    for _, residue in indexed_residues:
        yield residue


def assess_residue_stereochemistry(
    residue: ResidueSite,
    *,
    residue_geometry: ResidueGeometry,
    template: ResidueTemplate,
) -> StereochemistryReport:
    """Check each declared center independently on one residue.

    Parameters
    ----------
    residue : ResidueSite
        Sites with usable coordinates on this branch.
    residue_geometry : ResidueGeometry
        Coordinates for the selected residue.
    template : ResidueTemplate
        Expected orientations and ordered neighbor roles.

    Returns
    -------
    StereochemistryReport
        Passing, failing and skipped centers, with no entries for an empty template.
    """

    return StereochemistryReport.from_centers(
        (residue, residue_geometry, center) for center in template.tetrahedral_centers
    )


def residue_has_tetrahedral_center(
    residue: ResidueSite,
    center_semantics: TetrahedralCenterSemantics,
) -> bool:
    """Return whether one residue contains all atoms needed for one center."""

    required_atom_names = (
        center_semantics.center_atom_name,
        *center_semantics.ordered_neighbor_atom_names,
    )
    return all(residue.has_atom_site(atom_name) for atom_name in required_atom_names)


def tetrahedral_signed_volume(
    residue_geometry: ResidueGeometry,
    *,
    center_semantics: TetrahedralCenterSemantics,
) -> float:
    """Return the signed tetrahedral volume for one residue-local center."""

    center = residue_geometry.position(center_semantics.center_atom_name)
    first, second, third = (
        residue_geometry.position(atom_name)
        for atom_name in center_semantics.ordered_neighbor_atom_names
    )
    vector_1 = (
        first.x - center.x,
        first.y - center.y,
        first.z - center.z,
    )
    vector_2 = (
        second.x - center.x,
        second.y - center.y,
        second.z - center.z,
    )
    vector_3 = (
        third.x - center.x,
        third.y - center.y,
        third.z - center.z,
    )
    return (
        vector_1[0] * ((vector_2[1] * vector_3[2]) - (vector_2[2] * vector_3[1]))
        - vector_1[1] * ((vector_2[0] * vector_3[2]) - (vector_2[2] * vector_3[0]))
        + vector_1[2] * ((vector_2[0] * vector_3[1]) - (vector_2[1] * vector_3[0]))
    )
