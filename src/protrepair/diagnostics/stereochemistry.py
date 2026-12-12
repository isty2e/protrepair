"""Tetrahedral stereochemistry diagnostics over canonical structures."""

from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from math import isfinite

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
from protrepair.structure.slots import ResidueIndex

STEREOCHEMISTRY_DEGENERACY_EPSILON = 1.0e-6
_STANDARD_ALPHA_CARBON_SEMANTICS = TetrahedralCenterSemantics(
    center_atom_name="CA",
    ordered_neighbor_atom_names=("N", "C", "CB"),
    expected_orientation_sign=1,
)


@dataclass(frozen=True, slots=True)
class SidechainStereochemistryViolation:
    """One violated tetrahedral side-chain stereochemistry expectation."""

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
class StereochemistryReport:
    """Side-chain center observations in residue and template order.

    Parameters
    ----------
    violations : tuple[SidechainStereochemistryViolation, ...]
        Centers that failed the template orientation check.
    consistent_centers : tuple[AtomRef, ...]
        Centers with a measured orientation matching the template.
    unassessed_centers : tuple[AtomRef, ...]
        Declared centers missing at least one usable atom, possibly the center itself.
    """

    violations: tuple[SidechainStereochemistryViolation, ...]
    consistent_centers: tuple[AtomRef, ...] = ()
    unassessed_centers: tuple[AtomRef, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "violations", tuple(self.violations))
        object.__setattr__(self, "consistent_centers", tuple(self.consistent_centers))
        object.__setattr__(self, "unassessed_centers", tuple(self.unassessed_centers))

    def is_empty(self) -> bool:
        """Return whether no violations were found, even with incomplete coverage."""

        return not self.violations

    def to_issues(self) -> tuple[ValidationIssue, ...]:
        """Project stereochemistry violations into validation issues."""

        return tuple(
            ValidationIssue.for_residue(
                kind=ValidationIssueKind.INVALID_STEREOCHEMISTRY,
                severity=IssueSeverity.WARNING,
                message=(
                    f"{violation.residue_id.display_token()} has inverted or "
                    f"degenerate side-chain stereochemistry at "
                    f"{violation.center_atom_name} "
                    f"({violation.orientation_label()} orientation observed)"
                ),
                residue_id=violation.residue_id,
            )
            for violation in self.violations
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

    violations: list[SidechainStereochemistryViolation] = []
    consistent: list[AtomRef] = []
    unassessed: list[AtomRef] = []
    residues = (
        structure.constitution.iter_residues()
        if residue_ids is None
        else (
            residue
            for _, residue in _focused_polymer_residue_entries(structure, residue_ids)
        )
    )
    for report in residue_stereochemistry_reports(
        structure, residues=residues, component_library=component_library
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

        unknown = unresolved_atom_names(structure, residue.residue_id)
        residue_index = structure.constitution.residue_index(residue.residue_id)
        yield assess_residue_stereochemistry(
            residue.without_atom_sites(unknown) if unknown else residue,
            residue_geometry=structure.residue_geometry(residue_index),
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

    standard_component_library = build_standard_component_library()
    violations: list[ResidueId] = []
    for residue_index, residue in _focused_polymer_residue_entries(
        structure,
        residue_ids,
    ):
        component_id = standard_component_library.normalize_component_id(
            residue.component_id
        )
        unknown = unresolved_atom_names(structure, residue.residue_id)
        if unknown:
            residue = residue.without_atom_sites(unknown)
        if (
            component_id == "GLY"
            or not standard_component_library.has(component_id)
            or not residue_has_tetrahedral_center(
                residue,
                _STANDARD_ALPHA_CARBON_SEMANTICS,
            )
        ):
            continue

        signed_volume = tetrahedral_signed_volume(
            structure.residue_geometry(residue_index),
            center_semantics=_STANDARD_ALPHA_CARBON_SEMANTICS,
        )
        if (
            not isfinite(signed_volume)
            or signed_volume <= STEREOCHEMISTRY_DEGENERACY_EPSILON
        ):
            violations.append(residue.residue_id)

    return tuple(violations)


def _focused_polymer_residue_entries(
    structure: ProteinStructure,
    residue_ids: Collection[ResidueId],
) -> tuple[tuple[ResidueIndex, ResidueSite], ...]:
    """Return selected polymer residues in canonical structure order."""

    constitution = structure.constitution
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
    return tuple(indexed_residues)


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

    violations: list[SidechainStereochemistryViolation] = []
    consistent: list[AtomRef] = []
    unassessed: list[AtomRef] = []
    for center_semantics in template.tetrahedral_centers:
        ref = AtomRef(residue.residue_id, center_semantics.center_atom_name)
        if not residue_has_tetrahedral_center(residue, center_semantics):
            unassessed.append(ref)
            continue

        signed_volume = tetrahedral_signed_volume(
            residue_geometry,
            center_semantics=center_semantics,
        )
        if isfinite(signed_volume) and signed_volume * (
            center_semantics.expected_orientation_sign
        ) > (STEREOCHEMISTRY_DEGENERACY_EPSILON):
            consistent.append(ref)
            continue

        violations.append(
            SidechainStereochemistryViolation(
                residue_id=residue.residue_id,
                component_id=residue.component_id,
                center_atom_name=center_semantics.center_atom_name,
                ordered_neighbor_atom_names=center_semantics.ordered_neighbor_atom_names,
                expected_orientation_sign=center_semantics.expected_orientation_sign,
                observed_signed_volume=signed_volume,
            )
        )

    return StereochemistryReport(
        tuple(violations), tuple(consistent), tuple(unassessed)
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
