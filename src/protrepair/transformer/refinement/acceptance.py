"""Acceptance policy helpers for local refinement execution results."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

from protrepair.chemistry.component.library import ComponentLibrary
from protrepair.chemistry.restraint.library import RestraintLibrary
from protrepair.diagnostics.clashes import (
    ClashDetectionBasis,
    ClashPolicy,
    ClashReport,
    StericClash,
    prepare_clash_detection_basis,
)
from protrepair.diagnostics.events import ValidationIssue
from protrepair.diagnostics.geometry import BondLengthOutlier, detect_heavy_geometry
from protrepair.diagnostics.junction_geometry import (
    FocusedContacts,
    assess_focused_contacts,
)
from protrepair.diagnostics.kinds import (
    IssueSeverity,
    ValidationIssueKind,
)
from protrepair.diagnostics.near_covalent import (
    NearCovalentContact,
    NearCovalentContactPolicy,
)
from protrepair.diagnostics.parser_readability import (
    measure_rdkit_no_conect_sanitize_readability_metrics,
)
from protrepair.diagnostics.stereochemistry import detect_sidechain_stereochemistry
from protrepair.io.pdb_projection import RDKitNoConectPDBBlockProjector
from protrepair.scope import (
    AtomSetScope,
    ResidueSetScope,
    Scope,
    coarsen_atom_scope_to_residue_scope,
)
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.labels import ResidueId
from protrepair.structure.snapshot import ProteinStructureSnapshot
from protrepair.transformer.artifacts import RegionTransformationResult

SEVERE_RESTRAINT_BACKED_BOND_LENGTH_DEVIATION_ANGSTROM = 0.20

# Contact coverage is independent of the executing force-field model.
DEFAULT_REFINEMENT_CLASH_POLICY = ClashPolicy(include_ligands=True)


@dataclass(frozen=True, slots=True)
class FocusRefinementQualityMetrics:
    """Selected-region quality metrics used for local acceptance decisions."""

    clash_count: int
    geometry_outlier_count: int
    restraint_backed_geometry_outlier_count: int = 0
    fallback_geometry_outlier_count: int = 0
    severe_bond_length_outliers: tuple[BondLengthOutlier, ...] = ()
    clash_overlap_sum_angstrom: float = 0.0
    near_covalent_contact_count: int = 0
    worst_near_covalent_overlap_angstrom: float = 0.0
    total_near_covalent_overlap_angstrom: float = 0.0
    stereochemistry_violation_count: int = 0

    @property
    def severe_restraint_backed_bond_length_outlier_count(self) -> int:
        """Count the same severe findings used for endpoint comparison."""
        return len(self.severe_bond_length_outliers)


@dataclass(frozen=True, slots=True)
class WholeStructureProximityBurdenMetrics:
    """Whole-structure proximity burden used when parser failure remains global."""

    near_covalent_contact_count: int = 0
    worst_near_covalent_overlap_angstrom: float = 0.0
    total_near_covalent_overlap_angstrom: float = 0.0


@dataclass(frozen=True, slots=True)
class WholeStructureParserCompatibilityMetrics:
    """Whole-structure parser-profile compatibility metrics."""

    rdkit_sanitize_readable: bool | None = None
    extra_proximity_bond_count: int = 0
    extra_heavy_proximity_bond_count: int = 0


@dataclass(frozen=True, slots=True)
class RefinementAcceptanceMetrics:
    """Aggregate local-refinement acceptance metrics over orthogonal axes."""

    focus_quality: FocusRefinementQualityMetrics
    whole_structure_proximity: WholeStructureProximityBurdenMetrics = field(
        default_factory=WholeStructureProximityBurdenMetrics
    )
    parser_compatibility: WholeStructureParserCompatibilityMetrics = field(
        default_factory=WholeStructureParserCompatibilityMetrics
    )

    @property
    def focus_clash_count(self) -> int:
        """Return selected-region clash count."""

        return self.focus_quality.clash_count

    @property
    def focus_geometry_outlier_count(self) -> int:
        """Return selected-region geometry outlier count."""

        return self.focus_quality.geometry_outlier_count

    @property
    def focus_restraint_backed_geometry_outlier_count(self) -> int:
        """Return selected-region restraint-backed geometry outlier count."""

        return self.focus_quality.restraint_backed_geometry_outlier_count

    @property
    def focus_fallback_geometry_outlier_count(self) -> int:
        """Return selected-region fallback geometry outlier count."""

        return self.focus_quality.fallback_geometry_outlier_count

    @property
    def focus_severe_restraint_backed_bond_length_outlier_count(self) -> int:
        """Return selected-region severe backed bond-length outlier count."""

        return self.focus_quality.severe_restraint_backed_bond_length_outlier_count

    @property
    def focus_clash_overlap_sum_angstrom(self) -> float:
        """Return selected-region clash overlap sum."""

        return self.focus_quality.clash_overlap_sum_angstrom

    @property
    def focus_near_covalent_contact_count(self) -> int:
        """Return selected-region near-covalent contact count."""

        return self.focus_quality.near_covalent_contact_count

    @property
    def focus_worst_near_covalent_overlap_angstrom(self) -> float:
        """Return selected-region worst near-covalent overlap."""

        return self.focus_quality.worst_near_covalent_overlap_angstrom

    @property
    def focus_total_near_covalent_overlap_angstrom(self) -> float:
        """Return selected-region total near-covalent overlap."""

        return self.focus_quality.total_near_covalent_overlap_angstrom

    @property
    def focus_stereochemistry_violation_count(self) -> int:
        """Return selected-region stereochemistry violation count."""

        return self.focus_quality.stereochemistry_violation_count

    @property
    def whole_structure_near_covalent_contact_count(self) -> int:
        """Return whole-structure near-covalent contact count."""

        return self.whole_structure_proximity.near_covalent_contact_count

    @property
    def whole_structure_worst_near_covalent_overlap_angstrom(self) -> float:
        """Return whole-structure worst near-covalent overlap."""

        return self.whole_structure_proximity.worst_near_covalent_overlap_angstrom

    @property
    def whole_structure_total_near_covalent_overlap_angstrom(self) -> float:
        """Return whole-structure total near-covalent overlap."""

        return self.whole_structure_proximity.total_near_covalent_overlap_angstrom

    @property
    def whole_structure_rdkit_sanitize_readable(self) -> bool | None:
        """Return whole-structure no-CONECT RDKit sanitize readability."""

        return self.parser_compatibility.rdkit_sanitize_readable

    @property
    def whole_structure_parser_extra_proximity_bond_count(self) -> int:
        """Return whole-structure parser-inferred extra proximity bond count."""

        return self.parser_compatibility.extra_proximity_bond_count

    @property
    def whole_structure_parser_extra_heavy_proximity_bond_count(self) -> int:
        """Return whole-structure parser-inferred extra heavy bond count."""

        return self.parser_compatibility.extra_heavy_proximity_bond_count


class RefinementAcceptanceVerdict(str, Enum):
    """Closed acceptance verdicts for one executed refinement candidate."""

    ACCEPTED = "accepted"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class AssessedRefinementResult:
    """Executed refinement result plus assessment metrics and verdict."""

    executed_result: RegionTransformationResult
    before_metrics: RefinementAcceptanceMetrics
    after_metrics: RefinementAcceptanceMetrics
    verdict: RefinementAcceptanceVerdict
    rejection_issue: ValidationIssue | None = None

    def accepted_metrics(self) -> RefinementAcceptanceMetrics:
        """Return the metrics of the final accepted materialized outcome."""

        if self.verdict is RefinementAcceptanceVerdict.ACCEPTED:
            return self.after_metrics

        return self.before_metrics

    def is_accepted(self) -> bool:
        """Return whether the executed result passed refinement acceptance."""

        return self.verdict is RefinementAcceptanceVerdict.ACCEPTED


def assess_refinement_result(
    snapshot: ProteinStructureSnapshot,
    selected_scope: Scope,
    component_library: ComponentLibrary,
    restraint_library: RestraintLibrary,
    result: RegionTransformationResult,
    *,
    clash_basis: ClashDetectionBasis | None = None,
) -> AssessedRefinementResult:
    """Return assessed execution output without materializing fallback structure."""

    before_metrics = measure_refinement_acceptance_metrics_for_scope(
        snapshot.structure,
        selected_scope=selected_scope,
        component_library=component_library,
        restraint_library=restraint_library,
        clash_basis=clash_basis,
    )
    return assess_refinement_result_with_before_metrics(
        selected_scope,
        component_library,
        restraint_library,
        result,
        before_metrics=before_metrics,
        clash_basis=clash_basis,
    )


def assess_refinement_result_with_before_metrics(
    selected_scope: Scope,
    component_library: ComponentLibrary,
    restraint_library: RestraintLibrary,
    result: RegionTransformationResult,
    *,
    before_metrics: RefinementAcceptanceMetrics,
    clash_basis: ClashDetectionBasis | None = None,
    pdb_block_projector: RDKitNoConectPDBBlockProjector | None = None,
) -> AssessedRefinementResult:
    """Return assessed execution output using precomputed fallback metrics."""

    focus_residue_ids = frozenset(_focus_residue_ids(selected_scope))
    after_metrics = measure_refinement_acceptance_metrics(
        result.refined_structure,
        focus_residue_ids=focus_residue_ids,
        component_library=component_library,
        restraint_library=restraint_library,
        clash_basis=clash_basis,
        pdb_block_projector=pdb_block_projector,
    )
    if not refinement_metrics_rejected(before_metrics, after_metrics):
        return AssessedRefinementResult(
            executed_result=result,
            before_metrics=before_metrics,
            after_metrics=after_metrics,
            verdict=RefinementAcceptanceVerdict.ACCEPTED,
        )

    return AssessedRefinementResult(
        executed_result=result,
        before_metrics=before_metrics,
        after_metrics=after_metrics,
        verdict=RefinementAcceptanceVerdict.REJECTED,
        rejection_issue=refinement_rejected_issue(
            selected_scope,
            before_metrics=before_metrics,
            after_metrics=after_metrics,
        ),
    )


def measure_refinement_acceptance_metrics(
    structure: ProteinStructure,
    *,
    focus_residue_ids: frozenset[ResidueId],
    component_library: ComponentLibrary,
    restraint_library: RestraintLibrary,
    clash_basis: ClashDetectionBasis | None = None,
    pdb_block_projector: RDKitNoConectPDBBlockProjector | None = None,
) -> RefinementAcceptanceMetrics:
    """Return clash and geometry metrics over one selected residue region."""

    metrics, _ = measure_refinement_with_contacts(
        structure,
        focus_residue_ids=focus_residue_ids,
        component_library=component_library,
        restraint_library=restraint_library,
        clash_basis=clash_basis,
        pdb_block_projector=pdb_block_projector,
    )
    return metrics


def measure_refinement_with_contacts(
    structure: ProteinStructure,
    *,
    focus_residue_ids: frozenset[ResidueId],
    component_library: ComponentLibrary,
    restraint_library: RestraintLibrary,
    clash_basis: ClashDetectionBasis | None = None,
    pdb_block_projector: RDKitNoConectPDBBlockProjector | None = None,
) -> tuple[RefinementAcceptanceMetrics, FocusedContacts]:
    """Measure a pose once and keep the focused evidence alongside the score.

    Parameters
    ----------
    structure : ProteinStructure
        Current trial or parent pose.
    focus_residue_ids : frozenset of ResidueId
        Score contacts touching these residues against the full pocket.
    component_library : ComponentLibrary
        Chemistry for the contact and geometry checks.
    restraint_library : RestraintLibrary
        Reference values for bonded geometry.
    clash_basis : ClashDetectionBasis or None
        Reuse compatible chemistry and pair policy, or prepare the default.
    pdb_block_projector : RDKitNoConectPDBBlockProjector or None
        Optional reusable projection for the whole-structure parser check.

    Returns
    -------
    tuple[RefinementAcceptanceMetrics, FocusedContacts]
        Score inputs and the corresponding steric, near-covalent and junction
        observations, including bonds outside the contact search radius.
    """
    if clash_basis is None:
        clash_basis = prepare_clash_detection_basis(
            structure,
            component_library=component_library,
            policy=DEFAULT_REFINEMENT_CLASH_POLICY,
        )
    observed = assess_focused_contacts(
        structure,
        component_library=component_library,
        focus_residue_ids=focus_residue_ids,
        clash_basis=clash_basis,
        proximity=NearCovalentContactPolicy(),
    )
    focus_clashes = observed.steric.raw_report().clashes
    assert observed.near_covalent is not None
    near_covalent_contacts = observed.near_covalent.contacts

    geometry_report = detect_heavy_geometry(
        structure,
        component_library=component_library,
        restraint_library=restraint_library,
        residue_ids=focus_residue_ids,
    )
    stereochemistry_report = detect_sidechain_stereochemistry(
        structure,
        component_library=component_library,
        residue_ids=focus_residue_ids,
    )
    rdkit_readability_metrics = measure_rdkit_no_conect_sanitize_readability_metrics(
        structure.without_waters(),
        component_library=component_library,
        pdb_block_projector=pdb_block_projector,
    )
    metrics = RefinementAcceptanceMetrics(
        focus_quality=FocusRefinementQualityMetrics(
            clash_count=len(focus_clashes),
            geometry_outlier_count=(
                len(geometry_report.bond_length_outliers)
                + len(geometry_report.bond_angle_outliers)
            ),
            restraint_backed_geometry_outlier_count=(
                geometry_report.restraint_backed_outlier_count()
            ),
            fallback_geometry_outlier_count=(geometry_report.fallback_outlier_count()),
            severe_bond_length_outliers=tuple(
                bond
                for bond in geometry_report.bond_length_outliers
                if bond.restraint_backed
                and bond.deviation_angstrom()
                >= SEVERE_RESTRAINT_BACKED_BOND_LENGTH_DEVIATION_ANGSTROM
            ),
            clash_overlap_sum_angstrom=sum(
                clash.overlap_angstrom for clash in focus_clashes
            ),
            near_covalent_contact_count=len(near_covalent_contacts),
            worst_near_covalent_overlap_angstrom=(
                _worst_contact_overlap_angstrom(near_covalent_contacts)
            ),
            total_near_covalent_overlap_angstrom=(
                _total_contact_overlap_angstrom(near_covalent_contacts)
            ),
            stereochemistry_violation_count=len(stereochemistry_report.violations),
        ),
        parser_compatibility=WholeStructureParserCompatibilityMetrics(
            rdkit_sanitize_readable=rdkit_readability_metrics.sanitize_readable,
            extra_proximity_bond_count=(
                rdkit_readability_metrics.extra_proximity_bond_count
            ),
            extra_heavy_proximity_bond_count=(
                rdkit_readability_metrics.extra_heavy_proximity_bond_count
            ),
        ),
    )
    return metrics, observed


def count_focus_clashes(
    *,
    clash_report: ClashReport,
    focus_residue_ids: frozenset[ResidueId],
) -> int:
    """Return clash-pair count involving at least one selected residue."""

    return sum(
        1
        for clash in clash_report.clashes
        if clash.left_residue_id in focus_residue_ids
        or clash.right_residue_id in focus_residue_ids
    )


def count_focus_clash_overlap_sum_angstrom(
    *,
    clash_report: ClashReport,
    focus_residue_ids: frozenset[ResidueId],
) -> float:
    """Return total clash overlap involving at least one selected residue."""

    return sum(
        clash.overlap_angstrom
        for clash in clash_report.clashes
        if clash.left_residue_id in focus_residue_ids
        or clash.right_residue_id in focus_residue_ids
    )


def _worst_contact_overlap_angstrom(
    contacts: Sequence[StericClash | NearCovalentContact],
) -> float:
    """Return the worst overlap across one contact collection."""

    worst_overlap = 0.0
    for contact in contacts:
        overlap_angstrom = contact.overlap_angstrom
        worst_overlap = max(worst_overlap, overlap_angstrom)

    return worst_overlap


def _total_contact_overlap_angstrom(
    contacts: Sequence[StericClash | NearCovalentContact],
) -> float:
    """Return the total overlap across one contact collection."""

    return sum(contact.overlap_angstrom for contact in contacts)


def refinement_metrics_regressed(
    before_metrics: RefinementAcceptanceMetrics,
    after_metrics: RefinementAcceptanceMetrics,
) -> bool:
    """Return whether one refinement result regressed selected-region quality."""

    return refinement_metrics_order_key(after_metrics) > refinement_metrics_order_key(
        before_metrics
    )


def refinement_metrics_rejected(
    before_metrics: RefinementAcceptanceMetrics,
    after_metrics: RefinementAcceptanceMetrics,
) -> bool:
    """Return whether one refinement result should be rejected."""

    return (
        refinement_metrics_regressed(
            before_metrics,
            after_metrics,
        )
        or refinement_has_new_parser_visibility_failure(
            before_metrics,
            after_metrics,
        )
        or refinement_has_new_stereochemistry_failure(
            before_metrics,
            after_metrics,
        )
        or refinement_has_new_severe_restraint_backed_bond_length_failure(
            before_metrics,
            after_metrics,
        )
    )


def refinement_metrics_order_key(
    metrics: RefinementAcceptanceMetrics,
) -> tuple[int, int, int, int, float, int, float, float, int, int]:
    """Rank observed parser burden, clashes, then soft contact proxies.

    Parameters
    ----------
    metrics : RefinementAcceptanceMetrics
        Measured local quality and whole-structure parser observations.

    Returns
    -------
    tuple
        Lower is better. Unknown parser status is not treated as evidence of
        either readability or extra bonds. Equal keys retain candidate order.
    """

    parser = metrics.parser_compatibility
    observed = parser.rdkit_sanitize_readable is not None
    return (
        int(parser.rdkit_sanitize_readable is False),
        parser.extra_heavy_proximity_bond_count if observed else 0,
        parser.extra_proximity_bond_count if observed else 0,
        *_focus_metrics_order_key(metrics),
    )


def refinement_has_new_parser_visibility_failure(
    before_metrics: RefinementAcceptanceMetrics,
    after_metrics: RefinementAcceptanceMetrics,
) -> bool:
    """Return whether refinement introduced one new parser-visible failure."""

    return (
        before_metrics.parser_compatibility.rdkit_sanitize_readable is not False
        and after_metrics.parser_compatibility.rdkit_sanitize_readable is False
    )


def refinement_has_new_stereochemistry_failure(
    before_metrics: RefinementAcceptanceMetrics,
    after_metrics: RefinementAcceptanceMetrics,
) -> bool:
    """Return whether refinement introduced new focus stereochemistry burden."""

    return (
        after_metrics.focus_quality.stereochemistry_violation_count
        > before_metrics.focus_quality.stereochemistry_violation_count
    )


def refinement_has_new_severe_restraint_backed_bond_length_failure(
    before_metrics: RefinementAcceptanceMetrics,
    after_metrics: RefinementAcceptanceMetrics,
) -> bool:
    """Apply the count-based veto, independently of per-bond comparisons."""

    return (
        after_metrics.focus_quality.severe_restraint_backed_bond_length_outlier_count
        > before_metrics.focus_quality.severe_restraint_backed_bond_length_outlier_count
    )


def _clashes_involving_residues(
    clash_report: ClashReport,
    *,
    focus_residue_ids: frozenset[ResidueId],
) -> tuple[StericClash, ...]:
    """Return clash pairs involving at least one focus residue."""

    return tuple(
        clash
        for clash in clash_report.clashes
        if clash.left_residue_id in focus_residue_ids
        or clash.right_residue_id in focus_residue_ids
    )


def _focus_metrics_order_key(
    metrics: RefinementAcceptanceMetrics,
) -> tuple[int, float, int, float, float, int, int]:
    """Return one stable selected-region quality ordering key.

    Clash burden is primary. Stereochemistry and geometry only break ties after
    near-covalent and steric clash burden are unchanged.
    """

    focus_quality = metrics.focus_quality
    return (
        focus_quality.clash_count,
        focus_quality.clash_overlap_sum_angstrom,
        focus_quality.near_covalent_contact_count,
        focus_quality.worst_near_covalent_overlap_angstrom,
        focus_quality.total_near_covalent_overlap_angstrom,
        focus_quality.stereochemistry_violation_count,
        focus_quality.geometry_outlier_count,
    )


def severe_bond_regressions(
    before_metrics: RefinementAcceptanceMetrics,
    after_metrics: RefinementAcceptanceMetrics,
) -> tuple[tuple[BondLengthOutlier | None, BondLengthOutlier], ...]:
    """Find unmatched or worsened severe bonds in a coordinate-only trial.

    Parameters
    ----------
    before_metrics, after_metrics : RefinementAcceptanceMetrics
        Parent and candidate measured on the same occurrences and scope.

    Returns
    -------
    tuple of pairs
        Previous and current findings in candidate order. A missing previous
        finding means no severe match under the same target and tolerance.
        It does not establish that the parent bond was measured.
    """

    def key(bond: BondLengthOutlier) -> tuple[ResidueId, str, str, str, float, float]:
        left, right = sorted((bond.atom_name_1, bond.atom_name_2))
        return (
            bond.residue_id,
            bond.component_id,
            left,
            right,
            bond.expected_distance_angstrom,
            bond.tolerance_angstrom,
        )

    previous = {
        key(bond): bond
        for bond in before_metrics.focus_quality.severe_bond_length_outliers
    }
    changes = []
    for bond in after_metrics.focus_quality.severe_bond_length_outliers:
        prior = previous.get(key(bond))
        if prior is None or bond.deviation_angstrom() > prior.deviation_angstrom():
            changes.append((prior, bond))
    return tuple(changes)


def refinement_rejected_issue(
    selected_scope: Scope,
    *,
    before_metrics: RefinementAcceptanceMetrics,
    after_metrics: RefinementAcceptanceMetrics,
) -> ValidationIssue:
    """Return one structured issue describing a rejected refinement result."""

    referenced_residue_ids = _focus_residue_ids(selected_scope)
    residue_id = referenced_residue_ids[0] if len(referenced_residue_ids) == 1 else None
    before_focus = before_metrics.focus_quality
    after_focus = after_metrics.focus_quality
    before_parser = before_metrics.parser_compatibility
    after_parser = after_metrics.parser_compatibility
    before_proximity = before_metrics.whole_structure_proximity
    after_proximity = after_metrics.whole_structure_proximity
    message = (
        "Local refinement result was rejected because selected-region quality "
        "regressed: clashes "
        f"{before_focus.clash_count}->{after_focus.clash_count}, "
        "near-covalent "
        f"{before_focus.near_covalent_contact_count}"
        f"->{after_focus.near_covalent_contact_count}, "
        "near-covalent overlap "
        f"{before_focus.total_near_covalent_overlap_angstrom:.2f}"
        f"->{after_focus.total_near_covalent_overlap_angstrom:.2f}, "
        "stereo "
        f"{before_focus.stereochemistry_violation_count}"
        f"->{after_focus.stereochemistry_violation_count}, "
        "geometry "
        f"{before_focus.geometry_outlier_count}"
        f"->{after_focus.geometry_outlier_count}, "
        "severe bond geometry "
        f"{before_focus.severe_restraint_backed_bond_length_outlier_count}"
        f"->{after_focus.severe_restraint_backed_bond_length_outlier_count}, "
        "overlap "
        f"{before_focus.clash_overlap_sum_angstrom:.2f}"
        f"->{after_focus.clash_overlap_sum_angstrom:.2f}"
    )
    if (
        before_parser.rdkit_sanitize_readable is not None
        or after_parser.rdkit_sanitize_readable is not None
    ):
        message += (
            ", rdkit no-CONECT sanitize "
            f"{before_parser.rdkit_sanitize_readable}"
            f"->{after_parser.rdkit_sanitize_readable}"
        )
    if (
        before_parser.extra_proximity_bond_count
        or after_parser.extra_proximity_bond_count
    ):
        message += (
            ", parser extra proximity bonds "
            f"{before_parser.extra_proximity_bond_count}"
            f"->{after_parser.extra_proximity_bond_count}"
            " heavy "
            f"{before_parser.extra_heavy_proximity_bond_count}"
            f"->{after_parser.extra_heavy_proximity_bond_count}"
        )
    if (
        before_proximity.near_covalent_contact_count
        or after_proximity.near_covalent_contact_count
    ):
        message += (
            ", global near-covalent "
            f"{before_proximity.near_covalent_contact_count}"
            f"->{after_proximity.near_covalent_contact_count}"
            " overlap "
            f"{before_proximity.total_near_covalent_overlap_angstrom:.2f}"
            f"->{after_proximity.total_near_covalent_overlap_angstrom:.2f}"
        )
    changes = severe_bond_regressions(before_metrics, after_metrics)
    if changes:
        previous, bond = changes[0]
        baseline = (
            "no matching severe finding"
            if previous is None
            else f"{previous.observed_distance_angstrom:.3f} A"
        )
        message += (
            f". Severe bond {bond.residue_id.display_token()}."
            f"{bond.atom_name_1}-{bond.atom_name_2}: "
            f"{baseline} -> {bond.observed_distance_angstrom:.3f} A "
            f"(target {bond.expected_distance_angstrom:.3f} A)"
        )
        if len(changes) > 1:
            message += f"; {len(changes) - 1} more unmatched or worsened"

    if residue_id is None:
        return ValidationIssue(
            kind=ValidationIssueKind.REFINEMENT_REJECTED,
            severity=IssueSeverity.INFO,
            message=message,
        )

    return ValidationIssue.for_residue(
        kind=ValidationIssueKind.REFINEMENT_REJECTED,
        severity=IssueSeverity.INFO,
        residue_id=residue_id,
        message=message,
    )


def measure_refinement_acceptance_metrics_for_scope(
    structure: ProteinStructure,
    *,
    selected_scope: Scope,
    component_library: ComponentLibrary,
    restraint_library: RestraintLibrary,
    clash_basis: ClashDetectionBasis | None = None,
    pdb_block_projector: RDKitNoConectPDBBlockProjector | None = None,
) -> RefinementAcceptanceMetrics:
    """Return acceptance metrics over one semantic refinement scope."""

    return measure_refinement_acceptance_metrics(
        structure,
        focus_residue_ids=frozenset(_focus_residue_ids(selected_scope)),
        component_library=component_library,
        restraint_library=restraint_library,
        clash_basis=clash_basis,
        pdb_block_projector=pdb_block_projector,
    )


def _focus_residue_ids(selected_scope: Scope) -> tuple[ResidueId, ...]:
    """Return focus residues implied by one local refinement selection scope."""

    if isinstance(selected_scope, ResidueSetScope):
        return selected_scope.residue_ids

    if isinstance(selected_scope, AtomSetScope):
        return coarsen_atom_scope_to_residue_scope(selected_scope).residue_ids

    raise TypeError(
        "refinement acceptance requires one residue- or atom-set scope, "
        f"got {selected_scope.kind.value}"
    )
