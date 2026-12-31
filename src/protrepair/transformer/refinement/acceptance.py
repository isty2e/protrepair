"""Acceptance policy helpers for local refinement execution results."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

from protrepair.chemistry.restraint.template import AngleRestraintTarget
from protrepair.diagnostics.clashes import StericClash
from protrepair.diagnostics.events import ValidationIssue
from protrepair.diagnostics.geometry import BondAngleOutlier, BondLengthOutlier
from protrepair.diagnostics.kinds import IssueSeverity, ValidationIssueKind
from protrepair.diagnostics.near_covalent import NearCovalentContact
from protrepair.errors import RefinementError
from protrepair.scope import Scope
from protrepair.structure import ProteinStructure
from protrepair.transformer.artifacts import RegionTransformationResult
from protrepair.transformer.completion.shared.peptide_attachment import (
    PreparedHydrogenFrame,
)
from protrepair.transformer.refinement.observations import (
    MeasurementGap,
    ProductEvidence,
    RefinementObservations,
    refinement_focus_residue_ids,
)
from protrepair.transformer.refinement.product_comparison import (
    ContactChange,
    GeometryChange,
    ProductTransitionFacts,
    geometry_term_names,
    grading_key,
)
from protrepair.transformer.refinement.result import ShortenedStep

SEVERE_RESTRAINT_BACKED_BOND_LENGTH_DEVIATION_ANGSTROM = 0.20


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
    """A trial and the decision against its own fallback.

    Parameters
    ----------
    executed_result : RegionTransformationResult
        Pose measured for this verdict.
    before_metrics : RefinementAcceptanceMetrics
        Fallback observations.
    after_metrics : RefinementAcceptanceMetrics
        Trial observations in the same scope.
    verdict : RefinementAcceptanceVerdict
        Whether the trial is eligible for selection.
    rejection_issue : ValidationIssue or None
        Reason for retaining the fallback.
    shortened_step : ShortenedStep or None
        Origin of a shorter move that passed the checks.
    scoring_errors : tuple of RefinementError
        Failed displacement evaluations, independent of the selected pose.
    """

    executed_result: RegionTransformationResult
    before_metrics: RefinementAcceptanceMetrics
    after_metrics: RefinementAcceptanceMetrics
    verdict: RefinementAcceptanceVerdict
    rejection_issue: ValidationIssue | None = None
    shortened_step: ShortenedStep | None = None
    scoring_errors: tuple[RefinementError, ...] = ()

    def accepted_metrics(self) -> RefinementAcceptanceMetrics:
        """Return the metrics of the final accepted materialized outcome."""

        if self.verdict is RefinementAcceptanceVerdict.ACCEPTED:
            return self.after_metrics

        return self.before_metrics

    def is_accepted(self) -> bool:
        """Return whether the executed result passed refinement acceptance."""

        return self.verdict is RefinementAcceptanceVerdict.ACCEPTED


def assess_refinement_result(
    selected_scope: Scope,
    result: RegionTransformationResult,
    *,
    before_metrics: RefinementAcceptanceMetrics,
    after_metrics: RefinementAcceptanceMetrics,
) -> AssessedRefinementResult:
    """Decide whether to adopt a trial using the supplied comparison.

    Parameters
    ----------
    selected_scope : Scope
        Proposal scope for attributing a rejection.
    result : RegionTransformationResult
        Executed trial to retain alongside the verdict.
    before_metrics : RefinementAcceptanceMetrics
        Fallback metrics for the proposal.
    after_metrics : RefinementAcceptanceMetrics
        Trial metrics under the same observation query.

    Returns
    -------
    AssessedRefinementResult
        Verdict, both sets of metrics and any rejection issue.
    """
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


def coordinate_trial_refusal(
    parent: ProteinStructure,
    result: RegionTransformationResult,
) -> ValidationIssue | None:
    """Reject graph edits before using a pose with the parent's bound queries."""
    trial = result.refined_structure
    delta = result.delta
    if (
        trial.constitution != parent.constitution
        or trial.topology != parent.topology
        or delta.created_atom_indices
        or delta.deleted_atom_indices
        or delta.created_residue_indices
        or delta.deleted_residue_indices
        or delta.atom_element_rewrites
        or delta.atom_formal_charge_rewrites
        or delta.residue_identity_rewrites
        or delta.residue_topology_rewrites
        or delta.bond_topology_rewrites
    ):
        return product_rejection("the coordinate trial changed the molecular graph")
    return None


def product_rejection(reason: str) -> ValidationIssue:
    """Attribute a product-level refusal without implying a focus-only failure."""
    return ValidationIssue(
        kind=ValidationIssueKind.REFINEMENT_REJECTED,
        severity=IssueSeverity.WARNING,
        message=f"Local refinement result rejected: {reason}",
    )


def frame_refusal(
    trial: ProteinStructure, frames: tuple[PreparedHydrogenFrame, ...]
) -> ValidationIssue | None:
    """Keep every retained H attachment bound by the checked preparation."""
    for bound in frames:
        if conflict := bound.conflict(trial):
            return product_rejection(f"{bound.residue_id.display_token()}: {conflict}")
    return None


def refinement_acceptance_metrics(
    observations: RefinementObservations,
) -> RefinementAcceptanceMetrics:
    """Project a pose's observations onto the current acceptance criteria.

    Parameters
    ----------
    observations : RefinementObservations
        Local diagnostics and whole-structure parser evidence for one pose.

    Returns
    -------
    RefinementAcceptanceMetrics
        Comparable quantities and the severe bond findings used in rejections.

    Raises
    ------
    ValueError
        The near-covalent search was omitted.
    """
    observed = observations.contacts
    if observed.near_covalent is None:
        raise ValueError("refinement requires a near-covalent search")

    geometry_report = observations.geometry
    rdkit_readability_metrics = observations.parser
    focus_clashes = observed.steric.raw_report().clashes
    near_covalent_contacts = observed.near_covalent.contacts

    return RefinementAcceptanceMetrics(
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
            stereochemistry_violation_count=len(
                observations.stereochemistry.violations
            ),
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


class BondOutlierPolicy(Enum):
    """When a new or worsened bond length finding can remain in a product."""

    PRESERVE = "preserve"
    TRADE_FOR_CLASH_REDUCTION = "trade_for_clash_reduction"

    def allows(self, bond: BondLengthOutlier, *, clash_improved: bool) -> bool:
        """Limit the trade to graded, non-severe length findings."""
        return (
            self is BondOutlierPolicy.TRADE_FOR_CLASH_REDUCTION
            and clash_improved
            and bond.restraint_backed
            and bond.deviation_angstrom()
            < SEVERE_RESTRAINT_BACKED_BOND_LENGTH_DEVIATION_ANGSTROM
        )


def _increased(previous: float, current: float) -> bool:
    # Rigid turns preserve distances and angles up to roundoff. Apply this
    # comparison to matched measurements, never to the diagnostic thresholds.
    return current > previous + 1.0e-9


def _measurement_detail(
    previous: float | MeasurementGap, value: float, unit: str
) -> str:
    if isinstance(previous, MeasurementGap):
        return f"{previous.value} -> {value:.3f} {unit}"
    if previous == value:
        return f"unchanged at {value:.3f} {unit}"
    detail = f"{previous:.3f} -> {value:.3f} {unit}"
    if f"{previous:.3f}" == f"{value:.3f}":
        detail += f"; delta {value - previous:+.3g} {unit}"
    return detail


def _unmatched_reason(facts: ProductTransitionFacts, change: GeometryChange) -> str:
    term = change.current
    assert term is not None
    previous = facts.before.measure_term(*change.term)
    if isinstance(term, BondAngleOutlier):
        kind, value, unit = "angle", term.observed_angle_degrees, "deg"
    else:
        kind, value, unit = "bond", term.observed_distance_angstrom, "A"
    detail = _measurement_detail(previous, value, unit)
    if term.restraint_backed and previous is not MeasurementGap.DIFFERENT_SITE:
        targets = facts.after.bound_targets(*change.term)
        if targets:
            prior = facts.before.bound_targets(*change.term)
            if not prior:
                detail += "; newly applicable restraint"
            elif targets != prior:
                detail += "; changed restraint"
    label = f"{kind} outlier"
    if change.prior:
        if all(not old.restraint_backed for old in change.prior):
            detail += "; previously outside fallback limits"
        else:
            detail += "; previously outside different limits"
    else:
        label = f"newly reported {label}"
    names = "-".join(geometry_term_names(term))
    return f"{label} at {term.residue_id.display_token()} {names} ({detail})"


def _lost_measurement_reason(facts: ProductTransitionFacts) -> str | None:
    for term, target in facts.lost_measurements():
        bound = facts.after.bound_targets(*term)
        assert bound is not None
        details = []
        if target in bound:
            reason = "lost geometry measurement"
        elif bound:
            reason = "changed geometry reference"
            if all(
                (
                    t.esd_degrees
                    if isinstance(t, AngleRestraintTarget)
                    else t.esd_angstrom
                )
                is None
                for t in bound
            ):
                details.append("no ESD")
        else:
            reason = "lost geometry reference"
        measurement = facts.after.measure_term(*term)
        if isinstance(measurement, MeasurementGap):
            details.append(measurement.value)
        if details:
            reason += f" ({'; '.join(details)})"
        names = "-".join(geometry_term_names(target))
        return f"{reason} at {term.residue_id.display_token()} {names}"
    return None


def _new_clash_reason(facts: ProductTransitionFacts, hit: ContactChange) -> str:
    names = " / ".join(ref.display_token() for ref in hit.pair)
    before = facts.before.contact_geometry(hit.pair)
    details = []
    for label, sites in (
        ("absent", before.missing),
        ("unavailable", before.unavailable),
        ("placeholder", before.placeholders),
    ):
        if sites:
            detail = ", ".join(ref.display_token() for ref in hit.pair if ref in sites)
            details.append(f"{label} before: {detail}")
    if before.distance is not None:
        after = facts.after.contact_geometry(hit.pair)
        if after.distance is not None:
            details.append(
                "separation "
                + _measurement_detail(before.distance, after.distance, "A")
            )
    suffix = f" ({'; '.join(details)})" if details else ""
    return f"newly reported all-atom clash at {names}{suffix}"


def product_regression(
    before: ProductEvidence,
    after: ProductEvidence,
    *,
    policy: BondOutlierPolicy = BondOutlierPolicy.TRADE_FOR_CLASH_REDUCTION,
) -> str | None:
    """Identify a regression on a specific center, measured term or atom pair.

    Parameters
    ----------
    before, after : ProductEvidence
        Parent and trial from the same observation path and diagnostic
        policy. The applicable restraints can change as chemistry becomes known.
    policy : BondOutlierPolicy
        Admission of length findings. Findings remain in the geometry report.

    Returns
    -------
    str or None
        A witness for rejection, or None when no comparison vetoes the trial.
    """
    facts = ProductTransitionFacts(before, after)
    if lost := facts.lost_centers:
        return f"lost stereochemistry at {min(lost).display_token()}"
    if new := facts.new_violations:
        return f"new stereochemistry violation at {min(new).display_token()}"
    if unavailable := facts.newly_unavailable:
        return f"lost contact coverage at {min(unavailable).display_token()}"
    if reason := _lost_measurement_reason(facts):
        return reason

    improved = False
    for hit in facts.contacts(changed_depths_only=True):
        # This admission rule charges only reported overlap. It does not
        # assign a measured zero to an unreported pair in the observations.
        old = 0.0 if hit.before is None else hit.before
        depth = 0.0 if hit.after is None else hit.after
        if _increased(old, depth):
            if hit.before is None:
                return _new_clash_reason(facts, hit)
            names = " / ".join(ref.display_token() for ref in hit.pair)
            return f"worsened all-atom clash at {names}"
        improved = improved or _increased(depth, old)

    if before.geometry == after.geometry:
        return None
    for change in facts.geometry():
        term = change.current
        if term is None:
            continue
        prior = change.comparable
        if isinstance(term, BondAngleOutlier):
            if isinstance(prior, BondAngleOutlier) and not _increased(
                prior.deviation_degrees(), term.deviation_degrees()
            ):
                continue
            kind = "angle"
        else:
            if isinstance(prior, BondLengthOutlier) and not _increased(
                prior.deviation_angstrom(), term.deviation_angstrom()
            ):
                continue
            if policy.allows(term, clash_improved=improved):
                continue
            kind = "bond"
        if prior is None:
            return _unmatched_reason(facts, change)
        names = "-".join(geometry_term_names(term))
        return f"worsened {kind} at {term.residue_id.display_token()} {names}"
    return None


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

    previous = {
        grading_key(bond): bond
        for bond in before_metrics.focus_quality.severe_bond_length_outliers
    }
    changes = []
    for bond in after_metrics.focus_quality.severe_bond_length_outliers:
        prior = previous.get(grading_key(bond))
        if prior is None or _increased(
            prior.deviation_angstrom(), bond.deviation_angstrom()
        ):
            changes.append((prior, bond))
    return tuple(changes)


def refinement_rejected_issue(
    selected_scope: Scope,
    *,
    before_metrics: RefinementAcceptanceMetrics,
    after_metrics: RefinementAcceptanceMetrics,
) -> ValidationIssue:
    """Return one structured issue describing a rejected refinement result."""

    referenced_residue_ids = refinement_focus_residue_ids(selected_scope)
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
