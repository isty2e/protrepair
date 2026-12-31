from dataclasses import replace
from itertools import product

import pytest
from tests.support.canonical_builders import (
    atom_payload,
    build_structure,
    chain_payload,
    residue_payload,
)

from protrepair.chemistry import (
    RestraintLibrary,
    build_default_component_library,
    build_default_restraint_library,
)
from protrepair.diagnostics.geometry import (
    BondAngleOutlier,
    BondLengthOutlier,
    HeavyGeometryReport,
)
from protrepair.geometry import Vec3
from protrepair.scope import ResidueSetScope
from protrepair.structure import AtomRef, ResidueId
from protrepair.structure.provenance import FileFormat
from protrepair.transformer.refinement.acceptance import (
    BondOutlierPolicy,
    FocusRefinementQualityMetrics,
    RefinementAcceptanceMetrics,
    WholeStructureParserCompatibilityMetrics,
    product_regression,
    refinement_metrics_order_key,
    refinement_metrics_regressed,
    refinement_metrics_rejected,
    refinement_rejected_issue,
    severe_bond_regressions,
)
from protrepair.transformer.refinement.observations import (
    MeasurementGap,
    ProductEvidence,
    RefinementObservationQuery,
)
from protrepair.transformer.refinement.product_comparison import ProductTransitionFacts

_CE_NZ = BondLengthOutlier(
    ResidueId("A", 1), "LYS", "CE", "NZ", 1.8, 1.49, 0.08, restraint_backed=True
)


def _metrics(
    *,
    readable: bool | None = False,
    clashes: int = 11,
    overlap: float = 5.0,
    proxy_overlap: float = 0.1852622871,
    extra: int = 1,
    heavy: int = 1,
    severe_bonds: tuple[BondLengthOutlier, ...] = (),
    stereo: int = 0,
) -> RefinementAcceptanceMetrics:
    return RefinementAcceptanceMetrics(
        focus_quality=FocusRefinementQualityMetrics(
            clash_count=clashes,
            clash_overlap_sum_angstrom=overlap,
            geometry_outlier_count=len(severe_bonds),
            restraint_backed_geometry_outlier_count=len(severe_bonds),
            severe_bond_length_outliers=severe_bonds,
            stereochemistry_violation_count=stereo,
            near_covalent_contact_count=1,
            worst_near_covalent_overlap_angstrom=proxy_overlap,
            total_near_covalent_overlap_angstrom=proxy_overlap,
        ),
        parser_compatibility=WholeStructureParserCompatibilityMetrics(
            rdkit_sanitize_readable=readable,
            extra_proximity_bond_count=extra,
            extra_heavy_proximity_bond_count=heavy,
        ),
    )


def _lys_tip(
    nz: Vec3 | None, references: RestraintLibrary | None = None
) -> ProductEvidence:
    atoms = (
        atom_payload("CD", "C", Vec3(1.52, 0, 0)),
        atom_payload("CE", "C", Vec3(0, 0, 0)),
    )
    if nz is not None:
        atoms = (*atoms, atom_payload("NZ", "N", nz))
    tip = residue_payload(component_id="LYS", residue_id=_CE_NZ.residue_id, atoms=atoms)
    pose = build_structure(
        chains=(chain_payload("A", (tip,)),), source_format=FileFormat.PDB
    )
    return ProductEvidence.observe(
        pose,
        build_default_component_library(),
        build_default_restraint_library() if references is None else references,
    )


def test_new_reference_missing_atom_and_worse_angle_are_distinct_refusals() -> None:
    point = Vec3(-1, 1.1, 0)
    broad = _lys_tip(point, RestraintLibrary())
    strict = _lys_tip(point)
    assert broad.geometry.is_empty()
    (angle,) = strict.geometry.bond_angle_outliers
    change = next(ProductTransitionFacts(broad, strict).geometry())
    assert broad.measure_term(*change.term) == angle.observed_angle_degrees
    revealed = product_regression(broad, strict)
    assert revealed and "newly applicable restraint" in revealed
    assert "unchanged" in revealed

    incomplete = _lys_tip(None)
    assert incomplete.measure_term(*change.term) is MeasurementGap.MISSING_ATOM
    restored = product_regression(incomplete, strict)
    assert restored and "missing" in restored and "NZ" in restored
    assert "newly applicable restraint" not in restored
    crossed = product_regression(_lys_tip(Vec3(-0.5, 1.4, 0)), strict)
    assert crossed and "newly reported angle outlier" in crossed
    assert "newly applicable restraint" not in crossed
    worse = _lys_tip(Vec3(-1.1, 1, 0))
    refusal = product_regression(strict, worse)
    assert refusal and "worsened angle" in refusal
    assert product_regression(worse, strict) is None


def test_losing_a_measurement_is_distinct_from_changing_its_reference() -> None:
    point = Vec3(-0.5, 1.4, 0)
    strict = _lys_tip(point)
    lost_measurement = product_regression(strict, _lys_tip(None))
    assert lost_measurement and "lost geometry measurement" in lost_measurement
    lost_reference = product_regression(strict, _lys_tip(point, RestraintLibrary()))
    assert lost_reference and "lost geometry reference" in lost_reference

    assert strict.coverage is not None
    template = strict.coverage[0].reference
    alternate = replace(
        template,
        angle_targets=tuple(
            replace(t, target_angle_degrees=t.target_angle_degrees + 1)
            for t in template.angle_targets
        ),
    )
    changed = _lys_tip(point, RestraintLibrary({"LYS": alternate}))
    assert strict.geometry.is_empty() and changed.geometry.is_empty()
    reason = product_regression(strict, changed)
    assert reason and "changed geometry reference" in reason and "CD-CE-NZ" in reason


def test_verified_motion_reports_a_crossing_without_inferring_a_new_reference() -> None:
    scope = frozenset((_CE_NZ.residue_id,))
    query = RefinementObservationQuery(
        focus_residue_ids=scope,
        component_library=build_default_component_library(),
        restraint_library=build_default_restraint_library(),
    )
    before, after = (
        ProductEvidence.for_verified_motion(pose, scope, query.observe(pose))
        for pose in (_lys_tip(Vec3(-0.5, 1.4, 0)).pose, _lys_tip(Vec3(-1, 1.1, 0)).pose)
    )
    reason = product_regression(before, after)
    assert reason and "newly reported angle outlier" in reason
    assert "restraint" not in reason


def test_bond_can_move_and_gain_a_restraint_in_the_same_trial() -> None:
    broad = _lys_tip(Vec3(-0.5, 1.4, 0), RestraintLibrary())
    strict = _lys_tip(Vec3(-0.6, 1.65, 0))
    reason = product_regression(broad, strict)
    assert reason and "newly applicable restraint" in reason
    assert "1.487 -> 1.756" in reason
    close = _lys_tip(Vec3(-0.6, 1.65001, 0), RestraintLibrary())
    small_change = product_regression(close, strict)
    assert small_change and "delta" in small_change and "unchanged" not in small_change


def test_new_angle_reference_does_not_hide_an_independent_bond_regression() -> None:
    after = _lys_tip(Vec3(-1.5, 1.5, 0))
    assert after.coverage is not None
    bonds_only = replace(after.coverage[0].reference, angle_targets=())
    before = _lys_tip(Vec3(-1.25, 1.25, 0), RestraintLibrary({"LYS": bonds_only}))
    facts = ProductTransitionFacts(before, after)
    angle, bond = facts.geometry()
    assert angle.prior == () and isinstance(angle.current, BondAngleOutlier)
    assert before.measure_term(*angle.term) == pytest.approx(
        angle.current.observed_angle_degrees
    )
    assert not before.bound_targets(*angle.term) and after.bound_targets(*angle.term)
    assert isinstance(bond.comparable, BondLengthOutlier)
    assert isinstance(bond.current, BondLengthOutlier)
    assert bond.comparable.deviation_angstrom() < bond.current.deviation_angstrom()

    # Admission still stops at the angle. The bond remains queryable afterwards.
    reason = product_regression(before, after)
    assert reason and "angle" in reason and "newly applicable restraint" in reason
    assert tuple(facts.geometry()) == (angle, bond)
    reverse = tuple(ProductTransitionFacts(after, before).geometry())
    assert reverse[0].current is None and reverse[0].prior == (angle.current,)


def test_multiple_parent_limits_match_reversed_endpoints_but_not_a_new_center() -> None:
    after = _lys_tip(Vec3(-1.0, 1.1, 0))
    (angle,) = after.geometry.bond_angle_outliers
    same = replace(angle, atom_name_1="NZ", atom_name_2="CD")
    wider = replace(angle, maximum_angle_degrees=130.0)
    different = replace(angle, center_atom_name="CD", atom_name_1="CE")
    before = replace(after, geometry=HeavyGeometryReport((), (same, wider, different)))
    matched, unmatched = ProductTransitionFacts(before, after).geometry()
    assert matched.prior == (same, wider)
    assert matched.comparable == same
    assert unmatched.current is None and unmatched.prior == (different,)
    assert product_regression(before, after) is None


def test_ungraded_reference_and_degenerate_angle_are_independent_gaps() -> None:
    posed = _lys_tip(Vec3(-1.3, 0.73, 0))
    assert posed.coverage is not None
    reference = posed.coverage[0].reference
    no_esd = replace(
        reference,
        angle_targets=tuple(
            replace(t, esd_degrees=None) for t in reference.angle_targets
        ),
    )
    ungraded = _lys_tip(Vec3(-1.3, 0.73, 0), RestraintLibrary({"LYS": no_esd}))
    assert ungraded.geometry.is_empty()
    lost = ProductTransitionFacts(posed, ungraded)
    ((term, _),) = lost.lost_measurements()
    assert ungraded.bound_targets(*term)
    assert ungraded.measure_term(*term) == posed.measure_term(*term)
    reason = product_regression(posed, ungraded)
    assert reason and "no ESD" in reason
    degenerate = _lys_tip(Vec3(0, 0, 0))
    assert degenerate.measure_term(*term) is MeasurementGap.UNDEFINED
    both = _lys_tip(Vec3(0, 0, 0), RestraintLibrary({"LYS": no_esd}))
    reason = product_regression(posed, both)
    assert reason and "no ESD" in reason and "undefined angle" in reason
    blocked = replace(posed, unavailable=frozenset((AtomRef(term.residue_id, "NZ"),)))
    assert blocked.measure_term(*term) is MeasurementGap.UNAVAILABLE


@pytest.mark.parametrize("point", [Vec3(-1.3, 0.73, 0), Vec3(-0.7, 1.95, 0)])
def test_an_existing_fallback_outlier_does_not_become_a_new_finding(
    point: Vec3,
) -> None:
    before = _lys_tip(point, RestraintLibrary())
    after = _lys_tip(point)
    assert before.geometry.fallback_outlier_count() == 1
    assert after.geometry.restraint_backed_outlier_count() == 1
    reason = product_regression(before, after)
    assert reason and "previously outside fallback limits" in reason
    assert "unchanged" in reason and "newly applicable restraint" in reason
    assert "newly reported" not in reason and "worsened" not in reason


def test_bond_trade_requires_both_a_grade_and_an_actual_clash_reduction() -> None:
    pair = (AtomRef(_CE_NZ.residue_id, "HZ1"), AtomRef(ResidueId("B", 7), "HG"))
    before = replace(_lys_tip(Vec3(-0.5, 1.4, 0)), overlaps={pair: 0.5})
    mild = replace(_CE_NZ, observed_distance_angstrom=1.63)
    after = replace(
        before, geometry=HeavyGeometryReport((mild,), ()), overlaps={pair: 0.4}
    )
    assert product_regression(before, after, policy=BondOutlierPolicy.PRESERVE)
    assert product_regression(before, after) is None
    assert after.geometry.bond_length_outliers == (mild,)
    assert product_regression(before, replace(after, overlaps=before.overlaps))
    assert product_regression(before, replace(after, overlaps={})) is None
    # Losing a contact by losing its coverage never earns the trade.
    assert product_regression(
        before, replace(after, overlaps={}, unavailable=frozenset(pair))
    )
    alternate = (pair[0], AtomRef(ResidueId("C", 1), "H"))
    assert product_regression(before, replace(after, overlaps={alternate: 0.01}))
    for bond in (_CE_NZ, replace(mild, restraint_backed=False)):
        assert product_regression(
            before, replace(after, geometry=HeavyGeometryReport((bond,), ()))
        )
    angle = BondAngleOutlier(
        _CE_NZ.residue_id, "LYS", "CD", "CE", "NZ", 130.0, 90.0, 125.0, True
    )
    assert product_regression(
        before, replace(after, geometry=HeavyGeometryReport((), (angle,)))
    )


def test_a_count_tie_cannot_hide_a_different_or_worse_term() -> None:
    center = AtomRef(_CE_NZ.residue_id, "CA")
    before = replace(
        _lys_tip(Vec3(-0.6, 1.65, 0)),
        geometry=HeavyGeometryReport((_CE_NZ,), ()),
        assessed=frozenset({center}),
    )
    assert product_regression(before, before) is None
    assert product_regression(before, replace(before, assessed=frozenset()))
    assert product_regression(before, replace(before, violations=frozenset({center})))
    for bond in (
        replace(_CE_NZ, atom_name_1="CD"),
        replace(_CE_NZ, observed_distance_angstrom=1.9),
        replace(_CE_NZ, tolerance_angstrom=0.09),
    ):
        assert product_regression(
            before, replace(before, geometry=HeavyGeometryReport((bond,), ()))
        )


def test_unreadable_proxy_relief_does_not_buy_three_extra_clashes() -> None:
    endpoint = _metrics()
    intermediate = _metrics(clashes=14, proxy_overlap=0.1782656726)

    assert refinement_metrics_order_key(endpoint) < refinement_metrics_order_key(
        intermediate
    )
    assert refinement_metrics_rejected(endpoint, intermediate)
    assert not refinement_metrics_rejected(intermediate, endpoint)


@pytest.mark.parametrize("extra,heavy", [(2, 0), (1, 1)])
def test_actual_parser_bond_relief_precedes_local_contact_proxies(
    extra: int, heavy: int
) -> None:
    parent = _metrics(extra=2, heavy=1)
    candidate = _metrics(
        extra=extra, heavy=heavy, clashes=14, overlap=8.0, proxy_overlap=0.5
    )

    assert refinement_metrics_order_key(candidate) < refinement_metrics_order_key(
        parent
    )
    assert not refinement_metrics_rejected(parent, candidate)
    assert refinement_metrics_rejected(candidate, parent)


def test_clash_relief_can_progress_without_resolving_remote_parser_failure() -> None:
    parent = _metrics()
    candidate = _metrics(clashes=10, proxy_overlap=0.5)

    assert refinement_metrics_order_key(candidate) < refinement_metrics_order_key(
        parent
    )
    assert not refinement_metrics_rejected(parent, candidate)


@pytest.mark.parametrize("readable", [False, True, None])
def test_equal_observed_quality_is_not_regression(readable: bool | None) -> None:
    metrics = _metrics(readable=readable)

    assert not refinement_metrics_regressed(metrics, metrics)
    assert not refinement_metrics_rejected(metrics, metrics)
    assert metrics.parser_compatibility.rdkit_sanitize_readable is readable


def test_readability_recovery_precedes_remaining_contact_quality() -> None:
    unreadable = _metrics(clashes=0, overlap=0, extra=0, heavy=0)
    readable = _metrics(readable=True, clashes=12, extra=0, heavy=0)

    assert refinement_metrics_order_key(readable) < refinement_metrics_order_key(
        unreadable
    )
    assert not refinement_metrics_rejected(unreadable, readable)
    assert refinement_metrics_rejected(readable, unreadable)


def test_unobserved_extra_bonds_do_not_override_clashes() -> None:
    readable = None
    parent = _metrics(readable=readable, extra=2)
    candidate = _metrics(readable=readable, extra=0, heavy=0, clashes=14)

    assert refinement_metrics_order_key(parent) < refinement_metrics_order_key(
        candidate
    )
    assert refinement_metrics_rejected(parent, candidate)


def test_readable_hydrogen_attachment_relief_precedes_clashes() -> None:
    parent = _metrics(readable=True, extra=1, heavy=0, clashes=0)
    candidate = _metrics(readable=True, extra=0, heavy=0, clashes=1)

    assert refinement_metrics_order_key(candidate) < refinement_metrics_order_key(
        parent
    )
    assert not refinement_metrics_rejected(parent, candidate)
    assert refinement_metrics_rejected(candidate, parent)


@pytest.mark.parametrize(
    "stereo,bonds",
    [(1, ()), (0, (_CE_NZ,))],
    ids=["stereo", "severe-bond"],
)
def test_parser_recovery_does_not_bypass_chemical_vetoes(
    stereo: int, bonds: tuple[BondLengthOutlier, ...]
) -> None:
    parent = _metrics()
    candidate = _metrics(
        readable=True, clashes=0, extra=0, heavy=0, stereo=stereo, severe_bonds=bonds
    )

    assert refinement_metrics_order_key(candidate) < refinement_metrics_order_key(
        parent
    )
    assert refinement_metrics_rejected(parent, candidate)


def test_severe_bond_comparison_matches_the_reference_and_unordered_endpoints() -> None:
    parent = _metrics(severe_bonds=(_CE_NZ,))
    shorter = replace(
        _CE_NZ, atom_name_1="NZ", atom_name_2="CE", observed_distance_angstrom=1.1
    )
    assert severe_bond_regressions(parent, _metrics(severe_bonds=(shorter,))) == (
        (_CE_NZ, shorter),
    )
    for different in (
        replace(shorter, residue_id=ResidueId("A", 1, "B")),
        replace(shorter, expected_distance_angstrom=1.48),
        replace(shorter, tolerance_angstrom=0.09),
    ):
        assert severe_bond_regressions(parent, _metrics(severe_bonds=(different,))) == (
            (None, different),
        )


def test_rejection_identifies_the_changed_bond_even_when_the_count_is_flat() -> None:
    scope = ResidueSetScope((_CE_NZ.residue_id,))
    parent = _metrics(clashes=0, severe_bonds=(_CE_NZ,))
    worse = _metrics(
        clashes=1, severe_bonds=(replace(_CE_NZ, observed_distance_angstrom=1.9),)
    )
    assert refinement_metrics_rejected(parent, worse)
    issue = refinement_rejected_issue(scope, before_metrics=parent, after_metrics=worse)
    assert "A:1.CE-NZ" in issue.message
    assert "1.800" in issue.message and "1.900" in issue.message


def test_acceptance_and_ranking_share_one_order_without_chemical_vetoes() -> None:
    observations = tuple(
        _metrics(readable=readable, clashes=clashes, extra=extra, heavy=0)
        for readable, clashes, extra in product([False, True, None], [0, 2], [0, 1])
    )
    for parent, candidate in product(observations, repeat=2):
        worse = refinement_metrics_order_key(candidate) > refinement_metrics_order_key(
            parent
        )
        assert refinement_metrics_regressed(parent, candidate) is worse
        assert refinement_metrics_rejected(parent, candidate) is worse
