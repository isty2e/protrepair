from dataclasses import replace
from itertools import product

import pytest

from protrepair.diagnostics.geometry import (
    BondAngleOutlier,
    BondLengthOutlier,
    HeavyGeometryReport,
)
from protrepair.scope import ResidueSetScope
from protrepair.structure import AtomRef, ResidueId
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
from protrepair.transformer.refinement.observations import ProductEvidence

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


def test_bond_trade_requires_both_a_grade_and_an_actual_clash_reduction() -> None:
    pair = (AtomRef(_CE_NZ.residue_id, "HZ1"), AtomRef(ResidueId("B", 7), "HG"))
    before = ProductEvidence(
        HeavyGeometryReport((), ()),
        (),
        frozenset(),
        frozenset(),
        {pair: 0.5},
        frozenset(),
    )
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
    before = ProductEvidence(
        HeavyGeometryReport((_CE_NZ,), ()),
        (),
        frozenset(),
        frozenset({center}),
        {},
        frozenset(),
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
