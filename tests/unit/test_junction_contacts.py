"""Check contact attribution without changing the steric search or its profile."""

from dataclasses import replace

import pytest
from tests.support.glycosidic_links import (
    ROOT,
    SER,
    TIP,
    bond,
    deposited_glycan,
    with_bonds,
)

from protrepair import process_structure
from protrepair.chemistry import ComponentLibrary, build_default_component_library
from protrepair.diagnostics import clashes, junction_geometry
from protrepair.diagnostics.clash_pair_generation import PreparedAtomSitePairIndex
from protrepair.diagnostics.clashes import (
    ClashDetectionContext,
    ClashPolicy,
    ClashReport,
    StericClash,
)
from protrepair.diagnostics.junction_geometry import (
    AngleGap,
    BondAngle,
    BondLength,
    ContactDisposition,
    Direct,
    Via,
    assess_junction_contacts,
)
from protrepair.state.chemistry_observation import StructureChemistryObservation
from protrepair.structure import AtomRef, ProteinStructure, ResidueId
from protrepair.structure.topology import BondRelationshipType
from protrepair.workflow.contracts import StructureIngressOptions
from protrepair.workflow.contracts.planning import (
    WorkflowLigandContextMode,
    WorkflowPlanningContext,
)
from protrepair.workflow.contracts.policies import LigandPolicy

_LIBRARY = build_default_component_library()
_FOCUS = frozenset({SER.residue_id})
_C1 = AtomRef(ROOT, "C1")
_CROSSING_HITS = frozenset({("CB", "C1"), ("OG", "C1"), ("OG", "C2"), ("OG", "O5")})


def _hit_names(hit: StericClash) -> tuple[str, str]:
    assert (hit.left_residue_id, hit.right_residue_id) == (SER.residue_id, ROOT)
    return hit.left_atom_name, hit.right_atom_name


def _edit_edge(
    source: ProteinStructure,
    left: AtomRef,
    right: AtomRef,
    kind: BondRelationshipType | None,
    order: int | None,
) -> ProteinStructure:
    original = bond(source, left, right)
    assert original is not None
    remaining = tuple(b for b in source.topology.bonds if b != original)
    if kind is not None:
        remaining += (replace(original, relationship_type=kind, order=order),)
    return with_bonds(source, remaining)


@pytest.mark.parametrize(
    ("kind", "order"),
    [
        (BondRelationshipType.COVALENT, 1),
        (BondRelationshipType.COVALENT, None),
        (BondRelationshipType.UNKNOWN, 1),
        (BondRelationshipType.UNKNOWN, None),
        (None, None),
    ],
)
def test_relation_changes_explanations_not_raw_hits(
    kind: BondRelationshipType | None, order: int | None
) -> None:
    source = deposited_glycan(SER).read()
    original = clashes.detect_clashes(
        source, component_library=_LIBRARY, policy=ClashPolicy(include_ligands=True)
    )
    changed = _edit_edge(source, SER.ref, _C1, kind, order)
    _, whole = assess_junction_contacts(changed, component_library=_LIBRARY)
    assert whole.raw_report() == original
    focused = whole.touching(_FOCUS)
    assert {_hit_names(row.hit) for row in focused.contacts} == _CROSSING_HITS

    for row in focused.contacts:
        direct = _hit_names(row.hit) == ("OG", "C1")
        if kind is BondRelationshipType.COVALENT:
            (path,) = row.paths
            if direct:
                assert isinstance(path, BondLength) and path.order == order
            else:
                assert isinstance(path, BondAngle)
            assert row.disposition is ContactDisposition.BONDED_NEIGHBOR
        elif kind is BondRelationshipType.UNKNOWN and direct:
            (path,) = row.paths
            assert isinstance(path, Direct) and path.edge.order == order
            assert row.disposition is ContactDisposition.UNRESOLVED_PATH
        else:
            assert row.paths == ()
            assert row.disposition is ContactDisposition.UNEXPLAINED


@pytest.mark.parametrize("arm", ["C2", "O5"])
@pytest.mark.parametrize(
    "kind", [BondRelationshipType.COVALENT, BondRelationshipType.UNKNOWN, None]
)
def test_a_local_template_cannot_replace_a_missing_support_arm(
    arm: str, kind: BondRelationshipType | None
) -> None:
    source = deposited_glycan(SER).read()
    changed = _edit_edge(source, _C1, AtomRef(ROOT, arm), kind, None)
    _, whole = assess_junction_contacts(changed, component_library=_LIBRARY)
    focused = whole.touching(_FOCUS)
    rows = {_hit_names(row.hit): row for row in focused.contacts}
    assert rows.keys() == _CROSSING_HITS

    affected = rows.pop(("OG", arm))
    assert all(
        row.disposition is ContactDisposition.BONDED_NEIGHBOR for row in rows.values()
    )
    if kind is BondRelationshipType.COVALENT:
        (path,) = affected.paths
        assert isinstance(path, BondAngle)
        assert affected.disposition is ContactDisposition.BONDED_NEIGHBOR
    elif kind is BondRelationshipType.UNKNOWN:
        (path,) = affected.paths
        assert isinstance(path, Via)
        assert affected.disposition is ContactDisposition.UNRESOLVED_PATH
    else:
        assert not affected.paths
        assert affected.disposition is ContactDisposition.UNEXPLAINED


@pytest.mark.parametrize("all_sugar", [False, True])
def test_a_view_retains_the_availability_of_its_binding(
    monkeypatch: pytest.MonkeyPatch, all_sugar: bool
) -> None:
    deposit = deposited_glycan(SER)
    source = deposit.read()
    names = (
        frozenset(ref.atom_name for ref in deposit.atoms if ref.residue_id == ROOT)
        if all_sugar
        else frozenset({"C1"})
    )
    with monkeypatch.context() as hidden:
        hidden.setattr(
            clashes,
            "unresolved_atom_names",
            lambda _, rid: names if rid == ROOT else frozenset(),
        )
        geometry, contact_report = assess_junction_contacts(
            source, component_library=_LIBRARY
        )
        observed = StructureChemistryObservation(
            source
        ).interaction_facts.ligand_contacts
        assert observed is not None
        assert observed.unavailable == contact_report.unavailable
        assert (
            observed.hydrogen_inclusive_contacts
            == contact_report.touching(_FOCUS).contacts
        )

    _, rebound = assess_junction_contacts(source, component_library=_LIBRARY)
    assert rebound.touching(_FOCUS).disposition_counts() == {
        ContactDisposition.BONDED_NEIGHBOR: 4
    }
    assert not rebound.unavailable
    focused = contact_report.touching(_FOCUS)
    assert geometry.unavailable == frozenset(AtomRef(ROOT, name) for name in names)
    assert focused.unavailable is geometry.unavailable
    assert focused.touching(frozenset()).unavailable is geometry.unavailable
    assert geometry.touching(frozenset()).unavailable is geometry.unavailable
    if all_sugar:
        assert not focused.contacts
        assert geometry.angles
    else:
        assert {_hit_names(row.hit) for row in focused.contacts} == {
            ("OG", "C2"),
            ("OG", "O5"),
        }
        for row in focused.contacts:
            (path,) = row.paths
            assert (
                isinstance(path, BondAngle) and path.angle is AngleGap.BLOCKED_BY_ARMS
            )
            assert row.hit.distance_angstrom > 0.0
            assert row.disposition is ContactDisposition.UNUSABLE_PATH_WITNESS


def test_focused_views_match_streaming_and_indexed_search_on_the_same_sites(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bound = []

    def capture(
        structure: ProteinStructure,
        *,
        component_library: ComponentLibrary,
        policy: ClashPolicy,
    ) -> ClashDetectionContext:
        context = clashes.prepare_clash_detection_context(
            structure, component_library=component_library, policy=policy
        )
        bound.append(context)
        return context

    monkeypatch.setattr(junction_geometry, "prepare_clash_detection_context", capture)
    source = deposited_glycan(SER).read()
    geometry, contacts = assess_junction_contacts(source, component_library=_LIBRARY)
    (context,) = bound
    assert contacts.policy is context.policy
    assert contacts.policy == ClashPolicy(include_ligands=True)
    for focus in (
        None,
        frozenset(),
        _FOCUS,
        frozenset({TIP}),
        frozenset({SER.residue_id, ROOT}),
    ):
        view = contacts if focus is None else contacts.touching(focus)
        measured, searched = assess_junction_contacts(
            source, component_library=_LIBRARY, focus_residue_ids=focus
        )
        assert measured == geometry
        assert searched == view
        index = PreparedAtomSitePairIndex(
            atom_sites=context.atom_sites, focus_residue_ids=focus
        )
        assert view.raw_report() == context.detect_clashes(focus_residue_ids=focus)
        assert view.raw_report() == context.detect_clashes(
            focus_residue_ids=focus, prepared_pair_index=index
        )

    projected = clashes.prepare_projected_clash_detection_context(
        source,
        residue_ids=tuple(_FOCUS),
        component_library=_LIBRARY,
        policy=contacts.policy,
    )
    assert projected.detect_clashes().is_empty()
    assert len(contacts.touching(_FOCUS).contacts) == 4
    selected = geometry.touching(_FOCUS)
    assert selected.angles and len(selected.angles) < len(geometry.angles)
    assert any(
        angle.left not in selected.lengths or angle.right not in selected.lengths
        for angle in selected.angles
    )


def test_branch_counts_bonded_mixed_hits_but_not_sugar_sugar_hits() -> None:
    source = deposited_glycan(SER).read()
    result = process_structure(
        source,
        ingress=StructureIngressOptions(ligand_policy=LigandPolicy.KEEP),
        planning_context=WorkflowPlanningContext(
            ligand_context_mode=WorkflowLigandContextMode.CONSIDER_IF_PRESENT,
        ),
    )
    assert result.structure.geometry == source.geometry
    assert result.branch_report is not None
    branch = result.branch_report.preferred_outcome()
    contacts = branch.ligand_contacts
    assert contacts is not None

    _, whole = assess_junction_contacts(result.structure, component_library=_LIBRARY)
    sugar_pairs = whole.touching(frozenset({TIP})).contacts
    assert len(sugar_pairs) == 4
    assert contacts.policy == whole.policy
    assert contacts.hydrogen_inclusive_contacts == whole.touching(_FOCUS).contacts
    assert not any(row in sugar_pairs for row in contacts.hydrogen_inclusive_contacts)
    assert len(whole.raw_report().clashes) == 8
    assert {_hit_names(c.hit) for c in contacts.selected_contacts} == _CROSSING_HITS
    assert all(
        c.disposition is ContactDisposition.BONDED_NEIGHBOR
        for c in contacts.selected_contacts
    )
    assert branch.branch_quality_score.ligand_aware_clash_count == 4


def test_new_pose_does_not_borrow_an_explanation_for_an_unlinked_collision() -> None:
    deposit = deposited_glycan(SER)
    neighbor = AtomRef(ResidueId("A", 206), "CA")
    source = deposit.read()
    _, before = assess_junction_contacts(source, component_library=_LIBRARY)
    deposit.move(neighbor, deposit.position(_C1) + (0.5, 0.0, 0.0))
    _, after = assess_junction_contacts(deposit.read(), component_library=_LIBRARY)
    key = (neighbor.residue_id, neighbor.atom_name, ROOT, "C1")

    def matches(hit: StericClash) -> bool:
        return (
            hit.left_residue_id,
            hit.left_atom_name,
            hit.right_residue_id,
            hit.right_atom_name,
        ) == key

    assert not any(matches(row.hit) for row in before.contacts)
    (collision,) = (row for row in after.contacts if matches(row.hit))
    assert collision.hit.distance_angstrom == pytest.approx(0.5)
    assert not collision.paths
    assert collision.disposition is ContactDisposition.UNEXPLAINED


def test_hit_identity_order_and_multiplicity_survive_attribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = deposited_glycan(SER).read()
    raw = clashes.detect_clashes(
        source, component_library=_LIBRARY, policy=ClashPolicy(include_ligands=True)
    ).clashes
    supplied = ClashReport((raw[-1], *raw[::-1], raw[0]))
    monkeypatch.setattr(
        ClashDetectionContext,
        "detect_clashes",
        lambda self, *, focus_residue_ids: supplied,
    )
    _, view = assess_junction_contacts(source, component_library=_LIBRARY)
    assert tuple(map(id, view.raw_report().clashes)) == tuple(map(id, supplied.clashes))
    assert view.disposition_counts() == {
        ContactDisposition.BONDED_NEIGHBOR: len(supplied.clashes)
    }


def test_search_error_does_not_return_an_empty_assessment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def search_error(
        self: ClashDetectionContext, *, focus_residue_ids: frozenset[ResidueId] | None
    ) -> ClashReport:
        raise RuntimeError("contact index unavailable")

    source = deposited_glycan(SER).read()
    observation = StructureChemistryObservation(source, component_library=_LIBRARY)
    with monkeypatch.context() as broken:
        broken.setattr(ClashDetectionContext, "detect_clashes", search_error)
        with pytest.raises(RuntimeError, match="contact index unavailable"):
            assess_junction_contacts(source, component_library=_LIBRARY)
        with pytest.raises(RuntimeError, match="contact index unavailable"):
            _ = observation.interaction_facts

    assert observation.interaction_facts.ligand_aware_clash_count == 4
