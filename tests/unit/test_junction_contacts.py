"""Check contact attribution without changing the steric search or its profile."""

from dataclasses import replace

import pytest
from tests.support.glycosidic_links import (
    ASN,
    ROOT,
    SER,
    TIP,
    bond,
    deposited_glycan,
    prepare_glycan,
    with_bonds,
)

from protrepair import process_structure
from protrepair.chemistry import (
    ComponentLibrary,
    build_default_component_library,
    build_default_restraint_library,
)
from protrepair.diagnostics import clashes, junction_geometry
from protrepair.diagnostics.clash_pair_generation import PreparedAtomSitePairIndex
from protrepair.diagnostics.clashes import (
    ClashDetectionContext,
    ClashPolicy,
    ClashPoseSeries,
    ClashReport,
    StericClash,
)
from protrepair.diagnostics.junction_geometry import (
    AngleGap,
    BondAngle,
    BondLength,
    BondRole,
    ContactDisposition,
    Direct,
    Via,
    assess_focused_contacts,
    assess_junction_contacts,
)
from protrepair.diagnostics.near_covalent import NearCovalentContactPolicy
from protrepair.diagnostics.parser_readability import RDKitProximityBondCluster
from protrepair.geometry import Vec3
from protrepair.io import FileFormat, read_structure_string
from protrepair.state.chemistry_observation import StructureChemistryObservation
from protrepair.structure import AtomRef, ProteinStructure, ResidueId
from protrepair.structure.backbone_availability import backbone_repair_run
from protrepair.structure.topology import BondRelationshipType
from protrepair.transformer.completion.backbone_rebuild import (
    rebuild_selected_backbones,
)
from protrepair.transformer.discrete import axis_rotation
from protrepair.transformer.discrete.parser_witness_pre_untangle_scoring import (
    ParserWitnessContactAssessmentBasis,
)
from protrepair.transformer.refinement.acceptance import (
    refinement_acceptance_metrics,
)
from protrepair.transformer.refinement.observations import RefinementObservationQuery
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
@pytest.mark.parametrize("share_sites", [False, True])
def test_a_view_retains_the_availability_of_its_binding(
    monkeypatch: pytest.MonkeyPatch, all_sugar: bool, share_sites: bool
) -> None:
    deposit = deposited_glycan(SER)
    source = deposit.read()
    basis = clashes.prepare_clash_detection_basis(
        source, component_library=_LIBRARY, policy=ClashPolicy(include_ligands=True)
    )
    binding = ClashPoseSeries(basis) if share_sites else basis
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
        snapshot = assess_focused_contacts(
            source,
            component_library=_LIBRARY,
            clash_basis=binding,
            focus_residue_ids=_FOCUS,
        )
        assert snapshot.junctions == geometry.touching(_FOCUS)
        assert snapshot.steric == contact_report.touching(_FOCUS)
        assert snapshot.near_covalent is None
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
    assert assess_focused_contacts(
        source,
        component_library=_LIBRARY,
        clash_basis=binding,
        focus_residue_ids=_FOCUS,
    ).steric == rebound.touching(_FOCUS)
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
    candidate = deposit.read()
    _, after = assess_junction_contacts(candidate, component_library=_LIBRARY)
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

    focus = frozenset({neighbor.residue_id})
    for include_ligands in (True, False):
        basis = clashes.prepare_clash_detection_basis(
            source,
            component_library=_LIBRARY,
            policy=ClashPolicy(include_ligands=include_ligands),
        )
        view = assess_focused_contacts(
            candidate,
            component_library=_LIBRARY,
            clash_basis=basis,
            focus_residue_ids=focus,
        )
        assert (collision in view.steric.contacts) is include_ligands
        assert not view.junctions.lengths


@pytest.mark.parametrize("with_hydrogens", [False, True])
def test_asn_flip_rebinds_junctions_and_contacts_for_each_score(
    with_hydrogens: bool,
) -> None:
    """A flipped side chain changes the explanation even at equal raw counts."""
    source = deposited_glycan(ASN).read()
    if with_hydrogens:
        source = prepare_glycan(source).structure

    focus = frozenset({ASN.residue_id})
    policy = ClashPolicy(include_ligands=True)
    basis = clashes.prepare_clash_detection_basis(
        source, component_library=_LIBRARY, policy=policy
    )
    parser = ParserWitnessContactAssessmentBasis.prepare(
        source,
        RDKitProximityBondCluster((ASN.residue_id,), ()),
        component_library=_LIBRARY,
        clash_basis=basis,
    )
    index = source.constitution.residue_index(ASN.residue_id)
    flipped = axis_rotation.build_rotated_axis_correction_candidate(
        structure=source,
        residue_site=source.constitution.residue_site_at(index),
        residue_geometry=source.residue_geometry(index),
        formal_charge_by_atom_name=source.residue_formal_charge_by_atom_name(index),
        definition=axis_rotation.AXIS_ROTATION_CORRECTION_DEFINITIONS["ASN"],
        component_library=_LIBRARY,
        clash_basis=basis,
    )

    for pose, distance, missing_path, near in (
        (source, 1.453, 0, 0),
        (flipped.structure, 3.588, 3, 1),
    ):
        indexed = parser.assess(pose, component_library=_LIBRARY)
        streamed = assess_focused_contacts(
            pose,
            component_library=_LIBRARY,
            focus_residue_ids=focus,
            clash_basis=clashes.prepare_clash_detection_basis(
                pose, component_library=_LIBRARY, policy=policy
            ),
            proximity=NearCovalentContactPolicy(),
        )
        geometry, whole = assess_junction_contacts(pose, component_library=_LIBRARY)
        assert indexed == streamed
        assert indexed.steric == whole.touching(focus)
        assert indexed.junctions == geometry.touching(focus)
        (junction,) = (
            row for row in indexed.junctions.lengths if row.role is BondRole.JUNCTION
        )
        assert junction.ends == (ASN.ref, _C1)
        assert junction.distance == pytest.approx(distance, abs=0.001)
        assert (
            indexed.steric.disposition_counts().get(ContactDisposition.UNEXPLAINED, 0)
            == missing_path
        )
        assert indexed.near_covalent is not None
        assert len(indexed.near_covalent.contacts) == near

        query = RefinementObservationQuery(
            component_library=_LIBRARY,
            restraint_library=build_default_restraint_library(),
            focus_residue_ids=focus,
            clash_basis=basis,
        )
        metrics = refinement_acceptance_metrics(query.observe(pose)).focus_quality
        assert metrics.near_covalent_contact_count == near
        assert metrics.clash_count == len(indexed.steric.contacts) == 4
        assert metrics.clash_overlap_sum_angstrom == sum(
            row.hit.overlap_angstrom for row in indexed.steric.contacts
        )

        if pose is flipped.structure:
            assert flipped.score.focus_clash_count == metrics.clash_count
            assert (
                flipped.score.focus_clash_overlap_sum_angstrom
                == metrics.clash_overlap_sum_angstrom
            )


def test_prepared_contacts_refuse_a_different_chemical_interpretation() -> None:
    source = deposited_glycan(SER).read()
    basis = clashes.prepare_clash_detection_basis(source, component_library=_LIBRARY)
    with pytest.raises(ValueError, match="component library"):
        assess_focused_contacts(
            source,
            component_library=ComponentLibrary(),
            clash_basis=basis,
            focus_residue_ids=_FOCUS,
        )


def test_pose_series_keeps_graph_and_grid_checks_after_binding() -> None:
    source = deposited_glycan(SER).read()
    basis = clashes.prepare_clash_detection_basis(
        source, component_library=_LIBRARY, policy=ClashPolicy(include_ligands=True)
    )
    series = ClashPoseSeries(basis)
    size = basis.candidate_cell_size_angstrom

    def bind(structure: ProteinStructure, spacing: float) -> ClashDetectionContext:
        return series.bind_context(
            structure, component_library=_LIBRARY, candidate_cell_size_angstrom=spacing
        )

    original = bind(source, size)
    with pytest.raises(ValueError, match="immutable constitution and topology"):
        bind(_edit_edge(source, SER.ref, _C1, None, None), size)
    with pytest.raises(ValueError, match="candidate cell size"):
        bind(source, size / 2)
    with pytest.raises(ValueError, match="component library"):
        series.bind_context(
            source,
            component_library=ComponentLibrary(),
            candidate_cell_size_angstrom=size,
        )

    wider = bind(source, size + 1)
    assert wider == basis.bind_context(source, candidate_cell_size_angstrom=size + 1)
    assert (
        wider.detect_clashes()
        == original.detect_clashes()
        == bind(source, size).detect_clashes()
    )


def test_an_excluded_hydrogen_is_not_a_missing_junction_arm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = prepare_glycan(deposited_glycan(ASN).read()).structure
    focus = frozenset({ASN.residue_id})
    index = source.constitution.residue_index(ASN.residue_id)
    parents = source.topology.residue_hydrogen_anchor_by_name(
        constitution=source.constitution, residue_index=index
    )
    (name,) = (h for h, parent in parents.items() if parent == ASN.anchor)
    hydrogen = AtomRef(ASN.residue_id, name)
    monkeypatch.setattr(
        clashes,
        "unresolved_atom_names",
        lambda _, rid: frozenset({name}) if rid in focus else frozenset(),
    )
    for include_h in (True, False):
        basis = clashes.prepare_clash_detection_basis(
            source,
            component_library=_LIBRARY,
            policy=ClashPolicy(include_ligands=True, include_hydrogens=include_h),
        )
        view = assess_focused_contacts(
            source,
            component_library=_LIBRARY,
            clash_basis=basis,
            focus_residue_ids=focus,
        )
        expected = frozenset({hydrogen}) if include_h else frozenset()
        assert view.steric.unavailable == view.junctions.unavailable == expected
        assert any(hydrogen in row.ends for row in view.junctions.lengths) is include_h
        assert (
            any(row.angle is AngleGap.BLOCKED_BY_ARMS for row in view.junctions.angles)
            is include_h
        )


def _donor_source(donor_x: float) -> ProteinStructure:
    return read_structure_string(
        f"""ATOM      1  C   GLY A   1      -1.200   0.000   0.000  1.00 20.00           C
ATOM      2  O   GLY A   1       0.000   0.000   0.000  1.00 20.00           O
TER
ATOM      3  N   GLY B   1    {donor_x:8.3f}   0.000   0.000  0.00 20.00           N
ATOM      4  H   GLY B   1       1.800   0.000   0.000  1.00 20.00           H
ATOM      5  CA  GLY B   1       4.430   0.000   0.000  1.00 20.00           C
END
""",
        FileFormat.PDB,
    )


@pytest.mark.parametrize("donor_x", [3.0, 13.0])
def test_unavailable_donor_cannot_exempt_an_observed_hydrogen_contact(
    donor_x: float,
) -> None:
    stage, availability = rebuild_selected_backbones(_donor_source(donor_x), _LIBRARY)
    with backbone_repair_run(availability):
        _, view = assess_junction_contacts(stage.structure, component_library=_LIBRARY)
    assert view.unavailable == {AtomRef(ResidueId("B", 1), "N")}
    (hit,) = view.raw_report().clashes
    assert (hit.left_atom_name, hit.right_atom_name) == ("O", "H")


def test_pose_series_rechecks_a_donor_outside_the_focused_pair() -> None:
    stage, availability = rebuild_selected_backbones(_donor_source(3.0), _LIBRARY)
    source = stage.structure
    basis = clashes.prepare_clash_detection_basis(source, component_library=_LIBRARY)
    poses = ClashPoseSeries(basis)
    focus = frozenset({ResidueId("A", 1)})
    donor = ResidueId("B", 1)

    def has_hit(structure: ProteinStructure) -> bool:
        actual = assess_focused_contacts(
            structure,
            component_library=_LIBRARY,
            clash_basis=poses,
            focus_residue_ids=focus,
        )
        assert actual == assess_focused_contacts(
            structure,
            component_library=_LIBRARY,
            clash_basis=basis,
            focus_residue_ids=focus,
        )
        return any(
            (row.hit.left_atom_name, row.hit.right_atom_name) == ("O", "H")
            for row in actual.steric.contacts
        )

    assert not has_hit(source)
    geometry = source.residue_geometry(source.constitution.residue_index(donor))
    tilted = geometry.with_atom_geometry(
        "N", geometry.atom_geometry("N").with_position(Vec3(1.8, 1.2, 0.0))
    )
    assert has_hit(source.with_updated_residue_geometries([(donor, tilted)]))
    with backbone_repair_run(availability):
        assert has_hit(source)
    assert not has_hit(source)


def test_hit_identity_order_and_multiplicity_survive_attribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = deposited_glycan(SER).read()
    raw = clashes.detect_clashes(
        source, component_library=_LIBRARY, policy=ClashPolicy(include_ligands=True)
    ).clashes
    weaker = replace(raw[0], overlap_angstrom=raw[0].overlap_angstrom * 0.5)
    supplied = ClashReport((raw[-1], *raw[::-1], weaker))
    monkeypatch.setattr(
        ClashDetectionContext,
        "detect_clashes",
        lambda self, *, focus_residue_ids, prepared_pair_index: supplied,
    )
    _, view = assess_junction_contacts(source, component_library=_LIBRARY)
    assert tuple(map(id, view.raw_report().clashes)) == tuple(map(id, supplied.clashes))
    depths = view.overlaps_by_pair()
    assert len(depths) == len(raw)
    for hit in raw:
        left = AtomRef(hit.left_residue_id, hit.left_atom_name)
        right = AtomRef(hit.right_residue_id, hit.right_atom_name)
        assert depths[min(left, right), max(left, right)] == hit.overlap_angstrom
    assert view.disposition_counts() == {
        ContactDisposition.BONDED_NEIGHBOR: len(supplied.clashes)
    }


def test_search_error_does_not_return_an_empty_assessment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def search_error(
        self: ClashDetectionContext,
        *,
        focus_residue_ids: frozenset[ResidueId] | None,
        prepared_pair_index: PreparedAtomSitePairIndex | None,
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
