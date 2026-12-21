from math import isclose
from unittest.mock import patch

import pytest
from tests.support.canonical_builders import (
    atom_payload,
    build_structure,
    chain_payload,
    residue_payload,
)

from protrepair.chemistry import (
    UnknownElementRadiusError,
    build_default_component_library,
)
from protrepair.chemistry.component.library import ComponentLibrary
from protrepair.diagnostics.clashes import (
    detect_clashes_from_context,
    prepare_clash_detection_basis,
    prepare_clash_detection_context,
)
from protrepair.diagnostics.near_covalent import (
    detect_near_covalent_contacts_from_context,
)
from protrepair.diagnostics.parser_readability import (
    RDKitProximityBondCluster,
    RDKitProximityBondWitness,
    measure_rdkit_no_conect_extra_heavy_proximity_bond_count,
    rdkit_no_conect_extra_proximity_bond_clusters,
)
from protrepair.geometry import Vec3
from protrepair.io import FileFormat
from protrepair.io.pdb_projection import (
    prepare_rdkit_no_conect_pdb_block_projector,
)
from protrepair.structure import ProteinStructure
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.snapshot import ProteinStructureSnapshot
from protrepair.transformer.context import ProteinTransformationContext
from protrepair.transformer.discrete import (
    build_parser_witness_pre_untangle_candidate,
    parser_witness_pre_untangle_score,
)
from protrepair.transformer.discrete import parser_witness_pre_untangle as parser_module
from protrepair.transformer.discrete import (
    parser_witness_pre_untangle_materialization as parser_materialization_module,
)
from protrepair.transformer.discrete import (
    parser_witness_pre_untangle_scoring as parser_scoring_module,
)
from protrepair.transformer.discrete.parser_witness_pre_untangle_scoring import (
    ParserWitnessContactAssessmentBasis,
)
from protrepair.transformer.discrete.parser_witness_pre_untangle_types import (
    ParserWitnessPreUntangleCandidateRank,
)
from protrepair.transformer.local import (
    LocalScopeSpec,
    atom_input_from_local_scope_spec,
)


def test_parser_witness_pre_untangle_rotates_sidechain_without_moving_axis() -> None:
    tyr_id = ResidueId("A", 1)
    obstacle_id = ResidueId("B", 1)
    structure = build_structure(
        chains=(
            chain_payload(
                "A",
                (
                    residue_payload(
                        component_id="TYR",
                        residue_id=tyr_id,
                        atoms=(
                            atom_payload("CA", "C", Vec3(0.0, 0.0, 0.0)),
                            atom_payload("CB", "C", Vec3(1.5, 0.0, 0.0)),
                            atom_payload("CG", "C", Vec3(2.4, 0.5, 0.0)),
                            atom_payload("CD1", "C", Vec3(3.0, 1.2, 0.0)),
                            atom_payload("CD2", "C", Vec3(3.0, -0.2, 0.0)),
                            atom_payload("CE1", "C", Vec3(3.8, 1.1, 0.0)),
                            atom_payload("CE2", "C", Vec3(3.8, -0.1, 0.0)),
                            atom_payload("CZ", "C", Vec3(4.2, 0.5, 0.0)),
                            atom_payload("OH", "O", Vec3(5.0, 0.5, 0.0)),
                        ),
                    ),
                ),
            ),
            chain_payload(
                "B",
                (
                    residue_payload(
                        component_id="ALA",
                        residue_id=obstacle_id,
                        atoms=(atom_payload("C", "C", Vec3(5.0, 0.5, 0.3)),),
                    ),
                ),
            ),
        ),
        source_format=FileFormat.PDB,
    )
    cluster = RDKitProximityBondCluster(
        residue_ids=(tyr_id, obstacle_id),
        bonds=(
            RDKitProximityBondWitness(
                atom_ref_1=AtomRef(tyr_id, "OH"),
                atom_ref_2=AtomRef(obstacle_id, "C"),
                element_1="O",
                element_2="C",
                is_known_component_bond=False,
            ),
        ),
    )
    snapshot = ProteinStructureSnapshot.from_structure(structure)
    scope_spec = LocalScopeSpec.from_residues(cluster.residue_ids)
    component_library = build_default_component_library()
    atom_input = atom_input_from_local_scope_spec(
        snapshot,
        scope_spec,
        component_library=component_library,
    )

    candidate = build_parser_witness_pre_untangle_candidate(
        snapshot,
        atom_input,
        cluster,
        component_library=component_library,
    )

    assert candidate is not None
    assert candidate.score < parser_witness_pre_untangle_score(structure, cluster)
    assert candidate.structure.residue_geometry(
        candidate.structure.constitution.residue_index(tyr_id)
    ).position("CA") == structure.residue_geometry(
        structure.constitution.residue_index(tyr_id)
    ).position("CA")
    assert candidate.structure.residue_geometry(
        candidate.structure.constitution.residue_index(tyr_id)
    ).position("CB") == structure.residue_geometry(
        structure.constitution.residue_index(tyr_id)
    ).position("CB")
    before_tyr_geometry = structure.residue_geometry(
        structure.constitution.residue_index(tyr_id)
    )
    after_tyr_geometry = candidate.structure.residue_geometry(
        candidate.structure.constitution.residue_index(tyr_id)
    )
    assert after_tyr_geometry.position("OH").distance_to(
        structure.residue_geometry(
            structure.constitution.residue_index(obstacle_id)
        ).position("C")
    ) > before_tyr_geometry.position("OH").distance_to(
        structure.residue_geometry(
            structure.constitution.residue_index(obstacle_id)
        ).position("C")
    )
    assert isclose(
        after_tyr_geometry.position("CG").distance_to(
            after_tyr_geometry.position("CD1")
        ),
        before_tyr_geometry.position("CG").distance_to(
            before_tyr_geometry.position("CD1")
        ),
    )


def test_parser_witness_pre_untangle_score_uses_element_aware_clearance() -> None:
    """False-proximity scoring should not use a carbon-only fixed cutoff."""

    cys_id = ResidueId("A", 1)
    ala_id = ResidueId("B", 1)
    structure = build_structure(
        chains=(
            chain_payload(
                "A",
                (
                    residue_payload(
                        component_id="CYS",
                        residue_id=cys_id,
                        atoms=(atom_payload("SG", "S", Vec3(0.0, 0.0, 0.0)),),
                    ),
                ),
            ),
            chain_payload(
                "B",
                (
                    residue_payload(
                        component_id="ALA",
                        residue_id=ala_id,
                        atoms=(atom_payload("CB", "C", Vec3(1.98, 0.0, 0.0)),),
                    ),
                ),
            ),
        ),
        source_format=FileFormat.PDB,
    )
    cluster = RDKitProximityBondCluster(
        residue_ids=(cys_id, ala_id),
        bonds=(
            RDKitProximityBondWitness(
                atom_ref_1=AtomRef(cys_id, "SG"),
                atom_ref_2=AtomRef(ala_id, "CB"),
                element_1="S",
                element_2="C",
                is_known_component_bond=False,
            ),
        ),
    )

    score = parser_witness_pre_untangle_score(structure, cluster)

    assert score.unresolved_contact_count == 1
    assert score.total_overlap_angstrom > 0.0


def test_parser_witness_scoring_reports_unknown_radius_elements_once() -> None:
    """Witness scoring should aggregate unknown covalent radii before ranking."""

    cys_id = ResidueId("A", 1)
    ala_id = ResidueId("B", 1)
    structure = build_structure(
        chains=(
            chain_payload(
                "A",
                (
                    residue_payload(
                        component_id="CYS",
                        residue_id=cys_id,
                        atoms=(atom_payload("SG", "S", Vec3(0.0, 0.0, 0.0)),),
                    ),
                ),
            ),
            chain_payload(
                "B",
                (
                    residue_payload(
                        component_id="ALA",
                        residue_id=ala_id,
                        atoms=(atom_payload("CB", "C", Vec3(1.98, 0.0, 0.0)),),
                    ),
                ),
            ),
        ),
        source_format=FileFormat.PDB,
    )
    cluster = RDKitProximityBondCluster(
        residue_ids=(cys_id, ala_id),
        bonds=(
            RDKitProximityBondWitness(
                atom_ref_1=AtomRef(cys_id, "SG"),
                atom_ref_2=AtomRef(ala_id, "CB"),
                element_1="XX",
                element_2="C1",
                is_known_component_bond=False,
            ),
            RDKitProximityBondWitness(
                atom_ref_1=AtomRef(cys_id, "SG"),
                atom_ref_2=AtomRef(ala_id, "CB"),
                element_1="XX",
                element_2="C",
                is_known_component_bond=False,
            ),
        ),
    )

    with pytest.raises(UnknownElementRadiusError) as error_info:
        parser_scoring_module.parser_witness_scoring_context(structure, cluster)

    message = str(error_info.value)
    assert (
        "parser-witness pre-untangle scoring has unresolved covalent radius" in message
    )
    assert message.count("XX") == 1
    assert "C1" in message


def test_parser_witness_pre_untangle_deduplicates_rotation_plans_per_residue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated witness endpoints in one residue should not duplicate CA-CB plans."""

    tyr_id = ResidueId("A", 1)
    other_id = ResidueId("B", 1)
    component_library = build_default_component_library()
    structure = build_structure(
        chains=(
            chain_payload(
                "A",
                (
                    residue_payload(
                        component_id="TYR",
                        residue_id=tyr_id,
                        atoms=(
                            atom_payload("CA", "C", Vec3(0.0, 0.0, 0.0)),
                            atom_payload("CB", "C", Vec3(1.5, 0.0, 0.0)),
                            atom_payload("CG", "C", Vec3(2.4, 0.5, 0.0)),
                            atom_payload("CD1", "C", Vec3(3.0, 1.2, 0.0)),
                            atom_payload("CD2", "C", Vec3(3.0, -0.2, 0.0)),
                            atom_payload("CE1", "C", Vec3(3.8, 1.1, 0.0)),
                            atom_payload("CE2", "C", Vec3(3.8, -0.1, 0.0)),
                            atom_payload("CZ", "C", Vec3(4.2, 0.5, 0.0)),
                            atom_payload("OH", "O", Vec3(5.0, 0.5, 0.0)),
                        ),
                    ),
                ),
            ),
            chain_payload(
                "B",
                (
                    residue_payload(
                        component_id="ALA",
                        residue_id=other_id,
                        atoms=(atom_payload("C", "C", Vec3(5.0, 0.5, 0.3)),),
                    ),
                ),
            ),
        ),
        source_format=FileFormat.PDB,
    )
    cluster = RDKitProximityBondCluster(
        residue_ids=(tyr_id, other_id),
        bonds=(
            RDKitProximityBondWitness(
                atom_ref_1=AtomRef(tyr_id, "OH"),
                atom_ref_2=AtomRef(other_id, "C"),
                element_1="O",
                element_2="C",
                is_known_component_bond=False,
            ),
            RDKitProximityBondWitness(
                atom_ref_1=AtomRef(tyr_id, "CZ"),
                atom_ref_2=AtomRef(other_id, "C"),
                element_1="C",
                element_2="C",
                is_known_component_bond=False,
            ),
        ),
    )
    counted_atom_refs: list[str] = []
    module_path = (
        "protrepair.transformer.discrete.parser_witness_pre_untangle_materialization"
    )
    original_plan_builder = parser_materialization_module.sidechain_root_rotation_plan

    def counted_plan_builder(*args, **kwargs):
        atom_ref = args[1]
        counted_atom_refs.append(atom_ref.display_token())
        return original_plan_builder(*args, **kwargs)

    monkeypatch.setattr(
        f"{module_path}.sidechain_root_rotation_plan",
        counted_plan_builder,
    )

    plans = parser_materialization_module.deduplicated_sidechain_root_rotation_plans(
        structure,
        cluster,
        component_library=component_library,
    )

    assert len(plans) == 1
    assert len([token for token in counted_atom_refs if token.startswith("A:1.")]) == 1


def _serine_witnesses(
    component_library: ComponentLibrary, *, pairs: int
) -> ProteinTransformationContext:
    """Build independent OG...C parser witnesses with rotatable hydroxyls."""

    chains = []
    for index in range(pairs):
        x = 12.0 * index
        donor, obstacle = (("A", "B"), ("C", "D"))[index]
        serine = residue_payload(
            component_id="SER",
            residue_id=ResidueId(donor, 1),
            atoms=(
                atom_payload("CA", "C", Vec3(x, 0.0, 0.0)),
                atom_payload("CB", "C", Vec3(x + 1.5, 0.0, 0.0)),
                atom_payload("OG", "O", Vec3(x + 2.1, 1.28, 0.0)),
                atom_payload("HG", "H", Vec3(x + 3.04, 1.28, 0.0)),
            ),
        )
        alanine = residue_payload(
            component_id="ALA",
            residue_id=ResidueId(obstacle, 1),
            atoms=(atom_payload("C", "C", Vec3(x + 2.1, 2.2, 0.5)),),
        )
        chains.extend(
            (chain_payload(donor, (serine,)), chain_payload(obstacle, (alanine,)))
        )

    structure = build_structure(chains=tuple(chains), source_format=FileFormat.PDB)
    snapshot = ProteinStructureSnapshot.from_structure(structure)
    atom_input = atom_input_from_local_scope_spec(
        snapshot,
        LocalScopeSpec.from_residues(
            tuple(r.residue_id for r in structure.constitution.residue_slots)
        ),
        component_library=component_library,
    )
    return ProteinTransformationContext.from_snapshot_atom_input(snapshot, atom_input)


def test_transform_reuses_parser_and_contact_work_across_two_clusters() -> None:
    library = build_default_component_library()
    context = _serine_witnesses(library, pairs=2)
    source = context.source_snapshot.structure
    projector = prepare_rdkit_no_conect_pdb_block_projector(source)
    assert (
        len(
            rdkit_no_conect_extra_proximity_bond_clusters(
                source, component_library=library
            )
        )
        == 2
    )

    with (
        patch.object(
            parser_module,
            "prepare_near_covalent_contact_basis",
            wraps=parser_module.prepare_near_covalent_contact_basis,
        ) as prepare_contacts,
        patch.object(
            parser_module,
            "prepare_rdkit_no_conect_pdb_block_projector",
            wraps=prepare_rdkit_no_conect_pdb_block_projector,
        ) as prepare_projection,
        patch.object(
            parser_scoring_module,
            "measure_rdkit_no_conect_extra_heavy_proximity_bond_count",
            wraps=measure_rdkit_no_conect_extra_heavy_proximity_bond_count,
        ) as measure,
        patch.object(
            ParserWitnessContactAssessmentBasis,
            "assess",
            autospec=True,
            side_effect=ParserWitnessContactAssessmentBasis.assess,
        ) as assess,
    ):
        result = parser_module.ParserWitnessPreUntangleTransformer(
            library,
            pdb_block_projector=projector,
        ).transform(context)

    assert not rdkit_no_conect_extra_proximity_bond_clusters(
        result.structure, component_library=library
    )
    prepare_contacts.assert_called_once()
    prepare_projection.assert_not_called()
    probed = [call.args[0].geometry for call in measure.call_args_list]
    assert result.structure.geometry in probed
    assert source.geometry not in probed
    assert len(probed) == len(set(probed))
    assert all(
        call.kwargs["known_bond_lookup"] is not None for call in measure.call_args_list
    )
    assert all(
        call.kwargs["pdb_block_projector"] is not None
        for call in measure.call_args_list
    )

    # A parser count belongs to a pose; a contact assessment also depends on the focus.
    assessed = [
        (call.args[0].focus_residue_ids, call.args[1].geometry)
        for call in assess.call_args_list
    ]
    assert len({focus for focus, _ in assessed}) == 2
    assert len(assessed) == len(set(assessed))


def test_exhaustive_search_ranks_only_poses_with_minimum_parser_burden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library = build_default_component_library()
    context = _serine_witnesses(library, pairs=1)
    snapshot = context.source_snapshot
    (cluster,) = rdkit_no_conect_extra_proximity_bond_clusters(
        snapshot.structure, component_library=library
    )
    monkeypatch.setattr(
        parser_module, "PARSER_WITNESS_PRE_UNTANGLE_PRIMARY_ANGLE_DEGREES", ()
    )

    with (
        patch.object(
            parser_scoring_module,
            "measure_rdkit_no_conect_extra_heavy_proximity_bond_count",
            wraps=measure_rdkit_no_conect_extra_heavy_proximity_bond_count,
        ) as measure,
        patch.object(
            ParserWitnessContactAssessmentBasis,
            "assess",
            autospec=True,
            side_effect=ParserWitnessContactAssessmentBasis.assess,
        ) as assess,
    ):
        candidate = build_parser_witness_pre_untangle_candidate(
            snapshot,
            context.atom_input,
            cluster,
            component_library=library,
            baseline_extra_heavy_proximity_bond_count=len(cluster.bonds),
        )

    burdens = {
        call.args[0].geometry: measure_rdkit_no_conect_extra_heavy_proximity_bond_count(
            call.args[0],
            component_library=library,
        )
        for call in measure.call_args_list
    }
    assert set(burdens.values()) == {0, 1}
    assert snapshot.structure.geometry not in burdens
    ranked = {call.args[1].geometry for call in assess.call_args_list}
    assert ranked - {snapshot.structure.geometry} == {
        pose for pose, count in burdens.items() if count == 0
    }
    assert candidate is not None
    assert (
        candidate.parser_extra_heavy_proximity_bond_count
        == burdens[candidate.structure.geometry]
        == 0
    )
    assert candidate.score < parser_witness_pre_untangle_score(
        snapshot.structure, cluster
    )


@pytest.mark.parametrize("angle_degrees", (-30, 0, 30))
def test_parser_witness_contact_basis_preserves_candidate_rank(
    angle_degrees: int,
) -> None:
    """Prepared contact facts must preserve the exact candidate rank tuple."""

    structure, cluster = _parser_witness_contact_fixture()
    component_library = build_default_component_library()
    target_score = parser_witness_pre_untangle_score(structure, cluster)
    focus_residue_ids = frozenset(cluster.residue_ids)
    clash_context = prepare_clash_detection_context(
        structure,
        component_library=component_library,
    )
    focus_clashes = detect_clashes_from_context(
        clash_context,
        focus_residue_ids=focus_residue_ids,
    ).clashes
    near_covalent_contacts = detect_near_covalent_contacts_from_context(
        structure,
        clash_context,
        focus_residue_ids=focus_residue_ids,
    )
    expected_rank = ParserWitnessPreUntangleCandidateRank(
        parser_extra_heavy_proximity_bond_count=1,
        focus_near_covalent_contact_count=len(near_covalent_contacts),
        focus_total_near_covalent_overlap_angstrom=sum(
            contact.overlap_angstrom for contact in near_covalent_contacts
        ),
        focus_clash_count=len(focus_clashes),
        target_score=target_score,
        absolute_angle_degrees=abs(angle_degrees),
        angle_degrees=angle_degrees,
    )
    contact_assessment_basis = ParserWitnessContactAssessmentBasis.prepare(
        structure,
        cluster,
        component_library=component_library,
    )
    observed = contact_assessment_basis.assess(
        structure, component_library=component_library
    )
    assert observed.steric.raw_report().clashes == focus_clashes
    assert observed.near_covalent is not None
    assert observed.near_covalent.contacts == near_covalent_contacts
    assert not observed.junctions.lengths
    assert not observed.junctions.angles
    assert not observed.junctions.uncertain

    actual_rank = parser_scoring_module.parser_witness_pre_untangle_candidate_rank(
        structure,
        cluster,
        target_score=target_score,
        angle_degrees=angle_degrees,
        component_library=component_library,
        contact_assessment_basis=contact_assessment_basis,
        parser_extra_heavy_proximity_bond_count=1,
    )

    assert actual_rank == expected_rank


def test_parser_witness_contact_basis_rejects_mismatched_cluster_and_basis() -> None:
    """Prepared rank facts must remain bound to one focus and clash basis."""

    structure, cluster = _parser_witness_contact_fixture()
    component_library = build_default_component_library()
    clash_basis = prepare_clash_detection_basis(
        structure,
        component_library=component_library,
    )
    contact_assessment_basis = ParserWitnessContactAssessmentBasis.prepare(
        structure,
        cluster,
        component_library=component_library,
        clash_basis=clash_basis,
    )
    target_score = parser_witness_pre_untangle_score(structure, cluster)
    mismatched_cluster = RDKitProximityBondCluster(
        residue_ids=(cluster.residue_ids[0],),
        bonds=cluster.bonds,
    )

    with pytest.raises(ValueError, match="matching cluster"):
        parser_scoring_module.parser_witness_pre_untangle_candidate_rank(
            structure,
            mismatched_cluster,
            target_score=target_score,
            angle_degrees=30,
            component_library=component_library,
            contact_assessment_basis=contact_assessment_basis,
            parser_extra_heavy_proximity_bond_count=1,
        )

    independent_clash_basis = prepare_clash_detection_basis(
        structure,
        component_library=component_library,
    )
    with pytest.raises(ValueError, match="conflicts with clash basis"):
        parser_scoring_module.parser_witness_pre_untangle_candidate_rank(
            structure,
            cluster,
            target_score=target_score,
            angle_degrees=30,
            component_library=component_library,
            clash_basis=independent_clash_basis,
            contact_assessment_basis=contact_assessment_basis,
            parser_extra_heavy_proximity_bond_count=1,
        )


def test_transform_does_not_prepare_contact_basis_without_rotation_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-rotatable witness cluster remains a no-op before radius preparation."""

    structure, cluster = _parser_witness_contact_fixture()
    component_library = build_default_component_library()
    snapshot = ProteinStructureSnapshot.from_structure(structure)
    atom_input = atom_input_from_local_scope_spec(
        snapshot,
        LocalScopeSpec.from_residues(cluster.residue_ids),
        component_library=component_library,
    )
    monkeypatch.setattr(
        parser_module,
        "rdkit_no_conect_extra_proximity_bond_clusters",
        lambda *_args, **_kwargs: (cluster,),
    )
    monkeypatch.setattr(
        parser_module,
        "prepare_rdkit_no_conect_known_bond_lookup",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        parser_module,
        "prepare_rdkit_no_conect_pdb_block_projector",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        parser_module,
        "prepare_clash_detection_basis",
        lambda *_args, **_kwargs: pytest.fail(
            "contact facts must stay lazy until a rotation plan exists"
        ),
    )

    result = parser_module.ParserWitnessPreUntangleTransformer(
        component_library
    ).transform(
        ProteinTransformationContext(
            source_snapshot=snapshot,
            atom_input=atom_input,
            supporting_structures=(),
        )
    )

    assert result is snapshot


def _parser_witness_contact_fixture() -> tuple[
    ProteinStructure, RDKitProximityBondCluster
]:
    """Return a compact two-residue parser-witness contact fixture."""

    left_id = ResidueId("A", 1)
    right_id = ResidueId("B", 1)
    structure = build_structure(
        chains=(
            chain_payload(
                "A",
                (
                    residue_payload(
                        component_id="ALA",
                        residue_id=left_id,
                        atoms=(atom_payload("CB", "C", Vec3(0.0, 0.0, 0.0)),),
                    ),
                ),
            ),
            chain_payload(
                "B",
                (
                    residue_payload(
                        component_id="ALA",
                        residue_id=right_id,
                        atoms=(atom_payload("CB", "C", Vec3(1.5, 0.0, 0.0)),),
                    ),
                ),
            ),
        ),
        source_format=FileFormat.PDB,
    )
    return structure, RDKitProximityBondCluster(
        residue_ids=(left_id, right_id),
        bonds=(
            RDKitProximityBondWitness(
                atom_ref_1=AtomRef(left_id, "CB"),
                atom_ref_2=AtomRef(right_id, "CB"),
                element_1="C",
                element_2="C",
                is_known_component_bond=False,
            ),
        ),
    )
