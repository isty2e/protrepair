"""Representative workflow replay tests."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest
from tests.support.release_gate import (
    STRICT_RDKIT_RELEASE_GATE_ENV,
    strict_rdkit_release_gate_enabled,
)
from tests.support.representative_cases import REPRESENTATIVE_CASES
from tests.support.request_builders import (
    heavy_atom_completion_goals,
    ingress_options,
    transform_requests,
)
from tests.support.structure_summary import (
    semantic_digest_for_structure,
    structure_summaries_match_except_digest,
    structure_summary_mismatch_report,
    summarize_structure,
)
from tests.support.whole_structure_sources import WHOLE_STRUCTURE_CORPUS_SOURCES

from protrepair.api import process_structure
from protrepair.chemistry import build_default_component_library
from protrepair.diagnostics.clashes import detect_clashes_involving_residues
from protrepair.diagnostics.kinds import RepairEventKind, ValidationIssueKind
from protrepair.diagnostics.parser_readability import (
    diagnose_rdkit_no_conect_sanitize_readability,
    measure_rdkit_no_conect_sanitize_readability,
    rdkit_no_conect_extra_proximity_bond_clusters,
    rdkit_no_conect_parser_failing_residue_ids,
    rdkit_no_conect_parser_problem_witnesses,
)
from protrepair.io import FileFormat, read_structure, read_structure_string
from protrepair.state import HydrogenCoverageState
from protrepair.structure import AtomRef, ProteinStructure, ResidueId
from protrepair.transformer.completion.hydrogen import add_hydrogens
from protrepair.transformer.completion.retained_non_polymer_hydrogen.repair import (
    add_retained_non_polymer_hydrogens,
)
from protrepair.transformer.continuous.binding_policy import (
    ManualContinuousRelaxationBinding,
)
from protrepair.transformer.continuous.settings import ContinuousRelaxationForceField
from protrepair.transformer.local.models import LocalScopeSpec
from protrepair.transformer.refinement.local_pipeline.candidates import (
    ExecutedRefinementCandidate,
    RefinementExecutionCandidate,
)
from protrepair.transformer.refinement.local_pipeline.request import (
    LocalRefinementRequest,
)
from protrepair.transformer.refinement.spec import RepairRefinementSpec
from protrepair.transformer.refinement.speculative_planning import SpeculativeExecution
from protrepair.workflow.contracts import (
    LigandPolicy,
    ProcessResult,
)
from protrepair.workflow.engine import normalize_source_structure

WORKFLOW_REPRESENTATIVE_CASE_IDS: tuple[str, ...] = (
    "1aho-hydrogen-default",
    "1cjc-heavy-keep-ligand",
    "1cjc-hydrogen-keep-ligand",
    "1afc-hydrogen-his-protonated",
)
WORKFLOW_RDKIT_COORDINATE_DIGESTS_2DP: dict[str, dict[str, frozenset[str]]] = {
    # RDKit force-field coordinates can drift across backend/scientific-stack
    # environments even when topology, atom ordering, and workflow issues are
    # unchanged. Keep this as a backend-version-bounded regression check over
    # known digest sets, not a portable semantic digest.
    "1afc-hydrogen-his-protonated": {
        "2026.03.2": frozenset(
            {
                "642c0d0a955ba4d2bdb10d915a678512c5e1e1632da7298e639b05722d6b8ff7",
            }
        ),
    },
}
pytestmark = pytest.mark.workflow


@pytest.fixture(scope="module")
def protonated_1afc_result() -> ProcessResult:
    """Share this exact workflow request among read-only result checks."""

    case_id = "1afc-hydrogen-his-protonated"
    return run_workflow_representative_case(
        REPRESENTATIVE_CASES[case_id].input_path,
        case_id,
    )


@pytest.fixture
def representative_result(
    case_id: str,
    request: pytest.FixtureRequest,
) -> ProcessResult:
    # Resolve lazily: selecting another case must not run the 1AFC workflow.
    if case_id == "1afc-hydrogen-his-protonated":
        return request.getfixturevalue("protonated_1afc_result")

    return run_workflow_representative_case(
        REPRESENTATIVE_CASES[case_id].input_path,
        case_id,
    )


@pytest.fixture(scope="module")
def hydrogenated_2dn2_result() -> ProcessResult:
    source = WHOLE_STRUCTURE_CORPUS_SOURCES["2dn2-whole-structure"]
    return process_structure(
        source.output_path,
        ingress=ingress_options(ligand_policy=LigandPolicy.KEEP),
        selected_source_chain_ids=(source.selected_source_chain_ids or None),
        requested_goals=heavy_atom_completion_goals(
            HydrogenCoverageState.COMPLETE,
        ),
    )


@pytest.fixture(scope="module")
def hydrogenated_2qls_result() -> ProcessResult:
    source = WHOLE_STRUCTURE_CORPUS_SOURCES["2qls-whole-structure"]
    return process_structure(
        source.output_path,
        ingress=ingress_options(ligand_policy=LigandPolicy.KEEP),
        selected_source_chain_ids=(source.selected_source_chain_ids or None),
        requested_goals=heavy_atom_completion_goals(
            HydrogenCoverageState.COMPLETE,
        ),
    )


@pytest.mark.representative_regression
@pytest.mark.parametrize("case_id", WORKFLOW_REPRESENTATIVE_CASE_IDS)
def test_process_structure_preserves_representative_semantics(
    case_id: str,
    representative_result: ProcessResult,
) -> None:
    """Workflow replay should preserve the stored representative summary."""

    expected = REPRESENTATIVE_CASES[case_id]
    result = representative_result
    assert not result.has_errors()
    summary = summarize_structure(result.structure)

    if case_id in WORKFLOW_RDKIT_COORDINATE_DIGESTS_2DP:
        assert structure_summaries_match_except_digest(
            summary,
            expected.summary,
        ), structure_summary_mismatch_report(summary, expected.summary)
    else:
        assert summary == expected.summary, structure_summary_mismatch_report(
            summary,
            expected.summary,
        )


@pytest.mark.representative_regression
@pytest.mark.parametrize(
    "case_id",
    tuple(WORKFLOW_RDKIT_COORDINATE_DIGESTS_2DP),
)
def test_process_structure_preserves_rdkit_coordinate_digest(
    case_id: str,
    representative_result: ProcessResult,
) -> None:
    """RDKit-backed coordinate digest should match registered backend versions."""

    expected = REPRESENTATIVE_CASES[case_id]
    result = representative_result
    assert not result.has_errors()
    summary = summarize_structure(result.structure)
    assert structure_summaries_match_except_digest(
        summary,
        expected.summary,
    ), structure_summary_mismatch_report(summary, expected.summary)
    _assert_rdkit_coordinate_digest_matches(
        case_id,
        semantic_digest_for_structure(
            result.structure,
            coordinate_decimal_places=2,
        ),
    )


def _assert_rdkit_coordinate_digest_matches(
    case_id: str,
    actual_digest: str,
) -> None:
    expected_by_version = WORKFLOW_RDKIT_COORDINATE_DIGESTS_2DP[case_id]
    rdkit_version = _rdkit_version()
    if rdkit_version not in expected_by_version:
        message = (
            f"{case_id} coordinate digest is RDKit-version-bound; "
            f"no 2dp digest is registered for RDKit {rdkit_version!r}"
        )
        if strict_rdkit_release_gate_enabled():
            pytest.fail(message)
        pytest.skip(message)

    assert actual_digest in expected_by_version[rdkit_version]


def _rdkit_version() -> str | None:
    try:
        from rdkit import rdBase
    except ImportError:
        return None

    return str(rdBase.rdkitVersion)


def test_unknown_rdkit_coordinate_digest_skips_outside_release_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unregistered RDKit versions stay skippable outside release strict mode."""

    monkeypatch.delenv(STRICT_RDKIT_RELEASE_GATE_ENV, raising=False)
    _patch_rdkit_version(monkeypatch, "2099.99.9")

    with pytest.raises(pytest.skip.Exception):
        _assert_rdkit_coordinate_digest_matches(
            "1afc-hydrogen-his-protonated",
            "unused",
        )


def test_registered_rdkit_coordinate_digest_accepts_current_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each registered RDKit backend should accept the current-code digest."""

    case_id = "1afc-hydrogen-his-protonated"
    for rdkit_version, digests in WORKFLOW_RDKIT_COORDINATE_DIGESTS_2DP[
        case_id
    ].items():
        _patch_rdkit_version(monkeypatch, rdkit_version)
        for digest in digests:
            _assert_rdkit_coordinate_digest_matches(case_id, digest)
        with pytest.raises(AssertionError):
            _assert_rdkit_coordinate_digest_matches(case_id, "unregistered-digest")


def test_unknown_rdkit_coordinate_digest_fails_release_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Release strict mode should fail instead of skipping unknown RDKit."""

    monkeypatch.setenv(STRICT_RDKIT_RELEASE_GATE_ENV, "1")
    _patch_rdkit_version(monkeypatch, "2099.99.9")

    with pytest.raises(pytest.fail.Exception):
        _assert_rdkit_coordinate_digest_matches(
            "1afc-hydrogen-his-protonated",
            "unused",
        )


def test_unknown_rdkit_coordinate_digest_ignores_non_release_truthy_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strict release behavior is opt-in only for the documented env value."""

    monkeypatch.setenv(STRICT_RDKIT_RELEASE_GATE_ENV, "true")
    _patch_rdkit_version(monkeypatch, "2099.99.9")

    with pytest.raises(pytest.skip.Exception):
        _assert_rdkit_coordinate_digest_matches(
            "1afc-hydrogen-his-protonated",
            "unused",
        )


def test_missing_rdkit_coordinate_digest_fails_release_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Release strict mode treats missing RDKit as missing digest coverage."""

    monkeypatch.setenv(STRICT_RDKIT_RELEASE_GATE_ENV, "1")
    _patch_rdkit_version(monkeypatch, None)

    with pytest.raises(pytest.fail.Exception):
        _assert_rdkit_coordinate_digest_matches(
            "1afc-hydrogen-his-protonated",
            "unused",
        )


def _patch_rdkit_version(
    monkeypatch: pytest.MonkeyPatch,
    rdkit_version: str | None,
) -> None:
    """Patch the module-local RDKit version probe regardless of collection name."""

    monkeypatch.setattr(
        sys.modules[__name__],
        "_rdkit_version",
        lambda: rdkit_version,
    )


@pytest.mark.representative_regression
def test_process_structure_repairs_1afc_to_no_conect_rdkit_readable_output(
    protonated_1afc_result: ProcessResult,
) -> None:
    """Hydrogenated 1AFC workflow output should survive no-CONECT RDKit sanitize."""

    result = protonated_1afc_result

    assert measure_rdkit_no_conect_sanitize_readability(result.structure) is True


@pytest.mark.parametrize(
    ("number", "oxygen", "carbon"), [(34, "OE2", "CD"), (39, "OD2", "CG")]
)
def test_requested_uff_can_stop_short_of_a_stretched_carboxylate(
    number: int, oxygen: str, carbon: str
) -> None:
    source = read_structure(
        Path("tests/fixtures/pdb/span-reconstruction/1ubq.pdb")
    ).without_waters()
    rid = ResidueId("A", number)
    target = AtomRef(rid, oxygen)
    result = process_structure(
        source,
        transform_requests=transform_requests(
            repair_refinement=RepairRefinementSpec(
                scope_spec=LocalScopeSpec.from_atoms((target,)),
                binding=ManualContinuousRelaxationBinding(
                    ContinuousRelaxationForceField.UFF
                ),
            )
        ),
    )
    applied = [
        r for r in result.repairs if r.kind is RepairEventKind.LOCAL_REFINEMENT_APPLIED
    ]
    assert len(applied) == 1
    assert applied[0].atom_names == (oxygen,)
    assert "shortened" in (applied[0].details or "")
    assert not any(
        i.kind is ValidationIssueKind.REFINEMENT_REJECTED for i in result.issues
    )
    before = source.residue_geometry(source.constitution.residue_index(rid))
    after = result.structure.residue_geometry(
        result.structure.constitution.residue_index(rid)
    )
    assert after.position(oxygen) != before.position(oxygen)
    assert after.position(carbon) == before.position(carbon)
    assert result.validation_report is not None
    geometry = result.validation_report.heavy_geometry
    assert not any(bond.residue_id == rid for bond in geometry.bond_length_outliers)
    assert not any(angle.residue_id == rid for angle in geometry.bond_angle_outliers)
    assert measure_rdkit_no_conect_sanitize_readability(result.structure)


_HELIX = Path("tests/fixtures/pdb/refinement/3j6b_terminal_helix_misthread_local.pdb")
_HELIX_TARGETS = tuple(ResidueId("9", n) for n in (149, 152, 235))
_HELIX_REQUEST = transform_requests(
    repair_refinement=RepairRefinementSpec(
        scope_spec=LocalScopeSpec.from_residues(_HELIX_TARGETS),
        binding=ManualContinuousRelaxationBinding(ContinuousRelaxationForceField.UFF),
    )
)


@pytest.fixture(scope="module")
def refined_helix() -> ProcessResult:
    return process_structure(_HELIX, transform_requests=_HELIX_REQUEST)


@pytest.mark.representative_regression
def test_explicit_3j6b_repair_uses_calculation_only_peptide_boundaries(
    refined_helix: ProcessResult,
) -> None:
    """Close the FF graph without exporting caps or inventing free termini."""

    assert (
        measure_rdkit_no_conect_sanitize_readability(
            process_structure(_HELIX).structure
        )
        is True
    )
    result = refined_helix
    assert any(
        event.kind is RepairEventKind.LOCAL_REFINEMENT_APPLIED
        and "rdkit" in (event.details or "")
        for event in result.repairs
    )
    assert any(
        issue.kind is ValidationIssueKind.COMPUTATIONAL_PEPTIDE_CAP
        for issue in result.issues
    )
    assert measure_rdkit_no_conect_sanitize_readability(result.structure)
    assert not detect_clashes_involving_residues(
        result.structure,
        residue_ids=frozenset(_HELIX_TARGETS),
        component_library=build_default_component_library(),
    ).clashes
    for site in result.structure.constitution.residue_slots:
        assert site.residue_id.chain_id == "9"
    for number in (122, 155):
        site = result.structure.constitution.residue_or_ligand(ResidueId("9", number))
        assert site is not None and not site.has_atom_site("OXT")
    assert result.branch_report is not None
    score = result.branch_report.preferred_outcome().branch_quality_score
    assert score.parser_incompatible == 0
    assert score.parser_extra_heavy_bond_count == 0


def _repositioned(result: ProcessResult) -> set[AtomRef]:
    return {
        AtomRef(event.residue_id, name)
        for event in result.repairs
        if event.kind is RepairEventKind.HYDROGEN_REPOSITIONED
        and event.residue_id is not None
        for name in event.atom_names
    }


def test_preparation_motion_is_reported_separately_from_uff(
    refined_helix: ProcessResult,
) -> None:
    source = read_structure(_HELIX)
    actual = refined_helix.structure
    modeled = _repositioned(refined_helix)
    assert len(modeled) == 10
    (execution,) = refined_helix.relaxation_executions
    mobile = set(execution.movable_scope.atom_refs)
    assert {ref.residue_id for ref in mobile} == set(_HELIX_TARGETS)
    assert len(modeled - mobile) == 8
    for site in source.constitution.residue_slots:
        for atom in site.atom_sites:
            ref = AtomRef(site.residue_id, atom.name)
            assert actual.constitution.resolve_atom_site(ref) == atom
            before = source.geometry.atom_geometry(source.constitution.atom_index(ref))
            after = actual.geometry.atom_geometry(actual.constitution.atom_index(ref))
            if ref in modeled:
                assert atom.is_hydrogen() and before.occupancy == 0
                assert after.position != before.position
                assert after == before.with_position(after.position)
            elif ref not in mobile:
                assert after == before


def test_restored_cb_frame_does_not_claim_an_unrelated_alpha_hydrogen(
    refined_helix: ProcessResult,
) -> None:
    source = read_structure(_HELIX)
    rid = ResidueId("9", 148)
    original = source.residue_geometry(source.constitution.residue_index(rid))
    placeholder = replace(original.atom_geometry("HA"), occupancy=0.0)
    masked = source.with_updated_residue_geometries(
        ((rid, original.with_atom_geometry("HA", placeholder)),)
    )
    result = process_structure(masked, transform_requests=_HELIX_REQUEST)
    assert _repositioned(result) == _repositioned(refined_helix)
    assert any(
        e.kind is RepairEventKind.LOCAL_REFINEMENT_APPLIED for e in result.repairs
    )
    assert (
        result.structure.residue_geometry(
            result.structure.constitution.residue_index(rid)
        ).atom_geometry("HA")
        == placeholder
    )
    for target in _HELIX_TARGETS:
        assert result.structure.residue_geometry(
            result.structure.constitution.residue_index(target)
        ) == refined_helix.structure.residue_geometry(
            refined_helix.structure.constitution.residue_index(target)
        )


def _helix_with_hydrogen(name: str, occupancy: float) -> ProteinStructure:
    rows = _HELIX.read_text().splitlines()
    index = next(i for i, row in enumerate(rows) if row[12:26] == " HB3 LYS 9 148")
    row = rows[index]
    rows[index] = (
        f"{row[:12]} {name} {row[17:30]} 123.010 234.020 456.030"
        f"{occupancy:6.2f} 52.30{row[66:77]}{name[0]}  "
    )
    return read_structure_string("\n".join(rows) + "\n", FileFormat.PDB)


@pytest.mark.parametrize("name", ("DB3", "TB3"))
def test_preparation_ignores_dummy_coordinates_but_keeps_the_isotope(
    refined_helix: ProcessResult, name: str
) -> None:
    source = _helix_with_hydrogen(name, 0)
    result = process_structure(source, transform_requests=_HELIX_REQUEST)
    rid = ResidueId("9", 148)
    ref = AtomRef(rid, name)
    assert ref in _repositioned(result)
    assert result.structure.constitution.resolve_atom_site(
        ref
    ) == source.constitution.resolve_atom_site(ref)
    assert result.relaxation_executions
    before = source.geometry.atom_geometry(source.constitution.atom_index(ref))
    actual = result.structure.residue_geometry(
        result.structure.constitution.residue_index(rid)
    )
    expected = refined_helix.structure.residue_geometry(
        refined_helix.structure.constitution.residue_index(rid)
    )
    assert actual.position(name) == expected.position("HB3")
    assert actual.atom_geometry(name) == before.with_position(actual.position(name))
    assert actual.position("NZ") == expected.position("NZ")


def test_incompatible_observed_hydrogen_stays_fixed_without_losing_independent_preparation() -> (
    None
):
    source = _helix_with_hydrogen("HB3", 1)
    result = process_structure(source, transform_requests=_HELIX_REQUEST)
    ref = AtomRef(ResidueId("9", 148), "HB3")
    assert ref not in _repositioned(result)
    assert result.structure.geometry.atom_geometry(
        result.structure.constitution.atom_index(ref)
    ) == source.geometry.atom_geometry(source.constitution.atom_index(ref))
    assert (
        result.structure.constitution.resolve_atom_site(AtomRef(ref.residue_id, "CG"))
        is None
    )
    assert (
        result.structure.constitution.resolve_atom_site(
            AtomRef(ResidueId("9", 151), "NZ")
        )
        is not None
    )
    assert not result.relaxation_executions
    assert any(i.kind is ValidationIssueKind.REFINEMENT_REJECTED for i in result.issues)


@pytest.mark.parametrize("name", ("HB3", "OE2"))
def test_preparation_survives_invalid_refinement_coordinates(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Distinguish an executed but rejected displacement from a skipped solve."""
    execute = RefinementExecutionCandidate.execute_continuous
    prepared: list[ProteinStructure] = []
    rid = ResidueId("9", 152)

    def damage_one_atom(
        self: RefinementExecutionCandidate,
        *,
        request: LocalRefinementRequest,
    ) -> ExecutedRefinementCandidate:
        trial = execute(self, request=request).outcome
        prepared.append(self.fallback_structure)
        actual = trial.refined_structure
        r = actual.residue_geometry(actual.constitution.residue_index(rid))
        damaged = (
            r.position("HB2")
            if name == "HB3"
            else r.position(name).with_offset(3.0, 0, 0)
        )
        geometry = r.with_atom_geometries(
            ((name, r.atom_geometry(name).with_position(damaged)),)
        )
        damaged_trial = replace(
            trial,
            refined_structure=actual.with_updated_residue_geometries(
                ((rid, geometry),)
            ),
        )
        return SpeculativeExecution(self, damaged_trial)

    monkeypatch.setattr(
        RefinementExecutionCandidate, "execute_continuous", damage_one_atom
    )
    result = process_structure(_HELIX, transform_requests=_HELIX_REQUEST)
    assert result.relaxation_executions
    assert AtomRef(rid, "HB3") in _repositioned(result)
    assert not any(
        e.kind is RepairEventKind.LOCAL_REFINEMENT_APPLIED for e in result.repairs
    )
    assert any(i.kind is ValidationIssueKind.REFINEMENT_REJECTED for i in result.issues)
    (checked,) = prepared
    assert result.structure.geometry == checked.geometry
    assert result.structure.topology == checked.topology


@pytest.mark.representative_regression
def test_2dn2_heme_hydrogenation_preserves_no_conect_rdkit_readability(
    hydrogenated_2dn2_result: ProcessResult,
) -> None:
    """2DN2 should stay RDKit-readable after template-backed HEM hydrogenation."""

    result = hydrogenated_2dn2_result

    assert measure_rdkit_no_conect_sanitize_readability(result.structure) is True


@pytest.mark.representative_regression
def test_process_structure_2qls_heme_cofactor_uses_template_backed_hydrogens(
    hydrogenated_2qls_result: ProcessResult,
) -> None:
    """2QLS HEM ligands should use bundled template hydrogens, not generic fallback."""

    result = hydrogenated_2qls_result

    hem_ligands = tuple(
        ligand
        for ligand in result.structure.constitution.ligands
        if ligand.component_id == "HEM"
    )
    assert hem_ligands

    for ligand in hem_ligands:
        hydrogen_names = tuple(
            atom.name for atom in ligand.atom_sites if atom.element == "H"
        )
        assert len(hydrogen_names) == 32
        assert all(not name.startswith("H0") for name in hydrogen_names)
        assert "HHA" in hydrogen_names
        assert "H2A" in hydrogen_names


@pytest.mark.representative_regression
def test_process_structure_2qls_output_stays_no_conect_rdkit_readable(
    hydrogenated_2qls_result: ProcessResult,
) -> None:
    """2QLS should repair the LEU-local parser failure in default workflow."""

    result = hydrogenated_2qls_result

    assert measure_rdkit_no_conect_sanitize_readability(result.structure) is True
    assert not any(
        issue.kind is ValidationIssueKind.PARSER_READABILITY for issue in result.issues
    )
    assert not diagnose_rdkit_no_conect_sanitize_readability(result.structure)
    assert not rdkit_no_conect_parser_failing_residue_ids(result.structure)


@pytest.mark.representative_regression
def test_2qls_parser_witness_exposes_extra_leu32_proximity_bond() -> None:
    """2QLS parser diagnostics should explain the RDKit-inferred extra bond."""

    source = WHOLE_STRUCTURE_CORPUS_SOURCES["2qls-whole-structure"]
    component_library = build_default_component_library()
    structure = normalize_source_structure(
        source.output_path,
        ingress=ingress_options(ligand_policy=LigandPolicy.KEEP),
        selected_source_chain_ids=("D",),
    )
    structure = add_hydrogens(
        structure,
        component_library=component_library,
    ).structure
    structure = add_retained_non_polymer_hydrogens(
        structure,
        component_library=component_library,
    ).structure

    witnesses = rdkit_no_conect_parser_problem_witnesses(
        structure,
        component_library=component_library,
    )
    leu32_witnesses = tuple(
        witness for witness in witnesses if witness.residue_id == ResidueId("D", 32)
    )

    assert len(leu32_witnesses) == 1
    extra_bond_tokens = tuple(
        bond.display_token() for bond in leu32_witnesses[0].extra_proximity_bonds()
    )
    assert (
        "D:32.CD1-D:32.CD2" in extra_bond_tokens
        or "D:32.CD2-D:32.CD1" in extra_bond_tokens
    )
    clusters = rdkit_no_conect_extra_proximity_bond_clusters(
        structure,
        component_library=component_library,
    )
    assert clusters[0].residue_ids == (ResidueId("D", 32),)


@pytest.mark.representative_regression
def test_process_structure_2dn2_has_no_parser_readability_issue(
    hydrogenated_2dn2_result: ProcessResult,
) -> None:
    """2DN2 should stay free of parser-readability issues after HEM repair."""

    result = hydrogenated_2dn2_result

    assert not any(
        issue.kind is ValidationIssueKind.PARSER_READABILITY for issue in result.issues
    )


@pytest.mark.representative_regression
def test_process_structure_6nbb_nad_output_stays_no_conect_rdkit_readable() -> None:
    """6NBB should stay RDKit-readable after NAD hydrogen placement."""

    source = WHOLE_STRUCTURE_CORPUS_SOURCES["6nbb-whole-structure"]
    result = process_structure(
        source.output_path,
        ingress=ingress_options(ligand_policy=LigandPolicy.KEEP),
        selected_source_chain_ids=(source.selected_source_chain_ids or None),
        requested_goals=heavy_atom_completion_goals(
            HydrogenCoverageState.COMPLETE,
        ),
    )

    assert measure_rdkit_no_conect_sanitize_readability(result.structure) is True
    assert not any(
        issue.kind is ValidationIssueKind.PARSER_READABILITY
        and issue.residue_id == ResidueId("A", 401)
        for issue in result.issues
    )


def run_workflow_representative_case(
    source: Path,
    case_id: str,
) -> ProcessResult:
    """Run one representative workflow scenario through the public API."""

    if case_id == "1cjc-heavy-keep-ligand":
        return process_structure(
            source,
            ingress=ingress_options(ligand_policy=LigandPolicy.KEEP),
        )

    if case_id == "1aho-hydrogen-default":
        return process_structure(
            source,
            requested_goals=heavy_atom_completion_goals(
                HydrogenCoverageState.COMPLETE,
            ),
        )

    if case_id == "1cjc-hydrogen-keep-ligand":
        return process_structure(
            source,
            ingress=ingress_options(ligand_policy=LigandPolicy.KEEP),
            requested_goals=heavy_atom_completion_goals(
                HydrogenCoverageState.COMPLETE,
            ),
        )

    if case_id == "1afc-hydrogen-his-protonated":
        return process_structure(
            source,
            requested_goals=heavy_atom_completion_goals(
                HydrogenCoverageState.COMPLETE,
            ),
            transform_requests=transform_requests(
                protonate_histidines=True,
            ),
        )

    raise ValueError(f"unsupported workflow representative case: {case_id}")
