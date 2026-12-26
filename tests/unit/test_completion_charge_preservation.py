"""Coordinate completion preserves atom-specific charges without copying them."""

import pytest
from rdkit import Chem
from tests.support.canonical_builders import (
    atom_payload,
    build_structure,
    chain_payload,
    completion_payload,
    residue_payload,
)
from tests.support.correction_state_fixtures import (
    residue_bond_specs,
    with_topology_bonds,
)
from tests.support.refinement_contract import build_continuous_relaxation_problem

from protrepair.api import process_structure
from protrepair.chemistry.component.library import ComponentLibrary
from protrepair.chemistry.standard.components import build_standard_component_library
from protrepair.diagnostics.kinds import ValidationIssueKind
from protrepair.geometry import Vec3
from protrepair.io import read_structure_string, write_structure_string
from protrepair.scope import WholeStructureScope
from protrepair.sources.chemistry import RetainedNonPolymerChemistryOverride
from protrepair.state import SidechainHeavyAtomCompletenessState
from protrepair.structure import ProteinStructure
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.provenance import FileFormat
from protrepair.structure.slots import ResidueIndex
from protrepair.structure.snapshot import ProteinStructureSnapshot
from protrepair.transformer.completion.heavy.core import repair_heavy_atoms_core
from protrepair.transformer.completion.hydrogen import repair
from protrepair.transformer.completion.hydrogen.core import materialize_hydrogens_core
from protrepair.transformer.completion.hydrogen.repair import add_hydrogens
from protrepair.transformer.completion.retained_non_polymer_hydrogen.repair import (
    add_retained_non_polymer_hydrogens,
)
from protrepair.transformer.completion.shared.patch import (
    AtomPlacement,
    OrderedAtomPatch,
)
from protrepair.transformer.completion.terminal.augmentation import (
    augment_c_terminal_oxt,
)
from protrepair.transformer.continuous.rdkit import build_rdkit_molecule
from protrepair.transformer.local import LocalScopeSpec
from protrepair.transformer.result import TransformationResult
from protrepair.workflow.contracts import requested_process_goal


def _alanine(*, charge: int | None, missing_cb: bool = False) -> ProteinStructure:
    atoms = (
        atom_payload("N", "N", Vec3(0, 0, 0), formal_charge=charge),
        atom_payload("CA", "C", Vec3(1.458, 0, 0)),
        atom_payload("C", "C", Vec3(2.0, 1.4, 0)),
        atom_payload("O", "O", Vec3(1.5, 2.4, 0)),
    )
    if not missing_cb:
        atoms += (atom_payload("CB", "C", Vec3(2.0, -0.7, 1.2)),)
    residue = residue_payload(
        component_id="ALA", residue_id=ResidueId("A", 1), atoms=atoms
    )
    return build_structure(
        chains=(chain_payload("A", (residue,)),), source_format=FileFormat.PDB
    )


_ALPHA_H = Vec3(1.795, -0.485, 0.916)
_BETA_H = Vec3(3.086, -0.721, -1.198)


def _labelled_gap(
    isotope: str,
    *,
    alpha: Vec3 = _ALPHA_H,
    beta: Vec3 = _BETA_H,
    independent_gap: bool = False,
) -> ProteinStructure:
    residue = residue_payload(
        component_id="ALA",
        residue_id=ResidueId("A", 1),
        atoms=(
            atom_payload("N", "N", Vec3(0, 0, 0), formal_charge=1),
            atom_payload("CA", "C", Vec3(1.458, 0, 0)),
            atom_payload("C", "C", Vec3(2.0, 1.4, 0)),
            atom_payload("O", "O", Vec3(1.5, 2.4, 0)),
            atom_payload(
                isotope + "A",
                isotope,
                alpha,
                occupancy=0.6,
                b_factor=29,
                formal_charge=0,
                altloc="B",
            ),
            atom_payload(isotope + "B1", isotope, beta, b_factor=17),
        ),
    )
    chains = (chain_payload("A", (residue,)),)
    if independent_gap:
        other = residue_payload(
            component_id="ALA",
            residue_id=ResidueId("B", 1),
            atoms=(
                atom_payload("N", "N", Vec3(10, 0, 0)),
                atom_payload("CA", "C", Vec3(11.458, 0, 0)),
                atom_payload("C", "C", Vec3(12, 1.4, 0)),
                atom_payload("O", "O", Vec3(11.5, 2.4, 0)),
            ),
        )
        chains += (chain_payload("B", (other,)),)
    return build_structure(chains=chains, source_format=FileFormat.PDB)


@pytest.mark.parametrize("isotope", ("H", "D", "T"))
@pytest.mark.parametrize("path", ("local", "reference", "workflow"))
def test_heavy_completion_keeps_current_isotopes_and_fields(
    isotope: str, path: str
) -> None:
    source = _labelled_gap(isotope)
    if path == "workflow":
        goal = requested_process_goal(
            scope=WholeStructureScope(),
            value=SidechainHeavyAtomCompletenessState.COMPLETE,
        )
        result = process_structure(source, requested_goals=(goal,))
        assert result.requested_goals_fully_satisfied()
        output = result.structure
    else:
        donor = None
        if path == "reference":
            donor = add_hydrogens(_alanine(charge=1, missing_cb=True)).structure
        output = repair_heavy_atoms_core(
            source, reference_structure=donor, augment_c_terminal_oxt=False
        ).structure

    original = source.chain_site("A").residues[0]
    final = output.chain_site("A").residues[0]
    assert set(final.atom_site_names()) == {*original.atom_site_names(), "CB"}
    index = ResidueIndex(0)
    for atom in original.atom_sites:
        assert final.atom_site(atom.name) == atom
        assert output.residue_geometry(index).atom_geometry(
            atom.name
        ) == source.residue_geometry(index).atom_geometry(atom.name)
    assert dict(output.residue_formal_charge_by_atom_name(index)) == {
        "N": 1,
        isotope + "A": 0,
    }


def test_incompatible_donor_does_not_disqualify_local_placement() -> None:
    source = _labelled_gap("D")
    index = ResidueIndex(0)
    local = repair_heavy_atoms_core(source, augment_c_terminal_oxt=False).structure
    donor = local.without_hydrogens()
    geometry = donor.residue_geometry(index)
    shifted = Vec3(1.84, -0.75255, -1.20586)
    donor = donor.with_updated_residue_facets(
        donor.constitution.residue_site_at(index),
        residue_geometry=geometry.with_atom_geometry(
            "CB", geometry.atom_geometry("CB").with_position(shifted)
        ),
        formal_charge_by_atom_name=(),
    )

    def place(structure: ProteinStructure) -> Vec3:
        result = repair_heavy_atoms_core(
            structure, reference_structure=donor, augment_c_terminal_oxt=False
        )
        return result.structure.residue_geometry(index).position("CB")

    assert place(source.without_hydrogens()) == shifted
    assert place(source) == geometry.position("CB") != shifted


@pytest.mark.parametrize("bad", ("angle", "length"))
def test_heavy_placement_refuses_a_new_incompatible_hydrogen_term(bad: str) -> None:
    source = (
        _labelled_gap("D", alpha=Vec3(1.84, -0.535, -0.858))
        if bad == "angle"
        else _labelled_gap("D", beta=Vec3(5, 0, 0))
    )
    result = repair_heavy_atoms_core(source, augment_c_terminal_oxt=False)
    assert result.structure.constitution == source.constitution
    assert result.structure.geometry == source.geometry
    assert result.structure.topology == source.topology
    assert not result.repairs
    assert any(
        issue.kind is ValidationIssueKind.GEOMETRY_PLACEMENT_SKIPPED
        and "CB" in issue.atom_names
        for issue in result.issues
    )


def test_ambiguous_attachment_cannot_bypass_a_new_angle_check() -> None:
    source = with_topology_bonds(
        _labelled_gap("D", alpha=Vec3(1.84, -0.535, -0.858)),
        *residue_bond_specs(ResidueId("A", 1), (("N", "DA"), ("CA", "DA"))),
    )
    result = repair_heavy_atoms_core(source, augment_c_terminal_oxt=False)
    assert not result.repairs
    assert result.structure.topology == source.topology
    assert any("CB" in issue.atom_names for issue in result.issues)


def test_hydrogen_preparation_can_rebuild_an_incompatible_dependent_isotope() -> None:
    source = _labelled_gap("D", beta=Vec3(5, 0, 0))
    result = add_hydrogens(source)
    index = ResidueIndex(0)
    geometry = result.structure.residue_geometry(index)
    assert geometry.position("CB").distance_to(
        geometry.position("DB1")
    ) == pytest.approx(1.09, abs=0.01)
    assert geometry.atom_geometry("DB1").b_factor == 17
    assert (
        result.structure.constitution.residue_site_at(index).atom_site("DB1").element
        == "D"
    )


def test_failed_hydrogen_rebuild_cannot_publish_its_trial_parent(monkeypatch) -> None:
    source = _labelled_gap("D", beta=Vec3(5, 0, 0), independent_gap=True)
    attempted = []

    def unchanged(structure, **kwargs):
        attempted.append(structure)
        return TransformationResult(structure, repairs=(), issues=())

    monkeypatch.setattr(repair, "materialize_hydrogens_core", unchanged)
    result = add_hydrogens(source)
    assert any(s.chain_site("A").residues[0].has_atom_site("CB") for s in attempted)
    assert not result.structure.chain_site("A").residues[0].has_atom_site("CB")
    assert result.structure.residue_geometry(ResidueIndex(0)).atom_geometry(
        "DB1"
    ) == source.residue_geometry(ResidueIndex(0)).atom_geometry("DB1")
    assert result.structure.chain_site("B").residues[0].has_atom_site("CB")
    assert [
        event.residue_id for event in result.repairs if "CB" in event.atom_names
    ] == [ResidueId("B", 1)]
    assert any("CB" in issue.atom_names for issue in result.issues)


@pytest.mark.parametrize("standalone", (False, True))
def test_incompatible_deuterium_blocks_terminal_oxygen_in_both_paths(
    standalone: bool,
) -> None:
    source = _alanine(charge=None)
    index = ResidueIndex(0)
    residue = source.constitution.residue_site_at(index)
    deuterium, geometry, _ = atom_payload("DXT", "D", Vec3(12, 0, 0))
    source = source.with_updated_residue_facets(
        residue.with_atom_site(deuterium),
        residue_geometry=source.residue_geometry(index).with_atom_geometry(
            "DXT", geometry
        ),
        formal_charge_by_atom_name=(),
    )
    result = (
        augment_c_terminal_oxt(source)
        if standalone
        else repair_heavy_atoms_core(source)
    )
    assert result.structure.constitution == source.constitution
    assert result.structure.geometry == source.geometry
    assert not result.repairs
    assert any("OXT" in issue.atom_names for issue in result.issues)


@pytest.mark.parametrize("charge", (None, 0, -1, 1))
@pytest.mark.parametrize("element", ("H", "D", "T", "C"))
def test_patch_does_not_copy_charge_from_an_unrelated_atom(
    charge: int | None, element: str
) -> None:
    residue = completion_payload(
        component_id="ALA",
        residue_id=ResidueId("A", 1),
        atoms=(
            atom_payload("N", "N", Vec3(0, 0, 0), formal_charge=charge),
            atom_payload("CA", "C", Vec3(1.458, 0, 0), formal_charge=0),
        ),
    )
    patch = OrderedAtomPatch(
        placements=(
            AtomPlacement("N", Vec3(0.1, 0.2, 0.3), "N"),
            AtomPlacement("NEW", Vec3(0, 1, 0), element),
        )
    )
    updated = residue.apply_patch(patch)
    assert updated.formal_charge("N") == charge
    assert updated.formal_charge("CA") == 0
    assert updated.formal_charge("NEW") is None
    assert updated.position("N") == Vec3(0.1, 0.2, 0.3)
    assert updated.atom_site("NEW").element == element
    assert residue.position("N") == Vec3(0, 0, 0)


@pytest.mark.parametrize("assigned_charge", (0, -1, 1))
def test_patch_preserves_charge_explicitly_assigned_to_the_new_atom(
    assigned_charge: int,
) -> None:
    source = _alanine(charge=1)
    site = source.constitution.residue_site_at(ResidueIndex(0))
    geometry = source.residue_geometry(ResidueIndex(0))
    patch = OrderedAtomPatch((AtomPlacement("NEW", Vec3(0, 1, 0), "H"),))
    _, _, charges = patch.materialize_on_payload(
        site,
        residue_geometry=geometry,
        formal_charge_by_atom_name=(("N", 1), ("NEW", assigned_charge)),
    )
    assert dict(charges) == {"N": 1, "NEW": assigned_charge}


def test_snapshot_patch_preserves_only_existing_charge_assignments() -> None:
    source = _alanine(charge=1, missing_cb=True)
    patch = OrderedAtomPatch((AtomPlacement("CB", Vec3(2.0, -0.7, 1.2), "C"),))
    snapshot = patch.apply_to_snapshot(
        ProteinStructureSnapshot.from_structure(source), ResidueIndex(0)
    )
    assert dict(
        snapshot.structure.residue_formal_charge_by_atom_name(ResidueIndex(0))
    ) == {"N": 1}


@pytest.mark.parametrize("targeted", (False, True))
@pytest.mark.parametrize("charge", (None, 0, -1, 1))
def test_heavy_and_hydrogen_completion_do_not_spread_source_charge(
    targeted: bool, charge: int | None
) -> None:
    source = _alanine(charge=charge, missing_cb=True)
    targets = frozenset((ResidueId("A", 1),)) if targeted else None
    repaired = repair_heavy_atoms_core(source, target_residue_ids=targets).structure
    hydrogenated = materialize_hydrogens_core(
        repaired, target_residue_ids=targets
    ).structure
    assert (
        repaired.constitution.resolve_atom_index(AtomRef(ResidueId("A", 1), "CB"))
        is not None
    )
    assert any(atom.is_hydrogen() for atom in hydrogenated.constitution.atom_slots)
    for result in (repaired, hydrogenated):
        assert dict(result.residue_formal_charge_by_atom_name(ResidueIndex(0))) == (
            {} if charge is None else {"N": charge}
        )


@pytest.mark.parametrize("file_format", (FileFormat.PDB, FileFormat.MMCIF))
@pytest.mark.parametrize("prepare_heavy_atoms", (False, True))
def test_source_charged_n_terminus_keeps_neutral_generated_hydrogens(
    file_format: FileFormat, prepare_heavy_atoms: bool
) -> None:
    source = read_structure_string(
        write_structure_string(_alanine(charge=1), file_format), file_format
    )
    result = add_hydrogens(source, prepare_heavy_atoms=prepare_heavy_atoms).structure
    problem = build_continuous_relaxation_problem(
        result,
        LocalScopeSpec.from_residues((ResidueId("A", 1),)),
        component_library=build_standard_component_library(),
    )
    molecule, _ = build_rdkit_molecule(problem)
    Chem.SanitizeMol(molecule)
    hydrogens = [atom for atom in molecule.GetAtoms() if atom.GetAtomicNum() == 1]
    assert len(hydrogens) == 7
    assert all(atom.GetFormalCharge() == 0 for atom in hydrogens)
    assert all(atom.GetNumRadicalElectrons() == 0 for atom in hydrogens)
    nitrogen = next(atom for atom in molecule.GetAtoms() if atom.GetAtomicNum() == 7)
    assert nitrogen.GetFormalCharge() == 1
    assert nitrogen.GetTotalValence() == 4

    restored = read_structure_string(
        write_structure_string(result, file_format), file_format
    )
    charges = dict(restored.residue_formal_charge_by_atom_name(ResidueIndex(0)))
    assert charges["N"] == 1
    assert all(charges.get(name) == 0 for name in ("H1", "H2", "H3"))
    if prepare_heavy_atoms:
        assert charges["OXT"] == -1


@pytest.mark.parametrize("use_override", (False, True))
@pytest.mark.parametrize(
    ("element", "charge", "smiles", "expected_hydrogens"),
    (("O", -1, "[O-]C", 3), ("N", 1, "[NH3+]C", 6)),
)
def test_retained_ligand_hydrogenation_does_not_copy_the_first_atom_charge(
    use_override: bool,
    element: str,
    charge: int,
    smiles: str,
    expected_hydrogens: int,
) -> None:
    residue_id = ResidueId("L", 1)
    charged_atom_name = f"{element}1"
    source = build_structure(
        chains=(),
        ligands=(
            residue_payload(
                component_id="UNK",
                residue_id=residue_id,
                is_hetero=True,
                atoms=(
                    atom_payload(
                        charged_atom_name,
                        element,
                        Vec3(0, 0, 0),
                        formal_charge=charge,
                    ),
                    atom_payload("C1", "C", Vec3(1.4, 0, 0)),
                ),
            ),
        ),
        source_format=FileFormat.PDB,
    )
    evidence = (
        (
            RetainedNonPolymerChemistryOverride(
                residue_id=residue_id,
                smiles=smiles,
                heavy_atom_names=(charged_atom_name, "C1"),
            ).to_evidence(),
        )
        if use_override
        else ()
    )
    result = add_retained_non_polymer_hydrogens(
        source,
        component_library=ComponentLibrary(),
        chemistry_evidence=evidence,
    ).structure

    assert sum(atom.is_hydrogen() for atom in result.constitution.atom_slots) == (
        expected_hydrogens
    )
    expected_charges = {charged_atom_name: charge}
    if use_override:
        expected_charges["C1"] = 0
    assert dict(result.residue_formal_charge_by_atom_name(ResidueIndex(0))) == (
        expected_charges
    )
    for atom_name in (charged_atom_name, "C1"):
        assert result.residue_geometry(ResidueIndex(0)).position(atom_name) == (
            source.residue_geometry(ResidueIndex(0)).position(atom_name)
        )
