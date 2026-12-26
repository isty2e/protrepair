"""Adversarial edge cases for component-template semantics."""

from dataclasses import replace

import pytest
from tests.support.canonical_builders import (
    CanonicalAtomPayload,
    CanonicalResiduePayload,
    atom_payload,
    build_bonded_structure,
    chain_payload,
    residue_payload,
)
from tests.support.canonical_builders import (
    build_structure as build_canonical_structure,
)

from protrepair.chemistry import (
    ChemicalComponentDefinition,
    ComponentLibrary,
    ForceFieldAtomParams,
    HeavyAtomSemantics,
    HydrogenSemantics,
    ResidueTemplate,
    RotatableHydrogenKind,
)
from protrepair.chemistry.internal_coordinates import InternalCoordinateProgram
from protrepair.chemistry.standard.components import build_standard_component_library
from protrepair.diagnostics import (
    RepairEventKind,
    ValidationIssueKind,
)
from protrepair.diagnostics.geometry import detect_heavy_geometry
from protrepair.geometry import Vec3
from protrepair.structure import ProteinStructure
from protrepair.structure.labels import (
    AtomRef,
    ResidueId,
)
from protrepair.structure.provenance import FileFormat
from protrepair.structure.topology import (
    BondProvenance,
    BondRelationshipType,
    SourceBondMetadata,
    SourceBondRecordType,
    StructureTopology,
    TopologyBond,
)
from protrepair.transformer.completion.heavy import repair_heavy_atoms
from protrepair.transformer.completion.hydrogen import add_hydrogens
from protrepair.transformer.completion.terminal import augment_c_terminal_oxt
from protrepair.workflow.contracts import OrphanFragmentPolicy


def make_template(
    component_id: str,
    *,
    aliases: tuple[str, ...] = (),
) -> ResidueTemplate:
    """Build a minimal residue template for edge-case tests."""

    return ResidueTemplate(
        definition=ChemicalComponentDefinition(
            component_id=component_id,
            atom_names=("N", "CA", "C", "O"),
            aliases=aliases,
        )
    )


def atom_entry(
    name: str,
    element: str,
    position: Vec3,
    *,
    formal_charge: int | None = None,
) -> CanonicalAtomPayload:
    """Build one canonical atom payload for tests."""

    return atom_payload(
        name,
        element,
        position,
        formal_charge=formal_charge,
    )


def residue_entry(
    *,
    component_id: str,
    seq_num: int,
    atoms: tuple[CanonicalAtomPayload, ...],
    chain_id: str = "A",
    is_hetero: bool = False,
) -> CanonicalResiduePayload:
    """Build one canonical residue payload for tests."""

    return residue_payload(
        component_id=component_id,
        residue_id=ResidueId(chain_id=chain_id, seq_num=seq_num),
        atoms=atoms,
        is_hetero=is_hetero,
    )


def build_test_structure(
    *,
    residues: tuple[CanonicalResiduePayload, ...] = (),
    ligands: tuple[CanonicalResiduePayload, ...] = (),
    source_name: str,
    source_format: FileFormat = FileFormat.PDB,
    chain_id: str = "A",
) -> ProteinStructure:
    """Build one canonical test structure from payload tuples."""

    return build_canonical_structure(
        chains=(chain_payload(chain_id, residues),) if residues else (),
        ligands=ligands,
        source_format=source_format,
        source_name=source_name,
    )


def residue_component_id(
    structure: ProteinStructure,
    residue_id: ResidueId,
) -> str:
    """Return one canonical residue component id."""

    residue_site = structure.constitution.residue_or_ligand(residue_id)
    assert residue_site is not None
    return residue_site.component_id


def residue_atom_names(
    structure: ProteinStructure,
    residue_id: ResidueId,
) -> tuple[str, ...]:
    """Return atom-site names for one canonical residue."""

    residue_site = structure.constitution.residue_or_ligand(residue_id)
    assert residue_site is not None
    return residue_site.atom_site_names()


def ligand_atom_names(
    structure: ProteinStructure,
    index: int = 0,
) -> tuple[str, ...]:
    """Return atom-site names for one canonical ligand payload."""

    return structure.constitution.ligands[index].atom_site_names()


def has_atom(
    structure: ProteinStructure,
    residue_id: ResidueId,
    atom_name: str,
) -> bool:
    """Return whether one canonical atom site exists."""

    return (
        structure.constitution.resolve_atom_site(
            AtomRef(residue_id=residue_id, atom_name=atom_name)
        )
        is not None
    )


def topology_bond_between(
    structure: ProteinStructure,
    residue_id: ResidueId,
    atom_name_1: str,
    atom_name_2: str,
) -> TopologyBond | None:
    """Return a canonical residue-local topology bond when present."""

    atom_index_1 = structure.constitution.atom_index(AtomRef(residue_id, atom_name_1))
    atom_index_2 = structure.constitution.atom_index(AtomRef(residue_id, atom_name_2))
    for bond in structure.topology.bonds:
        if {bond.atom_index_1, bond.atom_index_2} == {atom_index_1, atom_index_2}:
            return bond

    return None


def has_template_topology_bond(
    structure: ProteinStructure,
    residue_id: ResidueId,
    atom_name_1: str,
    atom_name_2: str,
) -> bool:
    """Return whether canonical topology has one template-resolved covalent bond."""

    bond = topology_bond_between(structure, residue_id, atom_name_1, atom_name_2)
    return (
        bond is not None
        and bond.relationship_type is BondRelationshipType.COVALENT
        and bond.provenance is BondProvenance.TEMPLATE_RESOLVED
    )


def atom_position(
    structure: ProteinStructure,
    residue_id: ResidueId,
    atom_name: str,
) -> Vec3:
    """Return one canonical atom position."""

    atom_ref = AtomRef(residue_id=residue_id, atom_name=atom_name)
    atom_geometry = structure.geometry.atom_geometry(
        structure.constitution.atom_index(atom_ref)
    )

    return atom_geometry.position


def atom_distance(
    structure: ProteinStructure,
    residue_id: ResidueId,
    atom_name_1: str,
    atom_name_2: str,
) -> float:
    """Return the distance between two canonical atoms in one residue."""

    return atom_position(
        structure,
        residue_id,
        atom_name_1,
    ).distance_to(atom_position(structure, residue_id, atom_name_2))


def test_component_library_rejects_alias_collision_between_templates() -> None:
    """Two templates must not silently share the same alias."""

    with pytest.raises(ValueError, match="ambiguous alias"):
        ComponentLibrary(
            templates={
                "HIS": make_template("HIS", aliases=("HSE",)),
                "MSE": make_template("MSE", aliases=("HSE",)),
            }
        )


def test_component_library_rejects_alias_collision_with_component_id() -> None:
    """A template alias must not shadow another template's canonical id."""

    with pytest.raises(ValueError, match="ambiguous alias"):
        ComponentLibrary(
            templates={
                "HIS": make_template("HIS", aliases=("MSE",)),
                "MSE": make_template("MSE"),
            }
        )


def test_heavy_atom_semantics_rejects_duplicate_atom_names() -> None:
    """Heavy-atom semantics should reject duplicate atom-order entries."""

    with pytest.raises(ValueError, match="unique"):
        HeavyAtomSemantics(
            program=InternalCoordinateProgram.backbone_only(),
            atom_order=("N", "CA", "CA"),
        )


def test_hydrogen_semantics_rejects_rotatable_and_static_configuration_mix() -> None:
    """Hydrogen semantics must not mix rotatable and static planning modes."""

    with pytest.raises(ValueError, match="either"):
        HydrogenSemantics(
            plan_with_backbone=((("HA",), "class3", ("CB", "N", "CA")),),
            rotatable_kind=RotatableHydrogenKind.SER,
        )


def test_hydrogen_semantics_rejects_noop_configuration() -> None:
    """Hydrogen semantics should reject configurations with no executable plan."""

    with pytest.raises(ValueError, match="require"):
        HydrogenSemantics()


def test_hydrogen_semantics_rejects_without_backbone_only_plan() -> None:
    """Backbone-conditional plans require a primary with-backbone plan."""

    with pytest.raises(ValueError, match="with_backbone"):
        HydrogenSemantics(
            plan_without_backbone=((("HA",), "class3", ("CB", "N", "CA")),),
        )


def test_repair_heavy_atoms_preserves_ligand_hydrogens() -> None:
    """Direct heavy-atom repair should not strip ligand hydrogens."""

    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="GLY",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(1.0, 1.0, 1.0)),
                    atom_entry("CA", "C", Vec3(2.0, 1.5, 1.0)),
                    atom_entry("C", "C", Vec3(3.0, 1.0, 1.5)),
                    atom_entry("O", "O", Vec3(3.8, 1.2, 2.3)),
                ),
            ),
        ),
        ligands=(
            residue_entry(
                component_id="LIG",
                seq_num=2,
                atoms=(
                    atom_entry("C1", "C", Vec3(7.0, 7.0, 7.0)),
                    atom_entry("H1", "H", Vec3(7.8, 7.0, 7.0)),
                ),
                is_hetero=True,
            ),
        ),
        source_name="ligand-hydrogen-edge",
    )

    result = repair_heavy_atoms(structure)

    assert ligand_atom_names(result.structure) == ("C1", "H1")


def test_custom_alias_template_normalizes_and_repairs_heavy_atoms() -> None:
    """A custom alias should resolve to the canonical template during repair."""

    library = build_standard_component_library()
    ala_template = library.require("ALA")
    aliased_template = replace(
        ala_template,
        definition=replace(ala_template.definition, aliases=("DAL",)),
    )
    custom_library = library.with_template(aliased_template)
    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="DAL",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(1.0, 1.0, 1.0)),
                    atom_entry("CA", "C", Vec3(2.0, 1.5, 1.0)),
                    atom_entry("C", "C", Vec3(3.0, 1.0, 1.5)),
                    atom_entry("O", "O", Vec3(3.8, 1.2, 2.3)),
                ),
            ),
        ),
        source_name="alias-heavy-repair",
    )

    result = repair_heavy_atoms(structure, component_library=custom_library)
    residue_id = ResidueId(chain_id="A", seq_num=1)

    assert residue_component_id(result.structure, residue_id) == "ALA"
    assert has_atom(result.structure, residue_id, "CB")
    assert has_template_topology_bond(result.structure, residue_id, "CA", "CB")
    assert any(
        event.kind is RepairEventKind.COMPONENT_NORMALIZED for event in result.repairs
    )
    assert any(
        event.kind is RepairEventKind.HEAVY_ATOMS_ADDED for event in result.repairs
    )


def test_heavy_repair_adds_topology_for_sidechain_branch_atoms() -> None:
    """Repaired side-chain heavy atoms should carry template topology bonds."""

    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="SER",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(1.0, 1.0, 1.0)),
                    atom_entry("CA", "C", Vec3(2.0, 1.5, 1.0)),
                    atom_entry("C", "C", Vec3(3.0, 1.0, 1.5)),
                    atom_entry("O", "O", Vec3(3.8, 1.2, 2.3)),
                    atom_entry("CB", "C", Vec3(2.0, 2.5, 0.2)),
                ),
            ),
        ),
        source_name="ser-sidechain-topology-repair",
    )

    result = repair_heavy_atoms(structure)
    residue_id = ResidueId(chain_id="A", seq_num=1)

    assert has_atom(result.structure, residue_id, "OG")
    assert has_template_topology_bond(result.structure, residue_id, "CB", "OG")
    assert any(
        event.kind is RepairEventKind.HEAVY_ATOMS_ADDED and event.atom_names == ("OG",)
        for event in result.repairs
    )


def test_heavy_repair_preserves_source_explicit_topology_bonds() -> None:
    """Source-explicit topology bonds should survive heavy repair remapping."""

    residue_id = ResidueId(chain_id="A", seq_num=1)
    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="ALA",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(1.0, 1.0, 1.0)),
                    atom_entry("CA", "C", Vec3(2.0, 1.5, 1.0)),
                    atom_entry("C", "C", Vec3(3.0, 1.0, 1.5)),
                    atom_entry("O", "O", Vec3(3.8, 1.2, 2.3)),
                ),
            ),
        ),
        source_name="source-link-heavy-repair",
    )
    structure_with_source_bond = ProteinStructure.from_payload(
        constitution=structure.constitution,
        geometry=structure.geometry,
        topology=StructureTopology(
            constitution=structure.constitution,
            atom_topologies=structure.topology.atom_topologies,
            bonds=(
                TopologyBond(
                    atom_index_1=structure.constitution.atom_index(
                        AtomRef(residue_id, "N")
                    ),
                    atom_index_2=structure.constitution.atom_index(
                        AtomRef(residue_id, "CA")
                    ),
                    relationship_type=BondRelationshipType.COVALENT,
                    provenance=BondProvenance.SOURCE_EXPLICIT,
                    source_metadata=SourceBondMetadata(
                        record_type=SourceBondRecordType.PDB_LINK,
                        source_id="toy-source-link",
                    ),
                ),
            ),
        ),
        polymer_blueprint=structure.polymer_blueprint,
        provenance=structure.provenance,
    )

    result = repair_heavy_atoms(structure_with_source_bond)

    source_bond = topology_bond_between(result.structure, residue_id, "N", "CA")
    assert source_bond is not None
    assert source_bond.provenance is BondProvenance.SOURCE_EXPLICIT
    assert source_bond.source_metadata is not None
    assert source_bond.source_metadata.source_id == "toy-source-link"
    assert has_template_topology_bond(result.structure, residue_id, "CA", "CB")


def test_heavy_repair_adds_topology_for_terminal_oxt() -> None:
    """Terminal heavy-atom augmentation should add the C-OXT topology bond."""

    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="ALA",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(1.0, 1.0, 1.0)),
                    atom_entry("CA", "C", Vec3(2.0, 1.5, 1.0)),
                    atom_entry("C", "C", Vec3(3.0, 1.0, 1.5)),
                    atom_entry("O", "O", Vec3(3.8, 1.2, 2.3)),
                    atom_entry("CB", "C", Vec3(2.0, 2.5, 0.2)),
                ),
            ),
        ),
        source_name="terminal-oxt-topology-repair",
    )

    result = repair_heavy_atoms(structure)
    residue_id = ResidueId(chain_id="A", seq_num=1)

    assert has_atom(result.structure, residue_id, "OXT")
    assert has_template_topology_bond(result.structure, residue_id, "C", "OXT")
    assert not any(
        issue.kind is ValidationIssueKind.GEOMETRY_PLACEMENT_SKIPPED
        for issue in result.issues
    )


def test_integer_hydrogen_plan_arguments_are_accepted_end_to_end() -> None:
    """Integer-valued static hydrogen plans should be executable."""

    library = build_standard_component_library()
    ala_template = library.require("ALA")
    custom_template = replace(
        ala_template,
        hydrogen_semantics=HydrogenSemantics(
            plan_with_backbone=(
                (("HX",), "calcCoordinate", ("C", "CA", "CB", 1, 180, 109)),
            ),
        ),
    )
    custom_library = library.with_template(custom_template)
    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="ALA",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(1.0, 1.0, 1.0)),
                    atom_entry("CA", "C", Vec3(2.0, 1.5, 1.0)),
                    atom_entry("C", "C", Vec3(3.0, 1.0, 1.5)),
                    atom_entry("O", "O", Vec3(3.8, 1.2, 2.3)),
                    atom_entry("CB", "C", Vec3(2.0, 2.6, 0.0)),
                ),
            ),
        ),
        source_name="integer-hydrogen-plan",
    )

    result = add_hydrogens(structure, component_library=custom_library)

    assert has_atom(result.structure, ResidueId(chain_id="A", seq_num=1), "HX")


def test_rotatable_hydrogen_tolerates_missing_neighbor_forcefield_params() -> None:
    """Rotatable-hydrogen refinement should tolerate sparse neighbor parameters."""

    library = build_standard_component_library()
    gly_template = library.require("GLY")
    custom_library = library.with_template(
        replace(gly_template, forcefield_parameters={})
    )
    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="SER",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(1.0, 1.0, 1.0)),
                    atom_entry("CA", "C", Vec3(2.0, 1.5, 1.0)),
                    atom_entry("C", "C", Vec3(3.0, 1.0, 1.5)),
                    atom_entry("O", "O", Vec3(3.8, 1.2, 2.3)),
                    atom_entry("CB", "C", Vec3(2.0, 2.6, 0.0)),
                    atom_entry("OG", "O", Vec3(2.8, 3.5, -0.5)),
                ),
            ),
            residue_entry(
                component_id="GLY",
                seq_num=2,
                atoms=(
                    atom_entry("N", "N", Vec3(4.0, 0.8, 1.7)),
                    atom_entry("CA", "C", Vec3(5.0, 1.2, 2.1)),
                    atom_entry("C", "C", Vec3(5.9, 0.4, 3.0)),
                    atom_entry("O", "O", Vec3(6.9, 0.8, 3.4)),
                ),
            ),
        ),
        source_name="missing-forcefield-neighbor",
    )

    result = add_hydrogens(structure, component_library=custom_library)

    assert has_atom(result.structure, ResidueId(chain_id="A", seq_num=1), "HG")


def test_explicit_alias_map_resolves_lowercase_alias_during_heavy_repair() -> None:
    """Explicit alias maps should normalize lowercase aliases into templates."""

    template = replace(
        build_standard_component_library().require("GLY"),
        definition=replace(
            build_standard_component_library().require("GLY").definition,
            aliases=(),
        ),
    )
    library = ComponentLibrary(
        templates={"GLY": template},
        alias_to_component_id={"dgly": "gly"},
    )
    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="DGLY",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(1.0, 1.0, 1.0)),
                    atom_entry("CA", "C", Vec3(2.0, 1.5, 1.0)),
                    atom_entry("C", "C", Vec3(3.0, 1.0, 1.5)),
                ),
            ),
        ),
        source_name="explicit-alias-map",
    )

    result = repair_heavy_atoms(structure, component_library=library)
    residue_id = ResidueId(chain_id="A", seq_num=1)

    assert residue_component_id(result.structure, residue_id) == "GLY"
    assert has_atom(result.structure, residue_id, "O")


def test_lowercase_forcefield_parameter_keys_are_normalized() -> None:
    """Template force-field parameter keys should normalize to canonical atom names."""

    template = ResidueTemplate(
        definition=ChemicalComponentDefinition(
            component_id="SER",
            atom_names=("N", "CA", "C", "O", "CB", "OG"),
        ),
        forcefield_parameters={
            "og": ForceFieldAtomParams(0.1, 0.2, 0.3),
            "cb": ForceFieldAtomParams(0.1, 0.2, 0.3),
        },
    )

    assert template.has_forcefield_params("OG")
    assert template.has_forcefield_params("CB")


def test_repair_heavy_atoms_ligand_only_input_preserves_ligand_hydrogens() -> None:
    """Ligand-only heavy repair should preserve ligand hydrogens unchanged."""

    structure = build_test_structure(
        ligands=(
            residue_entry(
                component_id="LIG",
                seq_num=1,
                atoms=(
                    atom_entry("C1", "C", Vec3(7.0, 7.0, 7.0)),
                    atom_entry("H1", "H", Vec3(7.8, 7.0, 7.0)),
                ),
                is_hetero=True,
            ),
        ),
        source_name="ligand-only-heavy-repair",
    )

    result = repair_heavy_atoms(structure)

    assert result.structure.constitution.chains == ()
    assert ligand_atom_names(result.structure) == ("C1", "H1")


def test_repair_heavy_atoms_keeps_polymer_and_ligand_hydrogens() -> None:
    """Terminal oxygen placement does not own either hydrogen inventory."""

    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="GLY",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(1.0, 1.0, 1.0)),
                    atom_entry("CA", "C", Vec3(2.0, 1.5, 1.0)),
                    atom_entry("C", "C", Vec3(3.0, 1.0, 1.5)),
                    atom_entry("O", "O", Vec3(3.8, 1.2, 2.3)),
                    atom_entry("H1", "H", Vec3(0.5, 1.3, 1.2)),
                ),
            ),
        ),
        ligands=(
            residue_entry(
                component_id="LIG",
                seq_num=2,
                atoms=(
                    atom_entry("C1", "C", Vec3(7.0, 7.0, 7.0)),
                    atom_entry("H1", "H", Vec3(7.8, 7.0, 7.0)),
                ),
                is_hetero=True,
            ),
        ),
        source_name="polymer-vs-ligand-hydrogens",
    )

    result = repair_heavy_atoms(structure)
    residue_id = ResidueId(chain_id="A", seq_num=1)

    assert {"H1", "OXT"} <= set(residue_atom_names(result.structure, residue_id))
    index = structure.constitution.residue_index(residue_id)
    assert result.structure.residue_geometry(index).atom_geometry(
        "H1"
    ) == structure.residue_geometry(index).atom_geometry("H1")
    assert ligand_atom_names(result.structure) == ("C1", "H1")


def test_repair_heavy_atoms_does_not_duplicate_existing_oxt() -> None:
    """Terminal OXT repair should not duplicate an already-present atom."""

    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="GLY",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(1.0, 1.0, 1.0)),
                    atom_entry("CA", "C", Vec3(2.0, 1.5, 1.0)),
                    atom_entry("C", "C", Vec3(3.0, 1.0, 1.5)),
                    atom_entry("O", "O", Vec3(3.8, 1.2, 2.3)),
                    atom_entry("OXT", "O", Vec3(3.6, 0.2, 1.0)),
                ),
            ),
        ),
        source_name="existing-oxt",
    )

    result = repair_heavy_atoms(structure)
    residue_id = ResidueId(chain_id="A", seq_num=1)

    assert residue_atom_names(result.structure, residue_id).count("OXT") == 1
    assert not any(
        event.kind is RepairEventKind.C_TERMINAL_OXT_ADDED for event in result.repairs
    )


def test_terminal_oxt_augmentation_skips_degenerate_terminal_frame() -> None:
    """Undefined terminal geometry should report OXT as skipped, not repaired."""

    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="GLY",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(0.0, 0.0, 0.0)),
                    atom_entry("CA", "C", Vec3(1.0, 0.0, 0.0)),
                    atom_entry("C", "C", Vec3(1.0, 0.0, 0.0)),
                    atom_entry("O", "O", Vec3(2.0, 0.0, 0.0)),
                ),
            ),
        ),
        source_name="degenerate-terminal-oxt-frame",
    )

    result = augment_c_terminal_oxt(structure)
    residue_id = ResidueId(chain_id="A", seq_num=1)

    assert not has_atom(result.structure, residue_id, "OXT")
    assert not any(
        event.kind is RepairEventKind.C_TERMINAL_OXT_ADDED for event in result.repairs
    )
    assert any(
        issue.kind is ValidationIssueKind.GEOMETRY_PLACEMENT_SKIPPED
        and issue.atom_names == ("OXT",)
        and issue.affects_atom("oxt")
        for issue in result.issues
    )


def test_repair_heavy_atoms_skips_degenerate_terminal_oxt_frame() -> None:
    """Direct heavy repair should report skipped OXT without a repair event."""

    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="GLY",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(0.0, 0.0, 0.0)),
                    atom_entry("CA", "C", Vec3(1.0, 0.0, 0.0)),
                    atom_entry("C", "C", Vec3(1.0, 0.0, 0.0)),
                    atom_entry("O", "O", Vec3(2.0, 0.0, 0.0)),
                ),
            ),
        ),
        source_name="degenerate-direct-heavy-terminal-oxt-frame",
    )

    result = repair_heavy_atoms(structure)
    residue_id = ResidueId(chain_id="A", seq_num=1)

    assert not has_atom(result.structure, residue_id, "OXT")
    assert not any(
        event.kind is RepairEventKind.C_TERMINAL_OXT_ADDED for event in result.repairs
    )
    assert any(
        issue.kind is ValidationIssueKind.GEOMETRY_PLACEMENT_SKIPPED
        and issue.atom_names == ("OXT",)
        for issue in result.issues
    )


@pytest.mark.parametrize("supported", (True, False))
@pytest.mark.parametrize(
    "policy", (OrphanFragmentPolicy.REBUILD, OrphanFragmentPolicy.SALVAGE_WHEN_SAFE)
)
def test_refused_fragment_preserves_charged_atoms_and_bonds_after_neighbor_repair(
    supported: bool,
    policy: OrphanFragmentPolicy,
) -> None:
    alanine = residue_entry(
        component_id="ALA",
        seq_num=1,
        atoms=(
            atom_entry("N", "N", Vec3(-4.0, 0.0, 0.0)),
            atom_entry("CA", "C", Vec3(-2.55, 0.0, 0.0)),
            atom_entry("C", "C", Vec3(-1.60, 1.20, 0.0)),
            atom_entry("O", "O", Vec3(-1.90, 2.35, 0.0)),
        ),
    )
    # Missing CG disconnects CD and both oxygens. Coincident CA and CB prevent
    # rebuilding CG even though the backbone O can be placed first.
    glutamate = residue_entry(
        component_id="GLU",
        seq_num=2,
        atoms=(
            atom_entry("N", "N", Vec3(0.0, 0.0, 0.0)),
            atom_entry("CA", "C", Vec3(1.45, 0.0, 0.0)),
            atom_entry("C", "C", Vec3(2.40, 1.20, 0.0)),
            atom_entry("CB", "C", Vec3(1.45, 0.0, 0.0)),
            atom_entry("CD", "C", Vec3(4.0, -1.0, 0.0)),
            atom_entry("OE1", "O", Vec3(5.0, -1.75, 0.0), formal_charge=-1),
            atom_entry("OE2", "O", Vec3(4.0, 0.25, 0.0)),
        ),
    )
    source = build_bonded_structure(
        chains=(chain_payload("A", (alanine, glutamate)),), source_format=FileFormat.PDB
    )
    library = build_standard_component_library()
    if not supported:
        library = library.with_template(
            replace(library.require("GLU"), heavy_atom_semantics=None)
        )

    result = repair_heavy_atoms(
        source,
        component_library=library,
        augment_c_terminal_oxt=False,
        orphan_fragment_policy=policy,
    )

    first = ResidueId("A", 1)
    second = ResidueId("A", 2)
    assert [(event.residue_id, event.atom_names) for event in result.repairs] == [
        (first, ("CB",))
    ]
    assert has_template_topology_bond(result.structure, first, "CA", "CB")
    assert result.structure.chain_site("A").residues[1] == glutamate[0]
    index = result.structure.constitution.residue_index(second)
    assert result.structure.residue_geometry(index) == glutamate[1]
    assert result.structure.residue_formal_charge_by_atom_name(index) == (("OE1", -1),)
    for oxygen in ("OE1", "OE2"):
        assert has_template_topology_bond(source, second, "CD", oxygen)
        assert has_template_topology_bond(result.structure, second, "CD", oxygen)

    (issue,) = result.issues
    assert issue.residue_id == second
    if supported:
        assert issue.kind is ValidationIssueKind.GEOMETRY_PLACEMENT_SKIPPED
        assert set(issue.atom_names) == {"CG", "O"}
    else:
        assert issue.kind is ValidationIssueKind.UNSUPPORTED_TEMPLATE_REPAIR


def test_repair_heavy_atoms_keeps_backbone_o_when_sidechain_placement_fails() -> None:
    """Partial placement should report repaired O separately from skipped OG."""

    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="SER",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(0.0, 0.0, 0.0)),
                    atom_entry("CA", "C", Vec3(1.45, 0.0, 0.0)),
                    atom_entry("C", "C", Vec3(2.40, 1.20, 0.0)),
                    atom_entry("CB", "C", Vec3(1.45, 0.0, 0.0)),
                ),
            ),
        ),
        source_name="partial-heavy-placement-after-degenerate-sidechain",
    )

    result = repair_heavy_atoms(structure, augment_c_terminal_oxt=False)
    residue_id = ResidueId(chain_id="A", seq_num=1)

    assert has_atom(result.structure, residue_id, "O")
    assert not has_atom(result.structure, residue_id, "OG")
    assert any(
        event.kind is RepairEventKind.HEAVY_ATOMS_ADDED and event.atom_names == ("O",)
        for event in result.repairs
    )
    assert any(
        issue.kind is ValidationIssueKind.GEOMETRY_PLACEMENT_SKIPPED
        and issue.atom_names == ("OG",)
        and issue.component_id == "SER"
        for issue in result.issues
    )


def test_repair_heavy_atoms_rebuilds_orphan_sidechain_fragment() -> None:
    """Disconnected sidechain atoms should be rebuilt from the anchored fragment."""

    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="SER",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(0.0, 0.0, 0.0)),
                    atom_entry("CA", "C", Vec3(1.45, 0.0, 0.0)),
                    atom_entry("C", "C", Vec3(2.40, 1.20, 0.0)),
                    atom_entry("O", "O", Vec3(2.10, 2.35, 0.0)),
                    atom_entry("OG", "O", Vec3(3.00, -2.00, 0.0)),
                ),
            ),
        ),
        source_name="orphan-serine-fragment",
    )

    result = repair_heavy_atoms(structure)
    residue_id = ResidueId(chain_id="A", seq_num=1)

    assert has_atom(result.structure, residue_id, "CB")
    assert has_atom(result.structure, residue_id, "OG")
    assert atom_position(result.structure, residue_id, "OG") != Vec3(3.0, -2.0, 0.0)
    assert atom_distance(result.structure, residue_id, "CB", "OG") < 1.6


@pytest.mark.parametrize(
    ("oxygen", "fits"),
    [(Vec3(1.253, -2.192, -1.001), True), (Vec3(3.0, -2.0, 0.0), False)],
)
def test_repair_heavy_atoms_can_preserve_orphan_fragment_by_policy(
    oxygen: Vec3, fits: bool
) -> None:
    """Preserve policy should keep disconnected orphan atoms in place."""

    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="SER",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(0.0, 0.0, 0.0)),
                    atom_entry("CA", "C", Vec3(1.45, 0.0, 0.0)),
                    atom_entry("C", "C", Vec3(2.40, 1.20, 0.0)),
                    atom_entry("O", "O", Vec3(2.10, 2.35, 0.0)),
                    atom_entry("OG", "O", oxygen),
                ),
            ),
        ),
        source_name="preserved-orphan-serine-fragment",
    )

    result = repair_heavy_atoms(
        structure,
        orphan_fragment_policy=OrphanFragmentPolicy.PRESERVE,
    )
    residue_id = ResidueId(chain_id="A", seq_num=1)

    assert has_atom(result.structure, residue_id, "CB") is fits
    assert atom_position(result.structure, residue_id, "OG") == oxygen
    if not fits:
        assert any(
            issue.kind is ValidationIssueKind.GEOMETRY_PLACEMENT_SKIPPED
            and "CB-OG" in issue.message
            for issue in result.issues
        )


def test_collinear_backbone_cannot_support_a_tetrahedral_cb() -> None:
    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="ALA",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(0.0, 0.0, 0.0)),
                    atom_entry("CA", "C", Vec3(1.5, 0.0, 0.0)),
                    atom_entry("C", "C", Vec3(2.8, 0.0, 0.0)),
                    atom_entry("O", "O", Vec3(3.8, 0.0, 0.0)),
                ),
            ),
        ),
        source_name="collinear-backbone",
    )
    result = repair_heavy_atoms(structure)
    assert not has_atom(result.structure, ResidueId("A", 1), "CB")
    assert any(
        issue.kind is ValidationIssueKind.GEOMETRY_PLACEMENT_SKIPPED
        and "CB" in issue.atom_names
        for issue in result.issues
    )


def test_rejected_partial_graft_does_not_seed_the_local_retry() -> None:
    backbone = (
        atom_entry("N", "N", Vec3(0.0, 0.0, 0.0)),
        atom_entry("CA", "C", Vec3(1.45, 0.0, 0.0)),
        atom_entry("C", "C", Vec3(2.40, 1.20, 0.0)),
        atom_entry("O", "O", Vec3(2.10, 2.35, 0.0)),
    )
    source = build_test_structure(
        residues=(residue_entry(component_id="SER", seq_num=1, atoms=backbone),),
        source_name="missing-cb-og",
    )
    mirrored = atom_entry("CB", "C", Vec3(1.986, -1.092, 0.925))
    reference = build_test_structure(
        residues=(
            residue_entry(component_id="SER", seq_num=1, atoms=(*backbone, mirrored)),
        ),
        source_name="mirrored-cb-missing-og",
    )

    local = repair_heavy_atoms(source)
    retried = repair_heavy_atoms(source, reference_structure=reference)
    rid = ResidueId("A", 1)
    for name in ("CB", "OG"):
        assert atom_position(retried.structure, rid, name) == atom_position(
            local.structure, rid, name
        )
    assert retried.repairs == local.repairs
    assert retried.issues == local.issues


def _sidechain_trial(
    component_id: str, *sidechain: CanonicalAtomPayload
) -> ProteinStructure:
    residue = residue_entry(
        component_id=component_id,
        seq_num=1,
        atoms=(
            atom_entry("N", "N", Vec3(-1.458, 0.0, 0.0)),
            atom_entry("CA", "C", Vec3(0.0, 0.0, 0.0)),
            atom_entry("C", "C", Vec3(0.514, 1.432, 0.0)),
            atom_entry("O", "O", Vec3(-0.180, 2.440, 0.0)),
            *sidechain,
        ),
    )
    return build_bonded_structure(
        chains=(chain_payload("A", (residue,)),), source_format=FileFormat.PDB
    )


def test_local_retry_cannot_trade_bond_length_for_a_worse_angle() -> None:
    retained = (
        atom_entry("CB", "C", Vec3(0.514, -0.758, -1.218)),
        atom_entry("OD1", "O", Vec3(0.205, -2.198, -2.426)),
        atom_entry("OD2", "O", Vec3(-0.850, -1.915, -0.562)),
    )
    source = _sidechain_trial("ASP", *retained)
    reference = _sidechain_trial(
        "ASP", *retained, atom_entry("CG", "C", Vec3(0.222, -2.086, -1.181))
    )

    local = repair_heavy_atoms(
        source,
        orphan_fragment_policy=OrphanFragmentPolicy.PRESERVE,
        augment_c_terminal_oxt=False,
    ).structure
    library = build_standard_component_library()
    guided_report = detect_heavy_geometry(reference, component_library=library)
    local_report = detect_heavy_geometry(local, component_library=library)
    assert guided_report.bond_length_outliers
    assert not local_report.bond_length_outliers
    assert max(a.deviation_degrees() for a in local_report.bond_angle_outliers) > max(
        a.deviation_degrees() for a in guided_report.bond_angle_outliers
    )

    chosen = repair_heavy_atoms(
        source,
        reference_structure=reference,
        orphan_fragment_policy=OrphanFragmentPolicy.PRESERVE,
        augment_c_terminal_oxt=False,
    ).structure
    rid = ResidueId("A", 1)
    assert atom_position(chosen, rid, "CG") == atom_position(reference, rid, "CG")


@pytest.mark.parametrize(
    ("reference_ce", "reference_nz"),
    [
        pytest.param(
            Vec3(0.505, -4.406, -2.441),
            Vec3(1.005, -5.108, -1.227),
            id="fragment-alignment-fails",
        ),
        # The fragment aligns within 0.34 A, but the resulting CB-CG is 1.32 A.
        pytest.param(
            Vec3(1.272, -4.344, -2.082),
            Vec3(0.657, -5.343, -2.999),
            id="aligned-fragment-fails-join",
        ),
    ],
)
def test_local_salvage_can_beat_a_clean_reference_rebuild(
    reference_ce: Vec3, reference_nz: Vec3
) -> None:
    # Missing CB disconnects CG through NZ. Only the local pose can safely
    # reattach this fragment, even though the reference itself is well formed.
    stem = (
        atom_entry("CG", "C", Vec3(0.227, -2.223, -1.223)),
        atom_entry("CD", "C", Vec3(0.846, -2.925, -2.421)),
    )
    source = _sidechain_trial(
        "LYS",
        *stem,
        atom_entry("CE", "C", Vec3(0.505, -4.406, -2.441)),
        atom_payload(
            "NZ", "N", Vec3(1.101, -5.097, -3.618), occupancy=0.6, b_factor=31.0
        ),
    )
    reference = _sidechain_trial(
        "LYS",
        atom_entry("CB", "C", Vec3(0.558, -0.739, -1.205)),
        *stem,
        atom_entry("CE", "C", reference_ce),
        atom_entry("NZ", "N", reference_nz),
    )
    rid = ResidueId("A", 1)
    rebuilt = repair_heavy_atoms(
        source,
        reference_structure=reference,
        orphan_fragment_policy=OrphanFragmentPolicy.REBUILD,
        augment_c_terminal_oxt=False,
    ).structure
    assert atom_position(rebuilt, rid, "NZ") == reference_nz

    salvaged = repair_heavy_atoms(
        source,
        reference_structure=reference,
        orphan_fragment_policy=OrphanFragmentPolicy.SALVAGE_WHEN_SAFE,
        augment_c_terminal_oxt=False,
    ).structure
    assert has_atom(salvaged, rid, "CB")
    for name in ("CG", "CD", "CE", "NZ"):
        original = atom_position(source, rid, name)
        assert atom_position(salvaged, rid, name).distance_to(original) < 0.002
    nz = salvaged.geometry.atom_geometry(
        salvaged.constitution.atom_index(AtomRef(rid, "NZ"))
    )
    assert (nz.occupancy, nz.b_factor) == (0.6, 31.0)


@pytest.mark.parametrize("guided", [False, True])
@pytest.mark.parametrize("offset", [Vec3(0, 0, 0), Vec3(3, 5, -4)])
@pytest.mark.parametrize("damaged", ["1", "2"])
def test_salvage_preserves_other_ring_fragment_after_join_failure(
    guided: bool, offset: Vec3, damaged: str
) -> None:
    rid = ResidueId("A", 1)
    reference = repair_heavy_atoms(
        _sidechain_trial("PHE"), augment_c_terminal_oxt=False
    ).structure
    index = reference.constitution.residue_index(rid)
    geometry = reference.residue_geometry(index)
    bad = ("CD" + damaged, "CE" + damaged)
    good = ("CD2", "CE2") if damaged == "1" else ("CD1", "CE1")

    # Move both ends inward by 0.25 A. The shortened bond passes the rigid
    # fit, which can leave both endpoints exactly at their input positions.
    start, end = (geometry.position(name) for name in bad)
    inward = (end.to_array() - start.to_array()) * (0.25 / start.distance_to(end))
    damaged_geometry = geometry.with_atom_geometries(
        (
            name,
            replace(
                geometry.atom_geometry(name),
                position=geometry.position(name).with_offset(*delta),
            ),
        )
        for name, delta in zip(bad, (inward, -inward), strict=True)
    )
    damaged_geometry = damaged_geometry.with_atom_geometries(
        (name, replace(geometry.atom_geometry(name), occupancy=0.7, b_factor=42.0))
        for name in good
    )
    source = reference.with_updated_residue_geometries([(rid, damaged_geometry)])
    source = source.without_atom_refs(
        frozenset(AtomRef(rid, name) for name in ("CG", "CZ"))
    )

    def translated(structure: ProteinStructure) -> ProteinStructure:
        atoms = structure.residue_geometry(index)
        shifted = atoms.with_atom_geometries(
            (name, atom.with_position(atom.position.with_offset(*offset)))
            for name, atom in atoms.atoms_by_name.items()
        )
        return structure.with_updated_residue_geometries([(rid, shifted)])

    source, reference = translated(source), translated(reference)
    result = repair_heavy_atoms(
        source,
        reference_structure=reference if guided else None,
        orphan_fragment_policy=OrphanFragmentPolicy.SALVAGE_WHEN_SAFE,
        augment_c_terminal_oxt=False,
    ).structure
    assert atom_distance(result, rid, *bad) == pytest.approx(start.distance_to(end))
    for name in good:
        atom = result.residue_geometry(index).atom_geometry(name)
        assert (atom.occupancy, atom.b_factor) == (0.7, 42.0)
    for name in ("CG", "CZ", *good, *bad):
        expected = atom_position(reference, rid, name)
        assert atom_position(result, rid, name).distance_to(expected) < 1e-8


@pytest.mark.parametrize(
    "shortening", [pytest.param(0.25, id="join"), pytest.param(0.85, id="alignment")]
)
def test_salvage_distinguishes_valid_fragment_from_failed_sibling(
    shortening: float,
) -> None:
    rid = ResidueId("A", 1)
    reference = repair_heavy_atoms(
        _sidechain_trial("ARG"), augment_c_terminal_oxt=False
    ).structure
    source = reference.without_atom_refs(
        frozenset(AtomRef(rid, name) for name in ("CB", "NE"))
    )
    index = source.constitution.residue_index(rid)
    g = source.residue_geometry(index)
    # The intact CG-CD fragment has a distinct, admissible bond length.
    cg, cd, cz, nh2 = (g.position(k).to_array() for k in ("CG", "CD", "CZ", "NH2"))
    geometry = g.with_atom_geometries(
        (
            (
                "CD",
                g.atom_geometry("CD").with_position(
                    Vec3.from_iterable(cd + 0.02 * (cd - cg))
                ),
            ),
            (
                "NH2",
                g.atom_geometry("NH2").with_position(
                    Vec3.from_iterable(nh2 + shortening * (cz - nh2))
                ),
            ),
        )
    )
    source = source.with_updated_residue_geometries([(rid, geometry)])
    result = repair_heavy_atoms(
        source,
        reference_structure=reference,
        orphan_fragment_policy=OrphanFragmentPolicy.SALVAGE_WHEN_SAFE,
        augment_c_terminal_oxt=False,
    ).structure

    assert has_atom(result, rid, "CB") and has_atom(result, rid, "NE")
    assert atom_distance(result, rid, "CG", "CD") == pytest.approx(
        atom_distance(source, rid, "CG", "CD")
    )
    assert atom_distance(result, rid, "CZ", "NH2") == pytest.approx(
        atom_distance(reference, rid, "CZ", "NH2")
    )


def test_reference_guidance_replaces_orphan_fragment_atoms_after_pruning() -> None:
    """Reference-guided repair should replace orphan atoms, not preserve them."""

    input_structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="SER",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(0.0, 0.0, 0.0)),
                    atom_entry("CA", "C", Vec3(1.45, 0.0, 0.0)),
                    atom_entry("C", "C", Vec3(2.40, 1.20, 0.0)),
                    atom_entry("O", "O", Vec3(2.10, 2.35, 0.0)),
                    atom_entry("OG", "O", Vec3(3.00, -2.00, 0.0)),
                ),
            ),
        ),
        source_name="orphan-serine-input",
    )
    reference_structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="SER",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(0.0, 0.0, 0.0)),
                    atom_entry("CA", "C", Vec3(1.45, 0.0, 0.0)),
                    atom_entry("C", "C", Vec3(2.40, 1.20, 0.0)),
                    atom_entry("O", "O", Vec3(2.10, 2.35, 0.0)),
                    atom_entry("CB", "C", Vec3(1.986, -1.092, -0.925)),
                    atom_entry("OG", "O", Vec3(1.586, -2.332, -0.355)),
                ),
            ),
        ),
        source_name="orphan-serine-reference",
    )

    result = repair_heavy_atoms(
        input_structure,
        reference_structure=reference_structure,
    )
    residue_id = ResidueId(chain_id="A", seq_num=1)

    assert atom_position(result.structure, residue_id, "CB") == atom_position(
        reference_structure,
        residue_id,
        "CB",
    )
    assert atom_position(result.structure, residue_id, "OG") == atom_position(
        reference_structure,
        residue_id,
        "OG",
    )


def test_repair_heavy_atoms_rebuilds_multistep_orphan_sidechain_fragment() -> None:
    """Orphaned multi-atom sidechain subtrees should be rebuilt from the seed."""

    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="ASP",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(0.0, 0.0, 0.0)),
                    atom_entry("CA", "C", Vec3(1.45, 0.0, 0.0)),
                    atom_entry("C", "C", Vec3(2.40, 1.20, 0.0)),
                    atom_entry("O", "O", Vec3(2.10, 2.35, 0.0)),
                    atom_entry("CB", "C", Vec3(1.70, -0.80, -1.20)),
                    atom_entry("OD1", "O", Vec3(4.00, -2.20, 0.10)),
                    atom_entry("OD2", "O", Vec3(4.30, -1.40, -0.80)),
                ),
            ),
        ),
        source_name="orphan-aspartate-fragment",
    )

    result = repair_heavy_atoms(structure)
    residue_id = ResidueId(chain_id="A", seq_num=1)

    assert has_atom(result.structure, residue_id, "CG")
    assert has_atom(result.structure, residue_id, "OD1")
    assert has_atom(result.structure, residue_id, "OD2")
    assert atom_position(result.structure, residue_id, "OD1") != Vec3(4.0, -2.2, 0.1)
    assert atom_position(result.structure, residue_id, "OD2") != Vec3(4.3, -1.4, -0.8)


def test_repair_heavy_atoms_can_salvage_safe_orphan_fragment_geometry() -> None:
    """Safe salvage should preserve connected orphan geometry better than rebuild."""

    seed_structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="PHE",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(0.0, 0.0, 0.0)),
                    atom_entry("CA", "C", Vec3(1.45, 0.0, 0.0)),
                    atom_entry("C", "C", Vec3(2.40, 1.20, 0.0)),
                    atom_entry("O", "O", Vec3(2.10, 2.35, 0.0)),
                    atom_entry("CB", "C", Vec3(1.70, -0.80, -1.20)),
                    atom_entry("CD1", "C", Vec3(4.00, -2.20, 0.10)),
                    atom_entry("CE1", "C", Vec3(5.00, -2.80, 0.20)),
                    atom_entry("CZ", "C", Vec3(6.00, -3.10, 0.30)),
                ),
            ),
        ),
        source_name="seed-phenylalanine-fragment",
    )
    rebuilt_seed_structure = repair_heavy_atoms(
        seed_structure,
        orphan_fragment_policy=OrphanFragmentPolicy.REBUILD,
    ).structure
    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="PHE",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(0.0, 0.0, 0.0)),
                    atom_entry("CA", "C", Vec3(1.45, 0.0, 0.0)),
                    atom_entry("C", "C", Vec3(2.40, 1.20, 0.0)),
                    atom_entry("O", "O", Vec3(2.10, 2.35, 0.0)),
                    atom_entry("CB", "C", Vec3(1.70, -0.80, -1.20)),
                    atom_entry(
                        "CD1",
                        "C",
                        atom_position(
                            rebuilt_seed_structure,
                            ResidueId(chain_id="A", seq_num=1),
                            "CD1",
                        ).with_offset(0.00, 0.00, 0.00),
                    ),
                    atom_entry(
                        "CE1",
                        "C",
                        atom_position(
                            rebuilt_seed_structure,
                            ResidueId(chain_id="A", seq_num=1),
                            "CE1",
                        ).with_offset(0.12, -0.03, 0.02),
                    ),
                    atom_entry(
                        "CZ",
                        "C",
                        atom_position(
                            rebuilt_seed_structure,
                            ResidueId(chain_id="A", seq_num=1),
                            "CZ",
                        ).with_offset(0.08, 0.05, -0.01),
                    ),
                ),
            ),
        ),
        source_name="salvageable-phenylalanine-fragment",
    )

    rebuilt = repair_heavy_atoms(
        structure,
        orphan_fragment_policy=OrphanFragmentPolicy.REBUILD,
    ).structure
    salvaged = repair_heavy_atoms(
        structure,
        orphan_fragment_policy=OrphanFragmentPolicy.SALVAGE_WHEN_SAFE,
    ).structure
    residue_id = ResidueId(chain_id="A", seq_num=1)

    original_distance = atom_distance(structure, residue_id, "CD1", "CE1")
    rebuilt_distance = atom_distance(rebuilt, residue_id, "CD1", "CE1")
    salvaged_distance = atom_distance(salvaged, residue_id, "CD1", "CE1")

    assert has_atom(salvaged, residue_id, "CG")
    assert has_atom(salvaged, residue_id, "CD2")
    assert has_atom(salvaged, residue_id, "CE2")
    assert abs(salvaged_distance - original_distance) < abs(
        rebuilt_distance - original_distance
    )


@pytest.mark.parametrize(
    ("ce1_offset", "cz_offset"),
    [
        pytest.param((3.50, -2.70, -3.20), (6.20, -5.10, -6.40), id="bad-alignment"),
        # RMSD can be at most 0.4 / sqrt(3), but CD1-CE1 is just 1.02 A.
        pytest.param((0.0, 0.4, 0.0), (0.0, 0.0, 0.0), id="short-bond-after-alignment"),
    ],
)
def test_repair_heavy_atoms_falls_back_when_orphan_salvage_is_not_safe(
    ce1_offset: tuple[float, float, float],
    cz_offset: tuple[float, float, float],
) -> None:
    """Unsafe orphan salvage should fall back to rebuilt coordinates."""

    seed_structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="PHE",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(0.0, 0.0, 0.0)),
                    atom_entry("CA", "C", Vec3(1.45, 0.0, 0.0)),
                    atom_entry("C", "C", Vec3(2.40, 1.20, 0.0)),
                    atom_entry("O", "O", Vec3(2.10, 2.35, 0.0)),
                    atom_entry("CB", "C", Vec3(1.70, -0.80, -1.20)),
                    atom_entry("CD1", "C", Vec3(4.00, -2.20, 0.10)),
                    atom_entry("CE1", "C", Vec3(5.00, -2.80, 0.20)),
                    atom_entry("CZ", "C", Vec3(6.00, -3.10, 0.30)),
                ),
            ),
        ),
        source_name="unsafe-phenylalanine-seed",
    )
    rebuilt_seed_structure = repair_heavy_atoms(
        seed_structure,
        orphan_fragment_policy=OrphanFragmentPolicy.REBUILD,
    ).structure
    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="PHE",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(0.0, 0.0, 0.0)),
                    atom_entry("CA", "C", Vec3(1.45, 0.0, 0.0)),
                    atom_entry("C", "C", Vec3(2.40, 1.20, 0.0)),
                    atom_entry("O", "O", Vec3(2.10, 2.35, 0.0)),
                    atom_entry("CB", "C", Vec3(1.70, -0.80, -1.20)),
                    atom_entry(
                        "CD1",
                        "C",
                        atom_position(
                            rebuilt_seed_structure,
                            ResidueId(chain_id="A", seq_num=1),
                            "CD1",
                        ),
                    ),
                    atom_entry(
                        "CE1",
                        "C",
                        atom_position(
                            rebuilt_seed_structure,
                            ResidueId(chain_id="A", seq_num=1),
                            "CE1",
                        ).with_offset(*ce1_offset),
                    ),
                    atom_entry(
                        "CZ",
                        "C",
                        atom_position(
                            rebuilt_seed_structure,
                            ResidueId(chain_id="A", seq_num=1),
                            "CZ",
                        ).with_offset(*cz_offset),
                    ),
                ),
            ),
        ),
        source_name="unsafe-phenylalanine-fragment",
    )

    rebuilt = repair_heavy_atoms(
        structure,
        orphan_fragment_policy=OrphanFragmentPolicy.REBUILD,
    ).structure
    salvaged = repair_heavy_atoms(
        structure,
        orphan_fragment_policy=OrphanFragmentPolicy.SALVAGE_WHEN_SAFE,
    ).structure
    residue_id = ResidueId(chain_id="A", seq_num=1)

    assert atom_position(salvaged, residue_id, "CD1") == atom_position(
        rebuilt,
        residue_id,
        "CD1",
    )
    assert atom_position(salvaged, residue_id, "CE1") == atom_position(
        rebuilt,
        residue_id,
        "CE1",
    )
    assert atom_position(salvaged, residue_id, "CZ") == atom_position(
        rebuilt,
        residue_id,
        "CZ",
    )


def test_repair_heavy_atoms_rebuilds_aromatic_orphan_fragment() -> None:
    """Orphaned aromatic-ring fragments should be rebuilt from the first anchor."""

    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="PHE",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(0.0, 0.0, 0.0)),
                    atom_entry("CA", "C", Vec3(1.45, 0.0, 0.0)),
                    atom_entry("C", "C", Vec3(2.40, 1.20, 0.0)),
                    atom_entry("O", "O", Vec3(2.10, 2.35, 0.0)),
                    atom_entry("CB", "C", Vec3(1.70, -0.80, -1.20)),
                    atom_entry("CD1", "C", Vec3(4.00, -2.20, 0.10)),
                    atom_entry("CE1", "C", Vec3(5.00, -2.80, 0.20)),
                    atom_entry("CZ", "C", Vec3(6.00, -3.10, 0.30)),
                ),
            ),
        ),
        source_name="orphan-phenylalanine-fragment",
    )

    result = repair_heavy_atoms(structure)
    residue_id = ResidueId(chain_id="A", seq_num=1)

    assert has_atom(result.structure, residue_id, "CG")
    assert has_atom(result.structure, residue_id, "CD1")
    assert has_atom(result.structure, residue_id, "CD2")
    assert has_atom(result.structure, residue_id, "CE1")
    assert has_atom(result.structure, residue_id, "CE2")
    assert has_atom(result.structure, residue_id, "CZ")
    assert atom_position(result.structure, residue_id, "CD1") != Vec3(4.0, -2.2, 0.1)


def test_repair_heavy_atoms_reports_invalid_backbone_without_terminal_oxt_crash() -> (
    None
):
    """Invalid terminal backbones should report an error instead of crashing."""

    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="SER",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(0.0, 0.0, 0.0)),
                    atom_entry("C", "C", Vec3(2.40, 1.20, 0.0)),
                    atom_entry("O", "O", Vec3(2.10, 2.35, 0.0)),
                    atom_entry("CB", "C", Vec3(1.70, -0.80, -1.20)),
                    atom_entry("OG", "O", Vec3(2.80, -1.40, -1.90)),
                ),
            ),
        ),
        source_name="invalid-backbone-terminal-gap",
    )

    result = repair_heavy_atoms(structure)

    assert not has_atom(result.structure, ResidueId(chain_id="A", seq_num=1), "OXT")
    assert any(
        issue.kind is ValidationIssueKind.INVALID_BACKBONE for issue in result.issues
    )
    assert not any(
        event.kind is RepairEventKind.C_TERMINAL_OXT_ADDED for event in result.repairs
    )


def test_repair_heavy_atoms_skips_terminal_oxt_for_unsupported_component() -> None:
    """Unsupported terminal components should be left unchanged at chain end."""

    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="UNK",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(0.0, 0.0, 0.0)),
                    atom_entry("CA", "C", Vec3(1.45, 0.0, 0.0)),
                    atom_entry("C", "C", Vec3(2.40, 1.20, 0.0)),
                    atom_entry("O", "O", Vec3(2.10, 2.35, 0.0)),
                ),
            ),
        ),
        source_name="unsupported-terminal-component",
    )

    result = repair_heavy_atoms(structure)

    assert not has_atom(result.structure, ResidueId(chain_id="A", seq_num=1), "OXT")
    assert any(
        issue.kind is ValidationIssueKind.MISSING_COMPONENT_DEFINITION
        for issue in result.issues
    )
    assert not any(
        event.kind is RepairEventKind.C_TERMINAL_OXT_ADDED for event in result.repairs
    )


def test_repair_heavy_atoms_reports_known_nonstandard_template_repair_gap() -> None:
    """Known bundled nonstandard residues should report missing heavy-repair support."""

    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="MSE",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(0.0, 0.0, 0.0)),
                    atom_entry("CA", "C", Vec3(1.45, 0.0, 0.0)),
                    atom_entry("C", "C", Vec3(2.40, 1.20, 0.0)),
                    atom_entry("O", "O", Vec3(2.10, 2.35, 0.0)),
                    atom_entry("CB", "C", Vec3(1.70, -0.80, -1.20)),
                    atom_entry("CG", "C", Vec3(3.10, -1.20, -1.60)),
                    atom_entry("SE", "SE", Vec3(4.60, -0.50, -1.10)),
                ),
            ),
        ),
        source_name="mse-template-repair-gap",
    )

    result = repair_heavy_atoms(structure)

    assert any(
        issue.kind is ValidationIssueKind.UNSUPPORTED_TEMPLATE_REPAIR
        and "parent MET" in issue.message
        for issue in result.issues
    )


def test_add_hydrogens_with_custom_alias_library_preserves_ligand_hydrogens() -> None:
    """Hydrogenation should preserve ligand hydrogens while using custom aliases."""

    library = build_standard_component_library()
    gly_template = library.require("GLY")
    aliased_template = replace(
        gly_template,
        definition=replace(gly_template.definition, aliases=("DGLY",)),
    )
    custom_library = library.with_template(aliased_template)
    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="DGLY",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(1.0, 1.0, 1.0)),
                    atom_entry("CA", "C", Vec3(2.0, 1.5, 1.0)),
                    atom_entry("C", "C", Vec3(3.0, 1.0, 1.5)),
                    atom_entry("O", "O", Vec3(3.8, 1.2, 2.3)),
                ),
            ),
        ),
        ligands=(
            residue_entry(
                component_id="LIG",
                seq_num=2,
                atoms=(
                    atom_entry("C1", "C", Vec3(7.0, 7.0, 7.0)),
                    atom_entry("H1", "H", Vec3(7.8, 7.0, 7.0)),
                ),
                is_hetero=True,
            ),
        ),
        source_name="custom-alias-hydrogenation",
    )

    result = add_hydrogens(structure, component_library=custom_library)

    assert (
        residue_component_id(
            result.structure,
            ResidueId(chain_id="A", seq_num=1),
        )
        == "GLY"
    )
    assert ligand_atom_names(result.structure) == ("C1", "H1")


def test_rotatable_hydrogen_tolerates_missing_current_forcefield_params() -> None:
    """Rotatable hydrogen placement should tolerate missing current-residue params."""

    library = build_standard_component_library()
    ser_template = library.require("SER")
    custom_library = library.with_template(
        replace(ser_template, forcefield_parameters={})
    )
    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="SER",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(1.0, 1.0, 1.0)),
                    atom_entry("CA", "C", Vec3(2.0, 1.5, 1.0)),
                    atom_entry("C", "C", Vec3(3.0, 1.0, 1.5)),
                    atom_entry("O", "O", Vec3(3.8, 1.2, 2.3)),
                    atom_entry("CB", "C", Vec3(2.0, 2.6, 0.0)),
                    atom_entry("OG", "O", Vec3(2.8, 3.5, -0.5)),
                ),
            ),
            residue_entry(
                component_id="GLY",
                seq_num=2,
                atoms=(
                    atom_entry("N", "N", Vec3(4.0, 0.8, 1.7)),
                    atom_entry("CA", "C", Vec3(5.0, 1.2, 2.1)),
                    atom_entry("C", "C", Vec3(5.9, 0.4, 3.0)),
                    atom_entry("O", "O", Vec3(6.9, 0.8, 3.4)),
                ),
            ),
        ),
        source_name="missing-current-forcefield",
    )

    result = add_hydrogens(structure, component_library=custom_library)

    assert has_atom(result.structure, ResidueId(chain_id="A", seq_num=1), "HG")


def test_component_library_with_template_preserves_existing_aliases() -> None:
    """Adding one template should not break previously registered aliases."""

    library = build_standard_component_library()
    gly_template = library.require("GLY")
    extended_library = library.with_template(
        replace(
            gly_template,
            definition=replace(gly_template.definition, aliases=("DGLY",)),
        )
    )

    assert extended_library.normalize_component_id("HSE") == "HIS"
    assert extended_library.normalize_component_id("dgly") == "GLY"


def test_hydrogen_semantics_static_plan_prefers_without_backbone_variant() -> None:
    """Backbone-conditional static plans should select the alternate variant."""

    semantics = HydrogenSemantics(
        plan_with_backbone=((("HB",), "class3", ("CB", "N", "CA")),),
        plan_without_backbone=((("HX",), "class3", ("CB", "N", "CA")),),
    )

    assert semantics.static_plan(include_backbone_hydrogen=True) == (
        (("HB",), "class3", ("CB", "N", "CA")),
    )
    assert semantics.static_plan(include_backbone_hydrogen=False) == (
        (("HX",), "class3", ("CB", "N", "CA")),
    )


def test_hydrogen_semantics_static_plan_falls_back_to_primary_plan() -> None:
    """Static plans without an alternate should reuse the primary variant."""

    semantics = HydrogenSemantics(
        plan_with_backbone=((("HB",), "class3", ("CB", "N", "CA")),),
    )

    assert semantics.static_plan(include_backbone_hydrogen=False) == (
        (("HB",), "class3", ("CB", "N", "CA")),
    )


def test_residue_template_missing_atom_names_normalizes_inputs() -> None:
    """Missing-atom checks should normalize present and excluded atom names."""

    template = ResidueTemplate(
        definition=ChemicalComponentDefinition(
            component_id="SER",
            atom_names=("N", "CA", "C", "O", "CB", "OG", "OXT"),
        )
    )

    assert template.missing_atom_names(
        ("n", "ca", "c", "o"),
        exclude_atom_names=("oxt",),
    ) == ("CB", "OG")


def test_component_library_with_template_rejects_new_alias_collision() -> None:
    """Adding a template should still reject alias conflicts against the library."""

    library = ComponentLibrary(
        templates={
            "HIS": make_template("HIS", aliases=("HSE",)),
            "GLY": make_template("GLY"),
        }
    )

    with pytest.raises(ValueError, match="ambiguous alias"):
        library.with_template(make_template("MSE", aliases=("HSE",)))


def test_hydrogen_operation_rejects_unknown_method_name() -> None:
    """Hydrogen geometry DSL should reject unknown operation names."""

    with pytest.raises(ValueError, match="unsupported hydrogen geometry method"):
        HydrogenSemantics.evaluate_operation(
            "class999",
            ("CB", "N", "CA"),
            atom_coordinates={
                "CB": Vec3(1.0, 0.0, 0.0),
                "N": Vec3(0.0, 0.0, 0.0),
                "CA": Vec3(0.0, 1.0, 0.0),
            },
        )


def test_hydrogen_operation_argument_type_guards_hold() -> None:
    """Hydrogen geometry DSL should reject swapped numeric and atom arguments."""

    with pytest.raises(TypeError, match="coordinate arguments"):
        HydrogenSemantics.resolve_coordinate_argument(
            1.0,
            {"CA": Vec3(0.0, 0.0, 0.0)},
        )

    with pytest.raises(TypeError, match="numeric hydrogen-plan arguments"):
        HydrogenSemantics.resolve_numeric_argument("CA")


def test_custom_alias_heavy_repair_emits_single_normalization_event() -> None:
    """Alias-driven heavy repair should normalize exactly once per residue."""

    library = build_standard_component_library()
    ser_template = library.require("SER")
    custom_library = library.with_template(
        replace(
            ser_template,
            definition=replace(ser_template.definition, aliases=("DSER",)),
        )
    )
    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="DSER",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(1.0, 1.0, 1.0)),
                    atom_entry("CA", "C", Vec3(2.0, 1.5, 1.0)),
                    atom_entry("C", "C", Vec3(3.0, 1.0, 1.5)),
                    atom_entry("O", "O", Vec3(3.8, 1.2, 2.3)),
                    atom_entry("CB", "C", Vec3(2.0, 2.6, 0.0)),
                ),
            ),
        ),
        source_name="single-normalization-event",
    )

    result = repair_heavy_atoms(structure, component_library=custom_library)
    normalization_events = [
        event
        for event in result.repairs
        if event.kind is RepairEventKind.COMPONENT_NORMALIZED
    ]

    assert len(normalization_events) == 1
    assert normalization_events[0].component_id == "SER"


def test_integer_plan_single_residue_does_not_add_propagated_backbone_hydrogen() -> (
    None
):
    """Single-residue custom hydrogen plans should not manufacture propagated H."""

    library = build_standard_component_library()
    ala_template = library.require("ALA")
    custom_library = library.with_template(
        replace(
            ala_template,
            hydrogen_semantics=HydrogenSemantics(
                plan_with_backbone=(
                    (("HX",), "calcCoordinate", ("C", "CA", "CB", 1, 180, 109)),
                ),
            ),
        )
    )
    structure = build_test_structure(
        residues=(
            residue_entry(
                component_id="ALA",
                seq_num=1,
                atoms=(
                    atom_entry("N", "N", Vec3(1.0, 1.0, 1.0)),
                    atom_entry("CA", "C", Vec3(2.0, 1.5, 1.0)),
                    atom_entry("C", "C", Vec3(3.0, 1.0, 1.5)),
                    atom_entry("O", "O", Vec3(3.8, 1.2, 2.3)),
                    atom_entry("CB", "C", Vec3(2.0, 2.6, 0.0)),
                ),
            ),
        ),
        source_name="single-residue-custom-plan",
    )

    result = add_hydrogens(structure, component_library=custom_library)
    residue_id = ResidueId(chain_id="A", seq_num=1)

    assert has_atom(result.structure, residue_id, "HX")
    assert "H" not in residue_atom_names(result.structure, residue_id)


def test_component_library_accepts_matching_explicit_alias_mapping() -> None:
    """Explicit alias mappings may repeat template aliases when they agree."""

    template = make_template("GLY", aliases=("DGLY",))
    library = ComponentLibrary(
        templates={"GLY": template},
        alias_to_component_id={"dgly": "GLY"},
    )

    assert library.normalize_component_id("DGLY") == "GLY"


def test_class2_operation_accepts_integer_bond_length_argument() -> None:
    """Tetrahedral-pair DSL operations should accept integer bond lengths."""

    coordinates = HydrogenSemantics.evaluate_operation(
        "class2",
        ("CA", "CG", "CB", 1),
        atom_coordinates={
            "CA": Vec3(1.0, 0.0, 0.0),
            "CG": Vec3(0.0, 1.0, 0.0),
            "CB": Vec3(0.0, 0.0, 0.0),
        },
    )

    assert len(coordinates) == 2


def test_class5_operation_accepts_integer_bond_length_argument() -> None:
    """Planar-single DSL operations should accept integer bond lengths."""

    coordinates = HydrogenSemantics.evaluate_operation(
        "class5",
        ("CE1", "CD1", "CG", 1),
        atom_coordinates={
            "CE1": Vec3(1.0, 0.0, 0.0),
            "CD1": Vec3(0.0, 0.0, 0.0),
            "CG": Vec3(0.0, 1.0, 0.0),
        },
    )

    assert len(coordinates) == 1


def test_class3_operation_returns_one_coordinate() -> None:
    """Single-coordinate tetrahedral DSL operations should stay shape-stable."""

    coordinates = HydrogenSemantics.evaluate_operation(
        "class3",
        ("CB", "N", "CA"),
        atom_coordinates={
            "CB": Vec3(1.0, 0.0, 0.0),
            "N": Vec3(0.0, 0.0, 0.0),
            "CA": Vec3(0.0, 1.0, 0.0),
        },
    )

    assert len(coordinates) == 1
