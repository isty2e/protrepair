"""One declared O-glycosidic link decides the hydrogens of both joined residues."""

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from tests.support.request_builders import (
    c_terminal_oxt_requested_goals,
    whole_structure_requested_goals,
)

from protrepair import process_structure
from protrepair.chemistry import (
    ChemicalComponentDefinition,
    IdealGeometryHydrogenSemantics,
    ResidueTemplate,
    build_default_component_library,
)
from protrepair.chemistry.component.idealized import IdealizedComponent
from protrepair.diagnostics.kinds import ValidationIssueKind
from protrepair.io import (
    read_retained_component_definitions,
    read_structure_string,
    write_structure_string,
)
from protrepair.io.rdkit import to_rdkit_molecule
from protrepair.sources.chemistry import RetainedChemistryOverride, SmilesAssignment
from protrepair.state import HydrogenCoverageState
from protrepair.structure import AtomRef, ProteinStructure, ResidueId
from protrepair.structure.provenance import FileFormat
from protrepair.structure.topology import (
    BondProvenance,
    BondRelationshipType,
    StructureTopology,
    TopologyBond,
)
from protrepair.transformer.completion.hydrogen import (
    cleanup_residual_hydrogen_clashes,
)
from protrepair.transformer.completion.hydrogen.core import materialize_hydrogens_core
from protrepair.transformer.completion.hydrogen.topology import (
    resolve_fixed_hydrogen_topology,
)
from protrepair.transformer.completion.policies import OrphanFragmentPolicy
from protrepair.transformer.completion.retained_non_polymer_hydrogen.repair import (
    add_retained_non_polymer_hydrogens,
)
from protrepair.transformer.continuous.binding import (
    RecommendedContinuousRelaxationBinding,
)
from protrepair.transformer.local import LocalScopeSpec
from protrepair.transformer.refinement.spec import RepairRefinementSpec
from protrepair.transformer.result import TransformationResult
from protrepair.workflow.actions.context import TransformerExecutionContext
from protrepair.workflow.contracts import LigandPolicy, StructureIngressOptions
from protrepair.workflow.contracts.request import WorkflowTransformRequests
from protrepair.workflow.contracts.result import ProcessResult

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
DEPOSIT_2Z62 = FIXTURES / "corpus/pdb2z62.ent"
DEPOSIT_4XLW = FIXTURES / "pdb/linked_o_glycan_4xlw.pdb"
NAG_DICTIONARY = FIXTURES / "chemistry/retained/NAG.cif"
COMPLETE_HYDROGENS = whole_structure_requested_goals(
    HydrogenCoverageState.COMPLETE, include_default_heavy_completion=False
)
UNRESOLVED_HYDROGEN = frozenset(
    (
        ValidationIssueKind.UNRESOLVED_POLYMER_HYDROGEN,
        ValidationIssueKind.UNRESOLVED_RETAINED_HYDROGEN,
    )
)

# The deposit joins chain D through Asn 205: ND2 - NAG 1 C1, then O4 - NAG 2 C1.
ROOT = ResidueId("D", 1)
TIP = ResidueId("D", 2)
TIP_HYDROGENS = Counter(
    C1=1, C2=1, C3=1, C4=1, C5=1, C6=2, C8=3, N2=1, O3=1, O4=1, O6=1
)
ROOT_HYDROGENS = TIP_HYDROGENS - Counter(O4=1)

Vector = NDArray[np.float64]


@dataclass(frozen=True)
class Site:
    """A deposited attachment residue and where its glycan copy is placed."""

    residue_id: ResidueId
    reference: str
    carbon: str
    anchor: str
    dihedral: float
    hydrogens: Counter[str]

    @property
    def ref(self) -> AtomRef:
        """Return the atom bonded to the first sugar."""
        return AtomRef(self.residue_id, self.anchor)


SER = Site(
    ResidueId("A", 207), "CA", "CB", "OG", 180.0, Counter({"N": 1, "CA": 1, "CB": 2})
)
THR = Site(
    ResidueId("A", 110),
    "CA",
    "CB",
    "OG1",
    120.0,
    Counter({"N": 1, "CA": 1, "CB": 1, "CG2": 3}),
)
TYR = Site(
    ResidueId("A", 170),
    "CE1",
    "CZ",
    "OH",
    90.0,
    Counter({"N": 1, "CA": 1, "CB": 2, "CD1": 1, "CD2": 1, "CE1": 1, "CE2": 1}),
)
ASN = Site(
    ResidueId("A", 205), "OD1", "CG", "ND2", 0.0, Counter(N=1, CA=1, CB=2, ND2=1)
)


@dataclass
class Deposit:
    """Editable ATOM, HETATM and LINK records for one small input."""

    atoms: dict[AtomRef, str]
    links: list[str]

    def position(self, ref: AtomRef) -> Vector:
        """Return deposited coordinates."""
        line = self.atoms[ref]
        return np.array([float(line[i : i + 8]) for i in (30, 38, 46)])

    def move(self, ref: AtomRef, position: Vector) -> None:
        """Replace only the coordinates of an atom."""
        line = self.atoms[ref]
        xyz = "".join(f"{value:8.3f}" for value in position)
        self.atoms[ref] = line[:30] + xyz + line[54:]

    def add(self, ref: AtomRef, element: str, *, beside: str) -> None:
        """Add an atom one bond length above an existing atom of its residue."""
        parent = AtomRef(ref.residue_id, beside)
        line = self.atoms[parent]
        self.atoms[ref] = (
            f"{line[:12]} {ref.atom_name:<3}{line[16:76]}{element:>2}{line[78:]}"
        )
        length = 0.96 if element in {"H", "D", "T"} else 1.4
        self.move(ref, self.position(parent) + np.array([0.0, 0.0, length]))

    def link(self, first: AtomRef, second: AtomRef) -> None:
        """Declare a connection, including to an atom absent from the input."""
        ends = []
        for ref in (first, second):
            component = self.atoms[ref][17:20] if ref in self.atoms else "NAG"
            rid = ref.residue_id
            ends.append(
                f" {ref.atom_name:<3} {component} {rid.chain_id}{rid.seq_num:4d}"
            )
        self.links.append(
            f"LINK        {ends[0]}{'':16}{ends[1]}     1555   1555  1.45"
        )

    def text(self) -> str:
        """Return the records with every residue's atoms kept together."""
        residues = sorted(
            {ref.residue_id for ref in self.atoms},
            key=lambda residue_id: (residue_id.chain_id, residue_id.seq_num),
        )
        lines = [
            line
            for residue_id in residues
            for ref, line in self.atoms.items()
            if ref.residue_id == residue_id
        ]
        return "\n".join([*self.links, *lines, "END"]) + "\n"

    def read(self) -> ProteinStructure:
        """Read the records through ordinary file ingress."""
        return read_structure_string(self.text(), FileFormat.PDB)


def _basis(axis: Vector, toward: Vector) -> Vector:
    x = axis / np.linalg.norm(axis)
    y = toward - np.dot(toward, x) * x
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)])


def _deposit(site: Site) -> Deposit:
    """Move the deposited Asn 205 glycan, unchanged, onto another residue."""
    deposit = Deposit({}, [])
    window = range(site.residue_id.seq_num - 1, site.residue_id.seq_num + 2)
    asn: dict[str, Vector] = {}
    for line in DEPOSIT_2Z62.read_text().splitlines():
        if line[:6] not in {"ATOM  ", "HETATM"}:
            continue
        residue_id = ResidueId(line[21], int(line[22:26]))
        ref = AtomRef(residue_id, line[12:16].strip())
        if residue_id == ASN.residue_id:
            asn[ref.atom_name] = np.array(
                [float(line[i : i + 8]) for i in (30, 38, 46)]
            )
        if residue_id in (ROOT, TIP) or (
            residue_id.chain_id == "A" and residue_id.seq_num in window
        ):
            deposit.atoms[ref] = line

    if site is not ASN:
        carbon = deposit.position(AtomRef(site.residue_id, site.carbon))
        oxygen = deposit.position(site.ref)
        reference = deposit.position(AtomRef(site.residue_id, site.reference))
        anomer = deposit.position(AtomRef(ROOT, "C1"))
        before = _basis(asn["ND2"] - asn["CG"], anomer - asn["ND2"])
        after = _basis(oxygen - carbon, reference - carbon)
        angle = np.deg2rad(site.dihedral)
        turned = np.cos(angle) * after[1] + np.sin(angle) * after[2]
        rotation = _basis(after[0], turned).T @ before
        for ref in deposit.atoms:
            if ref.residue_id in (ROOT, TIP):
                deposit.move(
                    ref, rotation @ (deposit.position(ref) - asn["ND2"]) + oxygen
                )

    deposit.link(site.ref, AtomRef(ROOT, "C1"))
    deposit.link(AtomRef(ROOT, "O4"), AtomRef(TIP, "C1"))
    return deposit


def _prepare(
    source: ProteinStructure, *overrides: RetainedChemistryOverride
) -> ProcessResult:
    return process_structure(
        source,
        ingress=StructureIngressOptions(
            ligand_policy=LigandPolicy.KEEP,
            retained_non_polymer_chemistry_overrides=overrides,
        ),
        requested_goals=COMPLETE_HYDROGENS,
    )


def _hydrogens(structure: ProteinStructure, residue_id: ResidueId) -> Counter[str]:
    """Count written hydrogens by their bonded parent."""
    return Counter(
        structure.topology.residue_hydrogen_anchor_by_name(
            constitution=structure.constitution,
            residue_index=structure.constitution.residue_index(residue_id),
        ).values()
    )


def _unresolved(result: TransformationResult) -> set[ResidueId | None]:
    return {
        issue.residue_id for issue in result.issues if issue.kind in UNRESOLVED_HYDROGEN
    }


def _bond(
    structure: ProteinStructure, first: AtomRef, second: AtomRef
) -> TopologyBond | None:
    return structure.topology.bond_between(
        structure.constitution.atom_index(first),
        structure.constitution.atom_index(second),
    )


def _with_bonds(
    source: ProteinStructure, bonds: tuple[TopologyBond, ...]
) -> ProteinStructure:
    return ProteinStructure.from_payload(
        constitution=source.constitution,
        geometry=source.geometry,
        topology=StructureTopology(
            constitution=source.constitution,
            atom_topologies=source.topology.atom_topologies,
            bonds=bonds,
        ),
        polymer_blueprint=source.polymer_blueprint,
        provenance=source.provenance,
    )


def _edit_link(
    source: ProteinStructure,
    edit: Callable[[TopologyBond], TopologyBond | None],
) -> ProteinStructure:
    link = _bond(source, SER.ref, AtomRef(ROOT, "C1"))
    assert link is not None
    bonds = (edit(bond) if bond == link else bond for bond in source.topology.bonds)
    return _with_bonds(source, tuple(bond for bond in bonds if bond is not None))


def _assert_input_preserved(
    source: ProteinStructure, structure: ProteinStructure
) -> None:
    for old, _ in source.geometry.iter_positions():
        ref = source.constitution.atom_ref_at(old)
        new = structure.constitution.atom_index(ref)
        assert structure.constitution.atom_site_at(
            new
        ) == source.constitution.atom_site_at(old)
        assert structure.geometry.atom_geometry(new) == source.geometry.atom_geometry(
            old
        )
        charge = source.topology.formal_charge(old)
        if charge is not None:
            assert structure.topology.formal_charge(new) == charge

    for bond in source.topology.bonds:
        ends = tuple(source.constitution.atom_ref_at(i) for i in bond.endpoint_pair())
        kept = _bond(structure, ends[0], ends[1])
        assert kept is not None
        if ends[0].residue_id != ends[1].residue_id:
            assert kept.relationship_type is bond.relationship_type
        assert (kept.provenance, kept.source_metadata) == (
            bond.provenance,
            bond.source_metadata,
        )


def _assert_outcome(
    source: ProteinStructure,
    result: ProcessResult,
    site: Site,
    unresolved: set[ResidueId],
) -> None:
    """Check inventories, diagnostics and the published link independently."""
    structure = result.structure
    _assert_input_preserved(source, structure)
    assert _unresolved(result) == unresolved
    assert result.requested_goals_fully_satisfied() is (not unresolved)
    assert _hydrogens(structure, site.residue_id) == site.hydrogens
    for residue_id, complete in ((ROOT, ROOT_HYDROGENS), (TIP, TIP_HYDROGENS)):
        expected = Counter[str]() if residue_id in unresolved else complete
        assert _hydrogens(structure, residue_id) == expected

    link = _bond(structure, site.ref, AtomRef(ROOT, "C1"))
    assert link is not None
    if site is not ASN:
        assert link.order == (None if ROOT in unresolved else 1)


@pytest.mark.parametrize("site", (SER, THR), ids=("ser", "thr"))
def test_link_completes_the_alcohol_and_both_sugars(site: Site) -> None:
    source = _deposit(site).read()
    result = _prepare(source)
    _assert_outcome(source, result, site, set())
    assert not _prepare(result.structure).repairs

    for file_format in (FileFormat.PDB, FileFormat.MMCIF):
        reread = read_structure_string(
            write_structure_string(result.structure, file_format), file_format
        )
        _assert_outcome(reread, _prepare(reread), site, set())


@pytest.mark.parametrize("site", (SER, THR), ids=("ser", "thr"))
def test_prepared_link_is_one_native_molecule_and_can_be_refined_locally(
    site: Site,
) -> None:
    source = _deposit(site).read()
    last = replace(site.residue_id, seq_num=site.residue_id.seq_num + 1)
    result = process_structure(
        source,
        ingress=StructureIngressOptions(ligand_policy=LigandPolicy.KEEP),
        requested_goals=(
            *whole_structure_requested_goals(HydrogenCoverageState.COMPLETE),
            *c_terminal_oxt_requested_goals(last),
        ),
        transform_requests=WorkflowTransformRequests(
            repair_refinement=RepairRefinementSpec(
                scope_spec=LocalScopeSpec.from_residues((site.residue_id,)),
                binding=RecommendedContinuousRelaxationBinding(),
            )
        ),
    )
    assert result.requested_goals_fully_satisfied()
    assert len(result.relaxation_executions) == 1
    structure = result.structure
    assert _hydrogens(structure, site.residue_id) == site.hydrogens
    for index, _ in source.geometry.iter_positions():
        ref = source.constitution.atom_ref_at(index)
        if ref.residue_id in (ROOT, TIP):
            current = structure.constitution.atom_index(ref)
            assert structure.geometry.atom_geometry(
                current
            ) == source.geometry.atom_geometry(index)

    native = to_rdkit_molecule(structure)
    oxygen = native.GetAtomWithIdx(structure.constitution.atom_index(site.ref).value)
    anomer = structure.constitution.atom_index(AtomRef(ROOT, "C1")).value
    neighbors = [atom.GetIdx() for atom in oxygen.GetNeighbors()]
    assert len(neighbors) == 2 and anomer in neighbors
    assert all(atom.GetNumRadicalElectrons() == 0 for atom in native.GetAtoms())


def test_unresolved_link_is_not_passed_to_local_refinement() -> None:
    deposit = _deposit(SER)
    deposit.add(AtomRef(ROOT, "O1"), "O", beside="C1")
    result = process_structure(
        deposit.read(),
        ingress=StructureIngressOptions(ligand_policy=LigandPolicy.KEEP),
        transform_requests=WorkflowTransformRequests(
            repair_refinement=RepairRefinementSpec(
                scope_spec=LocalScopeSpec.from_residues((SER.residue_id,)),
                binding=RecommendedContinuousRelaxationBinding(),
            )
        ),
    )
    assert not result.relaxation_executions
    assert SER.residue_id in _unresolved(result)


def test_either_residue_can_be_prepared_first() -> None:
    source = _deposit(SER).read()
    library = build_default_component_library()
    polymer = materialize_hydrogens_core(source, library)
    assert not _unresolved(polymer)
    assert _hydrogens(polymer.structure, SER.residue_id) == SER.hydrogens
    assert not _hydrogens(polymer.structure, ROOT)
    link = _bond(polymer.structure, SER.ref, AtomRef(ROOT, "C1"))
    assert link is not None and link.order is None

    sugars = add_retained_non_polymer_hydrogens(source, library)
    assert not sugars.issues
    assert _hydrogens(sugars.structure, ROOT) == ROOT_HYDROGENS

    both = (
        add_retained_non_polymer_hydrogens(polymer.structure, library).structure,
        materialize_hydrogens_core(sugars.structure, library).structure,
    )
    for structure in both:
        assert _hydrogens(structure, SER.residue_id) == SER.hydrogens
        assert _hydrogens(structure, ROOT) == ROOT_HYDROGENS
        _assert_outcome(source, _prepare(structure), SER, set())


@pytest.mark.parametrize(
    ("residue_id", "center", "neighbors"),
    (
        (ROOT, "C1", (SER.ref, AtomRef(ROOT, "C2"), AtomRef(ROOT, "O5"))),
        (ROOT, "C3", tuple(AtomRef(ROOT, name) for name in ("C2", "C4", "O3"))),
        (
            TIP,
            "C1",
            (AtomRef(ROOT, "O4"), AtomRef(TIP, "C2"), AtomRef(TIP, "O5")),
        ),
        (TIP, "C4", tuple(AtomRef(TIP, name) for name in ("C3", "C5", "O4"))),
    ),
)
def test_wrong_hand_withholds_only_its_own_sugar(
    residue_id: ResidueId, center: str, neighbors: tuple[AtomRef, ...]
) -> None:
    deposit = _deposit(SER)
    a, b, c = (deposit.position(ref) for ref in neighbors)
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal)
    ref = AtomRef(residue_id, center)
    old = deposit.position(ref)
    deposit.move(ref, old - 2 * np.dot(old - a, normal) * normal)

    source = deposit.read()
    result = _prepare(source)
    _assert_outcome(source, result, SER, {residue_id})
    assert any(
        issue.residue_id == residue_id and "stereo" in issue.message
        for issue in result.issues
    )


@pytest.mark.parametrize("site", (SER, THR, ASN), ids=("ser", "thr", "asn"))
@pytest.mark.parametrize("donor", (ROOT, TIP), ids=("root", "tip"))
@pytest.mark.parametrize("selection", ("leaving oxygen", "dictionary", "refused"))
def test_isolated_donor_leaves_its_link_unresolved_at_both_ends(
    site: Site, donor: ResidueId, selection: str
) -> None:
    deposit = _deposit(site)
    overrides: list[RetainedChemistryOverride] = []
    if selection == "leaving oxygen":
        deposit.add(AtomRef(donor, "O1"), "O", beside="C1")
    elif selection == "dictionary":
        nag = read_retained_component_definitions(NAG_DICTIONARY)["NAG"]
        overrides.append(nag.for_residue(donor))
    else:
        overrides.append(SmilesAssignment(donor, "CCO"))

    # The middle sugar is the donor of one link and the acceptor of the other.
    if donor == TIP:
        unresolved = {ROOT, TIP}
    else:
        unresolved = {ROOT} if selection == "leaving oxygen" else {ROOT, TIP}
        if site is not ASN:
            unresolved.add(site.residue_id)
    source = deposit.read()
    _assert_outcome(source, _prepare(source, *overrides), site, unresolved)


def test_changing_the_selection_revokes_and_restores_the_link() -> None:
    prepared = _prepare(_deposit(SER).read()).structure
    nag = read_retained_component_definitions(NAG_DICTIONARY)["NAG"]
    changed = _prepare(prepared, nag.for_residue(ROOT))
    assert {SER.residue_id, ROOT} <= _unresolved(changed)
    assert not changed.requested_goals_fully_satisfied()
    _assert_input_preserved(prepared, changed.structure)

    restored = _prepare(changed.structure)
    assert restored.requested_goals_fully_satisfied() and not restored.repairs


def test_a_borrowed_preparation_does_not_keep_a_withdrawn_selection() -> None:
    source = _deposit(SER).read()
    library = build_default_component_library()
    isolated = read_retained_component_definitions(NAG_DICTIONARY)["NAG"].for_residue(
        ROOT
    )
    context = TransformerExecutionContext(
        library,
        source,
        OrphanFragmentPolicy.PRESERVE,
        retained_non_polymer_chemistry_evidence=(isolated,),
    )
    seed = context.hydrogen_preparation_for(source)
    targets = frozenset({SER.residue_id})
    conflicted = materialize_hydrogens_core(
        source, library, preparation=seed, target_residue_ids=targets
    )
    assert SER.residue_id in _unresolved(conflicted)

    current = replace(
        context, polymer_preparation=seed, retained_non_polymer_chemistry_evidence=()
    )
    restored = materialize_hydrogens_core(
        source,
        library,
        preparation=current.hydrogen_preparation_for(source),
        target_residue_ids=targets,
    )
    assert SER.residue_id not in _unresolved(restored)
    assert _hydrogens(restored.structure, SER.residue_id) == SER.hydrogens


@pytest.mark.parametrize("missing", ("CB", "C2", "O5", "O6"))
def test_only_atoms_beside_the_link_are_needed_to_establish_it(missing: str) -> None:
    deposit = _deposit(SER)
    owner = SER.residue_id if missing == "CB" else ROOT
    del deposit.atoms[AtomRef(owner, missing)]
    source = deposit.read()
    library = build_default_component_library()
    polymer = materialize_hydrogens_core(source, library)
    result = add_retained_non_polymer_hydrogens(polymer.structure, library)

    _assert_input_preserved(source, result.structure)
    assert not _hydrogens(result.structure, SER.residue_id)["OG"]
    assert not _hydrogens(result.structure, ROOT)
    assert ROOT in {issue.residue_id for issue in result.issues}
    assert (SER.residue_id in _unresolved(polymer)) is (missing != "O6")


@pytest.mark.parametrize(
    "edit",
    (
        lambda bond: replace(
            bond, relationship_type=BondRelationshipType.UNKNOWN, source_metadata=None
        ),
        lambda bond: replace(bond, order=2, source_metadata=None),
        lambda bond: replace(bond, aromatic=True, source_metadata=None),
        lambda bond: replace(
            bond,
            order=1,
            provenance=BondProvenance.REPAIR_INFERRED,
            source_metadata=None,
        ),
    ),
    ids=("untyped", "double", "aromatic", "inferred"),
)
def test_unestablished_attachment_is_neither_a_link_nor_a_free_alcohol(
    edit: Callable[[TopologyBond], TopologyBond],
) -> None:
    source = _edit_link(_deposit(SER).read(), edit)
    result = _prepare(source)
    _assert_input_preserved(source, result.structure)
    assert _unresolved(result) == {SER.residue_id, ROOT}
    assert _hydrogens(result.structure, SER.residue_id) == SER.hydrogens
    assert not _hydrogens(result.structure, ROOT)
    assert _hydrogens(result.structure, TIP) == TIP_HYDROGENS


@pytest.mark.parametrize(
    "relationship",
    (
        None,
        BondRelationshipType.HYDROGEN_BOND,
        BondRelationshipType.METAL_COORDINATION,
    ),
)
def test_nearby_sugar_without_a_covalent_link_keeps_the_free_alcohol(
    relationship: BondRelationshipType | None,
) -> None:
    deposit = _deposit(SER)
    if relationship is None:
        del deposit.links[0]
        source = deposit.read()
    else:
        source = _edit_link(
            deposit.read(),
            lambda bond: replace(
                bond, relationship_type=relationship, source_metadata=None
            ),
        )
    result = _prepare(source)
    _assert_input_preserved(source, result.structure)
    assert SER.residue_id not in _unresolved(result)
    assert _hydrogens(result.structure, SER.residue_id) == SER.hydrogens + Counter(OG=1)
    link = _bond(result.structure, SER.ref, AtomRef(ROOT, "C1"))
    assert (link and link.relationship_type) is relationship


def test_dropped_sugar_keeps_the_existing_free_alcohol_policy() -> None:
    result = process_structure(DEPOSIT_4XLW, requested_goals=COMPLETE_HYDROGENS)
    assert result.requested_goals_fully_satisfied()
    assert _hydrogens(result.structure, ResidueId("A", 458))["OG"] == 1


def test_phenol_is_not_an_alcohol_acceptor() -> None:
    source = _deposit(TYR).read()
    _assert_outcome(source, _prepare(source), TYR, {TYR.residue_id, ROOT})


@pytest.mark.parametrize(
    ("first", "second"),
    (
        (SER.ref, AtomRef(TIP, "C6")),
        (SER.ref, AtomRef(ResidueId("E", 1), "C1")),
        (AtomRef(ResidueId("A", 206), "O"), AtomRef(ROOT, "C1")),
        (AtomRef(ResidueId("A", 900), "OG"), AtomRef(ROOT, "C1")),
    ),
    ids=("oxygen", "oxygen to absent", "anomer", "anomer to absent"),
)
def test_second_declared_partner_invalidates_the_link(
    first: AtomRef, second: AtomRef
) -> None:
    deposit = _deposit(SER)
    deposit.link(first, second)
    source = deposit.read()
    result = _prepare(source)
    _assert_input_preserved(source, result.structure)
    assert {SER.residue_id, ROOT} <= _unresolved(result)
    assert _hydrogens(result.structure, SER.residue_id) == SER.hydrogens
    assert not _hydrogens(result.structure, ROOT)


@pytest.mark.parametrize("isotope", ("H", "D", "T"))
@pytest.mark.parametrize(
    ("site", "name"), ((SER, "HG"), (THR, "HG1")), ids=("ser", "thr")
)
def test_supplied_hydroxyl_hydrogen_is_kept_and_contradicts_the_link(
    site: Site, name: str, isotope: str
) -> None:
    deposit = _deposit(site)
    deposit.add(AtomRef(site.residue_id, name), isotope, beside=site.anchor)
    source = deposit.read()
    residue = source.constitution.residue_or_ligand(site.residue_id)
    assert residue is not None and residue.atom_site(name).element == isotope
    result = _prepare(source)
    _assert_input_preserved(source, result.structure)
    assert _unresolved(result) == {site.residue_id, ROOT}
    assert not _hydrogens(result.structure, ROOT)
    assert _hydrogens(result.structure, TIP) == TIP_HYDROGENS

    cleaned, _ = cleanup_residual_hydrogen_clashes(
        result.structure, component_library=build_default_component_library()
    )
    _assert_input_preserved(source, cleaned)


@pytest.mark.parametrize(
    ("added", "element", "beside"),
    (
        (AtomRef(SER.residue_id, "HG"), "H", "OG"),
        (AtomRef(SER.residue_id, "HG"), "D", "OG"),
        (AtomRef(ROOT, "O1"), "O", "C1"),
    ),
)
def test_discarding_contradictory_input_does_not_establish_the_link(
    added: AtomRef, element: str, beside: str
) -> None:
    deposit = _deposit(SER)
    deposit.add(added, element, beside=beside)
    source = deposit.read().without_atom_refs((added,))
    _assert_outcome(source, _prepare(source), SER, {SER.residue_id, ROOT})


def test_charged_oxygen_contradicts_the_link() -> None:
    deposit = _deposit(SER)
    line = deposit.atoms[SER.ref]
    deposit.atoms[SER.ref] = f"{line[:78]}1-{line[80:]}"
    source = deposit.read()
    index = source.constitution.atom_index(SER.ref)
    assert source.topology.formal_charge(index) == -1
    _assert_outcome(source, _prepare(source), SER, {SER.residue_id, ROOT})


def _with_generated_hydroxyl_hydrogen(deposit: Deposit) -> ProteinStructure:
    """Hydrate the free alcohol, then declare its link on that structure."""
    linked = deposit.read()
    link = _bond(linked, SER.ref, AtomRef(ROOT, "C1"))
    assert link is not None
    library = build_default_component_library()
    free = materialize_hydrogens_core(
        _edit_link(linked, lambda _: None), library
    ).structure
    assert _hydrogens(free, SER.residue_id)["OG"] == 1
    ends = tuple(
        free.constitution.atom_index(ref) for ref in (SER.ref, AtomRef(ROOT, "C1"))
    )
    declared = replace(link, atom_index_1=min(ends), atom_index_2=max(ends))
    return _with_bonds(free, (*free.topology.bonds, declared))


def test_generated_hydroxyl_hydrogen_is_replaced_by_the_link() -> None:
    deposit = _deposit(SER)
    current = _with_generated_hydroxyl_hydrogen(deposit)
    result = _prepare(current)
    _assert_outcome(deposit.read(), result, SER, set())
    assert not _prepare(result.structure).repairs


def test_topology_only_request_does_not_remove_a_generated_hydrogen() -> None:
    current = _with_generated_hydroxyl_hydrogen(_deposit(SER))
    result = resolve_fixed_hydrogen_topology(
        current,
        build_default_component_library(),
        target_residue_ids=frozenset((SER.residue_id,)),
    )
    assert result.structure.constitution == current.constitution
    assert result.structure.geometry == current.geometry

    no_hydrogen_goal = process_structure(
        current, ingress=StructureIngressOptions(ligand_policy=LigandPolicy.KEEP)
    )
    assert no_hydrogen_goal.structure.constitution == current.constitution
    assert no_hydrogen_goal.structure.geometry == current.geometry


def test_hydrogen_of_unknown_origin_is_not_removed() -> None:
    current = _with_generated_hydroxyl_hydrogen(_deposit(SER))
    provenance = current.provenance
    unknown = ProteinStructure.from_payload(
        constitution=current.constitution,
        geometry=current.geometry,
        topology=current.topology,
        polymer_blueprint=current.polymer_blueprint,
        provenance=replace(
            provenance, ingress=replace(provenance.ingress, observation=None)
        ),
    )
    for source in (
        unknown,
        read_structure_string(
            write_structure_string(current, FileFormat.MMCIF), FileFormat.MMCIF
        ),
    ):
        result = _prepare(source)
        _assert_input_preserved(source, result.structure)
        assert {SER.residue_id, ROOT} <= _unresolved(result)
        assert _hydrogens(result.structure, SER.residue_id)["OG"] == 1


def test_cleanup_does_not_treat_a_linked_oxygen_as_a_rotatable_alcohol() -> None:
    library = build_default_component_library()
    pending = _with_generated_hydroxyl_hydrogen(_deposit(SER))
    cleaned, _ = cleanup_residual_hydrogen_clashes(pending, component_library=library)
    hydroxyl = pending.constitution.atom_index(AtomRef(SER.residue_id, "HG"))
    assert cleaned.constitution == pending.constitution
    assert cleaned.geometry.atom_geometry(hydroxyl) == pending.geometry.atom_geometry(
        hydroxyl
    )

    prepared = _prepare(pending)
    assert prepared.requested_goals_fully_satisfied()
    cleaned, _ = cleanup_residual_hydrogen_clashes(
        prepared.structure, component_library=library
    )
    assert cleaned.constitution == prepared.structure.constitution
    assert _hydrogens(cleaned, SER.residue_id) == SER.hydrogens


@pytest.mark.parametrize("bad", (SER, THR), ids=("ser", "thr"))
def test_bad_link_does_not_affect_an_independent_link(bad: Site) -> None:
    combined = Deposit({}, [])
    for site, chain in ((SER, "X"), (THR, "Y")):
        deposit = _deposit(site)
        if site is bad:
            deposit.add(AtomRef(ROOT, "O1"), "O", beside="C1")
        for ref, line in deposit.atoms.items():
            if ref.residue_id in (ROOT, TIP):
                moved = AtomRef(replace(ref.residue_id, chain_id=chain), ref.atom_name)
                combined.atoms[moved] = f"{line[:21]}{chain}{line[22:]}"
            else:
                combined.atoms[ref] = line
        combined.links.extend(
            link.replace(" D ", f" {chain} ") for link in deposit.links
        )

    source = combined.read()
    result = _prepare(source)
    _assert_input_preserved(source, result.structure)
    assert _unresolved(result) == {
        bad.residue_id,
        replace(ROOT, chain_id="X" if bad is SER else "Y"),
    }
    for site, chain in ((SER, "X"), (THR, "Y")):
        assert _hydrogens(result.structure, site.residue_id) == site.hydrogens
        root = _hydrogens(result.structure, replace(ROOT, chain_id=chain))
        assert root == (Counter() if site is bad else ROOT_HYDROGENS)
        tip = _hydrogens(result.structure, replace(TIP, chain_id=chain))
        assert tip == TIP_HYDROGENS


def _rename(name: str) -> str:
    return f"{name[0]}X{name[1:]}"


def _glucose_template(*, invert_c2: bool, rename: bool) -> ResidueTemplate:
    """Derive glucose from bundled mannose, which differs only at C2."""
    semantics = build_default_component_library().require("BMA").hydrogen_semantics
    assert isinstance(semantics, IdealGeometryHydrogenSemantics)
    atoms = {atom.atom_name: atom for atom in semantics.component.atoms}
    bonds = semantics.component.bonds
    if invert_c2:
        assert atoms["C2"].stereo_config == "S"
        atoms["C2"] = replace(atoms["C2"], stereo_config="R")
        center, c1, c3 = (
            np.array(atoms[name].ideal_position) for name in ("C2", "C1", "C3")
        )
        normal = np.cross(c1 - center, c3 - center)
        normal /= np.linalg.norm(normal)
        for name in ("O2", "H2", "HO2"):
            old = np.array(atoms[name].ideal_position)
            x, y, z = (old - 2 * np.dot(old - center, normal) * normal).tolist()
            atoms[name] = replace(atoms[name], ideal_position=(x, y, z))

    if rename:
        atoms = {
            name: replace(atom, atom_name=_rename(name)) for name, atom in atoms.items()
        }
        bonds = tuple(
            replace(
                bond,
                atom_name_1=_rename(bond.atom_name_1),
                atom_name_2=_rename(bond.atom_name_2),
            )
            for bond in bonds
        )
    component = IdealizedComponent("BGC", None, tuple(atoms.values()), bonds)
    return ResidueTemplate(
        definition=ChemicalComponentDefinition(
            "BGC",
            component.heavy_atom_names(),
            component.heavy_bonds(),
            {atom.atom_name: atom.formal_charge for atom in component.heavy_atoms()},
        ),
        hydrogen_semantics=IdealGeometryHydrogenSemantics(component),
    )


@pytest.mark.parametrize("rename", (False, True), ids=("ccd names", "renamed"))
@pytest.mark.parametrize("invert_c2", (True, False), ids=("glucose", "mannose"))
def test_deposited_serine_glucose_link_uses_a_supplied_template(
    invert_c2: bool, rename: bool
) -> None:
    serine, glucose = ResidueId("A", 458), ResidueId("A", 604)
    text = DEPOSIT_4XLW.read_text()
    anomer = "C1"
    if rename:
        anomer = _rename(anomer)
        text = re.sub(r"(?<= )([CO]\d) ( BGC)", lambda m: _rename(m[1]) + m[2], text)
    source = read_structure_string(text, FileFormat.PDB)
    library = build_default_component_library().with_template(
        _glucose_template(invert_c2=invert_c2, rename=rename)
    )
    polymer = materialize_hydrogens_core(source, library)
    result = add_retained_non_polymer_hydrogens(polymer.structure, library)

    _assert_input_preserved(source, result.structure)
    assert not _unresolved(polymer)
    assert _hydrogens(result.structure, serine) == SER.hydrogens
    sugar = Counter(C1=1, C2=1, C3=1, C4=1, C5=1, C6=2, O2=1, O3=1, O4=1, O6=1)
    if rename:
        sugar = Counter({_rename(name): count for name, count in sugar.items()})
    # Deposited glucose does not match mannose at C2; that cannot change the serine.
    assert bool(result.issues) is not invert_c2
    assert _hydrogens(result.structure, glucose) == (sugar if invert_c2 else Counter())
    link = _bond(result.structure, AtomRef(serine, "OG"), AtomRef(glucose, anomer))
    assert link is not None and link.order == (1 if invert_c2 else None)
