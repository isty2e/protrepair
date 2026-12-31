"""One declared O-glycosidic link decides the hydrogens of both joined residues."""

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from tests.support.glycosidic_links import (
    ASN,
    COMPLETE_HYDROGENS,
    FIXTURES,
    ROOT,
    ROOT_HYDROGENS,
    SER,
    THR,
    TIP,
    TIP_HYDROGENS,
    TYR,
    UNRESOLVED_HYDROGEN,
    Deposit,
    Site,
)
from tests.support.glycosidic_links import (
    bond as _bond,
)
from tests.support.glycosidic_links import (
    deposited_glycan as _deposit,
)
from tests.support.glycosidic_links import (
    hydrogens_by_parent as _hydrogens,
)
from tests.support.glycosidic_links import (
    prepare_glycan as _prepare,
)
from tests.support.glycosidic_links import (
    with_bonds as _with_bonds,
)
from tests.support.request_builders import (
    c_terminal_oxt_requested_goals,
    heavy_atom_completion_goals,
)

from protrepair import process_structure
from protrepair.chemistry import (
    ChemicalComponentDefinition,
    IdealGeometryHydrogenSemantics,
    ResidueTemplate,
    build_default_component_library,
)
from protrepair.chemistry.component.idealized import IdealizedComponent
from protrepair.chemistry.microstate.context import PolymerMicrostateContext
from protrepair.chemistry.microstate.preparation import AminoAcidPreparation
from protrepair.chemistry.retained_non_polymer.evidence import (
    CorrespondenceFailure,
    RefusedSmiles,
)
from protrepair.diagnostics.kinds import ValidationIssueKind
from protrepair.geometry import Vec3
from protrepair.io import (
    read_retained_component_definitions,
    read_structure_string,
    write_structure_string,
)
from protrepair.io.rdkit import to_rdkit_molecule
from protrepair.scope import ResidueSetScope
from protrepair.sources.chemistry import RetainedChemistryOverride, SmilesAssignment
from protrepair.state import HydrogenCoverageState
from protrepair.structure import AtomRef, ProteinStructure, ResidueId
from protrepair.structure.provenance import FileFormat
from protrepair.structure.topology import (
    BondProvenance,
    BondRelationshipType,
    TopologyBond,
)
from protrepair.transformer.base import ProjectedDomainState
from protrepair.transformer.completion.hydrogen import (
    cleanup_residual_hydrogen_clashes,
)
from protrepair.transformer.completion.hydrogen.core import materialize_hydrogens_core
from protrepair.transformer.completion.hydrogen.repair import add_hydrogens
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
from protrepair.transformer.refinement.directive import RepairLocalRefinementDirective
from protrepair.transformer.refinement.spec import RepairRefinementSpec
from protrepair.transformer.result import TransformationResult
from protrepair.workflow.actions.context import TransformerExecutionContext
from protrepair.workflow.actions.hydrogen_completion import (
    HydrogenCompletionTransformer,
)
from protrepair.workflow.actions.hydrogen_topology import (
    PolymerHydrogenTopologyResolutionTransformer,
)
from protrepair.workflow.contracts import LigandPolicy, StructureIngressOptions
from protrepair.workflow.contracts.request import WorkflowTransformRequests
from protrepair.workflow.contracts.result import ProcessResult

DEPOSIT_4XLW = FIXTURES / "pdb/linked_o_glycan_4xlw.pdb"
NAG_DICTIONARY = FIXTURES / "chemistry/retained/NAG.cif"


def _unresolved(result: TransformationResult) -> set[ResidueId | None]:
    return {
        issue.residue_id for issue in result.issues if issue.kind in UNRESOLVED_HYDROGEN
    }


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
            *heavy_atom_completion_goals(HydrogenCoverageState.COMPLETE),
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


@pytest.mark.parametrize("site", (ASN, SER), ids=("asn", "ser"))
@pytest.mark.parametrize("refused", (False, True), ids=("isolated", "refused"))
def test_direct_refinement_keeps_the_current_sugar_selection(
    site: Site, refused: bool
) -> None:
    source = _deposit(site).read()
    library = build_default_component_library()
    selection = (
        RefusedSmiles(ROOT, CorrespondenceFailure.INCOMPATIBLE, "not NAG", None)
        if refused
        else read_retained_component_definitions(NAG_DICTIONARY)["NAG"].for_residue(
            ROOT
        )
    )
    preparation = AminoAcidPreparation(
        PolymerMicrostateContext(source), library, retained_selections={ROOT: selection}
    )
    directive = RepairLocalRefinementDirective.from_residue_ids(
        (site.residue_id,), binding=RecommendedContinuousRelaxationBinding()
    )
    result = add_hydrogens(
        source,
        library,
        prepare_heavy_atoms=False,
        target_residue_ids=frozenset((site.residue_id,)),
        local_refinement=directive,
        preparation=preparation,
    )

    assert not _hydrogens(result.structure, ROOT)
    bond = _bond(result.structure, site.ref, AtomRef(ROOT, "C1"))
    assert bond is not None and bond.order is None
    assert any(
        issue.kind is ValidationIssueKind.REFINEMENT_REJECTED for issue in result.issues
    )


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


@pytest.mark.parametrize("offset", (0, 24, 500))
def test_translating_a_planar_anomer_cannot_establish_its_hand(offset: int) -> None:
    deposit = _deposit(SER)
    center, carbon, oxygen = (
        deposit.position(AtomRef(ROOT, name)) for name in ("C1", "C2", "O5")
    )
    # In the deposited millangstrom coordinates the four points are exactly coplanar.
    displacement = 3 * center - carbon - oxygen - deposit.position(SER.ref)
    for ref in deposit.atoms:
        position = deposit.position(ref) + offset
        if ref.residue_id.chain_id == SER.residue_id.chain_id:
            position += displacement
        deposit.move(ref, position)

    source = deposit.read()
    result = _prepare(source)
    _assert_outcome(source, result, SER, {ROOT})
    assert any(
        issue.residue_id == ROOT and "degenerate" in issue.message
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


@pytest.mark.parametrize("seed_refused", (True, False), ids=("stale", "missing"))
@pytest.mark.parametrize(
    "action_type",
    (HydrogenCompletionTransformer, PolymerHydrogenTopologyResolutionTransformer),
)
def test_hydrogen_actions_follow_the_current_selection_not_a_borrowed_one(
    action_type: type[HydrogenCompletionTransformer]
    | type[PolymerHydrogenTopologyResolutionTransformer],
    seed_refused: bool,
) -> None:
    source = _with_generated_hydroxyl_hydrogen(_deposit(SER))
    library = build_default_component_library()
    refused = RefusedSmiles(ROOT, CorrespondenceFailure.INCOMPATIBLE, "not NAG", None)
    seed = AminoAcidPreparation(
        PolymerMicrostateContext(source),
        library,
        retained_selections={ROOT: refused} if seed_refused else {},
    )
    context = TransformerExecutionContext(
        library,
        source,
        OrphanFragmentPolicy.PRESERVE,
        retained_non_polymer_chemistry_evidence=() if seed_refused else (refused,),
        polymer_preparation=seed,
    )
    scope = ResidueSetScope((SER.residue_id,))
    outcome = action_type(scope=scope).transform_projected_domain(
        ProjectedDomainState(scope=scope, state=source),
        carrier=TransformationResult(source, (), ()),
        context=context,
    )
    unresolved = {
        issue.residue_id
        for issue in outcome.issues
        if issue.kind in UNRESOLVED_HYDROGEN
    }
    assert (SER.residue_id in unresolved) is not seed_refused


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


@pytest.mark.parametrize("element", ("D", "T"))
@pytest.mark.parametrize(
    ("oxygen", "donor", "h_suffix"),
    ((SER.ref, ROOT, "G"), (AtomRef(ROOT, "O4"), TIP, "O4")),
    ids=("polymer", "sugar"),
)
def test_an_isotope_supplied_after_ingress_is_not_a_removable_hydrogen(
    element: str, oxygen: AtomRef, donor: ResidueId, h_suffix: str
) -> None:
    deposit = _deposit(SER)
    original = deposit.read()
    ref = AtomRef(oxygen.residue_id, element + h_suffix)
    deposit.add(ref, element, beside=oxygen.atom_name)
    supplied = deposit.read()
    residue = supplied.constitution.residue_or_ligand(oxygen.residue_id)
    assert residue is not None
    source = original.with_updated_residue_facets(
        residue,
        residue_geometry=supplied.residue_geometry(
            supplied.constitution.residue_index(oxygen.residue_id)
        ),
    )
    result = _prepare(source)
    _assert_input_preserved(source, result.structure)
    assert _unresolved(result) == {oxygen.residue_id, donor}
    assert not _hydrogens(result.structure, donor)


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
    library = build_default_component_library()
    free = materialize_hydrogens_core(
        _edit_link(linked, lambda _: None), library
    ).structure
    return _restore_link(linked, free)


def _restore_link(linked: ProteinStructure, free: ProteinStructure) -> ProteinStructure:
    link = _bond(linked, SER.ref, AtomRef(ROOT, "C1"))
    assert link is not None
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


def _pending_link_with_neighbor() -> ProteinStructure:
    deposit = _deposit(SER)
    neighbor = ResidueId("B", 207)
    # A second hydroxyl can turn into the space vacated by A:207.HG.
    for serial, (name, xyz) in enumerate(
        (
            ("N", (3.321, 11.953, 8.003)),
            ("CA", (3.440, 11.467, 9.374)),
            ("C", (3.224, 12.656, 10.303)),
            ("O", (3.875, 13.697, 10.153)),
            ("CB", (4.802, 10.820, 9.614)),
            ("OG", (4.922, 9.621, 8.873)),
        ),
        start=5008,
    ):
        ref = AtomRef(neighbor, name)
        row = deposit.atoms[AtomRef(SER.residue_id, name)]
        deposit.atoms[ref] = f"{row[:6]}{serial:5d}{row[11:21]}B{row[22:]}"
        deposit.move(ref, np.array(xyz))

    linked = deposit.read()
    free = add_hydrogens(
        _edit_link(linked, lambda _: None),
        target_residue_ids=frozenset(ResidueId("A", i) for i in (206, 207, 208)),
    ).structure
    return _restore_link(linked, free)


def _neighbor_hg(structure: ProteinStructure) -> Vec3:
    other = AtomRef(ResidueId("B", 207), "HG")
    return structure.geometry.position(structure.constitution.atom_index(other))


def test_removed_hydroxyl_h_does_not_steer_another_chain() -> None:
    pending = _pending_link_with_neighbor()
    removed = AtomRef(SER.residue_id, "HG")
    actual = _prepare(pending)
    control = _prepare(pending.without_atom_refs({removed}))
    assert actual.requested_goals_fully_satisfied()
    assert control.requested_goals_fully_satisfied()
    assert actual.structure.constitution.resolve_atom_index(removed) is None
    assert _neighbor_hg(actual.structure) == _neighbor_hg(control.structure)


def test_failed_rebuild_keeps_the_old_hydroxyl_h_as_an_obstacle() -> None:
    pending = _pending_link_with_neighbor().without_atom_refs(
        {AtomRef(SER.residue_id, "N")}
    )
    held = AtomRef(SER.residue_id, "HG")
    position = pending.geometry.position(pending.constitution.atom_index(held))
    actual = materialize_hydrogens_core(pending, rebuild_existing=True)
    control = materialize_hydrogens_core(
        pending.without_atom_refs({held}), rebuild_existing=True
    )
    assert (
        actual.structure.geometry.position(
            actual.structure.constitution.atom_index(held)
        )
        == position
    )
    assert _neighbor_hg(actual.structure).distance_to(position) > _neighbor_hg(
        control.structure
    ).distance_to(position)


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
