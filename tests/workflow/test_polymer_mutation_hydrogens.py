"""Hydrogen preparation of a residue replaced by a packing mutation.

The tests run the packaged FASPR executable on a capped peptide and an excerpt
of ubiquitin (1UBQ residues 3-13 and 34-40). Hydrogen-bearing inputs are that
excerpt prepared by the library, written as PDB text, relabelled where a test
needs deposited evidence, and read again. Their hydrogens, isotopes, scalars
and charges therefore belong to a new input observation.

Residues are compared by the chemistry a PDB file preserves: component, atom
names, elements, hydrogen parents, formal charges (unknown stays distinct from
zero), occupancy and B factor. Coordinates are not compared.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import pytest

from protrepair import (
    ProcessResult,
    WorkflowTransformRequests,
    process_structure,
    requested_process_goal,
)
from protrepair.chemistry import build_default_component_library
from protrepair.diagnostics.kinds import ValidationIssueKind
from protrepair.io import FileFormat, read_structure_string, write_structure_string
from protrepair.scope import ResidueSetScope, WholeStructureScope
from protrepair.state import (
    BondedGeometryState,
    HydrogenCoverageState,
    SidechainHeavyAtomCompletenessState,
)
from protrepair.state.bonded_geometry import BondedGeometryObservation
from protrepair.structure import ProteinStructure, ResidueId
from protrepair.structure.labels import AtomRef
from protrepair.structure.observation import StructureObservation
from protrepair.structure.topology import BondProvenance, BondRelationshipType
from protrepair.transformer.continuous.shared import apply_position_updates
from protrepair.transformer.packing.faspr.paths import faspr_executable_path
from protrepair.workflow.actions.bonded_geometry_motion import BondedGeometryMotion
from protrepair.workflow.contracts import (
    LigandPolicy,
    PackingScope,
    PackingSpec,
    PolymerChemicalSite,
    SiteProtonation,
    SiteProtonationOutcome,
    SiteProtonationReason,
    SiteProtonationStatus,
    StructureIngressOptions,
    WorkflowPlanningContext,
)

pytestmark = pytest.mark.workflow

_PDB = Path(__file__).parents[1] / "fixtures/pdb/span-reconstruction/1ubq.pdb"
_CAPPED = _PDB.parents[1] / "linked-caps/openmm-heavy.pdb"
_KEEP = StructureIngressOptions(ligand_policy=LigandPolicy.KEEP)
_H_GOAL = requested_process_goal(
    scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
)

_LYS = ResidueId("A", 6)
_THR = ResidueId("A", 7)
_ASP = ResidueId("A", 39)
_REMOTE_ASP = ResidueId("B", 39)
_REMOTE_OFFSET = 80.0
_REFUSED_SHIFT = 6.0

_REFUSALS = frozenset(
    {
        ValidationIssueKind.UNSUPPORTED_HYDROGENATION,
        ValidationIssueKind.GEOMETRY_PLACEMENT_SKIPPED,
    }
)


@pytest.fixture(autouse=True)
def _packaged_faspr() -> None:
    try:
        faspr_executable_path()
    except FileNotFoundError:
        pytest.skip("packaged FASPR executable is unavailable")


@dataclass(frozen=True)
class _Atom:
    """One atom's file-preserved chemistry; ``parents`` is empty for heavy atoms."""

    element: str
    parents: frozenset[str]
    formal_charge: int | None
    occupancy: str
    b_factor: str


@dataclass(frozen=True)
class _Residue:
    component_id: str
    atoms: Mapping[str, _Atom]

    def hydrogens(self) -> dict[str, _Atom]:
        return {name: atom for name, atom in self.atoms.items() if atom.parents}

    def hydrogens_on(self, parent: str) -> frozenset[str]:
        return frozenset(
            name for name, atom in self.atoms.items() if parent in atom.parents
        )


def _written_scalars(
    structure: ProteinStructure, residue_id: ResidueId
) -> dict[str, tuple[str, str]]:
    """Return occupancy and B factor by atom name as the PDB writer emits them."""

    scalars: dict[str, tuple[str, str]] = {}
    for row in write_structure_string(structure, FileFormat.PDB).splitlines():
        if not row.startswith(("ATOM  ", "HETATM")):
            continue
        if row[21] != residue_id.chain_id or int(row[22:26]) != residue_id.seq_num:
            continue

        scalars[row[12:16].strip()] = (row[54:60].strip(), row[60:66].strip())
    return scalars


def _residue(structure: ProteinStructure, residue_id: ResidueId) -> _Residue:
    constitution = structure.constitution
    site = constitution.residue_or_ligand(residue_id)
    assert site is not None

    charges = dict(
        structure.topology.residue_formal_charge_by_atom_name(
            constitution=constitution,
            residue_index=constitution.residue_index(residue_id),
        )
    )
    scalars = _written_scalars(structure, residue_id)
    heavy = tuple(atom.name for atom in site.atom_sites if not atom.is_hydrogen())

    atoms: dict[str, _Atom] = {}
    for atom in site.atom_sites:
        index = constitution.atom_index(AtomRef(residue_id, atom.name))
        parents = frozenset(
            name
            for name in heavy
            if atom.is_hydrogen()
            and structure.topology.bond_between(
                index, constitution.atom_index(AtomRef(residue_id, name))
            )
            is not None
        )
        occupancy, b_factor = scalars[atom.name]
        atoms[atom.name] = _Atom(
            atom.element, parents, charges.get(atom.name), occupancy, b_factor
        )
    return _Residue(site.component_id, atoms)


def _observation(structure: ProteinStructure) -> StructureObservation:
    observation = structure.provenance.ingress.observation
    assert observation is not None
    return observation


def _number(row: str) -> int:
    return int(row[22:26])


def _name(row: str) -> str:
    return row[12:16].strip()


def _pdb_v3_lysine(row: str) -> str:
    """Rename LYS 6 methylene hydrogens so the deposited names include HE3."""

    name = _name(row)
    if _number(row) != _LYS.seq_num or name not in {"HB1", "HG1", "HD1", "HE1"}:
        return row
    return f"{row[:12]} {name[:2]}3{row[16:]}"


def _deuterium(row: str) -> str:
    """Label one hydrogen row as deuterium with occupancy 0.50 and B 99.00."""

    return f"{row[:54]}  0.50 99.00{row[66:76]} D{row[78:]}"


def _labelled_lysine_and_neighbor(row: str) -> str:
    row = _pdb_v3_lysine(row)
    lysine_hydrogen = _number(row) == _LYS.seq_num and row[76:78].strip() == "H"
    neighbor_amide = _number(row) == _THR.seq_num and _name(row) == "H"
    return _deuterium(row) if lysine_hydrogen or neighbor_amide else row


def _deuterated_aspartate_amide(row: str) -> str:
    amide = _number(row) == _ASP.seq_num and _name(row) == "H"
    return _deuterium(row) if amide else row


def _read(rows: tuple[str, ...]) -> ProteinStructure:
    return read_structure_string("\n".join([*rows, "END", ""]), FileFormat.PDB)


def _relabelled(text: str, relabel: Callable[[str], str]) -> ProteinStructure:
    rows = tuple(
        relabel(row) if row.startswith("ATOM  ") else row for row in text.splitlines()
    )
    return read_structure_string("\n".join([*rows, ""]), FileFormat.PDB)


def _reread(structure: ProteinStructure) -> ProteinStructure:
    text = write_structure_string(structure, FileFormat.PDB)
    return read_structure_string(text, FileFormat.PDB)


@cache
def _excerpt_rows() -> tuple[str, ...]:
    return tuple(
        row for row in _PDB.read_text().splitlines() if row.startswith("ATOM  ")
    )


@cache
def _heavy_source() -> ProteinStructure:
    return _read(_excerpt_rows())


@cache
def _prepared_text(*, protonated_aspartate: bool = False) -> str:
    """Return the excerpt with library-placed hydrogens as PDB text."""

    site_protonations = (
        (
            SiteProtonation(
                _ASP,
                PolymerChemicalSite.SIDECHAIN,
                site_charge=0,
                parent_hydrogens={"OD2": 1},
            ),
        )
        if protonated_aspartate
        else ()
    )
    result = process_structure(
        _heavy_source(),
        transform_requests=WorkflowTransformRequests(
            site_protonations=site_protonations
        ),
        requested_goals=(_H_GOAL,),
    )
    return write_structure_string(result.structure, FileFormat.PDB)


@cache
def _plain_source() -> ProteinStructure:
    """Deposited protium on every residue; ASP 39 is a carboxylate."""

    return read_structure_string(_prepared_text(), FileFormat.PDB)


@cache
def _pdb_v3_lysine_source() -> ProteinStructure:
    """As the plain source, with LYS 6 hydrogens named HB2/HB3 ... HE2/HE3."""

    return _relabelled(_prepared_text(), _pdb_v3_lysine)


@cache
def _labelled_lysine_source() -> ProteinStructure:
    """As the v3 source; LYS 6 hydrogens and the THR 7 amide are labelled D."""

    return _relabelled(_prepared_text(), _labelled_lysine_and_neighbor)


@cache
def _marked_aspartate_source() -> ProteinStructure:
    """Differs from the plain source at ASP 39 only: HD2 on OD2 and an amide D."""

    return _relabelled(
        _prepared_text(protonated_aspartate=True), _deuterated_aspartate_amide
    )


def _mutation(residue_id: ResidueId, code: str | None) -> PackingSpec:
    """Pack one residue; ``code`` names its target component, None keeps it."""

    return PackingSpec(
        "faspr",
        scope=PackingScope.LOCAL,
        mutable_residue_ids=(residue_id,),
        target_sequence=code,
    )


def _committed(residue_id: ResidueId, code: str | None) -> WorkflowTransformRequests:
    return WorkflowTransformRequests(
        committed_sidechain_packing=_mutation(residue_id, code)
    )


def _prepare(structure: ProteinStructure) -> ProcessResult:
    return process_structure(structure, requested_goals=(_H_GOAL,))


def _prepared_in_the_same_call(
    source: ProteinStructure, request: WorkflowTransformRequests
) -> ProcessResult:
    return process_structure(
        source, transform_requests=request, requested_goals=(_H_GOAL,)
    )


def _prepared_in_the_next_call(
    source: ProteinStructure, request: WorkflowTransformRequests
) -> ProcessResult:
    packed = process_structure(source, transform_requests=request)
    return _prepare(packed.structure)


_Preparation = Callable[[ProteinStructure, WorkflowTransformRequests], ProcessResult]
_PREPARATIONS = pytest.mark.parametrize(
    "prepare_after", (_prepared_in_the_same_call, _prepared_in_the_next_call)
)


def _file_control(
    source: ProteinStructure,
    request: WorkflowTransformRequests,
    residue_id: ResidueId,
) -> _Residue:
    """Prepare the packed residue after a PDB round trip that names it natively."""

    packed = process_structure(source, transform_requests=request)
    return _residue(_prepare(_reread(packed.structure)).structure, residue_id)


def _refusals(
    result: ProcessResult, residue_id: ResidueId
) -> frozenset[ValidationIssueKind]:
    kinds = frozenset(
        issue.kind for issue in result.issues if issue.residue_id == residue_id
    )
    return kinds & _REFUSALS


def _hydrogen_goal_met(result: ProcessResult) -> bool:
    report = result.requested_goal_report
    assert report is not None
    outcome = report.outcome_for(_H_GOAL)
    assert outcome is not None
    return outcome.is_satisfied()


def _site_outcome(result: ProcessResult) -> SiteProtonationOutcome:
    report = result.site_protonation_report
    assert report is not None
    (outcome,) = report.outcomes
    return outcome


@pytest.mark.parametrize(("number", "code"), [(2, "A"), (3, "G")])
@pytest.mark.parametrize("separate_calls", [False, True])
def test_substitution_next_to_a_deposited_cap_preserves_its_link_and_hydrogens(
    number: int, code: str, separate_calls: bool
) -> None:
    source = read_structure_string(
        _CAPPED.read_text(),
        FileFormat.PDB,
        policy=_KEEP.structure_normalization_policy(),
    )
    request = _committed(ResidueId("A", number), code)
    if separate_calls:
        source = process_structure(
            source, ingress=_KEEP, transform_requests=request
        ).structure
        request = WorkflowTransformRequests()
    result = process_structure(
        source, ingress=_KEEP, transform_requests=request, requested_goals=(_H_GOAL,)
    )
    assert _hydrogen_goal_met(result)
    structure = result.structure
    assert (
        structure.provenance.ingress.observation
        == source.provenance.ingress.observation
    )
    assert _residue(structure, ResidueId("A", 2)).hydrogens_on("N") == {"H"}
    assert (
        structure.constitution.resolve_atom_index(AtomRef(ResidueId("A", 3), "OXT"))
        is None
    )
    for left, right, cap, count in [(1, 2, 1, 3), (3, 4, 4, 4)]:
        c = structure.constitution.atom_index(AtomRef(ResidueId("A", left), "C"))
        n = structure.constitution.atom_index(AtomRef(ResidueId("A", right), "N"))
        bond = structure.topology.bond_between(c, n)
        assert bond is not None and bond.order == 1
        assert bond.provenance is BondProvenance.SOURCE_EXPLICIT
        assert bond.relationship_type is BondRelationshipType.COVALENT
        assert len(_residue(structure, ResidueId("A", cap)).hydrogens()) == count
    if separate_calls:
        for fmt in (FileFormat.PDB, FileFormat.MMCIF):
            reread = read_structure_string(
                write_structure_string(structure, fmt),
                fmt,
                policy=_KEEP.structure_normalization_policy(),
            )
            assert _hydrogen_goal_met(
                process_structure(reread, ingress=_KEEP, requested_goals=(_H_GOAL,))
            )


@pytest.mark.parametrize(("number", "name", "ready"), [(2, "N", True), (1, "C", False)])
def test_mutation_retires_only_the_polymer_partners_source_charge(
    number: int, name: str, ready: bool
) -> None:
    rows = [
        f"{row.ljust(80)[:78]}1+"
        if row.startswith(("ATOM", "HETATM"))
        and _number(row) == number
        and _name(row) == name
        else row
        for row in _CAPPED.read_text().splitlines()
    ]
    source = read_structure_string(
        "\n".join([*rows, ""]),
        FileFormat.PDB,
        policy=_KEEP.structure_normalization_policy(),
    )
    assert not _hydrogen_goal_met(
        process_structure(source, ingress=_KEEP, requested_goals=(_H_GOAL,))
    )
    packed = process_structure(
        source, ingress=_KEEP, transform_requests=_committed(ResidueId("A", 2), "A")
    )
    result = process_structure(
        packed.structure, ingress=_KEEP, requested_goals=(_H_GOAL,)
    )
    assert _hydrogen_goal_met(result) == ready


def test_bonded_motion_distinguishes_generated_and_supplied_replacement_hydrogens() -> (
    None
):
    result = _prepared_in_the_same_call(
        _marked_aspartate_source(), _committed(_ASP, "K")
    )
    structure = result.structure
    qualified = BondedGeometryObservation.from_structure(
        structure, component_library=build_default_component_library()
    ).qualified_residue_ids
    assert _ASP in qualified
    motion = BondedGeometryMotion(structure, qualified)
    for parent, children in [
        ("N", {"H"}),
        ("CA", {"HA"}),
        ("NZ", {"HZ1", "HZ2", "HZ3"}),
    ]:
        assert motion.group_for(AtomRef(_ASP, parent)) == {
            AtomRef(_ASP, name) for name in {parent, *children}
        }

    # An externally supplied HA has the same name, coordinates and template bond.
    ha = AtomRef(_ASP, "HA")
    without_ha = structure.without_atom_refs({ha})
    supplied = structure.with_provenance(without_ha.provenance)
    assert not BondedGeometryMotion(supplied, qualified).group_for(AtomRef(_ASP, "CA"))
    index = structure.constitution.residue_index(_ASP)
    site = structure.constitution.residue_site_at(index)
    branch = structure
    for element in ("D", "H"):
        branch = branch.with_updated_residue_facets(
            site.with_atom_site(replace(site.atom_site("HA"), element=element)),
            residue_geometry=structure.residue_geometry(index),
        )
        assert not BondedGeometryMotion(branch, qualified).group_for(
            AtomRef(_ASP, "CA")
        )
    assert not BondedGeometryMotion(_reread(structure), qualified).group_for(
        AtomRef(_ASP, "NZ")
    )


def test_bonded_repair_moves_lysine_with_generated_but_not_deposited_h() -> None:
    structure = _prepared_in_the_same_call(
        _marked_aspartate_source(), _committed(_ASP, "K")
    ).structure
    geometry = structure.residue_geometry(structure.constitution.residue_index(_ASP))
    shift = (
        geometry.position("CE").to_array() - geometry.position("NZ").to_array()
    ) * 0.25
    group = {AtomRef(_ASP, name) for name in ("NZ", "HZ1", "HZ2", "HZ3")}
    compressed = apply_position_updates(
        structure,
        moved_positions={
            structure.constitution.atom_index(ref): geometry.position(
                ref.atom_name
            ).with_offset(*shift)
            for ref in group
        },
    )
    goal = requested_process_goal(
        scope=ResidueSetScope((_ASP,)), value=BondedGeometryState.WITHIN_TOLERANCE
    )
    deposited = _prepare(_reread(compressed)).structure
    for source, movable in ((compressed, True), (deposited, False)):
        result = process_structure(
            source,
            requested_goals=(goal,),
            planning_context=WorkflowPlanningContext(max_speculative_nodes=12),
        )
        assert result.requested_goal_report is not None
        outcome = result.requested_goal_report.outcome_for(goal)
        assert outcome is not None and outcome.is_satisfied() == movable
        assert (
            any(
                group.issubset(run.movable_scope.atom_refs)
                for run in result.relaxation_executions
            )
            == movable
        )


def test_mutation_after_histidine_alias_normalization_prepares_the_amide() -> None:
    his = process_structure(_heavy_source(), transform_requests=_committed(_ASP, "H"))
    rows = write_structure_string(his.structure, FileFormat.PDB).splitlines()
    source = _read(
        tuple(
            f"{row[:17]}HSD{row[20:]}" if _number(row) == _ASP.seq_num else row
            for row in rows
            if row.startswith("ATOM  ")
            and not (_number(row) == _ASP.seq_num and _name(row) == "NE2")
        )
    )
    heavy = requested_process_goal(
        scope=WholeStructureScope(), value=SidechainHeavyAtomCompletenessState.COMPLETE
    )
    normalized = process_structure(source, requested_goals=(heavy,)).structure
    site = normalized.constitution.residue_or_ligand(_ASP)
    assert site is not None and site.component_id == "HIS" and site.has_atom_site("NE2")
    assert _refusals(_prepare(normalized), _ASP)

    result = _prepared_in_the_same_call(normalized, _committed(_ASP, "A"))
    replacement = _residue(result.structure, _ASP)
    assert replacement.component_id == "ALA"
    assert replacement.hydrogens_on("N") == {"H"}
    assert _hydrogen_goal_met(result)
    assert not any(
        i.kind in _REFUSALS and i.residue_id == _ASP and i.component_id == "ALA"
        for i in result.issues
    )
    assert _observation(result.structure) == _observation(source)

    unverified = normalized.with_provenance(source.provenance)
    unverified_result = _prepared_in_the_next_call(unverified, _committed(_ASP, "A"))
    assert _refusals(unverified_result, _ASP)
    assert not _residue(unverified_result.structure, _ASP).hydrogens_on("N")


@_PREPARATIONS
def test_replacement_lysine_is_prepared_like_a_lysine_read_from_a_file(
    prepare_after: _Preparation,
):
    source = _heavy_source()
    request = _committed(_ASP, "K")
    control = _file_control(source, request, _ASP)
    assert control.component_id == "LYS"
    assert control.hydrogens_on("N") == {"H"}
    assert control.hydrogens_on("NZ") == {"HZ1", "HZ2", "HZ3"}

    result = prepare_after(source, request)

    assert _residue(result.structure, _ASP) == control
    assert not _refusals(result, _ASP)
    assert _hydrogen_goal_met(result)


@_PREPARATIONS
def test_replacement_glutamate_ignores_deposited_lysine_hydrogens(
    prepare_after: _Preparation,
):
    source = _pdb_v3_lysine_source()
    assert _residue(source, _LYS).hydrogens_on("CE") == {"HE2", "HE3"}
    request = _committed(_LYS, "E")
    control = _file_control(source, request, _LYS)
    assert control.component_id == "GLU"
    assert control.hydrogens_on("N") == {"H"}
    assert not control.hydrogens_on("OE1") | control.hydrogens_on("OE2")

    result = prepare_after(source, request)

    assert _residue(result.structure, _LYS) == control
    assert not _refusals(result, _LYS)
    assert _hydrogen_goal_met(result)


@_PREPARATIONS
def test_deposited_isotopes_and_scalars_do_not_reach_the_replacement(
    prepare_after: _Preparation,
):
    labelled = _labelled_lysine_source()
    deposited = _residue(labelled, _LYS).hydrogens()
    assert {atom.element for atom in deposited.values()} == {"D"}
    assert {atom.b_factor for atom in deposited.values()} == {"99.00"}
    request = _committed(_LYS, "E")

    replacement = _residue(prepare_after(labelled, request).structure, _LYS)

    unlabelled = prepare_after(_pdb_v3_lysine_source(), request)
    assert replacement.hydrogens_on("N") == {"H"}
    assert replacement == _residue(unlabelled.structure, _LYS)


@_PREPARATIONS
def test_unchanged_neighbor_keeps_its_deposited_deuterium(
    prepare_after: _Preparation,
):
    labelled = _labelled_lysine_source()
    deposited = _residue(labelled, _THR).atoms["H"]
    assert (deposited.element, deposited.occupancy) == ("D", "0.50")

    result = prepare_after(labelled, _committed(_LYS, "E"))

    assert _residue(result.structure, _LYS).component_id == "GLU"
    assert _residue(result.structure, _THR).atoms["H"] == deposited


@_PREPARATIONS
def test_replacement_proline_gains_no_amide_hydrogen(prepare_after: _Preparation):
    source = _plain_source()
    assert _residue(source, _ASP).hydrogens_on("N") == {"H"}
    request = _committed(_ASP, "P")
    control = _file_control(source, request, _ASP)
    assert control.component_id == "PRO"
    assert not control.hydrogens_on("N")
    assert control.hydrogens_on("CD")

    result = prepare_after(source, request)

    assert _residue(result.structure, _ASP) == control
    assert not _refusals(result, _ASP)


def test_replacing_internal_proline_restores_the_amide_in_memory_and_in_mmcif():
    rid = ResidueId("A", 37)
    source = _plain_source()
    original = _residue(source, rid)
    assert original.component_id == "PRO" and not original.hydrogens_on("N")
    packed = process_structure(source, transform_requests=_committed(rid, "K"))
    reread = read_structure_string(
        write_structure_string(packed.structure, FileFormat.MMCIF), FileFormat.MMCIF
    )

    in_memory = _prepare(packed.structure)
    from_file = _prepare(reread)
    replacement = _residue(in_memory.structure, rid)
    assert replacement.component_id == "LYS"
    assert replacement.hydrogens_on("N") == {"H"}
    assert replacement.hydrogens_on("NZ") == {"HZ1", "HZ2", "HZ3"}
    assert replacement == _residue(from_file.structure, rid)
    assert not _refusals(in_memory, rid)


def test_shared_hydrogen_name_does_not_transfer_the_old_parent_or_isotope():
    serine = _prepared_in_the_same_call(_heavy_source(), _committed(_THR, "S"))
    text = write_structure_string(serine.structure, FileFormat.PDB)
    labelled = _relabelled(
        text,
        lambda row: (
            _deuterium(row)
            if _number(row) == _THR.seq_num and _name(row) == "HG"
            else row
        ),
    )
    deposited = _residue(labelled, _THR)
    assert deposited.hydrogens_on("OG") == {"HG"}
    assert deposited.atoms["HG"].element == "D"

    request = _committed(_THR, "C")
    prepared = _prepared_in_the_same_call(labelled, request)
    cysteine = _residue(prepared.structure, _THR)
    assert cysteine == _file_control(labelled, request, _THR)
    assert cysteine.hydrogens_on("SG") == {"HG"}
    assert cysteine.atoms["HG"].element == "H"


def test_original_observation_is_kept_through_mutation_and_preparation():
    source = _marked_aspartate_source()

    result = _prepared_in_the_same_call(source, _committed(_ASP, "K"))

    assert _residue(result.structure, _ASP).component_id == "LYS"
    assert _observation(result.structure) == _observation(source)
    original = _observation(result.structure).constitution.residue_or_ligand(_ASP)
    assert original is not None
    assert original.component_id == "ASP"
    assert original.has_atom_site("HD2")


def _back_after_away(source: ProteinStructure, *, repacked: bool) -> ProcessResult:
    """Mutate ASP 39 to LYS and back in separate calls, then prepare hydrogens."""

    away = process_structure(source, transform_requests=_committed(_ASP, "K"))
    back = process_structure(away.structure, transform_requests=_committed(_ASP, "D"))
    carrier = back.structure
    if repacked:
        carrier = process_structure(
            carrier, transform_requests=_committed(_ASP, None)
        ).structure
    return _prepare(carrier)


@pytest.mark.parametrize("repacked", (False, True), ids=("back", "back_then_repacked"))
def test_mutating_away_and_back_does_not_revive_deposited_chemistry(repacked: bool):
    plain, marked = _plain_source(), _marked_aspartate_source()
    elsewhere = tuple(
        site.residue_id
        for site in plain.constitution.iter_residues()
        if site.residue_id != _ASP
    )
    assert all(_residue(plain, r) == _residue(marked, r) for r in elsewhere)
    deposited = _residue(_prepare(marked).structure, _ASP)
    assert deposited.hydrogens_on("OD2") == {"HD2"}
    assert deposited.atoms["H"].element == "D"
    assert deposited != _residue(_prepare(plain).structure, _ASP)

    revisited = _back_after_away(marked, repacked=repacked)

    replacement = _residue(revisited.structure, _ASP)
    control = _residue(_back_after_away(plain, repacked=repacked).structure, _ASP)
    assert replacement.component_id == "ASP"
    assert replacement.atoms["H"].element == "H"
    assert not replacement.hydrogens_on("OD1") | replacement.hydrogens_on("OD2")
    assert replacement == control
    assert _observation(revisited.structure) == _observation(marked)


@pytest.mark.parametrize("code", (None, "D"), ids=("repack", "same_component_target"))
def test_same_component_packing_keeps_deposited_chemistry(code: str | None):
    marked = _marked_aspartate_source()

    repacked = process_structure(marked, transform_requests=_committed(_ASP, code))

    kept = _residue(_prepare(repacked.structure).structure, _ASP)
    assert kept.hydrogens_on("OD2") == {"HD2"}
    assert kept.atoms["H"].element == "D"


def test_reference_only_mutation_leaves_the_input_occurrence_as_deposited():
    marked = _marked_aspartate_source()
    reference = WorkflowTransformRequests(
        reference_sidechain_packing=_mutation(_ASP, "K")
    )

    result = process_structure(
        marked, transform_requests=reference, requested_goals=(_H_GOAL,)
    )

    assert _residue(result.structure, _ASP) == _residue(
        _prepare(marked).structure, _ASP
    )
    assert _observation(result.structure) == _observation(marked)


def _two_chain_rows(*, refused_site: bool) -> tuple[str, ...]:
    """Chain A holds residues 3-13; chain B is residues 34-40 moved 80 A away.

    With ``refused_site``, A:3 N and CA are zero-occupancy atoms displaced by
    6 A on each axis, which backbone rebuilding refuses.
    """

    rows: list[str] = []
    for chain, low, high in (("A", 3, 13), ("B", 34, 40)):
        for row in _excerpt_rows():
            if not low <= _number(row) <= high:
                continue

            x, y, z = (float(row[start : start + 8]) for start in (30, 38, 46))
            occupancy = row[54:60]
            if chain == "B":
                x += _REMOTE_OFFSET
            elif refused_site and _number(row) == low and _name(row) in {"N", "CA"}:
                x, y, z = (value + _REFUSED_SHIFT for value in (x, y, z))
                occupancy = "  0.00"
            rows.append(
                f"{row[:21]}{chain}{row[22:30]}{x:8.3f}{y:8.3f}{z:8.3f}"
                f"{occupancy}{row[60:]}"
            )
        rows.append("TER")
    return tuple(rows)


def _saved_choice_components(structure: ProteinStructure) -> frozenset[str]:
    return frozenset(
        choice.component_id
        for choice in structure.provenance.microstate_choices
        if choice.residue_id == _REMOTE_ASP
    )


@cache
def _prepared_remote_mutation(*, refused_site: bool) -> ProteinStructure:
    """Save a choice on B:39 ASP, mutate it to LYS in a later call, then prepare.

    The refused site on chain A makes the packing call regional; without it the
    same request is an ordinary packing call.
    """

    source = _read(_two_chain_rows(refused_site=refused_site))
    protonated = SiteProtonation(
        _REMOTE_ASP,
        PolymerChemicalSite.SIDECHAIN,
        site_charge=0,
        parent_hydrogens={"OD2": 1},
    )
    chosen = process_structure(
        source,
        transform_requests=WorkflowTransformRequests(site_protonations=(protonated,)),
    )
    assert _saved_choice_components(chosen.structure) == {"ASP"}

    packed = process_structure(
        chosen.structure,
        transform_requests=WorkflowTransformRequests(
            rebuild_zero_occupancy_backbone=True,
            committed_sidechain_packing=_mutation(_REMOTE_ASP, "K"),
        ),
    )
    rebuild_refused = any(
        issue.kind is ValidationIssueKind.BACKBONE_REBUILD_REFUSED
        for issue in packed.issues
    )
    assert rebuild_refused == refused_site
    assert _residue(packed.structure, _REMOTE_ASP).component_id == "LYS"
    return _prepare(packed.structure).structure


def test_regional_mutation_drops_the_replaced_residues_saved_choice():
    ordinary = _prepared_remote_mutation(refused_site=False)
    assert _saved_choice_components(ordinary) <= {"LYS"}

    regional = _prepared_remote_mutation(refused_site=True)

    assert _saved_choice_components(regional) <= {"LYS"}


def test_regional_mutation_prepares_the_residue_like_an_ordinary_mutation():
    ordinary = _residue(_prepared_remote_mutation(refused_site=False), _REMOTE_ASP)

    regional = _residue(_prepared_remote_mutation(refused_site=True), _REMOTE_ASP)

    assert regional.hydrogens_on("NZ") == {"HZ1", "HZ2", "HZ3"}
    assert regional == ordinary


def _neutral_side_chain() -> WorkflowTransformRequests:
    """Request charge 0 at residue 39's side chain, unique for LYS only."""

    neutral = SiteProtonation(_ASP, PolymerChemicalSite.SIDECHAIN, site_charge=0)
    return WorkflowTransformRequests(site_protonations=(neutral,))


def test_request_bound_to_the_replaced_residue_selects_nothing_for_its_replacement():
    source = _heavy_source()
    packing = _mutation(_ASP, "K")
    unrequested = _prepared_in_the_same_call(source, _committed(_ASP, "K"))

    bound = process_structure(
        source,
        transform_requests=WorkflowTransformRequests(
            committed_sidechain_packing=packing,
            site_protonations=_neutral_side_chain().site_protonations,
        ),
        requested_goals=(_H_GOAL,),
    )

    assert _site_outcome(bound).reason is SiteProtonationReason.SUPERSEDED_IDENTITY
    assert _residue(bound.structure, _ASP) == _residue(unrequested.structure, _ASP)


def test_new_request_selects_a_state_for_the_replacement():
    packed = process_structure(
        _heavy_source(), transform_requests=_committed(_ASP, "K")
    )
    control = process_structure(
        _reread(packed.structure), transform_requests=_neutral_side_chain()
    )
    assert _site_outcome(control).status is SiteProtonationStatus.APPLIED
    assert len(_residue(control.structure, _ASP).hydrogens_on("NZ")) == 2

    result = process_structure(
        packed.structure, transform_requests=_neutral_side_chain()
    )

    assert _site_outcome(result).status is SiteProtonationStatus.APPLIED
    assert _residue(result.structure, _ASP) == _residue(control.structure, _ASP)
