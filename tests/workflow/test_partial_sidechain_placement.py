"""Side-chain completion must join the proposed atoms to the actual residue."""

from pathlib import Path

import pytest

from protrepair import (
    WorkflowTransformRequests,
    process_structure,
    requested_process_goal,
)
from protrepair.chemistry import build_default_component_library
from protrepair.diagnostics.clashes import (
    ClashPolicy,
    detect_clashes_involving_residues,
)
from protrepair.diagnostics.kinds import RepairEventKind, ValidationIssueKind
from protrepair.geometry import Vec3
from protrepair.io import (
    FileFormat,
    read_structure,
    read_structure_string,
    write_structure_string,
)
from protrepair.scope import WholeStructureScope
from protrepair.state import HydrogenCoverageState, SidechainHeavyAtomCompletenessState
from protrepair.structure import AtomRef, ProteinStructure, ResidueId
from protrepair.transformer.completion.heavy import repair_heavy_atoms
from protrepair.transformer.packing.faspr.paths import faspr_executable_path
from protrepair.workflow.contracts import (
    OrphanFragmentPolicy,
    PackingScope,
    PackingSpec,
)

pytestmark = pytest.mark.workflow

_FIXTURES = Path(__file__).parents[1] / "fixtures"
_UBIQUITIN = _FIXTURES / "pdb/span-reconstruction/1ubq.pdb"
_GOAL = requested_process_goal(
    scope=WholeStructureScope(), value=SidechainHeavyAtomCompletenessState.COMPLETE
)


def _mask(structure: ProteinStructure, *refs: AtomRef) -> ProteinStructure:
    # No copy of the hidden coordinates in the ingress observation.
    masked = structure.without_atom_refs(frozenset(refs))
    return read_structure_string(
        write_structure_string(masked, FileFormat.PDB), FileFormat.PDB
    )


def test_completion_does_not_transfer_an_unrelated_atoms_fields() -> None:
    rows = [
        row
        for row in _UBIQUITIN.read_text().splitlines()
        if row.startswith("ATOM  ")
        and int(row[22:26]) <= 5
        and not (int(row[22:26]) == 3 and row[12:16].strip() == "CD1")
    ]
    n, cg2 = (
        next(
            i
            for i, row in enumerate(rows)
            if int(row[22:26]) == 3 and row[12:16].strip() == name
        )
        for name in ("N", "CG2")
    )
    rows[cg2] = (
        rows[cg2][:16] + "B" + rows[cg2][17:54] + "  0.00 46.00" + rows[cg2][66:]
    )
    rid = ResidueId("A", 3)
    goal = requested_process_goal(
        scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
    )
    products = []
    for _ in range(2):
        source = read_structure_string("\n".join((*rows, "END", "")), FileFormat.PDB)
        result = process_structure(source, requested_goals=(_GOAL, goal))
        assert result.requested_goals_fully_satisfied()
        before = source.residue_geometry(source.constitution.residue_index(rid))
        s = result.structure
        after = s.residue_geometry(s.constitution.residue_index(rid))
        assert before.atom_geometry("CG2").altloc == "B"
        for name in ("N", "CG2"):
            assert after.atom_geometry(name) == before.atom_geometry(name)
        additions = set(after.atom_names()) - set(before.atom_names())
        assert {"CD1", "HA"} <= additions
        for name in additions:
            atom = after.atom_geometry(name)
            assert (atom.occupancy, atom.b_factor, atom.altloc) == (None, None, None)
        products.append(after)
        rows[n], rows[cg2] = rows[cg2], rows[n]
    assert products[0] == products[1]


@pytest.mark.parametrize("removed", [("OG1", "HG1"), ("CG2", "1HG2", "2HG2", "3HG2")])
def test_retained_hydrogen_constrains_a_second_completion(removed):
    rows = [
        row
        for row in _UBIQUITIN.read_text().splitlines()
        if row.startswith("ATOM  ") and 6 <= int(row[22:26]) <= 8
    ]
    source = read_structure_string("\n".join((*rows, "END", "")), FileFormat.PDB)
    goal = requested_process_goal(
        scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE
    )
    filled = process_structure(source, requested_goals=(goal,))
    assert filled.requested_goals_fully_satisfied()
    rid = ResidueId("A", 7)
    partial = filled.structure.without_atom_refs(
        tuple(AtomRef(rid, n) for n in removed)
    )
    before = partial.residue_geometry(partial.constitution.residue_index(rid))
    assert before.atom_geometry("HB").occupancy is None

    result = process_structure(partial, requested_goals=(_GOAL,))
    assert result.requested_goals_fully_satisfied()
    s = result.structure
    after = s.residue_geometry(s.constitution.residue_index(rid))
    assert after.has_atom(removed[0])
    assert after.atom_geometry("HB") == before.atom_geometry("HB")

    # An unset occupancy must not make a fixed arm disappear from the check.
    bent = before.with_atom_geometry(
        "HB", before.atom_geometry("HB").with_position(after.position(removed[0]))
    )
    conflict = partial.with_updated_residue_geometries(((rid, bent),))
    rejected = process_structure(conflict, requested_goals=(_GOAL,))
    assert not rejected.requested_goals_fully_satisfied()
    assert (
        rejected.structure.constitution.resolve_atom_index(AtomRef(rid, removed[0]))
        is None
    )


def _reference_packing(rid: ResidueId) -> PackingSpec:
    try:
        faspr_executable_path()
    except FileNotFoundError:
        pytest.skip("packaged FASPR executable is unavailable")
    return PackingSpec("faspr", scope=PackingScope.LOCAL, mutable_residue_ids=(rid,))


@pytest.mark.parametrize(
    ("path", "target", "policy"),
    [
        (_UBIQUITIN, AtomRef(ResidueId("A", 39), "CG"), OrphanFragmentPolicy.PRESERVE),
        (
            _FIXTURES / "corpus/pdb1bpi.ent",
            AtomRef(ResidueId("A", 21), "CE1"),
            OrphanFragmentPolicy.REBUILD,
        ),
    ],
)
def test_faspr_reference_does_not_break_a_fixed_sidechain(
    path: Path, target: AtomRef, policy: OrphanFragmentPolicy
) -> None:
    native = read_structure(path)
    source = _mask(native, target)
    rid = target.residue_id
    result = process_structure(
        source,
        requested_goals=(_GOAL,),
        transform_requests=WorkflowTransformRequests(
            orphan_fragment_policy=policy,
            reference_sidechain_packing=_reference_packing(rid),
        ),
    )
    assert result.requested_goals_fully_satisfied()
    before = source.residue_geometry(source.constitution.residue_index(rid))
    after = result.structure.residue_geometry(
        result.structure.constitution.residue_index(rid)
    )
    for name, geometry in before.atoms_by_name.items():
        assert after.atom_geometry(name) == geometry

    truth = native.residue_geometry(native.constitution.residue_index(rid))
    assert (
        after.atom_geometry(target.atom_name).distance_to(
            truth.atom_geometry(target.atom_name)
        )
        < 0.15
    )
    assert result.validation_report is not None
    assert not any(
        bond.residue_id == rid
        and target.atom_name in (bond.atom_name_1, bond.atom_name_2)
        for bond in result.validation_report.heavy_geometry.bond_length_outliers
    )


def test_soft_bond_outlier_does_not_justify_clashing_ring_rebuild() -> None:
    rid = ResidueId("A", 22)
    target = AtomRef(rid, "CG")
    # Mask the entire ring so neither proposal moves an observed atom.
    ring = tuple(
        AtomRef(rid, name) for name in ("CG", "CD1", "CE1", "CZ", "CD2", "CE2")
    )
    source = _mask(read_structure(_FIXTURES / "corpus/pdb1bpi.ent"), *ring)

    def clashes_at_cg(reference: PackingSpec | None) -> bool:
        result = process_structure(
            source,
            requested_goals=(_GOAL,),
            transform_requests=WorkflowTransformRequests(
                orphan_fragment_policy=OrphanFragmentPolicy.REBUILD,
                reference_sidechain_packing=reference,
            ),
        )
        assert result.requested_goals_fully_satisfied()
        clashes = detect_clashes_involving_residues(
            result.structure,
            residue_ids=frozenset({rid}),
            component_library=build_default_component_library(),
            policy=ClashPolicy(include_ligands=True),
        )
        return any(
            target
            in (
                AtomRef(clash.left_residue_id, clash.left_atom_name),
                AtomRef(clash.right_residue_id, clash.right_atom_name),
            )
            for clash in clashes.clashes
        )

    assert clashes_at_cg(None)
    assert not clashes_at_cg(_reference_packing(rid))


def test_soft_bond_outlier_does_not_justify_flipping_an_observed_amide() -> None:
    rid = ResidueId("A", 31)
    source = _mask(read_structure(_FIXTURES / "corpus/pdb1bpi.ent"), AtomRef(rid, "CD"))
    result = process_structure(
        source,
        requested_goals=(_GOAL,),
        transform_requests=WorkflowTransformRequests(
            orphan_fragment_policy=OrphanFragmentPolicy.REBUILD,
            reference_sidechain_packing=_reference_packing(rid),
        ),
    )
    assert result.requested_goals_fully_satisfied()
    before = source.residue_geometry(source.constitution.residue_index(rid))
    after = result.structure.residue_geometry(
        result.structure.constitution.residue_index(rid)
    )
    for name in ("OE1", "NE2"):
        assert after.atom_geometry(name).distance_to(before.atom_geometry(name)) < 0.4
    assert result.validation_report is not None
    assert any(
        bond.residue_id == rid and {bond.atom_name_1, bond.atom_name_2} == {"CG", "CD"}
        for bond in result.validation_report.heavy_geometry.bond_length_outliers
    )


def test_rigid_placement_cannot_bridge_incompatible_retained_atoms() -> None:
    rid = ResidueId("A", 10)
    source = _mask(read_structure(_FIXTURES / "corpus/pdb1lnw.ent"), AtomRef(rid, "SE"))
    result = repair_heavy_atoms(
        source,
        target_residue_ids=frozenset({rid}),
        orphan_fragment_policy=OrphanFragmentPolicy.SALVAGE_WHEN_SAFE,
        augment_c_terminal_oxt=False,
    )
    assert source.residue_geometry(source.constitution.residue_index(rid)) == (
        result.structure.residue_geometry(
            result.structure.constitution.residue_index(rid)
        )
    )
    assert any(
        issue.kind is ValidationIssueKind.GEOMETRY_PLACEMENT_SKIPPED
        and issue.atom_names == ("SE",)
        for issue in result.issues
    )


@pytest.mark.parametrize(
    ("position", "accepted"),
    [
        (Vec3(22.506, 20.220, 2.955), True),  # Deposited SE.
        (Vec3(22.980, 20.220, 2.955), False),  # 2.25 and 1.60 A; angles intact.
        (Vec3(22.500, 19.040, 1.120), False),  # 58-degree CB-CG-SE; lengths intact.
    ],
)
def test_reference_join_without_esds_checks_lengths_and_angles(
    position: Vec3, accepted: bool
) -> None:
    native = read_structure(_FIXTURES / "corpus/pdb1lnw.ent")
    rid = ResidueId("A", 10)
    source = _mask(native, AtomRef(rid, "SE"))
    geometry = native.residue_geometry(native.constitution.residue_index(rid))
    trial = geometry.with_atom_geometry(
        "SE", geometry.atom_geometry("SE").with_position(position)
    )
    result = repair_heavy_atoms(
        source,
        reference_structure=native.with_updated_residue_geometries(((rid, trial),)),
        target_residue_ids=frozenset({rid}),
        orphan_fragment_policy=OrphanFragmentPolicy.SALVAGE_WHEN_SAFE,
        augment_c_terminal_oxt=False,
    )
    after = result.structure.residue_geometry(
        result.structure.constitution.residue_index(rid)
    )
    if accepted:
        assert after.atom_geometry("SE").position == position
    else:
        assert after == source.residue_geometry(source.constitution.residue_index(rid))


def test_incompatible_join_keeps_the_fragment_and_an_independent_repair() -> None:
    refused = AtomRef(ResidueId("A", 34), "CD")
    independent = AtomRef(ResidueId("A", 39), "CG")
    source = _mask(read_structure(_UBIQUITIN), refused, independent)
    result = process_structure(
        source,
        requested_goals=(_GOAL,),
        transform_requests=WorkflowTransformRequests(
            orphan_fragment_policy=OrphanFragmentPolicy.PRESERVE
        ),
    )

    assert not result.requested_goals_fully_satisfied()
    assert result.structure.constitution.resolve_atom_index(refused) is None
    assert result.structure.constitution.resolve_atom_index(independent) is not None
    rid = refused.residue_id
    assert source.residue_geometry(source.constitution.residue_index(rid)) == (
        result.structure.residue_geometry(
            result.structure.constitution.residue_index(rid)
        )
    )
    assert any(
        issue.kind is ValidationIssueKind.GEOMETRY_PLACEMENT_SKIPPED
        and rid in issue.scope.residue_ids
        and refused.atom_name in issue.atom_names
        for issue in result.issues
    )
    assert not any(
        event.kind is RepairEventKind.HEAVY_ATOMS_ADDED and event.residue_id == rid
        for event in result.repairs
    )
