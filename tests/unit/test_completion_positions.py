"""Check field and position evidence across successive completion steps."""

from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import gemmi
import numpy as np
import pytest

from protrepair.chemistry import build_default_component_library
from protrepair.chemistry.polar_contacts import PolarContactChemistry
from protrepair.geometry import RigidTransform, Vec3
from protrepair.io import FileFormat, read_structure_string
from protrepair.io.atom_declarations import FieldGap
from protrepair.io.gemmi_ingress import read_with_atom_declarations
from protrepair.io.ingress_policy import StructureNormalizationPolicy
from protrepair.scope import AbsentResidueSpanScope
from protrepair.structure import AtomRef, ProteinStructure, ResidueId
from protrepair.structure.bound_peptide_ports import BoundPeptidePorts
from protrepair.structure.geometry import AtomGeometry, InputFrame
from protrepair.structure.positions import ResiduePositions
from protrepair.transformer.completion.backbone_rebuild import (
    rebuild_selected_backbones,
)
from protrepair.transformer.completion.heavy.core import repair_heavy_atoms_core
from protrepair.transformer.completion.hydrogen import add_hydrogens
from protrepair.transformer.completion.policies import OrphanFragmentPolicy
from protrepair.transformer.completion.shared.domain import CompletionResiduePayload
from protrepair.transformer.completion.shared.peptide_attachment import (
    RetainedHydrogenConstraints,
    prepared_hydrogen_frames,
)
from protrepair.transformer.completion.span_reconstruction import (
    SpanReconstructionFailure,
    reconstruct_donor_span,
)
from protrepair.transformer.completion.terminal.cap_placement import PeptideCapPlacement
from protrepair.transformer.completion.terminal.cap_sequence import (
    qualified_peptide_neighbors,
)
from protrepair.transformer.continuous.binding import ManualContinuousRelaxationBinding
from protrepair.transformer.continuous.settings import ContinuousRelaxationForceField
from protrepair.transformer.refinement.acceptance import frame_refusal
from protrepair.transformer.refinement.directive import RepairLocalRefinementDirective
from protrepair.transformer.refinement.repair_stage import (
    apply_local_refinement_prerequisites,
)
from protrepair.transformer.result import TransformationResult

_ILE = ResidueId("A", 3)
_TIP = AtomRef(_ILE, "CD1")
_ZERO = AtomRef(_ILE, "CG2")
_HA = AtomRef(_ILE, "HA")
_UBIQUITIN = Path(__file__).parents[1] / "fixtures/pdb/span-reconstruction/1ubq.pdb"


def _geometry(structure: ProteinStructure, ref: AtomRef) -> AtomGeometry:
    return structure.geometry.atom_geometry(structure.constitution.atom_index(ref))


def _excerpt(*, zero_first: bool = False, masked: str | None = "CD1") -> str:
    rows = []
    for row in _UBIQUITIN.read_text().splitlines():
        if not row.startswith("ATOM") or int(row[22:26]) > 5:
            continue
        if int(row[22:26]) == 3:
            name = row[12:16].strip()
            if name == masked:
                continue
            if name == "CG2":
                row = row[:54] + "  0.00 46.00" + row[66:]
                if zero_first:
                    rows.insert(
                        next(i for i, line in enumerate(rows) if int(line[22:26]) == 3),
                        row,
                    )
                    continue
        rows.append(row)
    return "\n".join((*rows, "END", ""))


@pytest.mark.parametrize("separate", (True, False))
def test_completion_keeps_new_fields_unspecified_in_either_row_order(
    separate: bool,
) -> None:
    additions = (_TIP, _HA, AtomRef(ResidueId("A", 5), "OXT"))
    products = []
    for first in (False, True):
        text = _excerpt(zero_first=first)
        source = read_structure_string(text, FileFormat.PDB)
        start = repair_heavy_atoms_core(source).structure if separate else source
        result = add_hydrogens(start, prepare_heavy_atoms=not separate).structure
        if separate:
            assert _geometry(result, _TIP) == _geometry(start, _TIP)
        for ref in (_ZERO, AtomRef(_ILE, "N")):
            assert _geometry(result, ref) == _geometry(source, ref)
        added = {}
        for ref in additions:
            atom = result.geometry.atom_geometry(result.constitution.atom_index(ref))
            assert (atom.occupancy, atom.b_factor, atom.altloc) == (None, None, None)
            added[ref] = atom
        products.append(added)
    assert products[0] == products[1]


def test_omission_receipt_does_not_bind_a_rebuilt_atom_of_the_same_name() -> None:
    source, table = read_with_atom_declarations(
        _excerpt(zero_first=True, masked=None),
        FileFormat.PDB,
        policy=StructureNormalizationPolicy(
            omit_zero_occupancy_sidechain_heavy_atoms=True
        ),
    )
    assert table.before_omissions[_ZERO].occupancy_is_zero is True
    assert source.constitution.resolve_atom_index(_ZERO) is None
    heavy = repair_heavy_atoms_core(source).structure
    for step in (heavy, add_hydrogens(heavy, prepare_heavy_atoms=False).structure):
        rebuilt = _geometry(step, _ZERO)
        assert rebuilt.occupancy is None and rebuilt.b_factor is None
        assert _geometry(step, _TIP) == _geometry(source, _TIP)


@pytest.mark.parametrize(
    ("occupancy", "b_factor", "expected_occ", "expected_b"),
    [
        ("?", "20", None, Decimal(20)),
        ("1", "?", 1.0, FieldGap.UNKNOWN),
        (".", ".", None, FieldGap.INAPPLICABLE),
    ],
)
def test_rename_carries_reader_uncertainty_per_field_through_both_steps(
    occupancy: str,
    b_factor: str,
    expected_occ: float | None,
    expected_b: Decimal | FieldGap,
) -> None:
    raw = gemmi.read_pdb_string(_excerpt(masked=None).replace(" CD1 ILE", " CD  ILE"))
    raw.setup_entities()
    doc = raw.make_mmcif_document()
    block = doc.sole_block()
    index = list(block.find_values("_atom_site.label_atom_id")).index("CD")
    block.find_values("_atom_site.occupancy")[index] = occupancy
    block.find_values("_atom_site.B_iso_or_equiv")[index] = b_factor
    block.find_values("_atom_site.label_alt_id")[index] = "?"
    source, table = read_with_atom_declarations(doc.as_string(), FileFormat.MMCIF)
    ref = AtomRef(_ILE, "CD")
    assert table[ref].b_factor == expected_b
    assert table[ref].altloc is FieldGap.UNKNOWN
    old = _geometry(source, ref)
    heavy = repair_heavy_atoms_core(source).structure
    final = add_hydrogens(heavy, prepare_heavy_atoms=False).structure
    assert _geometry(heavy, _TIP) == _geometry(final, _TIP) == old
    assert old.occupancy == expected_occ


def _duplicate_tip(
    left: str, right: str, *, spelling: str = "CD", reverse: bool = False
) -> str:
    raw = gemmi.read_pdb_string(_excerpt(masked=None).replace(" CD1 ILE", " CD  ILE"))
    raw.setup_entities()
    doc = raw.make_mmcif_document()
    block = doc.sole_block()
    sites = block.find_mmcif_category("_atom_site.")
    tags = list(sites.tags)
    index = list(block.find_values("_atom_site.label_atom_id")).index("CD")
    occupancy = tags.index("_atom_site.occupancy")
    duplicate = list(sites[index])
    duplicate[tags.index("_atom_site.id")] = "200"
    duplicate[tags.index("_atom_site.label_atom_id")] = spelling
    duplicate[occupancy] = right
    sites[index][occupancy] = left
    sites.append_row(duplicate)
    sites.move_row(len(sites) - 1, index if reverse else index + 1)
    return doc.as_string()


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("?", ".", None),
        ("?", "1", 1.0),
        ("0.9999999999", "1", 1.0),
    ],
)
def test_reader_fill_requires_agreement_on_absence_before_consensus(
    left: str, right: str, expected: float | None
) -> None:
    for flip in (False, True):
        text = _duplicate_tip(left, right, reverse=flip)
        source, table = read_with_atom_declarations(text, FileFormat.MMCIF)
        declaration = table[AtomRef(_ILE, "CD")]
        assert len(declaration.candidates) == 2
        assert declaration.occupancy is FieldGap.AMBIGUOUS
        product = add_hydrogens(source).structure
        assert _geometry(product, _TIP).occupancy == expected


@pytest.mark.parametrize("spelling", ("CD", "' CD '"))
def test_renamed_site_keeps_discarded_records_outside_its_candidates(
    spelling: str,
) -> None:
    outcomes = []
    for other in ("0.43", "0"):
        text = _duplicate_tip("1", other, spelling=spelling)
        source, table = read_with_atom_declarations(text, FileFormat.MMCIF)
        declaration = table[AtomRef(_ILE, "CD")]
        (selected,) = declaration.candidates
        assert selected.occupancy == 1
        group = table.population.groups[declaration.identity]
        assert {item.occupancy for item in group} == {Decimal(1), Decimal(other)}
        outcomes.append(add_hydrogens(source))
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize("token", ("  1.00", "  0.00", "      "))
@pytest.mark.parametrize("block_frame", (False, True))
def test_attachment_retry_depends_on_frame_support_not_first_row(
    token: str,
    block_frame: bool,
) -> None:
    fixture = (
        Path(__file__).parents[1] / "fixtures/pdb/linked-caps/openmm-populated.pdb"
    )
    rows = []
    for line in fixture.read_text().splitlines():
        if not line.startswith("ATOM") or line[12:16].strip() == "CB":
            continue
        if int(line[22:26]) == 3:
            if line[12:16].strip() == "N":
                line = line[:54] + token + line[60:]
            elif block_frame and line[12:16].strip() == "CA":
                line = line[:54] + "  0.00" + line[60:]
        rows.append(line)
    source = read_structure_string("\n".join((*rows, "END", "")), FileFormat.PDB)
    result = add_hydrogens(source).structure
    ala = ResidueId("A", 3)
    n = AtomRef(ala, "N")
    assert _geometry(source, n) == _geometry(result, n)
    # Rebuilding HA requires both HA-CA-CB and HA-CA-N. A blank field
    # does not exclude the held N; an unfitted explicit zero does.
    placed = result.constitution.resolve_atom_index(AtomRef(ala, "CB")) is not None
    assert placed == (not block_frame and token != "  0.00")
    hb = AtomRef(ala, "HB1")
    if placed:
        assert _geometry(result, hb).same_fields(_geometry(source, hb))
    else:
        assert _geometry(result, hb) == _geometry(source, hb)


def test_salvage_transports_one_fragment_while_refitting_another_site() -> None:
    source = read_structure_string(_excerpt(masked="CB"), FileFormat.PDB)
    product = add_hydrogens(
        source, orphan_fragment_policy=OrphanFragmentPolicy.SALVAGE_WHEN_SAFE
    ).structure
    tip = _geometry(product, _TIP)
    assert isinstance(tip.position_basis, InputFrame)
    assert tip.position_basis == _geometry(product, AtomRef(_ILE, "CG1")).position_basis
    assert tip.same_fields(_geometry(source, _TIP))
    refit = _geometry(product, _ZERO)
    assert refit.position_basis == "placed" and refit.occupancy == 0
    assert _geometry(product, AtomRef(_ILE, "CB")).occupancy is None


def _prepare(
    number: int,
    token: str,
    *,
    oxygen_first: bool = False,
    retained_ha: bool = False,
    cif_occupancies: dict[str, str] | None = None,
) -> tuple[ProteinStructure, ProteinStructure, frozenset[AtomRef]]:
    fixture = Path(__file__).parents[1] / "fixtures/pdb/1aho.pdb"
    rows = []
    for row in fixture.read_text().splitlines():
        if not row.startswith("ATOM  ") or abs(int(row[22:26]) - number) > 2:
            continue
        if int(row[22:26]) == number:
            name = row[12:16].strip()
            if name == "HA" and retained_ha:
                row = row[:30] + "   6.400  -3.350   0.060" + row[54:]
            elif name not in {"N", "CA", "C", "O", "CB", "HB2", "HB3"}:
                continue
            occ = {"HB3": token, "O": "0.00", "HA": "0.00"}.get(name, "1.00")
            row = row[:54] + f"{occ:>6} 10.00" + row[66:]
            if oxygen_first and name == "O":
                rows.insert(
                    next(i for i, r in enumerate(rows) if int(r[22:26]) == number), row
                )
                continue
        rows.append(row)
    text = "\n".join((*rows, "END", ""))
    file_format = FileFormat.PDB
    if cif_occupancies is not None:
        raw = gemmi.read_pdb_string(text)
        raw.setup_entities()
        doc = raw.make_mmcif_document()
        block = doc.sole_block()
        occupancy = block.find_values("_atom_site.occupancy")
        for i, (seq, name) in enumerate(
            block.find("_atom_site.", ["auth_seq_id", "label_atom_id"])
        ):
            if int(seq) == number and name in cif_occupancies:
                occupancy[i] = cif_occupancies[name]
        text, file_format = doc.as_string(), FileFormat.MMCIF
    request = RepairLocalRefinementDirective.from_residue_ids(
        (ResidueId("A", number),),
        binding=ManualContinuousRelaxationBinding(ContinuousRelaxationForceField.UFF),
    )
    source = read_structure_string(text, file_format)
    live, _, moved = apply_local_refinement_prerequisites(
        TransformationResult(source, (), ()),
        local_refinement=request,
        component_library=build_default_component_library(),
        allow_retained_non_polymer_rdkit_fallback=True,
        retained_non_polymer_chemistry_evidence=(),
    )
    return source, live.structure, moved


@pytest.mark.parametrize("number", (8, 32))
@pytest.mark.parametrize("token", ("0.00", "1.00"))
def test_reselect_fitted_branch_without_manufacturing_occupancy(
    number: int, token: str
) -> None:
    rid = ResidueId("A", number)
    cg = AtomRef(rid, "CG")
    hb = AtomRef(rid, "HB3")
    poses = []
    for first in (False, True):
        original, s, moved = _prepare(number, token, oxygen_first=first)
        assert moved == ({hb} if token == "0.00" else set())
        assert s.geometry.atom_geometry(s.constitution.atom_index(cg)).occupancy is None
        poses.append(
            {
                s.constitution.atom_site_at(i).name: s.geometry.position(i)
                for i in s.constitution.atom_indices_for_residue(rid)
            }
        )
        for i in original.constitution.atom_indices_for_residue(rid):
            ref = original.constitution.atom_ref_at(i)
            if ref == hb and token == "0.00":
                continue
            assert s.geometry.atom_geometry(s.constitution.atom_index(ref)) == (
                original.geometry.atom_geometry(i)
            )
    assert poses[0] == poses[1]


@pytest.mark.parametrize("token", ("1e-60", "", "0.bad"))
@pytest.mark.parametrize("retained_ha", (False, True))
def test_other_placeholder_cannot_authorize_a_numeric_zero(
    token: str, retained_ha: bool
) -> None:
    source, product, moved = _prepare(8, token, retained_ha=retained_ha)
    hb = AtomRef(ResidueId("A", 8), "HB3")
    assert hb not in moved
    assert _geometry(source, hb) == _geometry(product, hb)


@pytest.mark.parametrize("token", ("0.00", "1.00", "1e-60", ""))
def test_prepared_frames_keep_position_support_but_recheck_actual_angles(
    token: str,
) -> None:
    source, s, moved = _prepare(8, token, oxygen_first=True)
    rid = ResidueId("A", 8)
    original = s.residue_geometry(s.constitution.residue_index(rid))
    assert original.atom_geometry("CG").occupancy is None
    frames = prepared_hydrogen_frames(
        source, s, build_default_component_library(), moved
    )
    (bound,) = frames
    assert bound.modeled == ({"HB3"} if token == "0.00" else set())
    assert frame_refusal(s, frames) is None

    # Putting CG on the CB-HB2 ray must still fail the actual angle check.
    cg = original.atom_geometry("CG").with_position(original.position("HB2"))
    distorted = s.with_updated_residue_geometries(
        [(rid, original.with_atom_geometry("CG", cg))]
    )
    assert frame_refusal(distorted, frames) is not None


@pytest.mark.parametrize("name", ("CB", "HB2"))
@pytest.mark.parametrize("token", ("?", ".", "1e-60", "1"))
def test_direction_requires_both_positive_declarations(name: str, token: str) -> None:
    # Only HB2 can supply a direction. HB3 must still pass the final angle check.
    source, product, _ = _prepare(8, "1.00", cif_occupancies={"HB3": "?", name: token})
    rid = ResidueId("A", 8)
    cg = AtomRef(rid, "CG")
    for h in ("HB2", "HB3"):
        ref = AtomRef(rid, h)
        assert _geometry(source, ref) == _geometry(product, ref)
    placed = product.constitution.resolve_atom_site(cg) is not None
    assert placed == (token in ("1e-60", "1"))


@pytest.mark.parametrize("token", ("?", ".", "1e-60", "1"))
def test_joint_fit_does_not_take_its_direction_from_the_placeholder(token: str) -> None:
    source, product, moved = _prepare(8, "0.00", cif_occupancies={"HB2": token})
    rid = ResidueId("A", 8)
    hb = AtomRef(rid, "HB3")
    assert ResiduePositions(source, rid).read("HB3").source_placeholder()
    assert moved == ({hb} if token in ("1e-60", "1") else set())
    assert ResiduePositions(product, rid).read("HB3").source_placeholder() == (
        hb not in moved
    )


@pytest.mark.parametrize("refitted", ("CB", "HB2"))
def test_refit_at_input_xyz_keeps_the_angle_but_not_the_direction(
    refitted: str,
) -> None:
    source, placed, _ = _prepare(8, "1.00")
    rid = ResidueId("A", 8)
    lib = build_default_component_library()
    geometry = source.residue_geometry(source.constitution.residue_index(rid))
    atom = geometry.atom_geometry(refitted)
    refit = source.with_updated_residue_geometries(
        [
            (
                rid,
                geometry.with_atom_geometry(
                    refitted, atom.with_position(atom.position)
                ),
            )
        ]
    )
    copied = source.with_updated_residue_geometries(
        [(rid, geometry.with_atom_geometry(refitted, replace(atom)))]
    )
    assert copied == source
    assert tuple(source.geometry.iter_positions()) == tuple(
        refit.geometry.iter_positions()
    )
    assert source != refit
    for carrier, guides in ((source, True), (copied, True), (refit, False)):
        (bound,) = prepared_hydrogen_frames(carrier, placed, lib, frozenset())
        (frame,) = bound.constraints.frames
        assert ("HB2" in bound.constraints.direction_names(frame)) is guides
        assert bound.conflict(placed) is None


def test_direction_follows_the_observation_frame_not_numeric_equality() -> None:
    base, _, _ = _prepare(8, "1.00")
    rid = ResidueId("A", 8)
    cb, hb = AtomRef(rid, "CB"), AtomRef(rid, "HB2")
    identity = (Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1))
    quarter = (Vec3(0, 1, 0), Vec3(-1, 0, 0), Vec3(0, 0, 1))
    both = (cb, hb)
    zero = Vec3(0, 0, 0)

    def move(
        source: ProteinStructure,
        refs: tuple[AtomRef, ...],
        translation: Vec3 | None,
        *,
        turn: bool = False,
    ) -> ProteinStructure:
        geometry = source.residue_geometry(source.constitution.residue_index(rid))
        for ref in refs:
            i = source.constitution.atom_index(ref)
            atom = source.constitution.atom_site_at(i)
            new = source.geometry.atom_geometry(i)
            if translation is None:
                new = new.with_position(new.position)
            else:
                new = new.transported(
                    RigidTransform(
                        np.stack(
                            [row.to_array() for row in (quarter if turn else identity)]
                        ),
                        np.zeros(3),
                        translation.to_array(),
                    )
                )
            geometry = geometry.with_atom_geometry(atom.name, new)
        return source.with_updated_residue_geometries([(rid, geometry)])

    def supported(snapshot: ProteinStructure) -> bool:
        points = ResiduePositions(snapshot, rid)
        return points.read("CB").shares_observed_direction(points.read("HB2"))

    dx, dy = Vec3(1, 0, 0), Vec3(0, 1, 0)
    assert supported(move(base, (hb,), zero))
    shifted = move(base, both, dx)
    assert supported(shifted)
    assert supported(move(shifted, both, zero, turn=True))
    assert not supported(move(shifted, (hb,), zero, turn=True))
    back = move(shifted, both, Vec3(-1, 0, 0))
    assert _geometry(back, hb).position_basis == _geometry(base, hb).position_basis

    # Translate along X, then rotate: the first shift is now along Y.
    split = move(move(base, (cb,), dx), (cb,), zero, turn=True)
    assert not supported(split)
    assert not supported(move(split, (hb,), dx, turn=True))
    assert supported(move(split, (hb,), dy, turn=True))
    for ref in both:
        refit = move(base, (ref,), None)
        assert not supported(refit)
        assert not supported(move(refit, both, dx))

    hb3 = AtomRef(rid, "HB3")
    source, _, _ = _prepare(8, "0.00")
    transported = move(source, (*both, hb3), dx)
    assert ResiduePositions(transported, rid).read("HB3").source_placeholder()
    refitted = move(transported, (hb3,), None)
    assert not ResiduePositions(refitted, rid).read("HB3").source_placeholder()


def test_fitted_distal_group_needs_a_path_to_the_retained_scaffold() -> None:
    source, full, _ = _prepare(32, "1.00", oxygen_first=True)
    lib = build_default_component_library()
    rid = ResidueId("A", 32)
    before = CompletionResiduePayload.from_structure(source, rid)
    original = before.without_atom_sites(("CB",))
    branch = frozenset({"CB", "CG", "CD", "OE1", "OE2"})
    # CD still has both oxygens when CG is absent. Checking each degree is insufficient.
    for missing in (frozenset(), frozenset({"CG"})):
        pose = full.without_atom_refs({AtomRef(rid, n) for n in missing})
        residue = CompletionResiduePayload.from_structure(pose, rid)
        constraints = RetainedHydrogenConstraints.bind(
            lib.require(residue.component_id),
            original,
            residue,
            PolarContactChemistry(pose.constitution, pose.topology, lib),
            branch - missing,
            source=source,
        )
        assert (constraints.conflict(residue) is not None) == bool(missing)
        if not missing:
            assert (
                constraints.conflict(residue.without_atom_sites(("OE1",))) is not None
            )


def _fit_input(
    window: range,
    target: int,
    *,
    zero: str | None = None,
    first: bool = False,
    omit: tuple[str, ...] = (),
    gap: tuple[int, ...] = (),
    header: str = "",
) -> ProteinStructure:
    rows = [header] if header else []
    atoms: dict[int, list[str]] = {n: [] for n in window}
    for row in _UBIQUITIN.read_text().splitlines():
        if not row.startswith("ATOM  ") or (n := int(row[22:26])) not in window:
            continue
        name = row[12:16].strip()
        if n == target and name in omit:
            continue
        if n in gap or (n == target and name == zero):
            row = row[:54] + "  0.00" + row[60:]
        if first and n == target and name == zero:
            atoms[n].insert(0, row)
        else:
            atoms[n].append(row)
    for block in atoms.values():
        rows.extend(block)
    return read_structure_string(
        "\n".join((*rows, "END", "")),
        FileFormat.PDB,
        policy=StructureNormalizationPolicy(
            omit_consecutive_zero_occupancy_polymer_residues=bool(gap)
        ),
    )


def _heavy(source: ProteinStructure, target: int) -> ProteinStructure:
    return repair_heavy_atoms_core(
        source, target_residue_ids=frozenset((ResidueId("A", target),))
    ).structure


@pytest.mark.parametrize("supplied", (False, True))
def test_proline_cap_requires_an_independent_ring_anchor(
    supplied: bool,
) -> None:
    port = AtomRef(ResidueId("A", 37), "N")
    library = build_default_component_library()
    for first in (False, True):
        parent = _fit_input(
            range(37, 40),
            37,
            zero="CD" if supplied else "O",
            first=first,
            omit=() if supplied else ("CD",),
            header="SEQRES   1 A    4  ILE PRO PRO ASP",
        )
        heavy = _heavy(parent, 37)
        cd = _geometry(heavy, AtomRef(port.residue_id, "CD"))
        assert cd.occupancy == (0.0 if supplied else None)
        ports = BoundPeptidePorts.bind(
            parent,
            only=(port,),
            qualified_gap_ports=qualified_peptide_neighbors(parent),
        )
        cap = PeptideCapPlacement.execute(
            ports, heavy, port, ports.cap_ids[port], library
        )
        assert cap.reason == "unoccupied_anchor" and cap.structure is heavy


@pytest.mark.parametrize("first", (False, True))
@pytest.mark.parametrize("missing", ("source", "donor"))
def test_span_fit_needs_independent_anchors_on_both_sides(
    first: bool,
    missing: str,
) -> None:
    a, b, c, d = (ResidueId("A", i) for i in range(34, 38))
    scope = AbsentResidueSpanScope(a, d, (b, c))
    source, donor = (
        _heavy(
            _fit_input(
                range(34, 39),
                37,
                zero="CB" if gap else "O",
                first=first,
                omit=("CD",) if side == missing else (),
                gap=gap,
            ),
            37,
        )
        for side, gap in (("source", (35, 36)), ("donor", ()))
    )
    trial = reconstruct_donor_span(
        source,
        scope=scope,
        donor_structure=donor,
        donor_residue_ids=(b, c),
        donor_preceding_residue_id=a,
        donor_following_residue_id=d,
    )
    assert isinstance(trial, SpanReconstructionFailure)


def test_reconstructed_sidechain_is_not_donor_evidence() -> None:
    a, b, c, d, e = (ResidueId("A", i) for i in range(3, 8))
    source = _fit_input(range(3, 9), 5, gap=(4, 5, 6))
    donor = _heavy(_fit_input(range(3, 9), 5, omit=("CG1",)), 5)
    result = reconstruct_donor_span(
        source,
        scope=AbsentResidueSpanScope(a, e, (b, c, d)),
        donor_structure=donor,
        donor_residue_ids=(b, c, d),
        donor_preceding_residue_id=a,
        donor_following_residue_id=e,
    )
    assert isinstance(result, SpanReconstructionFailure)


def _with_h(source: ProteinStructure, target: int) -> ProteinStructure:
    return add_hydrogens(
        _heavy(source, target),
        prepare_heavy_atoms=False,
        target_residue_ids=frozenset((ResidueId("A", target),)),
    ).structure


def test_backbone_rebuild_keeps_a_generated_ha_in_either_row_order() -> None:
    ca = AtomRef(ResidueId("A", 5), "CA")
    ha = AtomRef(ca.residue_id, "HA")
    fits = []
    for first in (False, True):
        heavy = _heavy(
            _fit_input(
                range(3, 14), 5, zero="CA", first=first, omit=("CB", "CG1", "CG2")
            ),
            5,
        )
        with_h = _with_h(_fit_input(range(3, 14), 5, zero="CA", first=first), 5)
        lib = build_default_component_library()
        rebuilt, _ = rebuild_selected_backbones(heavy, lib)
        checked, _ = rebuild_selected_backbones(with_h, lib)
        assert _geometry(rebuilt.structure, ca) != _geometry(heavy, ca)
        assert _geometry(checked.structure, ca) != _geometry(with_h, ca)
        assert _geometry(checked.structure, ha) == _geometry(with_h, ha)
        fits.append(
            (_geometry(rebuilt.structure, ca), _geometry(checked.structure, ha))
        )
    assert fits[0] == fits[1]


@pytest.mark.parametrize("name", ("CB", "NZ", "HA"))
def test_leaving_a_site_out_of_the_fit_keeps_its_physical_checks(name: str) -> None:
    rid = ResidueId("A", 6)
    source = _fit_input(
        range(3, 14),
        6,
        zero="CA",
        first=True,
        omit=() if name == "HA" else ("CB", "CG", "CD", "CE", "NZ"),
    )
    structure = _with_h(source, 6) if name == "HA" else _heavy(source, 6)
    lib = build_default_component_library()
    ca = AtomRef(rid, "CA")
    fitted, _ = rebuild_selected_backbones(structure, lib)
    assert _geometry(fitted.structure, ca) != _geometry(structure, ca)
    g = structure.residue_geometry(structure.constitution.residue_index(rid))
    # Break the CA-CB bond, force a distal clash or invalidate the retained H.
    target = {"CB": "N", "NZ": "CA", "HA": "CB"}[name]
    atom = g.atom_geometry(name).with_position(g.position(target))
    moved = structure.with_updated_residue_geometries(
        [(rid, g.with_atom_geometry(name, atom))]
    )
    rejected, _ = rebuild_selected_backbones(moved, lib)
    assert rejected.issues
    assert _geometry(rejected.structure, ca) == _geometry(moved, ca)
