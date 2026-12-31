"""Zero-occupancy ingress applies only to declared source positions."""

from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType

import gemmi
import pytest

from protrepair import process_structure
from protrepair.errors import StructureNormalizationError
from protrepair.io import read_structure_string, write_structure_string
from protrepair.io.atom_declarations import DeclarationCapture, FieldGap
from protrepair.io.gemmi_ingress import (
    read_structure_string_with_policy,
    read_with_atom_declarations,
)
from protrepair.io.ingress_policy import (
    LigandHandling,
    MutationPolicy,
    OccupancyPolicy,
    StructureNormalizationPolicy,
)
from protrepair.io.structure_ingress import (
    apply_structure_normalization_policy,
    normalize_raw_structure,
)
from protrepair.io.zero_occupancy import declarations_after_omissions
from protrepair.scope import WholeStructureScope
from protrepair.state import SidechainHeavyAtomCompletenessState
from protrepair.structure import AtomRef, FileFormat, ResidueId, StructureIngress
from protrepair.transformer.completion.heavy.core import repair_heavy_atoms_core
from protrepair.workflow.contracts import (
    StructureIngressOptions,
    requested_process_goal,
)

LYS = ResidueId("A", 1)
NZ = AtomRef(LYS, "NZ")
OMIT_ZEROS = StructureNormalizationPolicy(
    omit_zero_occupancy_sidechain_heavy_atoms=True
)
LYS_POSITIONS = MappingProxyType(
    {
        "N": (0.0, 0.0, 0.0),
        "CA": (1.458, 0.0, 0.0),
        "C": (2.0, 1.4, 0.0),
        "O": (3.2, 1.6, 0.0),
        "CB": (1.95, -0.8, -1.2),
        "CG": (3.4, -1.0, -1.25),
        "CD": (3.9, -2.0, -2.3),
        "CE": (5.4, -2.0, -2.4),
        "NZ": (35.0, 18.0, -7.0),
    }
)


def _pdb_atom(
    name: str,
    position: tuple[float, float, float],
    *,
    serial: int,
    occupancy: str = "1.00",
    component: str = "LYS",
    chain: str = "A",
    residue_number: int = 1,
    altloc: str = " ",
    element: str | None = None,
    charge: str = "",
    record: str = "ATOM",
) -> str:
    x, y, z = position
    symbol = name[0] if element is None else element
    return (
        f"{record:<6}{serial:5d} {name:^4}{altloc}{component:>3} "
        f"{chain}{residue_number:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
        f"{occupancy:>6}{24.0:6.2f}          {symbol:>2}{charge:>2}"
    )


def _lys_atoms(occupancies: dict[str, str]) -> list[str]:
    return [
        _pdb_atom(
            name, position, serial=serial, occupancy=occupancies.get(name, "1.00")
        )
        for serial, (name, position) in enumerate(LYS_POSITIONS.items(), start=1)
    ]


def _pdb(lines: list[str]) -> str:
    return "\n".join((*lines, "END", ""))


def _lys_mmcif(occupancy: str | None) -> str:
    raw = gemmi.read_pdb_string(_pdb(_lys_atoms({})))
    raw.setup_entities()
    document = raw.make_mmcif_document()
    block = document.sole_block()
    values = block.find_values("_atom_site.occupancy")
    if occupancy is None:
        values.erase()
    else:
        values[len(LYS_POSITIONS) - 1] = occupancy
    return document.as_string()


def _with_omissions(text: str, file_format: FileFormat = FileFormat.PDB):
    return read_structure_string(
        text,
        file_format,
        policy=OMIT_ZEROS,
    )


def test_pdb_declarations_distinguish_native_zeros_without_tightening_ingress():
    for token, expected in (
        ("", FieldGap.MISSING),
        ("0.00", Decimal(0)),
        ("1e-60", Decimal("1e-60")),
        ("0.bad", FieldGap.INVALID),
    ):
        text = _pdb(_lys_atoms({"NZ": token}))
        selected, rows = read_with_atom_declarations(text, FileFormat.PDB)
        assert selected == read_structure_string(text, FileFormat.PDB)
        assert selected.geometry.atom_geometry(
            selected.constitution.atom_index(NZ)
        ).occupancy == (0 if token else None)
        assert rows[NZ].occupancy == expected
        assert rows[NZ].altloc is None
        assert rows[NZ].b_factor == 24


def test_mmcif_declarations_distinguish_nulls_and_reader_defaults():
    for occ, b, alt, fields in (
        ("1", "20.0", ".", (Decimal(1), Decimal(20), None)),
        ("?", ".", "?", (FieldGap.UNKNOWN, FieldGap.INAPPLICABLE, FieldGap.UNKNOWN)),
        (".", "20", ".", (FieldGap.INAPPLICABLE, Decimal(20), None)),
        (None, None, ".", (FieldGap.MISSING, FieldGap.MISSING, None)),
        ("0.00(3)", "?", ".", (Decimal(0), FieldGap.UNKNOWN, None)),
        ("1e-60", "20", ".", (Decimal("1e-60"), Decimal(20), None)),
    ):
        doc = gemmi.cif.read_string(_lys_mmcif(occ))
        block = doc.sole_block()
        for name, token in (("B_iso_or_equiv", b), ("label_alt_id", alt)):
            column = block.find_values("_atom_site." + name)
            if token is None:
                column.erase()
            else:
                column[len(column) - 1] = token
        text = doc.as_string()
        selected, rows = read_with_atom_declarations(text, FileFormat.MMCIF)
        assert selected == read_structure_string(text, FileFormat.MMCIF)
        row = rows[NZ]
        assert (row.occupancy, row.b_factor, row.altloc) == fields
        carried = selected.geometry.atom_geometry(selected.constitution.atom_index(NZ))
        assert (carried.occupancy is None) == (occ in ("?", ".", None))


def test_equal_length_cif_loops_do_not_establish_atom_correspondence():
    doc = gemmi.cif.read_string(_lys_mmcif("1"))
    block = doc.sole_block()
    block.find_values("_atom_site.B_iso_or_equiv").erase()
    separate = block.init_loop("_atom_site.", ["B_iso_or_equiv"])
    separate.set_all_values([["7.4"] * len(LYS_POSITIONS)])
    text = doc.as_string()
    selected, rows = read_with_atom_declarations(text, FileFormat.MMCIF)
    assert selected == read_structure_string(text, FileFormat.MMCIF)
    assert rows[NZ].occupancy == 1
    assert rows[NZ].b_factor is FieldGap.MISSING


@pytest.mark.parametrize("joined", [False, True])
def test_only_author_names_in_the_coordinate_table_can_reassign_fields(joined):
    doc = gemmi.cif.read_string(_lys_mmcif("0.43"))
    block = doc.sole_block()
    names = list(block.find_values("_atom_site.label_atom_id"))
    n, nz = names.index("N"), names.index("NZ")
    names[n], names[nz] = names[nz], names[n]
    if joined:
        loop = block.find_loop("_atom_site.label_atom_id").get_loop()
        loop.add_columns(["_atom_site.auth_atom_id"], "?")
        column = block.find_values("_atom_site.auth_atom_id")
        for i, name in enumerate(names):
            column[i] = name
    else:
        block.init_loop("_atom_site.", ["auth_atom_id"]).set_all_values([names])
    text = doc.as_string()
    structure, table = read_with_atom_declarations(text, FileFormat.MMCIF)
    assert structure == read_structure_string(text, FileFormat.MMCIF)
    assert table[NZ].occupancy == (1 if joined else Decimal("0.43"))
    assert table[AtomRef(LYS, "N")].occupancy == (Decimal("0.43") if joined else 1)


def test_disconnected_author_names_cannot_supply_zero_occupancy():
    doc = gemmi.cif.read_string(_lys_mmcif("1e-60"))
    block = doc.sole_block()
    names = list(block.find_values("_atom_site.label_atom_id"))
    n, nz = names.index("N"), names.index("NZ")
    block.find_values("_atom_site.occupancy")[n] = "0"
    names[n], names[nz] = names[nz], names[n]
    block.init_loop("_atom_site.", ["auth_atom_id"]).set_all_values([names])
    selected = _with_omissions(doc.as_string(), FileFormat.MMCIF)
    assert selected.constitution.resolve_atom_index(NZ) is not None


@pytest.mark.parametrize("column", ["label_atom_id", "auth_atom_id"])
def test_cif_native_spelling_selects_a_record_before_normalized_duplicate_checks(
    column,
):
    doc = gemmi.cif.read_string(_lys_mmcif("0.43"))
    block = doc.sole_block()
    if column == "auth_atom_id":
        loop = block.find_loop("_atom_site.label_atom_id").get_loop()
        loop.add_columns(["_atom_site.auth_atom_id"], "?")
        auth = block.find_values("_atom_site.auth_atom_id")
        for i, name in enumerate(block.find_values("_atom_site.label_atom_id")):
            auth[i] = name
    sites = block.find_mmcif_category("_atom_site.")
    columns = list(sites.tags)
    padded = list(sites[8])
    padded[columns.index("_atom_site." + column)] = "' NZ '"
    padded[columns.index("_atom_site.occupancy")] = "0.57"
    padded[columns.index("_atom_site.Cartn_x")] = "18"
    padded[columns.index("_atom_site.id")] = "10"
    sites.append_row(padded)
    for index in (9, 8):
        if index == 8:
            sites.move_row(9, 8)
        text = doc.as_string()
        selected, table = read_with_atom_declarations(text, FileFormat.MMCIF)
        assert selected == read_structure_string(text, FileFormat.MMCIF)
        assert selected.geometry.position(selected.constitution.atom_index(NZ)).x == 18
        assert table[NZ].occupancy == Decimal("0.57")
        assert table[NZ].record_count == 2
        (record,) = table[NZ].candidates
        assert record.ordinal == index + 1
        assert not table.population.unpaired


@pytest.mark.parametrize("first", ["?", ".", "0", "1"])
@pytest.mark.parametrize("occupancy,later", [("1e-60", "0"), ("0", "1e-60")])
def test_declarations_keep_the_parsed_model_before_and_after_filtering(
    first, occupancy, later
):
    doc = gemmi.cif.read_string(_lys_mmcif(occupancy))
    block = doc.sole_block()
    sites = block.find_mmcif_category("_atom_site.")
    models = block.find_values("_atom_site.pdbx_PDB_model_num")
    for i in range(len(sites)):
        models[i] = first
    columns = list(sites.tags)
    for row in [list(site) for site in sites]:
        row[columns.index("_atom_site.pdbx_PDB_model_num")] = "2"
        serial = columns.index("_atom_site.id")
        row[serial] = str(int(row[serial]) + len(LYS_POSITIONS))
        if row[columns.index("_atom_site.label_atom_id")] == "NZ":
            row[columns.index("_atom_site.occupancy")] = later
            row[columns.index("_atom_site.B_iso_or_equiv")] = "47"
            row[columns.index("_atom_site.Cartn_x")] = "9"
        sites.append_row(row)
    text = doc.as_string()
    ordinary, table = read_with_atom_declarations(text, FileFormat.MMCIF)
    site = ordinary.geometry.atom_geometry(ordinary.constitution.atom_index(NZ))
    assert site.position.x == 35 and site.occupancy == 0
    assert table[NZ].occupancy == Decimal(occupancy)
    assert table[NZ].b_factor == 24
    (source,) = table[NZ].candidates
    assert (
        source.model_number
        == {"?": FieldGap.UNKNOWN, ".": FieldGap.INAPPLICABLE, "0": 0, "1": 1}[first]
    )
    selected, filtered = read_with_atom_declarations(
        text, FileFormat.MMCIF, policy=OMIT_ZEROS
    )
    assert selected == _with_omissions(text, FileFormat.MMCIF)
    assert (selected.constitution.resolve_atom_index(NZ) is None) == (occupancy == "0")
    assert filtered.before_omissions[NZ] == table[NZ]
    assert not filtered.population.gaps
    assert not filtered.population.unpaired


def test_interleaved_model_population_precedes_residue_selection():
    doc = gemmi.cif.read_string(_lys_mmcif("0.43"))
    models = doc.sole_block().find_values("_atom_site.pdbx_PDB_model_num")
    for i, number in enumerate(["3"] * 4 + ["1"] * 2 + ["3"] * 3):
        models[i] = number
    _, table = read_with_atom_declarations(doc.as_string(), FileFormat.MMCIF)
    assert {key.atom_ref.atom_name for key in table.population.groups} == {
        "N",
        "CA",
        "C",
        "O",
        "CD",
        "CE",
        "NZ",
    }
    assert not table.population.gaps


def test_mmcif_singleton_and_unparsed_coordinates_are_distinct_from_empty_input():
    source = gemmi.cif.read_string(_lys_mmcif("0.43"))
    sites = source.sole_block().find_mmcif_category("_atom_site.")
    singleton = gemmi.cif.Document().add_new_block("single")
    for tag, token in zip(sites.tags, sites[len(sites) - 1], strict=True):
        singleton.set_pair(tag, token)
    _, table = read_with_atom_declarations(singleton.as_string(), FileFormat.MMCIF)
    assert table[NZ].occupancy == Decimal("0.43")
    assert not table.population.gaps

    _, empty = read_with_atom_declarations("data_empty\n", FileFormat.MMCIF)
    assert not empty.rows and not empty.population.gaps
    for missing in (("label_alt_id",), ("type_symbol", "Cartn_y")):
        doc = gemmi.cif.read_string(source.as_string())
        for column in missing:
            doc.sole_block().find_values("_atom_site." + column).erase()
        text = doc.as_string()
        selected, unparsed = read_with_atom_declarations(text, FileFormat.MMCIF)
        assert selected == read_structure_string(text, FileFormat.MMCIF)
        assert not unparsed.rows
        assert unparsed.population.gaps


def test_an_empty_observation_cannot_prove_a_filter_of_another_read():
    _, empty = read_with_atom_declarations("data_empty\n", FileFormat.MMCIF)
    _, other = read_with_atom_declarations("data_other\n", FileFormat.MMCIF)
    _, populated = read_with_atom_declarations(_lys_mmcif("1"), FileFormat.MMCIF)
    assert declarations_after_omissions(empty, empty.observation) == empty
    for table in (other, populated):
        with pytest.raises(ValueError, match="same source"):
            declarations_after_omissions(table, empty.observation)


def test_unaddressable_residue_does_not_replace_the_normal_ingress_refusal():
    doc = gemmi.cif.read_string(_lys_mmcif("1"))
    doc.sole_block().find_values("_atom_site.auth_seq_id")[8] = "?"
    text = doc.as_string()
    with pytest.raises(
        StructureNormalizationError, match="without a sequence number"
    ) as refusal:
        read_structure_string(text, FileFormat.MMCIF)
    with pytest.raises(StructureNormalizationError) as compared:
        read_with_atom_declarations(text, FileFormat.MMCIF)
    assert str(compared.value) == str(refusal.value)


@pytest.mark.parametrize("component,atom", [("LIG", ""), ("", "C")])
def test_incomplete_excluded_chain_does_not_block_a_selected_atom(component, atom):
    other = _pdb_atom(
        atom,
        (2, 3, 4),
        serial=10,
        component=component,
        chain="B",
        element="C",
        record="HETATM",
    )
    text = _pdb([other, *_lys_atoms({"NZ": "0.43"})])
    policy = StructureNormalizationPolicy(selected_chain_ids=("A",))
    expected = read_structure_string(text, FileFormat.PDB, policy=policy)
    selected, table = read_with_atom_declarations(text, FileFormat.PDB, policy=policy)
    assert selected == expected
    assert table.population.gaps
    assert table[NZ].occupancy == Decimal("0.43")


def test_selected_declarations_follow_the_chosen_altloc_and_renamed_oxygen():
    lines = [line for line in _lys_atoms({}) if line[12:16].strip() not in {"NZ", "O"}]
    lines.extend(
        (
            _pdb_atom(
                "OT1", LYS_POSITIONS["O"], serial=10, occupancy="0.68", charge="1-"
            ),
            _pdb_atom("OT2", (1.4, 2.0, 0.0), serial=11, occupancy="0.70"),
        )
    )
    variants = [
        _pdb_atom("NZ", LYS_POSITIONS["NZ"], serial=12, altloc="A", occupancy="0.25"),
        _pdb_atom("NZ", LYS_POSITIONS["NZ"], serial=13, altloc="B", occupancy="0.75"),
    ]
    for order in (variants, variants[::-1]):
        for policy, label, occ in (
            (OccupancyPolicy.HIGHEST, "B", "0.75"),
            (OccupancyPolicy.LOWEST, "A", "0.25"),
        ):
            text = _pdb(lines + order)
            options = StructureNormalizationPolicy(occupancy_policy=policy)
            selected, rows = read_with_atom_declarations(
                text, FileFormat.PDB, policy=options
            )
            assert selected == read_structure_string(
                text, FileFormat.PDB, policy=options
            )
            assert (rows[NZ].altloc, rows[NZ].occupancy) == (label, Decimal(occ))
            assert {
                record.occupancy
                for identity, group in rows.population.groups.items()
                if identity.atom_ref == NZ
                for record in group
            } == {Decimal("0.25"), Decimal("0.75")}
            oxt = rows[AtomRef(LYS, "OXT")]
            assert oxt.identity.atom_ref.atom_name == "OT1"
            assert oxt.occupancy == Decimal("0.68")
            assert rows[AtomRef(LYS, "O")].occupancy == Decimal("0.70")


def test_duplicate_declarations_are_ambiguous_only_for_disagreeing_fields():
    lines = _lys_atoms({"NZ": "0.00"})
    other = _pdb_atom("NZ", LYS_POSITIONS["NZ"], serial=10, occupancy="")
    for duplicates in ([lines[-1], other], [other, lines[-1]]):
        text = _pdb(lines[:-1] + duplicates)
        selected, rows = read_with_atom_declarations(text, FileFormat.PDB)
        assert selected == read_structure_string(text, FileFormat.PDB)
        assert rows[NZ].occupancy is FieldGap.AMBIGUOUS
        assert rows[NZ].record_count == 2
        assert rows[NZ].b_factor == 24
        assert not rows.population.unpaired
        with pytest.raises(StructureNormalizationError, match="ambiguous source"):
            read_with_atom_declarations(text, FileFormat.PDB, policy=OMIT_ZEROS)


@pytest.mark.parametrize("model", ["bad", "1.0"])
def test_uncertain_model_membership_opens_only_the_possible_atom_group(model):
    doc = gemmi.cif.read_string(_lys_mmcif("0"))
    native = gemmi.make_structure_from_block(doc.sole_block())
    sites = doc.sole_block().find_mmcif_category("_atom_site.")
    columns = list(sites.tags)
    extra = list(sites[8])
    extra[columns.index("_atom_site.pdbx_PDB_model_num")] = model
    extra[columns.index("_atom_site.occupancy")] = "1"
    sites.append_row(extra)

    # Gemmi refuses this input. Exercise binding independently with the
    # ambiguous row absent from the parsed atoms.
    text = doc.as_string()
    with pytest.raises(StructureNormalizationError):
        read_with_atom_declarations(text, FileFormat.MMCIF)
    capture = DeclarationCapture()
    capture.read_mmcif(doc, native)
    assert capture.population is not None and capture.population.gaps
    assert not capture.population.unpaired
    residue = capture.by_residue[0, 0]
    assert residue[0].occupancy == 1
    assert residue[8].identity.atom_ref == NZ
    assert residue[8].occupancy is FieldGap.UNBOUND


def test_incomplete_atom_name_leaves_its_residue_open_but_not_the_whole_chain():
    first = _lys_atoms({"NZ": "0"})
    second = _pdb_atom("N", (4, 3, 2), residue_number=2, serial=10)
    native = gemmi.read_pdb_string(_pdb([*first, second]))
    unnamed = _pdb_atom("", (5, 3, 2), serial=11, element="N")
    with pytest.raises(StructureNormalizationError):
        read_structure_string(_pdb([unnamed]), FileFormat.PDB)
    capture = DeclarationCapture()
    capture.read_pdb(_pdb([*first, unnamed, second]), native)
    assert capture.population is not None and capture.population.gaps
    assert not capture.population.unpaired
    assert capture.by_residue[0, 0][8].occupancy is FieldGap.UNBOUND
    assert capture.by_residue[0, 1][0].occupancy == 1


def test_one_record_cannot_supply_two_parsed_atoms():
    lines = _lys_atoms({"NZ": "0.00"})
    native = gemmi.read_pdb_string(_pdb([*lines, lines[-1]]))
    capture = DeclarationCapture()
    capture.read_pdb(_pdb(lines), native)
    assert capture.population is not None
    assert not capture.population.gaps
    assert {key.atom for key in capture.population.unpaired} == {"NZ"}
    assert tuple(capture.population.unpaired.values()) == ((1, 2),)
    residue = capture.by_residue[0, 0]
    assert residue[0].occupancy == 1
    assert [r.occupancy for r in residue.values() if r.identity.atom_ref == NZ] == [
        FieldGap.UNBOUND,
        FieldGap.UNBOUND,
    ]


@pytest.mark.parametrize("charge", ["1+", "0+"])
def test_only_distinguishable_native_charges_separate_other_declarations(charge):
    lines = _lys_atoms({"NZ": "1e-60"})
    charged = _pdb_atom("NZ", (7, 8, 9), serial=10, occupancy="0", charge=charge)
    for pair in ([charged, lines[-1]], [lines[-1], charged]):
        text = _pdb(lines[:-1] + pair)
        selected, table = read_with_atom_declarations(text, FileFormat.PDB)
        assert table[NZ].record_count == 2
        if charge == "0+":
            assert table[NZ].formal_charge is FieldGap.AMBIGUOUS
            assert table[NZ].occupancy is FieldGap.AMBIGUOUS
        else:
            idx = selected.constitution.atom_index(NZ)
            at_charged_site = selected.geometry.position(idx).x == 7
            assert selected.topology.formal_charge(idx) == (
                1 if at_charged_site else None
            )
            assert table[NZ].occupancy == (0 if at_charged_site else Decimal("1e-60"))


def test_charge_agreement_uses_only_the_selected_occupancy_group():
    lines = _lys_atoms({"NZ": "0.60"})
    neutral = _pdb_atom("NZ", (7, 8, 9), serial=9, occupancy="0.60", charge="0+")
    lower = _pdb_atom("NZ", (9, 8, 7), serial=9, occupancy="0.40", charge="0+")
    for tied in ([lines[-1], neutral], [neutral, lines[-1]]):
        text = _pdb([*lines[:-1], tied[0], lower, tied[1]])
        structure, high = read_with_atom_declarations(text, FileFormat.PDB)
        assert high[NZ].record_count == 3
        assert len(high[NZ].candidates) == 2
        assert high[NZ].occupancy == Decimal("0.60")
        assert high[NZ].formal_charge is FieldGap.AMBIGUOUS
        observation = structure.provenance.ingress.observation
        assert observation is not None and NZ in observation.ambiguous_formal_charges

        policy = StructureNormalizationPolicy(occupancy_policy=OccupancyPolicy.LOWEST)
        _, low = read_with_atom_declarations(text, FileFormat.PDB, policy=policy)
        assert low[NZ].record_count == 3
        assert len(low[NZ].candidates) == 1
        assert low[NZ].formal_charge == 0


def test_equal_counts_still_require_distinct_compatible_suppliers():
    lines = _lys_atoms({"NZ": "0.43"})
    native = gemmi.read_pdb_string(_pdb([*lines, lines[-1]]))
    charged = lines[-1][:78] + "1+"
    capture = DeclarationCapture()
    capture.read_pdb(_pdb([*lines, charged]), native)
    assert capture.population is not None and capture.population.gaps
    assert not capture.population.unpaired
    assert [capture.by_residue[0, 0][i].occupancy for i in (8, 9)] == [
        FieldGap.UNBOUND,
        FieldGap.UNBOUND,
    ]


def test_inferred_element_can_only_fill_a_remaining_native_slot():
    plain = _pdb_atom("H1", (1, 2, 3), serial=10, element="", occupancy="0.80")
    tritium = _pdb_atom("H1", (4, 5, 6), serial=11, element="T", occupancy="0.20")
    ref = AtomRef(LYS, "H1")
    for pair in ([plain, tritium], [tritium, plain]):
        text = _pdb([*_lys_atoms({}), *pair])
        for mode, occ, symbol in (
            (OccupancyPolicy.HIGHEST, "0.80", "H"),
            (OccupancyPolicy.LOWEST, "0.20", "T"),
        ):
            policy = StructureNormalizationPolicy(occupancy_policy=mode)
            selected, table = read_with_atom_declarations(
                text, FileFormat.PDB, policy=policy
            )
            idx = selected.constitution.atom_index(ref)
            assert selected.constitution.atom_site_at(idx).element == symbol
            assert table[ref].occupancy == Decimal(occ)


def test_same_native_element_does_not_prove_tritium():
    text = _pdb(
        [
            *_lys_atoms({}),
            _pdb_atom("H1", (1, 2, 3), serial=10, element="X"),
            _pdb_atom("H1", (4, 5, 6), serial=11, element="T"),
        ]
    )
    with pytest.raises(StructureNormalizationError, match="ambiguous source isotope"):
        read_structure_string(text, FileFormat.PDB)


def test_numeric_domain_checks_precede_altloc_selection_within_the_read_scope():
    valid = _pdb_atom("NZ", (1, 2, 3), serial=10, altloc="A", occupancy="1")
    invalid = _pdb_atom("NZ", (4, 5, 6), serial=11, altloc="B", occupancy="-1e-60")
    text = _pdb([*_lys_atoms({})[:-1], valid, invalid])
    with pytest.raises(StructureNormalizationError, match="occupancy outside"):
        read_structure_string(text, FileFormat.PDB)
    water = _pdb_atom(
        "O",
        (4, 5, 6),
        serial=12,
        component="HOH",
        record="HETATM",
        residue_number=2,
        occupancy="1.17",
    )
    selected = read_structure_string(_pdb([*_lys_atoms({}), water]), FileFormat.PDB)
    assert selected.constitution.resolve_atom_index(NZ) is not None


def test_native_choice_does_not_erase_the_normalized_collision():
    lines = _lys_atoms({"NZ": "0.00"})
    other = _pdb_atom("nz", (1, 2, 3), serial=10, occupancy="0.43", element="N")
    for pair in ([lines[-1], other], [other, lines[-1]]):
        text = _pdb(lines[:-1] + pair)
        structure, table = read_with_atom_declarations(text, FileFormat.PDB)
        assert structure == read_structure_string(text, FileFormat.PDB)
        assert table[NZ].occupancy == Decimal("0.43")
        assert len(table[NZ].candidates) == 1
        assert table[NZ].record_count == 2
        with pytest.raises(StructureNormalizationError, match="ambiguous source"):
            _with_omissions(text)


def test_equal_occupancies_do_not_imply_agreement_on_declared_charge():
    lines = _lys_atoms({"NZ": "0.00"})
    for charge in ("", "0+"):
        duplicate = _pdb_atom(
            "NZ", LYS_POSITIONS["NZ"], serial=10, occupancy="0.00", charge=charge
        )
        text = _pdb([*lines, duplicate])
        _, table = read_with_atom_declarations(text, FileFormat.PDB)
        assert table[NZ].occupancy == 0
        assert [r.formal_charge for r in table[NZ].candidates] == [
            None,
            0 if charge else None,
        ]
        if charge:
            capture = DeclarationCapture()
            with pytest.raises(StructureNormalizationError, match="ambiguous source"):
                read_structure_string_with_policy(
                    text, FileFormat.PDB, policy=OMIT_ZEROS, _capture=capture
                )
            assert capture.population == table.population
        else:
            selected, filtered = read_with_atom_declarations(
                text, FileFormat.PDB, policy=OMIT_ZEROS
            )
            assert selected.constitution.resolve_atom_index(NZ) is None
            assert filtered.before_omissions[NZ] == table[NZ]


@pytest.mark.parametrize("end", ["END", "end", "END #comment"])
def test_pdb_declarations_end_at_the_entry_not_the_last_atom_line(end):
    text = _pdb([*_lys_atoms({"NZ": "0.00"}), end, *_lys_atoms({"NZ": "0.43"})])
    selected, table = read_with_atom_declarations(text, FileFormat.PDB)
    assert selected == read_structure_string(text, FileFormat.PDB)
    assert table[NZ].occupancy == 0
    assert table[NZ].record_count == 1
    assert _with_omissions(text).constitution.resolve_atom_index(NZ) is None


@pytest.mark.parametrize("separator", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize("first,second", [("0.00", "1e-60"), ("1e-60", "0.00")])
def test_pdb_declarations_and_coordinates_use_the_same_record_boundaries(
    separator, first, second
):
    lines = _lys_atoms({"NZ": first})
    joined = separator.join((*lines[-2:], "ENDMDL", "MODEL        2"))
    other = _pdb_atom("NZ", (9, 0, 0), serial=10, occupancy=second)
    text = _pdb(["MODEL        1", *lines[:-2], joined, other, "ENDMDL"])
    selected, table = read_with_atom_declarations(text, FileFormat.PDB)
    x = selected.geometry.position(selected.constitution.atom_index(NZ)).x
    expected = {35.0: first, 9.0: second}[x]
    assert table[NZ].occupancy == Decimal(expected)
    assert (_with_omissions(text).constitution.resolve_atom_index(NZ) is None) == (
        Decimal(expected) == 0
    )


@pytest.mark.parametrize("file_format", tuple(FileFormat))
@pytest.mark.parametrize("name", ["HB2", "hb2"])
@pytest.mark.parametrize("isotope", ["D", "T"])
def test_isotope_follows_selected_native_atom(file_format, name, isotope):
    ref = AtomRef(LYS, "HB2")
    atoms = [
        _pdb_atom("HB2", (4, 5, 6), serial=10, element="H", occupancy="0.80"),
        _pdb_atom(name, (7, 8, 9), serial=11, element=isotope, occupancy="0.20"),
    ]
    for pair in (atoms, atoms[::-1]):
        text = _pdb([*_lys_atoms({}), *pair])
        if file_format is FileFormat.MMCIF:
            doc = gemmi.read_pdb_string(text).make_mmcif_document()
            block = doc.sole_block()
            # Gemmi serializes tritium as X.
            i = list(block.find_values("_atom_site.Cartn_x")).index("7")
            block.find_values("_atom_site.type_symbol")[i] = isotope
            text = doc.as_string()
        for mode, x, symbol in (
            (OccupancyPolicy.HIGHEST, 4, "H"),
            (OccupancyPolicy.LOWEST, 7, isotope),
        ):
            policy = StructureNormalizationPolicy(occupancy_policy=mode)
            structure = read_structure_string(text, file_format, policy=policy)
            idx = structure.constitution.atom_index(ref)
            assert structure.geometry.position(idx).x == x
            assert structure.constitution.atom_site_at(idx).element == symbol


@pytest.mark.parametrize("file_format", tuple(FileFormat))
@pytest.mark.parametrize("column", ["occupancy", "B_iso_or_equiv"])
def test_negative_declaration_cannot_round_into_the_valid_range(file_format, column):
    def source(token):
        if file_format is FileFormat.MMCIF:
            doc = gemmi.cif.read_string(_lys_mmcif("0.43"))
            doc.sole_block().find_values("_atom_site." + column)[8] = token
            return doc.as_string()
        rows = _lys_atoms({})
        start = 54 if column == "occupancy" else 60
        rows[-1] = rows[-1][:start] + token.rjust(6) + rows[-1][start + 6 :]
        return _pdb(rows)

    for valid in ("-0.00", "1e-60"):
        assert (
            read_structure_string(
                source(valid), file_format
            ).constitution.resolve_atom_index(NZ)
            is not None
        )
    message = "occupancy outside" if column == "occupancy" else "negative B factor"
    with pytest.raises(StructureNormalizationError, match=message):
        read_structure_string(source("-1e-60"), file_format)


def test_mmcif_high_occupancy_cannot_round_down_to_one():
    with pytest.raises(StructureNormalizationError, match="occupancy outside"):
        read_structure_string(_lys_mmcif("1.00000001"), FileFormat.MMCIF)


@pytest.mark.parametrize(
    "header,number",
    [("MODEL 1", 1), ("MODEL    10000", 10000), ("MODEL     10000", 10000)],
)
def test_pdb_model_token_and_membership_are_separate(header, number):
    lines = _lys_atoms({"NZ": "0.43"})
    for records in ([header], [" " + lines[-1], header, "  END"]):
        text = _pdb([*records, *lines, "ENDMDL"])
        selected, table = read_with_atom_declarations(text, FileFormat.PDB)
        assert selected == read_structure_string(text, FileFormat.PDB)
        assert table[NZ].occupancy == Decimal("0.43")
        (record,) = table[NZ].candidates
        assert record.model_number == number
        assert not table.population.gaps


@pytest.mark.parametrize("header", [[], ["MODEL        1"]])
def test_comparison_preserves_refusal_of_a_second_model_without_endmdl(header):
    lines = _lys_atoms({"NZ": "0.43"})
    text = _pdb([*header, *lines, "MODEL        2", *lines, "ENDMDL"])
    with pytest.raises(StructureNormalizationError) as refusal:
        read_structure_string(text, FileFormat.PDB)
    with pytest.raises(StructureNormalizationError) as compared:
        read_with_atom_declarations(text, FileFormat.PDB)
    assert str(compared.value) == str(refusal.value)


def test_same_backbone_slots_cannot_carry_declarations_across_substitution():
    _, rows = read_with_atom_declarations(_pdb(_lys_atoms({})[:5]), FileFormat.PDB)
    original = rows.observation
    chain = original.constitution.chains[0]
    other = chain.with_residues([chain.residues[0].with_component_id("ALA")])
    substituted = replace(
        original, constitution=original.constitution.with_updated_chain(other)
    )
    with pytest.raises(ValueError, match="component"):
        declarations_after_omissions(rows, substituted)
    relabeled = replace(
        original,
        constitution=replace(original.constitution, chains=(), ligands=chain.residues),
    )
    with pytest.raises(ValueError, match="role"):
        declarations_after_omissions(rows, relabeled)


def test_declarations_follow_retained_slots_after_first_model_omissions():
    lines = _lys_atoms({"NZ": "0.00", "CE": "0.43"})
    lines.insert(0, lines.pop())
    text = _pdb(
        [
            "MODEL        1",
            *lines,
            "ENDMDL",
            "MODEL        2",
            *_lys_atoms({}),
            "ENDMDL",
        ]
    )
    selected, rows = read_with_atom_declarations(
        text, FileFormat.PDB, policy=OMIT_ZEROS
    )
    assert selected == _with_omissions(text)
    assert rows.observation is selected.provenance.ingress.observation
    assert len(rows.rows) == len(LYS_POSITIONS) - 1
    assert rows[AtomRef(LYS, "CE")].occupancy == Decimal("0.43")
    assert rows.rows[0].identity.atom_ref == AtomRef(LYS, "N")


@pytest.mark.parametrize(
    ("token", "omitted"),
    [("0.00", True), ("-0.00", True), ("", False), ("0.01", False)],
)
def test_pdb_original_token_without_an_alternate(token, omitted):
    text = _pdb(_lys_atoms({"NZ": token}))
    default = read_structure_string(text, FileFormat.PDB)
    assert default.constitution.resolve_atom_index(NZ) is not None
    assert default.provenance.ingress.zero_occupancy_omissions is None

    projected = _with_omissions(text)
    ingress = projected.provenance.ingress
    assert ingress.observation is not None
    assert ingress.zero_occupancy_omissions is not None
    assert (projected.constitution.resolve_atom_index(NZ) is None) is omitted
    assert (ingress.observation.constitution.resolve_atom_index(NZ) is None) is omitted
    assert len(ingress.zero_occupancy_omissions) == int(omitted)
    if omitted:
        (row,) = ingress.zero_occupancy_omissions
        assert row.source_identity.atom_ref == NZ
        assert row.source_identity.component_id == "LYS"
        assert row.source_identity.altloc is None
        assert row.element.chemical_symbol == "N"
        assert row.geometry == default.geometry.atom_geometry(
            default.constitution.atom_index(NZ)
        )
        expected = default.without_atom_refs((NZ,))
        assert projected.constitution == expected.constitution
        assert projected.geometry == expected.geometry
        assert projected.topology == expected.topology
    else:
        assert projected.geometry == default.geometry


@pytest.mark.parametrize(
    ("token", "omitted"),
    [
        ("0", True),
        ("-0", True),
        ("0.00(3)", True),
        ("?", False),
        (".", False),
        (None, False),
        ("1e-60", False),
    ],
)
def test_mmcif_original_token_not_the_native_float(token, omitted):
    projected = _with_omissions(_lys_mmcif(token), FileFormat.MMCIF)
    assert (projected.constitution.resolve_atom_index(NZ) is None) is omitted
    if token == "1e-60":
        assert (
            projected.geometry.atom_geometry(
                projected.constitution.atom_index(NZ)
            ).occupancy
            == 0.0
        )


def test_pdb_malformed_occupancy_is_not_a_zero_declaration():
    text = _pdb(_lys_atoms({"NZ": "0.bad"}))
    with pytest.raises(StructureNormalizationError, match="invalid source occupancy"):
        _with_omissions(text)


def test_a_short_pdb_coordinate_record_is_not_a_zero_declaration():
    lines = _lys_atoms({})
    lines[-1] = lines[-1][:54]
    result = _with_omissions(_pdb(lines))
    assert result.constitution.resolve_atom_index(NZ) is not None
    assert result.provenance.ingress.zero_occupancy_omissions == ()


def test_raw_numeric_zero_does_not_prove_a_zero_declaration():
    raw = gemmi.read_pdb_string(_pdb(_lys_atoms({"NZ": ""})))
    with pytest.raises(StructureNormalizationError, match="source coordinate text"):
        normalize_raw_structure(
            raw, file_format=FileFormat.PDB, source_connections=(), policy=OMIT_ZEROS
        )


@pytest.mark.parametrize("duplicate", [False, True])
def test_zero_proof_must_match_the_parsed_scalar(duplicate):
    lines = _lys_atoms({"NZ": "0.00"})
    if duplicate:
        lines.append(_pdb_atom("NZ", LYS_POSITIONS["NZ"], serial=10, occupancy="0.00"))
    text = _pdb(lines)
    raw = gemmi.read_pdb_string(text)
    raw[0][0][0][-1].occ = 1.0
    capture = DeclarationCapture()
    capture.read_pdb(text, raw)
    with pytest.raises(StructureNormalizationError, match="disagrees with parsed atom"):
        normalize_raw_structure(
            raw,
            file_format=FileFormat.PDB,
            source_connections=(),
            policy=OMIT_ZEROS,
            declaration_capture=capture,
        )


@pytest.mark.parametrize("file_format", tuple(FileFormat))
def test_duplicate_occurrences_with_conflicting_custody_refuse(file_format):
    lines = _lys_atoms({"NZ": "0.00"})
    lines.insert(6, _pdb_atom("NZ", LYS_POSITIONS["NZ"], serial=10, occupancy=""))
    text = _pdb(lines)
    if file_format is FileFormat.MMCIF:
        raw = gemmi.read_pdb_string(text)
        raw.setup_entities()
        document = raw.make_mmcif_document()
        block = document.sole_block()
        names = block.find_values("_atom_site.label_atom_id")
        occupancies = block.find_values("_atom_site.occupancy")
        first, second = (index for index, name in enumerate(names) if name == "NZ")
        occupancies[first] = "1e-60"
        occupancies[second] = "0.00"
        text = document.as_string()

    assert (
        read_structure_string(text, file_format).constitution.resolve_atom_index(NZ)
        is not None
    )
    with pytest.raises(
        StructureNormalizationError, match="ambiguous source atom annotations"
    ):
        _with_omissions(text, file_format)


@pytest.mark.parametrize("file_format", tuple(FileFormat))
def test_omit_after_altloc_selection_without_fallback(file_format):
    lines = _lys_atoms({})[:-1]
    lines.extend(
        (
            _pdb_atom(
                "NZ", LYS_POSITIONS["NZ"], serial=9, occupancy="0.00", altloc="A"
            ),
            _pdb_atom("NZ", (5.0, -3.0, -3.0), serial=10, occupancy="0.80", altloc="B"),
        )
    )
    text = _coordinate_text(lines, file_format)
    highest = _with_omissions(text, file_format)
    assert (
        highest.geometry.atom_geometry(highest.constitution.atom_index(NZ)).altloc
        == "B"
    )
    assert highest.provenance.ingress.zero_occupancy_omissions == ()

    lowest = read_structure_string(
        text,
        file_format,
        policy=StructureNormalizationPolicy(
            occupancy_policy=OccupancyPolicy.LOWEST,
            omit_zero_occupancy_sidechain_heavy_atoms=True,
        ),
    )
    assert lowest.constitution.resolve_atom_index(NZ) is None
    assert lowest.provenance.ingress.zero_occupancy_omissions is not None
    (omitted,) = lowest.provenance.ingress.zero_occupancy_omissions
    assert omitted.source_identity.altloc == "A"


def _coordinate_text(lines: list[str], file_format: FileFormat) -> str:
    text = _pdb(lines)
    if file_format is FileFormat.PDB:
        return text
    raw = gemmi.read_pdb_string(text)
    raw.setup_entities()
    return raw.make_mmcif_document().as_string()


@pytest.mark.parametrize(
    ("file_format", "unassigned_wins"),
    [
        (FileFormat.PDB, OccupancyPolicy.LOWEST),
        (FileFormat.MMCIF, OccupancyPolicy.HIGHEST),
    ],
)
def test_altloc_rank_is_separate_from_the_carried_occupancy(
    file_format, unassigned_wins
):
    base = _lys_atoms({})[:-1]
    for labels in ("AB", "BA"):
        variants = [
            _pdb_atom(
                "NZ",
                LYS_POSITIONS["NZ"],
                serial=10 + i,
                altloc=label,
                occupancy="" if label == "A" else "0.50",
            )
            for i, label in enumerate(labels)
        ]
        text = _coordinate_text(base + variants, file_format)
        if file_format is FileFormat.MMCIF:
            doc = gemmi.cif.read_string(text)
            column = doc.sole_block().find_values("_atom_site.occupancy")
            column[len(base) + labels.index("A")] = "?"
            text = doc.as_string()
        for mode in (OccupancyPolicy.HIGHEST, OccupancyPolicy.LOWEST):
            structure = read_structure_string(
                text,
                file_format,
                policy=StructureNormalizationPolicy(occupancy_policy=mode),
            )
            atom = structure.geometry.atom_geometry(
                structure.constitution.atom_index(NZ)
            )
            expected = ("A", None) if mode is unassigned_wins else ("B", 0.5)
            assert (atom.altloc, atom.occupancy) == expected


def test_residue_variant_is_selected_before_omission():
    lines = _lys_atoms({"NZ": "0.00", "CB": "0.43"})
    lines.extend(
        _pdb_atom(name, position, serial=serial, component="ALA", occupancy="1.00")
        for serial, (name, position) in enumerate(
            tuple(LYS_POSITIONS.items())[:5], start=10
        )
    )
    text = _pdb(lines)
    preferred = _with_omissions(text)
    assert preferred.constitution.chains[0].residues[0].component_id == "ALA"
    assert preferred.provenance.ingress.zero_occupancy_omissions == ()
    compared, rows = read_with_atom_declarations(
        text, FileFormat.PDB, policy=OMIT_ZEROS
    )
    assert compared == preferred
    assert rows[AtomRef(LYS, "CB")].occupancy == 1

    selected, rows = read_with_atom_declarations(
        text,
        FileFormat.PDB,
        policy=StructureNormalizationPolicy(
            mutation_policy=MutationPolicy.LOWEST_OCCUPANCY,
            omit_zero_occupancy_sidechain_heavy_atoms=True,
        ),
    )
    assert selected.constitution.chains[0].residues[0].component_id == "LYS"
    assert rows[AtomRef(LYS, "CB")].occupancy == Decimal("0.43")
    assert selected.constitution.resolve_atom_index(NZ) is None
    assert selected.provenance.ingress.zero_occupancy_omissions is not None
    assert len(selected.provenance.ingress.zero_occupancy_omissions) == 1


@pytest.mark.parametrize("file_format", tuple(FileFormat))
@pytest.mark.parametrize(("isotope", "mass"), [("H", None), ("D", 2), ("T", 3)])
def test_dependent_zero_hydrogen_keeps_isotope_history(file_format, isotope, mass):
    name = isotope + "Z1"
    lines = _lys_atoms({"NZ": "0.00"})
    lines.extend(
        (
            _pdb_atom(
                name, (35.1, 18.0, -7.0), serial=10, occupancy="0.00", element=isotope
            ),
            _pdb_atom(
                "HB2", (1.95, -1.8, -1.2), serial=11, occupancy="0.00", element="H"
            ),
        )
    )
    text = _coordinate_text(lines, file_format)
    if file_format is FileFormat.MMCIF and isotope == "T":
        document = gemmi.cif.read_string(text)
        element_types = document.sole_block().find_values("_atom_site.type_symbol")
        element_types[9] = "T"
        text = document.as_string()
    result = _with_omissions(text, file_format)
    ingress = result.provenance.ingress
    assert (
        ingress.observation is not None and ingress.zero_occupancy_omissions is not None
    )
    heavy, hydrogen = ingress.zero_occupancy_omissions
    assert heavy.source_identity.atom_ref == NZ
    href = AtomRef(LYS, name)
    assert hydrogen.source_identity.atom_ref == href
    assert hydrogen.element.isotope_mass_number == mass
    assert ingress.observation.constitution.resolve_atom_index(href) is None
    assert result.constitution.resolve_atom_index(href) is None
    assert result.constitution.resolve_atom_index(AtomRef(LYS, "HB2")) is not None


@pytest.mark.parametrize("occupancy", ("1.00", ""))
def test_retained_hydrogen_cannot_lose_its_parent(occupancy):
    lines = _lys_atoms({"NZ": "0.00"})
    lines.append(_pdb_atom("HZ1", (36.0, 18.0, -7.0), serial=10, occupancy=occupancy))
    with pytest.raises(StructureNormalizationError, match="parent of retained H/D/T"):
        _with_omissions(_pdb(lines))


def test_unresolved_hydrogen_in_affected_residue_refuses():
    lines = _lys_atoms({"NZ": "0.00"})
    lines.append(_pdb_atom("HHH", (36.0, 18.0, -7.0), serial=10, occupancy="0.00"))
    with pytest.raises(StructureNormalizationError, match="unresolved H attachment"):
        _with_omissions(_pdb(lines))


def test_omitted_numerical_zero_charge_and_retained_nonzero_charge_are_protected():
    removed_charge = _lys_atoms({"NZ": "0.00"})
    removed_charge[-1] = removed_charge[-1][:78] + "0+"
    with pytest.raises(StructureNormalizationError, match=r"formal charge at .*NZ"):
        _with_omissions(_pdb(removed_charge))

    retained_charge = _lys_atoms({"NZ": "0.00"})
    retained_charge[-2] = retained_charge[-2][:78] + "1+"
    with pytest.raises(StructureNormalizationError, match=r"formal charge at .*CE"):
        _with_omissions(_pdb(retained_charge))

    retained_charge[-2] = retained_charge[-2][:78] + "0+"
    retained_charge[0] = retained_charge[0][:78] + "1+"
    kept = _with_omissions(_pdb(retained_charge))
    assert kept.constitution.resolve_atom_index(NZ) is None
    assert dict(
        kept.residue_formal_charge_by_atom_name(kept.constitution.residue_index(LYS))
    ) == {
        "CE": 0,
        "N": 1,
    }


def test_unexpected_charged_sidechain_atom_is_protected():
    lines = _lys_atoms({"NZ": "0.00"})
    lines.append(
        _pdb_atom("Q1", (6.0, -2.7, -2.8), serial=10, element="C", charge="1+")
    )
    with pytest.raises(StructureNormalizationError, match=r"formal charge at .*Q1"):
        _with_omissions(_pdb([*lines, "CONECT    8   10"]))


def test_an_interior_cut_cannot_disconnect_observed_heavy_atoms():
    with pytest.raises(
        StructureNormalizationError, match="disconnect retained atoms: CE, NZ"
    ):
        _with_omissions(_pdb(_lys_atoms({"CD": "0.00"})))
    safe = _with_omissions(_pdb(_lys_atoms({"CE": "0.00", "NZ": "0.00"})))
    assert (
        safe.constitution.chains[0].residues[0].atom_site_names()
        == tuple(LYS_POSITIONS)[:-2]
    )


def test_ring_cut_retains_the_connected_ring_atoms():
    ring = ("CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ")
    names = ("N", "CA", "C", "O", *ring)
    lines = [
        _pdb_atom(
            name,
            LYS_POSITIONS.get(name, (float(serial), 2.0, 1.0)),
            serial=serial,
            component="PHE",
            occupancy="0.00" if name == "CZ" else "1.00",
        )
        for serial, name in enumerate(names, start=1)
    ]
    text = _pdb(lines)
    source = read_structure_string(text, FileFormat.PDB)
    projected = _with_omissions(text)
    expected = source.without_atom_refs((AtomRef(LYS, "CZ"),))
    assert projected.constitution == expected.constitution
    assert projected.geometry == expected.geometry
    assert projected.topology == expected.topology
    repaired = repair_heavy_atoms_core(projected, augment_c_terminal_oxt=False)
    for name in names[:-1]:
        ref = AtomRef(LYS, name)
        assert repaired.structure.geometry.atom_geometry(
            repaired.structure.constitution.atom_index(ref)
        ) == projected.geometry.atom_geometry(projected.constitution.atom_index(ref))
    assert (
        repaired.structure.constitution.resolve_atom_index(AtomRef(LYS, "CZ"))
        is not None
        or repaired.issues
    )


def test_whole_zero_proline_terminal_and_ligand_stay_as_observed():
    lines = _lys_atoms(dict.fromkeys(LYS_POSITIONS, "0.00"))
    for serial, name in enumerate(
        ("N", "CA", "C", "O", "CB", "CG", "CD", "OXT"), start=10
    ):
        lines.append(
            _pdb_atom(
                name,
                LYS_POSITIONS.get(name, (2.0, 2.4, 0.0)),
                serial=serial,
                component="PRO",
                residue_number=2,
                occupancy="0.00" if name in {"CD", "OXT"} else "1.00",
            )
        )
    lines.extend(
        (
            _pdb_atom(
                "C1",
                (55.1, 25.0, -7.0),
                serial=18,
                component="LIG",
                chain="B",
                occupancy="0.00",
                record="HETATM",
            ),
            _pdb_atom(
                "O1",
                (56.4, 25.0, -7.0),
                serial=19,
                component="LIG",
                chain="B",
                occupancy="0.00",
                record="HETATM",
            ),
        )
    )
    text = _pdb(lines)
    source = read_structure_string(text, FileFormat.PDB)
    projected = _with_omissions(text)
    assert projected.provenance.ingress.zero_occupancy_omissions == ()
    assert projected.constitution == source.constitution
    assert projected.geometry == source.geometry
    assert projected.topology == source.topology


def test_unexpected_element_is_not_omitted():
    lines = _lys_atoms({})[:-1]
    lines.append(
        _pdb_atom("NZ", LYS_POSITIONS["NZ"], serial=9, occupancy="0.00", element="O")
    )
    result = _with_omissions(_pdb(lines))
    assert result.constitution.resolve_atom_index(NZ) is not None
    assert result.provenance.ingress.zero_occupancy_omissions == ()


def test_incident_conect_is_protected_but_an_unaffected_conect_survives():
    lines = _lys_atoms({"NZ": "0.00"})
    incident = "CONECT    8    9"
    with pytest.raises(StructureNormalizationError, match=r"pdb_conect .*NZ"):
        _with_omissions(_pdb(["MODEL        1", *lines, "ENDMDL", incident]))
    after_end = _with_omissions(_pdb([*lines, "END", incident]))
    assert after_end.constitution.resolve_atom_index(NZ) is None
    safe = _with_omissions(_pdb([*lines, "CONECT    7    8"]))
    observation = safe.provenance.ingress.observation
    assert observation is not None
    (bond,) = observation.topology.bonds
    assert {
        observation.constitution.atom_ref_at(index).atom_name
        for index in bond.endpoint_pair()
    } == {"CD", "CE"}


@pytest.mark.parametrize("file_format", tuple(FileFormat))
@pytest.mark.parametrize("altloc", ("A", "B"))
@pytest.mark.parametrize("linked_name", ("NZ", "CE"))
def test_connection_to_excluded_partner_protects_the_selected_sidechain(
    file_format, altloc, linked_name
):
    lines = _lys_atoms({})[:-1]
    if linked_name == "CE":
        lines[-1] = lines[-1][:16] + altloc + lines[-1][17:]
    lines.extend(
        (
            _pdb_atom(
                "NZ", LYS_POSITIONS["NZ"], serial=9, occupancy="0.00", altloc="A"
            ),
            _pdb_atom("NZ", (9.0, 8.0, 7.0), serial=10, occupancy="0.80", altloc="B"),
            _pdb_atom(
                "C1",
                (36.4, 18.0, -7.0),
                serial=11,
                component="LIG",
                chain="B",
                record="HETATM",
            ),
            _pdb_atom(
                "O1",
                (37.5, 18.0, -7.0),
                serial=12,
                component="LIG",
                chain="B",
                record="HETATM",
            ),
        )
    )
    raw = gemmi.read_pdb_string(_pdb(lines))
    raw.setup_entities()
    connection = gemmi.Connection()
    connection.name = "covalent"
    connection.type = gemmi.ConnectionType.Covale
    connection.reported_distance = 1.4
    connection.partner1 = gemmi.AtomAddress(
        "A", gemmi.SeqId(1, " "), "LYS", linked_name, altloc
    )
    connection.partner2 = gemmi.AtomAddress("B", gemmi.SeqId(1, " "), "LIG", "C1")
    raw.connections.append(connection)
    text = (
        raw.make_pdb_string()
        if file_format is FileFormat.PDB
        else raw.make_mmcif_document().as_string()
    )
    drop_partner = StructureNormalizationPolicy(
        occupancy_policy=OccupancyPolicy.LOWEST,
        ligand_handling=LigandHandling.DROP,
        selected_chain_ids=("A",),
        omit_zero_occupancy_sidechain_heavy_atoms=True,
    )
    keep_partner = read_structure_string(
        text,
        file_format,
        policy=StructureNormalizationPolicy(
            occupancy_policy=OccupancyPolicy.LOWEST
            if altloc == "A"
            else OccupancyPolicy.HIGHEST,
        ),
    )
    assert keep_partner.provenance.ingress.observation is not None
    assert len(keep_partner.provenance.ingress.observation.topology.bonds) == 1
    if altloc == "A":
        type_name = "pdb_link" if file_format is FileFormat.PDB else "mmcif_struct_conn"
        with pytest.raises(
            StructureNormalizationError, match=rf"{type_name} .*{linked_name}"
        ):
            read_structure_string(text, file_format, policy=drop_partner)
    else:
        result = read_structure_string(text, file_format, policy=drop_partner)
        assert result.constitution.resolve_atom_index(NZ) is None
        assert not result.constitution.ligands


def test_canonical_opt_in_requires_the_source_receipt_even_on_a_noop():
    text = _pdb(_lys_atoms({}))
    unchecked = read_structure_string(text, FileFormat.PDB)
    assert unchecked.provenance.ingress.observation is not None
    with pytest.raises(StructureNormalizationError, match="re-reading the original"):
        apply_structure_normalization_policy(unchecked, policy=OMIT_ZEROS)
    with pytest.raises(ValueError, match="requires a source observation"):
        StructureIngress(FileFormat.PDB, zero_occupancy_omissions=())

    checked = _with_omissions(text)
    assert checked.provenance.ingress.zero_occupancy_omissions == ()
    assert apply_structure_normalization_policy(checked, policy=OMIT_ZEROS) is checked


def test_source_history_keeps_its_scope_after_later_chain_selection(tmp_path: Path):
    lines = _lys_atoms({"NZ": "0.00"})
    partner = [
        _pdb_atom(
            name,
            position,
            serial=serial,
            chain="B",
            occupancy="0.00" if name == "NZ" else "1.00",
        )
        for serial, (name, position) in enumerate(LYS_POSITIONS.items(), start=10)
    ]
    path = tmp_path / "chains.pdb"
    path.write_text(_pdb([*lines, "TER", *partner]))
    ingress = StructureIngressOptions(omit_zero_occupancy_sidechain_heavy_atoms=True)
    result = process_structure(path, ingress=ingress, selected_source_chain_ids=("A",))
    assert result.structure.constitution.chain_ids() == ("A",)
    history = result.structure.provenance.ingress.zero_occupancy_omissions
    assert history is not None
    assert [
        record.source_identity.atom_ref.residue_id.chain_id for record in history
    ] == ["A"]
    assert not result.repairs

    full = _with_omissions(path.read_text())
    narrowed = apply_structure_normalization_policy(
        full, policy=replace(OMIT_ZEROS, selected_chain_ids=("A",))
    )
    assert narrowed.constitution.chain_ids() == ("A",)
    assert narrowed.provenance.ingress is full.provenance.ingress
    original = narrowed.provenance.ingress.zero_occupancy_omissions
    assert original is not None
    assert [
        record.source_identity.atom_ref.residue_id.chain_id for record in original
    ] == ["A", "B"]


@pytest.mark.parametrize("source_format", tuple(FileFormat))
def test_ingress_alone_does_not_repair_and_the_existing_goal_can_rebuild(
    tmp_path: Path,
    source_format: FileFormat,
):
    path = tmp_path / (
        "sidechain.pdb" if source_format is FileFormat.PDB else "sidechain.cif"
    )
    path.write_text(_coordinate_text(_lys_atoms({"NZ": "0.00"}), source_format))
    ingress = StructureIngressOptions(omit_zero_occupancy_sidechain_heavy_atoms=True)

    observed = process_structure(path, ingress=ingress)
    assert observed.structure.constitution.resolve_atom_index(NZ) is None
    assert not observed.repairs
    without_reapplication = process_structure(observed.structure)
    assert without_reapplication.structure is observed.structure
    assert without_reapplication.branch_report == observed.branch_report

    repaired = process_structure(
        path,
        ingress=ingress,
        requested_goals=(
            requested_process_goal(
                scope=WholeStructureScope(),
                value=SidechainHeavyAtomCompletenessState.COMPLETE,
            ),
        ),
    )
    restored = repaired.structure
    index = restored.constitution.atom_index(NZ)
    source = restored.provenance.ingress
    assert (
        source.observation is not None and source.zero_occupancy_omissions is not None
    )
    assert source.observation.constitution.resolve_atom_index(NZ) is None
    assert (
        restored.geometry.atom_geometry(index).position
        != source.zero_occupancy_omissions[0].geometry.position
    )
    assert repaired.repairs
    assert process_structure(restored, ingress=ingress).structure is restored
    assert process_structure(restored).structure.provenance.ingress is source
    for file_format in FileFormat:
        reread = read_structure_string(
            write_structure_string(restored, file_format), file_format
        )
        assert reread.constitution.resolve_atom_index(NZ) is not None
