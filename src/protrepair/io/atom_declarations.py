"""First-model coordinate declarations before native scalar conversion."""

__all__ = [
    "AtomDeclarations",
    "CoordinateRecord",
    "DeclarationCapture",
    "DeclarationTable",
    "FieldGap",
    "NativeAtomName",
    "PdbCoordinate",
    "PopulationGap",
    "RecordPopulation",
]

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import TypeVar

from protrepair.errors import StructureNormalizationError
from protrepair.io.deposited_peptide import MmcifSequenceSlot
from protrepair.io.gemmi_normalization import gemmi
from protrepair.io.pdb_records import (
    decode_pdb_integer,
    first_model_lines,
    pdb_atom_identity,
)
from protrepair.io.source_identity import (
    normalize_altloc,
    normalize_chain_id,
    normalize_insertion_code,
)
from protrepair.io.source_peptide import SourcePolymerLabels
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.observation import FieldGap, StructureObservation
from protrepair.structure.source_connection import SourceAtomIdentity

_NUMBER = r"[+-]?(?P<coefficient>[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
PDB_NUMBER = re.compile(_NUMBER)
CIF_NUMBER = re.compile(rf"{_NUMBER}(?:\([0-9]+\))?")


def _number(token: str, pattern: re.Pattern[str]) -> Decimal | FieldGap:
    if not pattern.fullmatch(token):
        return FieldGap.INVALID
    try:
        value = Decimal(token.partition("(")[0])
    except InvalidOperation:
        return FieldGap.INVALID
    return value if value.is_finite() else FieldGap.INVALID


def _pdb_number(line: str, start: int) -> Decimal | FieldGap:
    token = line[start : start + 6].strip()
    if not token:
        return FieldGap.MISSING
    if len(line) < start + 6:
        return FieldGap.INVALID
    return _number(token, PDB_NUMBER)


def _cif_token(token: str | None) -> str | FieldGap:
    if token is None:
        return FieldGap.MISSING
    if token == "?":
        return FieldGap.UNKNOWN
    if token == ".":
        return FieldGap.INAPPLICABLE
    return token


def _cif_number(token: str | None) -> Decimal | FieldGap:
    value = _cif_token(token)
    if isinstance(value, FieldGap):
        return value
    return _number(gemmi.cif.as_string(value).strip(), CIF_NUMBER)


@dataclass(frozen=True, slots=True)
class NativeAtomName:
    """Reader spelling before case folding and terminal renaming.

    Parameters
    ----------
    residue : ResidueId
        Chain, sequence number and insertion code.
    component, atom : str
        Component and atom names in the reader's case.
    altloc : str or None
        Parsed alternate-location label.
    """

    residue: ResidueId
    component: str
    atom: str
    altloc: str | None

    def normalized(self) -> SourceAtomIdentity:
        """Return the possibly coarser identity used for duplicate checks."""
        return SourceAtomIdentity(
            AtomRef(self.residue, self.atom), self.component, self.altloc
        )


@dataclass(frozen=True, slots=True)
class CoordinateRecord:
    """Fields that must stay together to compare duplicate records.

    Parameters
    ----------
    ordinal : int
        One-based PDB line or mmCIF coordinate row.
    model_number : int or FieldGap
        Declared number, independent of the reader's choice of model.
    name : NativeAtomName
        Identity used for matching to the native parse.
    kind, declared_element : str
        Record kind and element before native inference.
    formal_charge : int, None or FieldGap
        Signed charge, absence of a declaration or invalid token.
    occupancy, b_factor : Decimal or FieldGap
        Numbers before conversion or reasons for absence.
    altloc : str, None or FieldGap
        Explicit label, explicit blank or missing information.
    """

    ordinal: int
    model_number: int | FieldGap
    name: NativeAtomName
    kind: str
    declared_element: str
    formal_charge: int | None | FieldGap
    occupancy: Decimal | FieldGap
    b_factor: Decimal | FieldGap
    altloc: str | None | FieldGap


@dataclass(frozen=True, slots=True)
class PopulationGap:
    """Missing evidence about membership in the first model.

    Parameters
    ----------
    reason : str
        Which record or parsed slot could not be accounted for and why.
    scope : NativeAtomName, ResidueId, str or None
        Affected native group, residue, chain or the entire model, respectively.
    """

    reason: str
    scope: NativeAtomName | ResidueId | str | None = None


@dataclass(frozen=True, slots=True)
class RecordPopulation:
    """First-model records before native variant selection.

    Parameters
    ----------
    groups : mapping
        Normalized identity to all its records, including discarded alternates.
    gaps : tuple of PopulationGap
        Open populations, independent of any count mismatches.
    unpaired : mapping
        Record and native counts for names without a one-to-one pairing.
    """

    groups: Mapping[SourceAtomIdentity, tuple[CoordinateRecord, ...]]
    gaps: tuple[PopulationGap, ...]
    unpaired: Mapping[NativeAtomName, tuple[int, int]]


_Field = TypeVar("_Field")


def _consensus(values: Iterable[_Field]) -> _Field | FieldGap:
    candidates = iter(values)
    first = next(candidates, FieldGap.UNBOUND)
    if any(value != first for value in candidates):
        return FieldGap.AMBIGUOUS
    return first


@dataclass(frozen=True, slots=True)
class AtomDeclarations:
    """Binding of one native atom before variant selection.

    Parameters
    ----------
    native_slot : tuple of int
        Chain, residue and atom offsets in the first parsed model.
    identity : SourceAtomIdentity
        Normalized key for duplicate checks before terminal renaming.
    candidates : tuple of records
        Possible supplying records, empty when the binding failed.
    record_count : int
        Known records in the normalized group, including other native spellings.
        Check population gaps before inferring uniqueness.
    """

    native_slot: tuple[int, int, int]
    identity: SourceAtomIdentity
    candidates: tuple[CoordinateRecord, ...]
    record_count: int

    @property
    def occupancy(self) -> Decimal | FieldGap:
        """Return the agreed declaration before floating-point conversion."""
        if len(self.candidates) == 1:
            return self.candidates[0].occupancy
        return _consensus(r.occupancy for r in self.candidates)

    def omits_occupancy(self) -> bool:
        """Whether every possible supplier leaves the occupancy unspecified."""
        return bool(self.candidates) and all(
            r.occupancy in (FieldGap.MISSING, FieldGap.UNKNOWN, FieldGap.INAPPLICABLE)
            for r in self.candidates
        )

    @property
    def formal_charge(self) -> int | None | FieldGap:
        """Keep an explicit zero distinct from a missing charge."""
        if len(self.candidates) == 1:
            return self.candidates[0].formal_charge
        return _consensus(r.formal_charge for r in self.candidates)

    @property
    def declared_element(self) -> str | FieldGap:
        """Return only an element shared by all possible supplying rows."""
        if len(self.candidates) == 1:
            return self.candidates[0].declared_element
        return _consensus(r.declared_element for r in self.candidates)

    @property
    def occupancy_is_positive(self) -> bool | FieldGap:
        """Return the agreed answer to occupancy > 0, even if the values differ."""
        return self._occupancy_test(lambda value: value > 0)

    @property
    def occupancy_is_zero(self) -> bool | FieldGap:
        """Resolve explicit zero over supplying records before numeric rounding."""
        return self._occupancy_test(Decimal.is_zero)

    def _occupancy_test(self, test: Callable[[Decimal], bool]) -> bool | FieldGap:
        if len(self.candidates) == 1:
            value = self.candidates[0].occupancy
            return value if isinstance(value, FieldGap) else test(value)
        return _consensus(
            r.occupancy if isinstance(r.occupancy, FieldGap) else test(r.occupancy)
            for r in self.candidates
        )

    @property
    def b_factor(self) -> Decimal | FieldGap:
        """Return the B factor independently of occupancy disagreement."""
        return _consensus(r.b_factor for r in self.candidates)

    @property
    def altloc(self) -> str | None | FieldGap:
        """Distinguish an explicit blank label from an unknown label."""
        return _consensus(r.altloc for r in self.candidates)


@dataclass(frozen=True, slots=True)
class DeclarationTable:
    """First-model comparison before and after omission.

    Parameters
    ----------
    observation : StructureObservation
        Source observation after filtering.
    rows : tuple of AtomDeclarations
        Bindings in surviving observation order.
    before_omissions : mapping
        Chosen atoms after renaming but before the first omission.
    population : record population
        Source groups and gaps, including those with no surviving atom.
    """

    observation: StructureObservation
    rows: tuple[AtomDeclarations, ...]
    before_omissions: Mapping[AtomRef, AtomDeclarations]
    population: RecordPopulation

    def __getitem__(self, ref: AtomRef) -> AtomDeclarations:
        return self.rows[self.observation.constitution.atom_index(ref).value]


@dataclass(frozen=True, slots=True)
class PdbCoordinate:
    """First-model address used by CONECT, peptide and cap readers.

    Parameters
    ----------
    serial : int
        Decoded serial, not necessarily unique.
    identity : SourceAtomIdentity
        Endpoint before variant selection and terminal renaming.
    segment : str
        PDB segment field.
    hetero : bool
        Whether this row is a HETATM record.
    """

    serial: int
    identity: SourceAtomIdentity
    segment: str
    hetero: bool


@dataclass(slots=True)
class DeclarationCapture:
    """Bind one first-model parse and optionally retain its selected rows.

    Parameters
    ----------
    retain_selection : bool, default=True
        Build a separate table in observation order for comparison reads.
    """

    retain_selection: bool = field(default=True, kw_only=True)
    population: RecordPopulation | None = field(default=None, init=False)
    by_residue: dict[tuple[int, int], dict[int, AtomDeclarations]] = field(
        default_factory=dict, init=False
    )
    selection: DeclarationTable | None = field(default=None, init=False)

    def read_pdb(
        self, contents: str, structure: gemmi.Structure
    ) -> list[PdbCoordinate | None]:
        """Bind declarations and collect addresses in first-model order.

        Parameters
        ----------
        contents : str
            Original coordinate text.
        structure : gemmi.Structure
            Native parse of the same text.

        Returns
        -------
        list of PdbCoordinate or None
            Coordinate addresses with None for each TER boundary.

        Raises
        ------
        StructureNormalizationError
            A serial or residue number has an unsupported encoding.
        """
        groups: dict[SourceAtomIdentity, list[CoordinateRecord]] = defaultdict(list)
        gaps = []
        addresses: list[PdbCoordinate | None] = []
        model: int | FieldGap = FieldGap.MISSING
        for line_no, line in enumerate(first_model_lines(contents), start=1):
            prefix = line[:4].upper()
            if prefix == "MODE":
                fields = line[6:].split(maxsplit=1)
                model = _model_number(fields[0]) if fields else FieldGap.MISSING
                continue
            if line[:6].strip() == "TER":
                addresses.append(None)
                continue
            if prefix not in ("ATOM", "HETA"):
                continue
            try:
                serial = decode_pdb_integer(line[6:11], width=5)
            except ValueError as exc:
                raise StructureNormalizationError(
                    f"invalid PDB atom serial {line[6:11]!r}: {exc}"
                ) from exc
            try:
                identity = pdb_atom_identity(line)
            except ValueError as exc:
                raise StructureNormalizationError(
                    f"invalid PDB residue number {line[22:26]!r}: {exc}"
                ) from exc
            if identity is None:
                gaps.append(
                    PopulationGap(
                        f"PDB line {line_no}: incomplete identity", _pdb_scope(line)
                    )
                )
                continue
            addresses.append(
                PdbCoordinate(
                    serial, identity, line[72:76].strip(), line.startswith("HETATM")
                )
            )
            name = NativeAtomName(
                identity.atom_ref.residue_id,
                line[17:20].strip(),
                line[12:16].strip(),
                identity.altloc,
            )
            groups[identity].append(
                CoordinateRecord(
                    line_no,
                    model,
                    name,
                    line[:6].rstrip(),
                    line[76:78].strip().upper(),
                    _pdb_formal_charge(line[78:80].strip()),
                    _pdb_number(line, 54),
                    _pdb_number(line, 60),
                    identity.altloc,
                )
            )
        self._bind(structure, groups, gaps)
        return addresses

    def read_mmcif(
        self, document: gemmi.cif.Document, structure: gemmi.Structure
    ) -> tuple[list[MmcifSequenceSlot], frozenset[str]]:
        """Bind the coordinate table and collect its ordered residue labels.

        Parameters
        ----------
        document : gemmi.cif.Document
            Original input, including any independent loops.
        structure : gemmi.Structure
            Native parse of the same document.

        Returns
        -------
        list[MmcifSequenceSlot]
            Consecutive runs of first-model residues and their polymer labels.
        frozenset[str]
            Chains with an unassigned model token. These cannot establish
            complete deposited sequence paths.
        """
        groups: dict[SourceAtomIdentity, list[CoordinateRecord]] = defaultdict(list)
        gaps = []
        slots: list[MmcifSequenceSlot] = []
        uncertain_chains: set[str] = set()
        if len(document):
            block = document[0]
            sites = block.find(
                "_atom_site.",
                ["Cartn_x", "Cartn_y", "Cartn_z", *("?" + tag for tag in _SITE_FIELDS)],
            )
            if not sites and _has_atom_site_fields(block):
                gaps.append(PopulationGap("missing coordinate table"))
            if sites and not len(structure):
                gaps.append(
                    PopulationGap(
                        f"{len(sites)} coordinate rows without a parsed model"
                    )
                )
                self._bind(structure, groups, gaps)
                return slots, frozenset()
            for ordinal, row in enumerate(sites, start=1):
                tokens = {
                    name: row[i]
                    for i, name in enumerate(_SITE_FIELDS, start=3)
                    if row.has(i)
                }
                # A null token has a native model but cannot certify a
                # particular deposited polymer instance.
                if tokens.get("pdbx_PDB_model_num") in {"?", "."}:
                    uncertain_chains.add(
                        normalize_chain_id(_cif_identifier(tokens, "asym_id"))
                    )
                record = _cif_record(ordinal, structure[0].num, tokens)
                if isinstance(record, PopulationGap):
                    gaps.append(record)
                elif record is not None:
                    name = record.name
                    groups[name.normalized()].append(record)
                    slot = MmcifSequenceSlot(
                        name.residue,
                        name.component.strip(),
                        gemmi.cif.as_string(tokens.get("label_comp_id", "?")).strip(),
                        SourcePolymerLabels(
                            gemmi.cif.as_string(
                                tokens.get("label_asym_id", "?")
                            ).strip(),
                            gemmi.cif.as_string(
                                tokens.get("label_entity_id", "?")
                            ).strip(),
                            gemmi.cif.as_string(
                                tokens.get("label_seq_id", "?")
                            ).strip(),
                        ),
                    )
                    if not slots or slot != slots[-1]:
                        slots.append(slot)
        self._bind(structure, groups, gaps)
        return slots, frozenset(uncertain_chains)

    def _bind(
        self,
        structure: gemmi.Structure,
        groups: dict[SourceAtomIdentity, list[CoordinateRecord]],
        gaps: list[PopulationGap],
    ) -> None:
        if self.population is not None:
            raise ValueError("declaration capture already bound to a read")
        native = self._native_slots(structure, gaps)
        open_scopes = {gap.scope for gap in gaps}
        unpaired = {}
        normalized = {}
        for identity, group in groups.items():
            records = tuple(group)
            normalized[identity] = records
            for name, candidates in _native_groups(records):
                slots = native.pop(name, [])
                if len(candidates) != len(slots):
                    unpaired[name] = len(candidates), len(slots)
                    candidates = ()
                elif open_scopes and not open_scopes.isdisjoint(
                    (None, name.residue.chain_id, name.residue, name)
                ):
                    candidates = ()
                if len(candidates) > 1:
                    matches = _compatible_records(structure, slots, candidates)
                    if not matches:
                        gaps.append(PopulationGap("incompatible native atoms", name))
                        matches = [()] * len(slots)
                else:
                    matches = [candidates] * len(slots)
                for slot, possible in zip(slots, matches, strict=True):
                    ci, ri, ai = slot
                    self.by_residue[ci, ri][ai] = AtomDeclarations(
                        slot, identity, possible, len(records)
                    )

        # A parsed spelling missing from the source can still collide
        # with another spelling under the duplicate-check identity.
        for name, slots in native.items():
            unpaired[name] = 0, len(slots)
            identity = name.normalized()
            count = len(normalized.get(identity, ()))
            for slot in slots:
                ci, ri, ai = slot
                self.by_residue[ci, ri][ai] = AtomDeclarations(
                    slot, identity, (), count
                )
        self.population = RecordPopulation(
            MappingProxyType(normalized), tuple(gaps), MappingProxyType(unpaired)
        )

    def _native_slots(
        self, structure: gemmi.Structure, gaps: list[PopulationGap]
    ) -> dict[NativeAtomName, list[tuple[int, int, int]]]:
        """Keep the original offsets even if an excluded site lacks a name."""
        native: dict[NativeAtomName, list[tuple[int, int, int]]] = defaultdict(list)
        if not len(structure):
            return native
        for ci, chain in enumerate(structure[0]):
            chain_id = normalize_chain_id(chain.name)
            for ri, residue in enumerate(chain):
                self.by_residue[ci, ri] = {}
                number = residue.seqid.num
                if number is None:
                    gaps.append(
                        PopulationGap(
                            f"native residue {ci}:{ri}: missing number", chain_id
                        )
                    )
                    continue
                rid = ResidueId(
                    chain_id,
                    number,
                    normalize_insertion_code(residue.seqid.icode),
                )
                if not residue.name.strip():
                    gaps.append(
                        PopulationGap(
                            f"native residue {ci}:{ri}: missing component", rid
                        )
                    )
                    continue
                for ai, atom in enumerate(residue):
                    if not atom.name.strip():
                        gaps.append(
                            PopulationGap(
                                f"native atom {ci}:{ri}:{ai}: missing name", rid
                            )
                        )
                        continue
                    name = NativeAtomName(
                        rid, residue.name, atom.name, normalize_altloc(atom.altloc)
                    )
                    native[name].append((ci, ri, ai))
        return native

    def record_selection(
        self, observation: StructureObservation, rows: tuple[AtomDeclarations, ...]
    ) -> None:
        """Bind the chosen atoms once, before any omission can erase its evidence."""
        if not self.retain_selection:
            return
        if self.population is None:
            raise ValueError("expected a native parse before selecting declarations")
        refs = (
            AtomRef(residue.residue_id, atom.name)
            for residue in observation.constitution.residue_slots
            for atom in residue.atom_sites
        )
        self.selection = DeclarationTable(
            observation,
            rows,
            MappingProxyType(dict(zip(refs, rows, strict=True))),
            self.population,
        )


def _native_groups(
    records: tuple[CoordinateRecord, ...],
) -> Iterable[tuple[NativeAtomName, tuple[CoordinateRecord, ...]]]:
    """Split only colliding normalized identities by their original spellings."""
    if len(records) == 1:
        yield records[0].name, records
        return
    by_name: dict[NativeAtomName, list[CoordinateRecord]] = defaultdict(list)
    for record in records:
        by_name[record.name].append(record)
    for name, group in by_name.items():
        yield name, tuple(group)


def _native_occupancies(
    atoms: list[gemmi.Atom], records: tuple[CoordinateRecord, ...]
) -> list[float] | None:
    """Split duplicates only when the forward conversion accounts for every slot."""
    remaining = Counter(atom.occ for atom in atoms)
    if len(remaining) == 1:
        return None

    # Project through the reader's storage precision. Missing declarations
    # can fill the remaining slots, but do not assert a format default.
    native = gemmi.Atom()
    scores = []
    for record in records:
        value = record.occupancy
        if isinstance(value, FieldGap):
            scores.append(None)
            continue
        if not 0 <= value <= 1:
            return None
        native.occ = float(value)
        if not remaining[native.occ]:
            return None
        remaining[native.occ] -= 1
        scores.append(native.occ)

    residual = [score for score, count in remaining.items() if count]
    if len(residual) > 1:
        return None
    return [score if score is not None else residual[0] for score in scores]


_Bucket = tuple[int, float | None]


def _compatible_records(
    structure: gemmi.Structure,
    slots: list[tuple[int, int, int]],
    records: tuple[CoordinateRecord, ...],
) -> list[tuple[CoordinateRecord, ...]]:
    """Return suppliers extendible to a complete native matching."""
    atoms = [structure[0][ci][ri][ai] for ci, ri, ai in slots]
    scores = _native_occupancies(atoms, records)
    declared: dict[tuple[_Bucket, str], list[CoordinateRecord]] = defaultdict(list)
    inferred: dict[_Bucket, list[CoordinateRecord]] = defaultdict(list)
    buckets: Counter[_Bucket] = Counter()
    for i, record in enumerate(records):
        if isinstance(record.formal_charge, FieldGap):
            return []
        bucket = (record.formal_charge or 0, scores[i] if scores is not None else None)
        buckets[bucket] += 1
        if record.declared_element:
            declared[bucket, gemmi.Element(record.declared_element).name].append(record)
        else:
            inferred[bucket].append(record)
    keys = [
        ((atom.charge, atom.occ if scores is not None else None), atom.element.name)
        for atom in atoms
    ]
    counts = Counter(keys)
    if buckets != Counter(bucket for bucket, _ in keys) or any(
        len(rows) > counts[key] for key, rows in declared.items()
    ):
        return []

    # A row without an element can fill only the remaining slots of
    # its bucket. Slots with the same native key are interchangeable.
    groups = {}
    for key, count in counts.items():
        rows = declared[key]
        if len(rows) < count:
            rows = rows + inferred[key[0]]
        groups[key] = tuple(rows)
    return [groups[key] for key in keys]


def _pdb_formal_charge(token: str) -> int | None | FieldGap:
    """Distinguish an omitted charge from explicit signed zero.

    Parameters
    ----------
    token : str
        Stripped formal charge field.

    Returns
    -------
    int, None or FieldGap
        Signed charge, no declaration or an invalid token.
    """
    if not token:
        return None
    if len(token) == 2 and token[0] in "0123456789" and token[1] in "+-":
        return int(token[0]) * (-1 if token[1] == "-" else 1)
    return FieldGap.INVALID


def _model_number(token: str) -> int | FieldGap:
    if not re.fullmatch(r"[+-]?[0-9]+", token):
        return FieldGap.INVALID
    try:
        return int(token)
    except ValueError:
        return FieldGap.INVALID


def _pdb_scope(line: str) -> ResidueId | str | None:
    if len(line) < 22:
        return None
    chain = normalize_chain_id(line[20:22])
    try:
        number = decode_pdb_integer(line[22:26], width=4)
    except ValueError:
        return chain
    return ResidueId(chain, number, normalize_insertion_code(line[26:27]))


def _has_atom_site_fields(block: gemmi.cif.Block) -> bool:
    """Recognize a partial table without requiring any particular column."""
    for item in block:
        pair = item.pair
        if isinstance(pair, tuple) and pair[0].lower().startswith("_atom_site."):
            return True
        if item.loop is not None and any(
            tag.lower().startswith("_atom_site.") for tag in item.loop.tags
        ):
            return True
    return False


_SITE_FIELDS = (
    "group_PDB",
    "type_symbol",
    "auth_atom_id",
    "label_atom_id",
    "auth_comp_id",
    "label_comp_id",
    "auth_asym_id",
    "label_asym_id",
    "label_entity_id",
    "auth_seq_id",
    "label_seq_id",
    "pdbx_PDB_ins_code",
    "label_alt_id",
    "occupancy",
    "B_iso_or_equiv",
    "pdbx_formal_charge",
    "pdbx_PDB_model_num",
)


def _cif_identifier(tokens: dict[str, str], suffix: str) -> str:
    # Quoted spaces are part of the reader's atom and component names.
    return gemmi.cif.as_string(
        tokens.get("auth_" + suffix, "?")
    ) or gemmi.cif.as_string(tokens.get("label_" + suffix, "?"))


def _cif_record(
    ordinal: int, first_model: int, tokens: dict[str, str]
) -> CoordinateRecord | PopulationGap | None:
    token = _cif_token(tokens.get("pdbx_PDB_model_num"))
    if isinstance(token, str):
        model_number = _model_number(token)
        if isinstance(model_number, int) and gemmi.cif.as_int(token) != first_model:
            return None
    else:
        # A present column with a null maps to Gemmi model 0.
        model_number = token
        if token is not FieldGap.MISSING and first_model != 0:
            return None

    def value(tag: str) -> str:
        return gemmi.cif.as_string(tokens.get(tag, "?"))

    chain = normalize_chain_id(_cif_identifier(tokens, "asym_id"))
    try:
        number = int(_cif_identifier(tokens, "seq_id"))
    except ValueError:
        return PopulationGap(f"mmCIF row {ordinal}: invalid residue number", chain)
    rid = ResidueId(chain, number, normalize_insertion_code(value("pdbx_PDB_ins_code")))
    component = _cif_identifier(tokens, "comp_id")
    atom = _cif_identifier(tokens, "atom_id")
    if not atom.strip() or not component.strip():
        return PopulationGap(f"mmCIF row {ordinal}: incomplete atom identity", rid)
    altloc = normalize_altloc(value("label_alt_id"))
    name = NativeAtomName(rid, component, atom, altloc)
    if model_number is FieldGap.INVALID:
        return PopulationGap(f"mmCIF row {ordinal}: invalid model number", name)
    label = altloc
    if "label_alt_id" not in tokens:
        label = FieldGap.MISSING
    elif tokens["label_alt_id"] == "?":
        label = FieldGap.UNKNOWN
    charge = value("pdbx_formal_charge").strip()
    try:
        formal_charge = int(charge) if charge else None
    except ValueError:
        formal_charge = FieldGap.INVALID
    return CoordinateRecord(
        ordinal,
        model_number,
        name,
        value("group_PDB").strip(),
        value("type_symbol").strip().upper(),
        formal_charge,
        _cif_number(tokens.get("occupancy")),
        _cif_number(tokens.get("B_iso_or_equiv")),
        label,
    )
