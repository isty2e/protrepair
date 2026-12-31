"""gemmi-backed canonical structure ingress for coordinate formats."""

import itertools
from collections import Counter
from math import isfinite
from os import PathLike
from pathlib import Path

from protrepair.errors import (
    ProtrepairError,
    StructureInputTooLargeError,
    StructureNormalizationError,
)
from protrepair.io.atom_declarations import (
    DeclarationCapture,
    DeclarationTable,
    NativeAtomName,
    PdbCoordinate,
    PopulationGap,
)
from protrepair.io.deposited_peptide import (
    MmcifSequenceSlot,
    PdbSequenceSlot,
    mmcif_peptide_paths,
    pdb_peptide_paths,
    pdb_seqres_sequences,
)
from protrepair.io.gemmi_normalization import (
    gemmi,
    infer_file_format,
    to_gemmi_coor_format,
)
from protrepair.io.ingress_policy import StructureNormalizationPolicy
from protrepair.io.pdb_records import (
    decode_pdb_integer,
    pdb_entry_lines,
)
from protrepair.io.peptide_link_evidence import (
    cif_uncertain_peptide_ports,
    pdb_uncertain_peptide_ports,
)
from protrepair.io.source_identity import (
    normalize_altloc,
    normalize_chain_id,
    normalize_insertion_code,
)
from protrepair.io.source_peptide import SourcePolymerLabels
from protrepair.io.source_peptide_caps import PdbCapSourceContext
from protrepair.io.structure_ingress import normalize_raw_structure
from protrepair.io.zero_occupancy import declarations_after_omissions
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.peptide import PEPTIDE_CAP_COMPONENT_IDS
from protrepair.structure.provenance import FileFormat
from protrepair.structure.sequence_boundary import (
    DepositedPeptideBoundary,
    DepositedPeptideSequence,
)
from protrepair.structure.source_connection import SourceAtomIdentity, SourceConnection
from protrepair.structure.topology import (
    BondRelationshipType,
    SourceBondMetadata,
    SourceBondRecordType,
)

MAX_STRUCTURE_INPUT_BYTES = 256 * 1024 * 1024


def read_structure(
    path: Path | str | PathLike[str],
    *,
    policy: StructureNormalizationPolicy | None = None,
) -> ProteinStructure:
    """Read a path-like coordinate file into the canonical first-model structure."""

    source_path = Path(path)
    try:
        _assert_structure_file_size(source_path)
        file_format = infer_file_format(source_path)
        active_policy = StructureNormalizationPolicy() if policy is None else policy
        contents = source_path.read_text(encoding="utf-8")
        return _normalize_structure_text(
            contents,
            file_format=file_format,
            policy=active_policy,
            source_name=source_path.name,
        )
    except ProtrepairError:
        raise
    except UnicodeDecodeError as error:
        raise StructureNormalizationError(
            f"could not decode structure file {source_path.name!r} as UTF-8"
        ) from error
    except OSError as error:
        raise StructureNormalizationError(
            f"could not read structure file {source_path.name!r}: {error.strerror}"
        ) from error
    except (RuntimeError, ValueError) as error:
        raise StructureNormalizationError(
            f"could not parse structure file {source_path.name!r}: {error}"
        ) from error


def read_structure_string(
    contents: str,
    file_format: FileFormat,
    *,
    policy: StructureNormalizationPolicy | None = None,
    source_name: str | None = None,
) -> ProteinStructure:
    """Read an in-memory coordinate payload into the canonical first-model structure."""

    active_policy = StructureNormalizationPolicy() if policy is None else policy
    return read_structure_string_with_policy(
        contents,
        file_format,
        policy=active_policy,
        source_name=source_name,
    )


def read_with_atom_declarations(
    contents: str,
    file_format: FileFormat,
    *,
    policy: StructureNormalizationPolicy | None = None,
    source_name: str | None = None,
) -> tuple[ProteinStructure, DeclarationTable]:
    """Compare selected source declarations with a normal first-model read.

    Parameters
    ----------
    contents : str
        Original coordinate text.
    file_format : FileFormat
        PDB or mmCIF.
    policy : StructureNormalizationPolicy or None, default=None
        The same selection and omission rules as for an ordinary read.
    source_name : str or None, default=None
        Input name recorded by the reader.

    Returns
    -------
    tuple of ProteinStructure and DeclarationTable
        Unmodified reader result and a separate table in observation order.

    Raises
    ------
    StructureInputTooLargeError
        The coordinate text exceeds the reader's size limit.
    StructureNormalizationError
        Parsing or normalization fails under the selected policy.
    """
    capture = DeclarationCapture()
    structure = read_structure_string_with_policy(
        contents,
        file_format,
        policy=StructureNormalizationPolicy() if policy is None else policy,
        source_name=source_name,
        _capture=capture,
    )
    observation = structure.provenance.ingress.observation
    table = capture.selection
    assert observation is not None and table is not None
    if observation is not table.observation:
        table = declarations_after_omissions(table, observation)
    return structure, table


def read_structure_string_with_policy(
    contents: str,
    file_format: FileFormat,
    *,
    policy: StructureNormalizationPolicy,
    source_name: str | None = None,
    _capture: DeclarationCapture | None = None,
) -> ProteinStructure:
    """Read one first-model payload using one canonical normalization policy.

    Parser and normalization failures are exposed as project-owned
    StructureNormalizationError values.
    """

    try:
        return _normalize_structure_text(
            contents,
            file_format=file_format,
            policy=policy,
            source_name=source_name,
            capture=_capture,
        )
    except ProtrepairError:
        raise
    except (RuntimeError, ValueError) as error:
        source = "" if source_name is None else f" {source_name!r}"
        raise StructureNormalizationError(
            f"could not parse structure text{source}: {error}"
        ) from error


def _normalize_structure_text(
    contents: str,
    *,
    file_format: FileFormat,
    policy: StructureNormalizationPolicy,
    source_name: str | None,
    capture: DeclarationCapture | None = None,
) -> ProteinStructure:
    """Parse and normalize one coordinate payload through one boundary path."""

    _assert_structure_text_size(contents, source_name=source_name)
    omit_consecutive_residues = policy.omit_consecutive_zero_occupancy_polymer_residues
    declarations = (
        capture if capture is not None else DeclarationCapture(retain_selection=False)
    )
    source_orders_by_id: dict[str, int | None] = {}
    source_labels_by_residue: dict[ResidueId, frozenset[SourcePolymerLabels]] = {}
    pdb_cap_source = None
    unresolved_conect_ports: frozenset[AtomRef] = frozenset()
    if file_format is FileFormat.PDB:
        raw_structure = gemmi.read_pdb_string(contents)
        coordinates = declarations.read_pdb(contents, raw_structure)
        assert declarations.population is not None
        sequences = pdb_seqres_sequences(contents)
        uncertain_links = (
            pdb_uncertain_peptide_ports(
                contents, include_sidechains=omit_consecutive_residues
            )
            if "LINK" in contents
            else frozenset()
        )
        observe_cap_paths = len(raw_structure) != 0 and any(
            residue.het_flag == "H" and residue.name in PEPTIDE_CAP_COMPONENT_IDS
            for chain in raw_structure[0]
            for residue in chain
        )
        # Validate serials even without CONECT, independently of atom attributes.
        atom_identity_by_serial, duplicate_ports = _first_model_pdb_atom_identities(
            coordinates
        )
        (
            pdb_conect_source_connections,
            first_model_conect_pairs,
            unbound_conect_atoms,
            unresolved_conect_ports,
        ) = _pdb_conect_source_connections(
            contents,
            atom_identity_by_serial=atom_identity_by_serial,
            observe_cap_paths=observe_cap_paths,
            observe_sequence_ports=True,
            include_sidechains=omit_consecutive_residues,
            duplicate_ports=duplicate_ports,
        )
        backbone_link_vetoes = unresolved_conect_ports | uncertain_links
        uncertain_attachment_atoms = (
            (uncertain_links | unresolved_conect_ports)
            if omit_consecutive_residues
            else frozenset()
        )
        unresolved_conect_ports = frozenset(
            ref
            for ref in unresolved_conect_ports
            if (sequences or observe_cap_paths) and ref.atom_name in ("N", "C")
        )
        uncertain_links |= unresolved_conect_ports
        peptide_break_after, adjacent_slots, sequence_slots = _pdb_peptide_slots(
            coordinates,
            declarations.population.gaps,
            observe_cap_paths=observe_cap_paths,
            read_sequence_slots=bool(sequences),
        )
        sequence_boundaries, deposited_sequences = pdb_peptide_paths(
            sequences,
            sequence_slots,
            peptide_break_after,
            remarks=raw_structure.raw_remarks,
        )
        if observe_cap_paths:
            pdb_cap_source = PdbCapSourceContext(
                adjacent_slots,
                first_model_conect_pairs,
                unbound_conect_atoms.union(
                    identity
                    for identity, records in declarations.population.groups.items()
                    if len(records) != 1
                ),
            )
    else:
        source_document = gemmi.cif.Document()
        raw_structure = gemmi.read_structure_string(
            contents,
            True,
            to_gemmi_coor_format(file_format),
            source_document,
        )
        slots, uncertain_chains = declarations.read_mmcif(
            source_document, raw_structure
        )
        assert declarations.population is not None
        pdb_conect_source_connections = ()
        source_labels_by_residue, (sequence_boundaries, deposited_sequences) = (
            _mmcif_peptide_evidence(
                source_document, slots, declarations.population.gaps, uncertain_chains
            )
        )
        source_orders_by_id = _mmcif_connection_orders(source_document)
        uncertain_links = (
            cif_uncertain_peptide_ports(
                source_document.sole_block(),
                source_labels_by_residue,
                include_sidechains=omit_consecutive_residues,
            )
            if len(source_document)
            else frozenset()
        )
        uncertain_attachment_atoms = (
            uncertain_links if omit_consecutive_residues else frozenset()
        )
        peptide_break_after = frozenset()
        backbone_link_vetoes = uncertain_links

    # Typed Gemmi declarations precede untyped PDB CONECT fallback so the
    # canonical endpoint keeps the strongest surviving source fact.
    intra_residue_links: list[SourceConnection] = []
    source_connections = (
        *_source_connections_from_raw_structure(
            raw_structure,
            file_format=file_format,
            orders_by_id=source_orders_by_id,
            local_pdb_links=intra_residue_links if omit_consecutive_residues else None,
        ),
        *pdb_conect_source_connections,
    )
    return normalize_raw_structure(
        raw_structure,
        file_format=file_format,
        policy=policy,
        source_name=source_name,
        source_connections=source_connections,
        declaration_capture=declarations,
        source_peptide_break_after=peptide_break_after,
        source_labels_by_residue=source_labels_by_residue,
        deposited_peptide_boundaries=sequence_boundaries,
        deposited_peptide_sequences=deposited_sequences,
        unresolved_conect_ports=unresolved_conect_ports,
        backbone_link_vetoes=backbone_link_vetoes,
        uncertain_peptide_link_ports=frozenset(
            ref for ref in uncertain_links if ref.atom_name in ("N", "C")
        ),
        uncertain_attachment_atoms=uncertain_attachment_atoms,
        intra_residue_pdb_links=tuple(intra_residue_links),
        pdb_cap_source=pdb_cap_source,
    )


def _assert_structure_file_size(path: Path) -> None:
    """Reject oversized local coordinate files before parser ingress."""

    file_size = path.stat().st_size
    if file_size > MAX_STRUCTURE_INPUT_BYTES:
        raise StructureInputTooLargeError(
            "structure input file exceeds "
            f"{MAX_STRUCTURE_INPUT_BYTES} bytes: {path.name}"
        )


def _assert_structure_text_size(
    contents: str,
    *,
    source_name: str | None,
) -> None:
    """Reject oversized in-memory coordinate payloads before parser ingress."""

    if len(contents) > MAX_STRUCTURE_INPUT_BYTES:
        source = "" if source_name is None else f": {source_name}"
        raise StructureInputTooLargeError(
            "structure input text exceeds "
            f"{MAX_STRUCTURE_INPUT_BYTES} characters{source}"
        )


def _source_connections_from_raw_structure(
    raw_structure: gemmi.Structure,
    *,
    file_format: FileFormat,
    orders_by_id: dict[str, int | None] | None = None,
    local_pdb_links: list[SourceConnection] | None = None,
) -> tuple[SourceConnection, ...]:
    """Project Gemmi connection records into boundary-normalized facts."""

    source_connections: list[SourceConnection] = []
    for connection in raw_structure.connections:
        endpoint_1 = _source_atom_identity_from_connection_partner(connection.partner1)
        endpoint_2 = _source_atom_identity_from_connection_partner(connection.partner2)
        if endpoint_1 is None or endpoint_2 is None:
            continue
        if endpoint_1.atom_ref == endpoint_2.atom_ref:
            continue
        destination = source_connections
        if (
            file_format is FileFormat.PDB
            and endpoint_1.atom_ref.residue_id == endpoint_2.atom_ref.residue_id
        ):
            if local_pdb_links is None:
                continue
            destination = local_pdb_links

        relationship_type = _relationship_type_from_connection(connection.type)
        destination.append(
            SourceConnection(
                endpoint_1=endpoint_1,
                endpoint_2=endpoint_2,
                source_metadata=SourceBondMetadata(
                    reported_relationship_type=relationship_type,
                    record_type=_source_connection_record_type(
                        file_format=file_format,
                        relationship_type=relationship_type,
                    ),
                    source_id=connection.link_id or connection.name,
                    reported_distance_angstrom=_normalize_reported_connection_distance(
                        connection.reported_distance
                    ),
                    reported_order=None
                    if orders_by_id is None
                    else orders_by_id.get(connection.name),
                ),
            )
        )

    return tuple(dict.fromkeys(source_connections))


def _mmcif_connection_orders(document: gemmi.cif.Document) -> dict[str, int | None]:
    """Read order evidence that Gemmi's Connection object does not expose."""
    orders: dict[str, int | None] = {}
    if not document:
        return orders
    tokens = {"sing": 1, "doub": 2, "trip": 3, "quad": 4}
    for row in document[0].find("_struct_conn.", ["id", "?pdbx_value_order"]):
        source_id = gemmi.cif.as_string(row[0])
        raw_token = row[1] if row.has(1) else "?"
        if raw_token in {"?", "."}:
            order = None
        else:
            token = gemmi.cif.as_string(raw_token).lower()
            order = tokens.get(token)
            if order is None:
                raise StructureNormalizationError(
                    f"unsupported struct_conn bond order: {token!r}"
                )
        if source_id in orders and orders[source_id] != order:
            raise StructureNormalizationError(
                f"conflicting struct_conn orders for id {source_id!r}"
            )
        orders[source_id] = order
    return orders


def _source_connection_record_type(
    *,
    file_format: FileFormat,
    relationship_type: BondRelationshipType,
) -> SourceBondRecordType:
    """Return the source record contract for one Gemmi connection."""

    if file_format is FileFormat.MMCIF:
        return SourceBondRecordType.MMCIF_STRUCT_CONN
    if relationship_type is BondRelationshipType.DISULFIDE:
        return SourceBondRecordType.PDB_SSBOND
    return SourceBondRecordType.PDB_LINK


def _source_atom_identity_from_connection_partner(
    partner: gemmi.AtomAddress,
) -> SourceAtomIdentity | None:
    """Return a normalized endpoint for one Gemmi connection partner."""

    atom_name = partner.atom_name.strip()
    component_id = partner.res_id.name.strip()
    seq_num = partner.res_id.seqid.num
    if not atom_name or not component_id or seq_num is None:
        return None

    return SourceAtomIdentity(
        atom_ref=AtomRef(
            residue_id=ResidueId(
                chain_id=normalize_chain_id(partner.chain_name),
                seq_num=int(seq_num),
                insertion_code=normalize_insertion_code(partner.res_id.seqid.icode),
            ),
            atom_name=atom_name,
        ),
        component_id=component_id,
        altloc=normalize_altloc(partner.altloc),
    )


def _relationship_type_from_connection(
    connection_type: gemmi.ConnectionType,
) -> BondRelationshipType:
    """Map one Gemmi connection type into canonical relationship semantics."""

    if connection_type is gemmi.ConnectionType.Covale:
        return BondRelationshipType.COVALENT
    if connection_type is gemmi.ConnectionType.Disulf:
        return BondRelationshipType.DISULFIDE
    if connection_type is gemmi.ConnectionType.Hydrog:
        return BondRelationshipType.HYDROGEN_BOND
    if connection_type is gemmi.ConnectionType.MetalC:
        return BondRelationshipType.METAL_COORDINATION
    return BondRelationshipType.UNKNOWN


def _normalize_reported_connection_distance(
    reported_distance: float,
) -> float | None:
    """Return a positive finite source distance when one was reported."""

    try:
        normalized_distance = float(reported_distance)
    except (TypeError, ValueError):
        return None
    if not isfinite(normalized_distance) or normalized_distance <= 0.0:
        return None
    return normalized_distance


def _pdb_conect_source_connections(
    contents: str,
    *,
    atom_identity_by_serial: dict[int, SourceAtomIdentity],
    observe_cap_paths: bool,
    observe_sequence_ports: bool,
    duplicate_ports: dict[int, tuple[AtomRef, ...]],
    include_sidechains: bool = False,
) -> tuple[
    tuple[SourceConnection, ...],
    frozenset[tuple[SourceAtomIdentity, SourceAtomIdentity]],
    frozenset[SourceAtomIdentity],
    frozenset[AtomRef],
]:
    """Decode CONECT and retain model and serial facts for cap qualification."""

    connections_by_pair: dict[
        tuple[SourceAtomIdentity, SourceAtomIdentity], SourceConnection
    ] = {}
    directed_counts: Counter[tuple[int, int]] = Counter()
    seen_rows: set[tuple[int, tuple[int, ...]]] = set()
    unbound_atoms: set[SourceAtomIdentity] = set()
    first_model_serial_pairs: set[tuple[int, int]] = set()
    unresolved_ports: set[AtomRef] = set()
    explicit_model_count = 0
    in_later_model = False
    for line in pdb_entry_lines(contents):
        if observe_cap_paths or observe_sequence_ports:
            if line.startswith("MODEL"):
                explicit_model_count += 1
                in_later_model = explicit_model_count > 1
            elif line.startswith("ENDMDL"):
                in_later_model = False
        if not line.startswith("CONECT"):
            continue

        source, targets = _pdb_conect_serials(
            line, observe_blank_source=observe_cap_paths or observe_sequence_ports
        )
        unbound_serial = (observe_cap_paths or observe_sequence_ports) and (
            source is None
            or source not in atom_identity_by_serial
            or any(target not in atom_identity_by_serial for target in targets)
        )
        if unbound_serial or (
            observe_sequence_ports and (not targets or source in targets)
        ):
            identifiable = tuple(
                atom_identity_by_serial[serial]
                for serial in (source, *targets)
                if serial is not None and serial in atom_identity_by_serial
            )
            if observe_cap_paths and targets and unbound_serial:
                unbound_atoms.update(identifiable)
            if observe_sequence_ports and not in_later_model:
                unresolved_ports.update(
                    atom.atom_ref
                    for atom in identifiable
                    if include_sidechains or atom.atom_ref.atom_name in {"C", "N"}
                )
                unresolved_ports.update(
                    ref
                    for serial in (source, *targets)
                    if serial is not None
                    for ref in duplicate_ports.get(serial, ())
                    if include_sidechains or ref.atom_name in {"C", "N"}
                )
        if not targets or source is None or source not in atom_identity_by_serial:
            continue
        if observe_cap_paths and not in_later_model:
            first_model_serial_pairs.update((source, target) for target in targets)
        row = (source, tuple(sorted(targets)))
        if row in seen_rows:
            continue
        seen_rows.add(row)
        directed_counts.update((source, target) for target in targets)

    first_model_pairs: set[tuple[SourceAtomIdentity, SourceAtomIdentity]] = set()
    for (source_serial, target_serial), multiplicity in directed_counts.items():
        source_identity = atom_identity_by_serial[source_serial]
        target_identity = atom_identity_by_serial.get(target_serial)
        if (
            target_identity is None
            or target_identity.atom_ref == source_identity.atom_ref
        ):
            continue
        if multiplicity > 4:
            raise StructureNormalizationError(
                "CONECT bond order exceeds quadruple multiplicity"
            )
        connection = SourceConnection(
            endpoint_1=source_identity,
            endpoint_2=target_identity,
            source_metadata=SourceBondMetadata(
                record_type=SourceBondRecordType.PDB_CONECT,
                source_id="CONECT",
                reported_order=multiplicity if multiplicity > 1 else None,
            ),
        )
        pair = connection.endpoint_pair()
        if (source_serial, target_serial) in first_model_serial_pairs:
            first_model_pairs.add(pair)
        existing = connections_by_pair.get(pair)
        connections_by_pair[pair] = (
            connection if existing is None else existing.merge(connection)
        )

    return (
        tuple(connections_by_pair.values()),
        frozenset(first_model_pairs),
        frozenset(unbound_atoms),
        frozenset(unresolved_ports),
    )


def _first_model_pdb_atom_identities(
    coordinates: list[PdbCoordinate | None],
) -> tuple[dict[int, SourceAtomIdentity], dict[int, tuple[AtomRef, ...]]]:
    """Separate usable first-model serials from possible ports on duplicate serials.

    CONECT is lowered onto the canonical first-model structure, so serial reuse
    in later MODEL sections does not make a first-model serial ambiguous. After
    first-model ENDMDL, atom records are treated as outside model one even when
    malformed trailing atoms appear without another MODEL record.
    """

    records_by_serial: dict[int, list[SourceAtomIdentity]] = {}
    for row in coordinates:
        if row is not None:
            records_by_serial.setdefault(row.serial, []).append(row.identity)

    unique = {
        serial: records[0]
        for serial, records in records_by_serial.items()
        if len(records) == 1
    }
    return unique, {
        serial: tuple(r.atom_ref for r in records)
        for serial, records in records_by_serial.items()
        if len(records) > 1
    }


def _pdb_peptide_slots(
    coordinates: list[PdbCoordinate | None],
    gaps: tuple[PopulationGap, ...],
    *,
    observe_cap_paths: bool,
    read_sequence_slots: bool,
) -> tuple[
    frozenset[ResidueId],
    frozenset[tuple[ResidueId, ResidueId]],
    list[PdbSequenceSlot],
]:
    """Read TER boundaries and first-model residue order before projection."""

    peptide_break_after: set[ResidueId] = set()
    previous_residue: ResidueId | None = None
    source_slots: list[tuple[ResidueId, str, str]] = []
    previous_slot: tuple[ResidueId, str, str] | None = None
    sequence_slots: list[PdbSequenceSlot] = []
    sequence_key: tuple[ResidueId, str, str, bool] | None = None
    for row in coordinates:
        if row is None:
            if previous_residue is not None:
                peptide_break_after.add(previous_residue)
            previous_slot = None
            sequence_key = None
            continue
        identity = row.identity
        previous_residue = identity.atom_ref.residue_id
        if read_sequence_slots:
            key = (
                previous_residue,
                identity.component_id,
                row.segment,
                row.hetero,
            )
            if key != sequence_key:
                sequence_slots.append(PdbSequenceSlot(*key))
                sequence_key = key
            if sequence_slots[-1].hetero and identity.atom_ref.atom_name in {
                "N",
                "CA",
                "C",
            }:
                sequence_slots[-1].backbone_names.add(identity.atom_ref.atom_name)
        if observe_cap_paths:
            slot = (previous_residue, identity.component_id, row.segment)
            if slot != previous_slot:
                source_slots.append(slot)
                previous_slot = slot

    unaddressable_chains = _chains_with_gaps(gaps)
    slot_counts = Counter(residue_id for residue_id, _, _ in source_slots)
    adjacent_slots = frozenset(
        (first, second)
        for (first, _, first_segment), (
            second,
            _,
            second_segment,
        ) in itertools.pairwise(source_slots)
        if first.immediately_precedes(second)
        and first not in peptide_break_after
        and first_segment == second_segment
        and slot_counts[first] == slot_counts[second] == 1
    )
    return (
        frozenset(peptide_break_after),
        adjacent_slots,
        [
            slot
            for slot in sequence_slots
            if unaddressable_chains is not None
            and slot.residue_id.chain_id not in unaddressable_chains
        ],
    )


def _mmcif_peptide_evidence(
    document: gemmi.cif.Document,
    slots: list[MmcifSequenceSlot],
    gaps: tuple[PopulationGap, ...],
    uncertain_chains: frozenset[str],
) -> tuple[
    dict[ResidueId, frozenset[SourcePolymerLabels]],
    tuple[tuple[DepositedPeptideBoundary, ...], tuple[DepositedPeptideSequence, ...]],
]:
    """Use only labels attached to rows of the selected coordinate table."""
    labels: dict[ResidueId, set[SourcePolymerLabels]] = {}
    for slot in slots:
        row = slot.labels
        if row.subchain_id or row.entity_id or row.position_token:
            labels.setdefault(slot.residue_id, set()).add(row)

    excluded = _chains_with_gaps(gaps)
    return (
        {rid: frozenset(rows) for rid, rows in labels.items()},
        mmcif_peptide_paths(
            document[0], slots, unaddressable_chains=uncertain_chains.union(excluded)
        )
        if slots and excluded is not None
        else ((), ()),
    )


def _chains_with_gaps(gaps: tuple[PopulationGap, ...]) -> set[str] | None:
    """A missing residue can break a sequence claim anywhere on its chain."""
    excluded = set()
    for gap in gaps:
        scope = gap.scope
        if scope is None:
            return None
        if isinstance(scope, NativeAtomName):
            scope = scope.residue
        excluded.add(scope.chain_id if isinstance(scope, ResidueId) else scope)
    return excluded


def _pdb_conect_serials(
    line: str, *, observe_blank_source: bool
) -> tuple[int | None, tuple[int, ...]]:
    """Decode CONECT, optionally retaining targets of a blank source field."""

    source = None
    targets: list[int] = []
    # Accept RDKit's extended fifth/sixth neighbor fields through column 41.
    for offset in range(6, min(len(line), 41), 5):
        field = line[offset : offset + 5]
        if not field.strip():
            if offset == 6 and not observe_blank_source:
                return None, ()
            continue
        try:
            serial = decode_pdb_integer(field.ljust(5), width=5)
        except ValueError as error:
            # A blank source row was ignored by the decoder. Its parseable
            # targets are useful as a veto, but it still cannot declare a bond.
            if offset != 6 and source is None:
                continue
            raise StructureNormalizationError(
                f"invalid PDB CONECT serial {field!r}: {error}"
            ) from error
        if offset == 6:
            source = serial
        else:
            targets.append(serial)

    return source, tuple(targets)
