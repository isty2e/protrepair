"""Fixed-column identities and the uppercase Gemmi PDB integer dialect."""

from collections.abc import Iterator
from typing import Literal

from protrepair.io.source_identity import (
    normalize_altloc,
    normalize_chain_id,
    normalize_insertion_code,
)
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.source_connection import SourceAtomIdentity

PDB_MAX_ATOM_SERIAL = 43770015
PDB_MAX_RESIDUE_NUMBER = 1223055
_BASE36_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def pdb_entry_lines(contents: str) -> Iterator[str]:
    """Yield records of the entry supplied to the native PDB reader.

    Parameters
    ----------
    contents : str
        Text passed to the parser, after any file newline translation.

    Yields
    ------
    str
        One line without its LF or CRLF terminator. Records after ENDMDL
        can still describe the entry, in particular CONECT.
    """
    # splitlines() also treats embedded CR and other control characters
    # as record boundaries that the native coordinate reader never saw.
    for line in contents.partition("\0")[0].split("\n"):
        line = line.removesuffix("\r")
        prefix = line[:4].upper()
        if prefix.startswith("END") and prefix[3:] < "0":
            break
        yield line


def first_model_lines(contents: str) -> Iterator[str]:
    """Yield PDB lines up to the first model boundary, including headers.

    Parameters
    ----------
    contents : str
        PDB entry text, with or without explicit MODEL records.

    Yields
    ------
    str
        Original lines in order, so enumeration preserves record numbers.
    """
    started = False
    for line in pdb_entry_lines(contents):
        prefix = line[:4].upper()
        if prefix == "ENDM" or (started and prefix == "MODE"):
            break
        if prefix in ("MODE", "ATOM", "HETA"):
            started = True
        yield line


def pdb_text_field_fits(value: str, *, width: int) -> bool:
    """Check whether text fits a fixed-width printable ASCII field.

    Parameters
    ----------
    value : str
        Unpadded text, including an allowed empty field.
    width : int
        Maximum number of columns.

    Returns
    -------
    bool
        Whether the value fits without truncation or encoding loss.
    """
    return (
        len(value) <= width and value.isascii() and (not value or value.isprintable())
    )


def decode_pdb_integer(field: str, *, width: Literal[4, 5]) -> int:
    """Decode decimal or uppercase hybrid-36 without accepting the lowercase block.

    Parameters
    ----------
    field : str
        Complete fixed-width field, including decimal padding.
    width : Literal[4, 5]
        Residue-number or atom-serial width.

    Returns
    -------
    int
        The identifier represented by the field.

    Raises
    ------
    ValueError
        The field is not in the supported integer dialect.
    """
    if len(field) == width and field.isascii():
        token = field.strip()
        digits = token[1:] if token.startswith(("-", "+")) else token
        if digits and all("0" <= c <= "9" for c in digits):
            return int(token)
        if "A" <= field[0] <= "Z" and all(c in _BASE36_DIGITS for c in field):
            return int(field, 36) - 10 * 36 ** (width - 1) + 10**width
    raise ValueError(f"unsupported {width}-column PDB integer {field!r}")


def encode_pdb_integer(value: int, *, width: Literal[4, 5]) -> str:
    """Encode one bounded decimal or uppercase hybrid-36 identifier.

    Parameters
    ----------
    value : int
        Identifier to encode; decimal negatives must fit the field.
    width : Literal[4, 5]
        Residue-number or atom-serial width.

    Returns
    -------
    str
        A complete fixed-width field.

    Raises
    ------
    ValueError
        The identifier would overflow or wrap the supported alphabet.
    """
    if -(10 ** (width - 1) - 1) <= value < 10**width:
        return f"{value:>{width}}"
    encoded = value + 10 * 36 ** (width - 1) - 10**width
    if value < 10**width or encoded >= 36**width:
        raise ValueError(f"PDB integer {value} exceeds the {width}-column range")
    characters: list[str] = []
    for _ in range(width):
        encoded, digit = divmod(encoded, 36)
        characters.append(_BASE36_DIGITS[digit])
    return "".join(reversed(characters))


def pdb_atom_identity(line: str) -> SourceAtomIdentity | None:
    """Read atom identity independently of the serial field.

    Parameters
    ----------
    line : str
        One PDB record, including fixed-column padding.

    Returns
    -------
    SourceAtomIdentity or None
        Identity for a populated ATOM/HETATM record, or no identity otherwise.

    Raises
    ------
    ValueError
        A populated residue number has unsupported encoding.
    """
    fields = _pdb_atom_identity_fields(line)
    if fields is None:
        return None
    atom_name, component, chain, number, insertion, altloc = fields
    return SourceAtomIdentity(
        atom_ref=AtomRef(
            residue_id=ResidueId(
                chain_id=chain,
                seq_num=number,
                insertion_code=insertion,
            ),
            atom_name=atom_name,
        ),
        component_id=component,
        altloc=altloc,
    )


def pdb_atom_identity_matches(
    line: str,
    atom_ref: AtomRef,
    component_id: str,
    altloc: str | None,
) -> bool:
    """Compare a record with canonical identity without constructing source objects.

    Parameters
    ----------
    line : str
        One fixed-column PDB record.
    atom_ref : AtomRef
        Expected canonical residue and atom name.
    component_id : str
        Expected canonical uppercase component identifier.
    altloc : str or None
        Expected normalized alternate location.

    Returns
    -------
    bool
        Whether every source identity field matches the expected identity.

    Raises
    ------
    ValueError
        A populated residue number has unsupported encoding.
    """
    return _pdb_atom_identity_fields(line) == (
        atom_ref.atom_name,
        component_id,
        atom_ref.residue_id.chain_id,
        atom_ref.residue_id.seq_num,
        atom_ref.residue_id.insertion_code,
        altloc,
    )


def _pdb_atom_identity_fields(
    line: str,
) -> tuple[str, str, str, int, str | None, str | None] | None:
    if not line.startswith(("ATOM  ", "HETATM")):
        return None
    atom_name, component = line[12:16].strip(), line[17:20].strip()
    if not atom_name or not component or not line[22:26].strip():
        return None
    return (
        atom_name.upper(),
        component.upper(),
        normalize_chain_id(line[20:22]),
        decode_pdb_integer(line[22:26], width=4),
        normalize_insertion_code(line[26:27]),
        normalize_altloc(line[16:17]),
    )
