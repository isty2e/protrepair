"""Other source declarations at the atoms of a represented O-glycosidic link."""

from dataclasses import replace

import gemmi
import pytest
from tests.support.glycosidic_links import (
    ASN,
    ROOT,
    ROOT_HYDROGENS,
    SER,
    TIP,
    TIP_HYDROGENS,
    UNRESOLVED_HYDROGEN,
    Deposit,
    Site,
    deposited_glycan,
    hydrogens_by_parent,
    prepare_glycan,
)

from protrepair.io import read_structure_string
from protrepair.io.ingress_policy import StructureNormalizationPolicy
from protrepair.io.zero_occupancy import project_zero_occupancy_omissions
from protrepair.structure import AtomRef, ProteinStructure, ResidueId
from protrepair.structure.observation import StructureObservation
from protrepair.structure.provenance import FileFormat

ABSENT_SUGAR = AtomRef(ResidueId("F", 1), "C1")
ROOT_O4 = AtomRef(ROOT, "O4")
LEU = ResidueId("A", 206)
LINKED_ATOMS = pytest.mark.parametrize(
    ("ref", "unresolved"),
    ((SER.ref, {SER.residue_id, ROOT}), (ROOT_O4, {ROOT, TIP})),
    ids=("serine", "sugar"),
)


def _labelled(line: str, residue_id: ResidueId, altloc: str, component: str) -> str:
    """Qualify every reference to one residue in an atom or LINK record."""
    for start in (12, 42) if line.startswith("LINK") else (12,):
        if line[start + 9 : start + 14] == (
            f"{residue_id.chain_id}{residue_id.seq_num:4d}"
        ):
            name = component or line[start + 5 : start + 8]
            line = f"{line[: start + 4]}{altloc}{name}{line[start + 8 :]}"
    return line


def _with_minor_pose(
    deposit: Deposit, residue_id: ResidueId, component: str = ""
) -> str:
    """Add a second pose of one residue and declare its links in both poses."""
    lines: list[str] = []
    for line in deposit.text().splitlines():
        major = _labelled(line, residue_id, "A", "")
        minor = _labelled(line, residue_id, "B", component)
        if major == line:
            lines.append(line)
        elif line.startswith("LINK"):
            lines.extend((major, minor))
        else:
            x = float(line[30:38]) + 0.15
            lines.append(f"{major[:54]}  0.60{major[60:]}")
            lines.append(f"{minor[:30]}{x:8.3f}{minor[38:54]}  0.40{minor[60:]}")
    return "\n".join(lines) + "\n"


def _coordinate(deposit: Deposit, ref: AtomRef) -> None:
    """Declare coordination by a zinc that the atom records do not contain."""
    deposit.links.append(
        f"LINK        {deposit.atoms[ref][12:26]}{'':16}"
        "ZN    ZN E   1     1555   1555  2.10"
    )


def _written(text: str, file_format: FileFormat) -> str:
    if file_format is FileFormat.MMCIF:
        return gemmi.read_pdb_string(text).make_mmcif_document().as_string()
    return text


def _observation(source: ProteinStructure) -> StructureObservation:
    observation = source.provenance.ingress.observation
    assert observation is not None
    return observation


def _with_marker_only_evidence(source: ProteinStructure) -> ProteinStructure:
    """Add an incoming Ser marker whose own declaration was not supplied."""
    observation = _observation(source)
    marked = StructureObservation.from_source_facets(
        constitution=observation.constitution,
        geometry=observation.geometry,
        topology=observation.topology,
        occupancy_signs=observation.occupancy_signs,
        ambiguous_formal_charges=observation.ambiguous_formal_charges,
        source_connections=observation.unresolved_polymer_links,
        unresolved_polymer_endpoints=frozenset((SER.ref,)),
    )
    provenance = source.provenance
    return source.with_provenance(
        replace(provenance, ingress=replace(provenance.ingress, observation=marked))
    )


def _assert_outcome(
    source: ProteinStructure,
    site: Site,
    unresolved: set[ResidueId],
    *,
    incomplete: frozenset[ResidueId] = frozenset(),
) -> None:
    """Check the refused residues and the hydrogens written on the rest."""
    result = prepare_glycan(source)
    assert unresolved == {
        issue.residue_id
        for issue in result.issues
        if issue.kind in UNRESOLVED_HYDROGEN and issue.residue_id not in incomplete
    }

    for residue_id, hydrogens in (
        (site.residue_id, site.hydrogens),
        (ROOT, ROOT_HYDROGENS),
        (TIP, TIP_HYDROGENS),
    ):
        written = hydrogens_by_parent(result.structure, residue_id)
        if residue_id in unresolved and residue_id != site.residue_id:
            assert not written
        else:
            assert written == hydrogens


@pytest.mark.parametrize("file_format", (FileFormat.PDB, FileFormat.MMCIF))
@pytest.mark.parametrize(
    ("site", "residue_id", "component"),
    (
        (ASN, ROOT, ""),
        (ASN, TIP, ""),
        (ASN, TIP, "NDG"),
        (SER, SER.residue_id, ""),
        (SER, ROOT, ""),
    ),
)
def test_discarded_pose_is_not_another_partner(
    site: Site, residue_id: ResidueId, component: str, file_format: FileFormat
) -> None:
    text = _with_minor_pose(deposited_glycan(site), residue_id, component)
    source = read_structure_string(_written(text, file_format), file_format)
    observation = _observation(source)
    assert (
        observation.unresolved_polymer_endpoints
        or observation.unresolved_non_polymer_links
    )
    _assert_outcome(source, site, set())


def test_discarded_pose_bonded_elsewhere_is_another_partner() -> None:
    deposit = deposited_glycan(SER)
    deposit.link(SER.ref, AtomRef(TIP, "C1"))
    row = _labelled(deposit.links.pop(), TIP, "B", "")
    text = f"{row}\n{_with_minor_pose(deposit, TIP)}"
    source = read_structure_string(text, FileFormat.PDB)
    _assert_outcome(source, SER, {SER.residue_id, ROOT})


@pytest.mark.parametrize("file_format", (FileFormat.PDB, FileFormat.MMCIF))
@pytest.mark.parametrize("present", (True, False), ids=("present", "absent"))
@pytest.mark.parametrize("ref", (SER.ref, ROOT_O4), ids=("serine", "sugar"))
def test_metal_is_not_another_covalent_partner(
    ref: AtomRef, present: bool, file_format: FileFormat
) -> None:
    deposit = deposited_glycan(SER)
    _coordinate(deposit, ref)
    x, y, z = deposit.position(ref)
    deposit.atoms[AtomRef(ResidueId("E", 1), "ZN")] = (
        f"HETATM 9999 ZN    ZN E   1    {x:8.3f}{y + 2.1:8.3f}{z:8.3f}"
        f"  1.00 20.00{'':10}ZN  "
    )
    text = _written(deposit.text(), file_format)
    if not present:
        # Gemmi would also drop the declaration of an atom absent before writing.
        text = "\n".join(
            line
            for line in text.splitlines()
            if not (line.startswith("HETATM") and "ZN" in line)
        )

    source = read_structure_string(text, file_format)
    if not present:
        # Protonation and coordination checks still need this endpoint.
        observation = _observation(source)
        assert ref in observation.unresolved_polymer_endpoints | {
            end.atom_ref
            for link in observation.unresolved_non_polymer_links
            for end in link.endpoint_pair()
        }
    _assert_outcome(source, SER, set())


@pytest.mark.parametrize("companion", ("metal", "pose"))
@LINKED_ATOMS
def test_absent_covalent_partner_counts_beside_other_declarations(
    ref: AtomRef, unresolved: set[ResidueId], companion: str
) -> None:
    deposit = deposited_glycan(SER)
    deposit.link(ref, ABSENT_SUGAR)
    if companion == "metal":
        _coordinate(deposit, ref)
        text = deposit.text()
    else:
        partner = ROOT if ref == SER.ref else TIP
        text = _with_minor_pose(deposit, partner)
    _assert_outcome(read_structure_string(text, FileFormat.PDB), SER, unresolved)


@pytest.mark.parametrize(
    ("evidence", "unresolved"),
    (
        ("metal", set[ResidueId]()),
        ("metal and sugar", {SER.residue_id, ROOT}),
        ("metal and marker", {SER.residue_id, ROOT}),
    ),
)
@pytest.mark.parametrize("project", (False, True), ids=("selected", "projected"))
def test_absent_metal_does_not_hide_other_evidence_at_the_same_atom(
    evidence: str, unresolved: set[ResidueId], project: bool
) -> None:
    deposit = deposited_glycan(SER)
    _coordinate(deposit, SER.ref)
    if evidence == "metal and sugar":
        deposit.link(SER.ref, ABSENT_SUGAR)
    for ref, line in deposit.atoms.items():
        if ref.residue_id == LEU and ref.atom_name in {"CG", "CD1", "CD2"}:
            deposit.atoms[ref] = f"{line[:54]}  0.00{line[60:]}"

    source = deposit.read()
    if evidence == "metal and marker":
        source = _with_marker_only_evidence(source)
    if project:
        omissions = read_structure_string(
            deposit.text(),
            FileFormat.PDB,
            policy=StructureNormalizationPolicy(
                omit_zero_occupancy_sidechain_heavy_atoms=True
            ),
        ).provenance.ingress.zero_occupancy_omissions
        assert {o.source_identity.atom_ref.residue_id for o in omissions or ()} == {LEU}
        source = project_zero_occupancy_omissions(
            source, atom_omissions=omissions, residue_omissions=None
        )
    assert _observation(source).unresolved_polymer_endpoints == {SER.ref}
    _assert_outcome(source, SER, unresolved, incomplete=frozenset((LEU,)))
