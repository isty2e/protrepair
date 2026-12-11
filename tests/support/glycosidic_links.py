"""Small glycosidic-link structures and graph observations shared by workflow tests."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from protrepair import process_structure
from protrepair.diagnostics.kinds import ValidationIssueKind
from protrepair.io import read_structure_string
from protrepair.sources.chemistry import RetainedChemistryOverride
from protrepair.state import HydrogenCoverageState
from protrepair.structure import AtomRef, ProteinStructure, ResidueId
from protrepair.structure.provenance import FileFormat
from protrepair.structure.topology import StructureTopology, TopologyBond
from protrepair.workflow.contracts import LigandPolicy, StructureIngressOptions
from protrepair.workflow.contracts.result import ProcessResult
from tests.support.request_builders import whole_structure_requested_goals

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
DEPOSIT_2Z62 = FIXTURES / "corpus/pdb2z62.ent"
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


def deposited_glycan(site: Site) -> Deposit:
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


def prepare_glycan(
    source: ProteinStructure, *overrides: RetainedChemistryOverride
) -> ProcessResult:
    """Request complete hydrogen coverage without allowing heavy-atom completion."""
    return process_structure(
        source,
        ingress=StructureIngressOptions(
            ligand_policy=LigandPolicy.KEEP,
            retained_non_polymer_chemistry_overrides=overrides,
        ),
        requested_goals=COMPLETE_HYDROGENS,
    )


def hydrogens_by_parent(
    structure: ProteinStructure, residue_id: ResidueId
) -> Counter[str]:
    """Count written hydrogens by their bonded parent."""
    return Counter(
        structure.topology.residue_hydrogen_anchor_by_name(
            constitution=structure.constitution,
            residue_index=structure.constitution.residue_index(residue_id),
        ).values()
    )


def bond(
    structure: ProteinStructure, first: AtomRef, second: AtomRef
) -> TopologyBond | None:
    """Read a bond by its two atom identities."""
    return structure.topology.bond_between(
        structure.constitution.atom_index(first),
        structure.constitution.atom_index(second),
    )


def with_bonds(
    source: ProteinStructure, bonds: tuple[TopologyBond, ...]
) -> ProteinStructure:
    """Replace the current bond graph while preserving the source observation."""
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
