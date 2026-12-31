"""Original structure observations, independent of the current repaired graph."""

from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType

from protrepair.errors import ModelInvariantError
from protrepair.structure.constitution import (
    ResidueRole,
    ResidueSite,
    StructureConstitution,
)
from protrepair.structure.geometry import StructureGeometry
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.sequence_boundary import (
    DepositedPeptideBoundary,
    PeptideSequenceBoundary,
)
from protrepair.structure.source_connection import SourceAtomIdentity, SourceConnection
from protrepair.structure.topology import (
    BondProvenance,
    BondRelationshipType,
    StructureTopology,
    TopologyBond,
)


class FieldGap(Enum):
    """Reason the input records cannot establish a field or a claim about it."""

    MISSING = "missing"
    UNKNOWN = "unknown"
    INAPPLICABLE = "inapplicable"
    INVALID = "invalid"
    AMBIGUOUS = "ambiguous"
    UNBOUND = "unbound"


class OccupancySign(Enum):
    """What all possible source records establish, before numeric conversion."""

    ZERO = "zero"
    POSITIVE = "positive"


@dataclass(frozen=True, slots=True)
class StructureObservation:
    """Keep selected input facts in their original atom address space.

    Parameters
    ----------
    constitution : StructureConstitution
        Original selected atom identities, including observed H/D/T.
    geometry : StructureGeometry
        Original coordinates, retained even when current parents move.
    topology : StructureTopology
        Reported charges and source-explicit bonds only. Unreported orders are
        None and unreported relationships are UNKNOWN, not template-filled
        values. Missing H is not negative evidence.
    excluded_coordination_connections : tuple[SourceConnection, ...]
        Typed declarations to partners removed by source normalization. These
        endpoints do not become atoms or bonds in the selected address space.
    unresolved_non_polymer_links : tuple[SourceConnection, ...]
        Additional inter-residue declarations with only the retained
        non-polymer endpoint represented. They cannot establish a bond or
        certify that the retained site is chemically isolated.
    unresolved_polymer_endpoints : frozenset[AtomRef]
        Selected polymer endpoints whose declared external partner was excluded.
    unresolved_polymer_links : tuple[SourceConnection, ...]
        Every declaration at some of those endpoints. An endpoint without an
        entry has declarations of unknown type and partner.
    unverified_polymer_ports : frozenset[AtomRef]
        Outer backbone ports whose position in a declared sequence is unverified.
    deposited_peptide_boundaries : tuple[DepositedPeptideBoundary, ...]
        Declared ends and obligatory coordinate gaps at selected polymer residues.
        An absent entry makes neither claim. These facts do not establish vacancy.
    unresolved_conect_ports : frozenset[AtomRef]
        Sequence boundaries touched by a PDB CONECT row with an unbound serial.
        Such a row does not establish a topology bond.
    occupancy_signs : tuple of OccupancySign or FieldGap
        Declaration evidence in source slot order. Empty if the caller
        supplied facets without the input records.
    ambiguous_formal_charges : frozenset[AtomRef]
        Selected atoms whose possible input rows disagree on whether
        a charge was declared. Their topology has no assigned charge.

    Raises
    ------
    ModelInvariantError
        Facets are misaligned, topology contains inferred chemistry, or excluded
        coordination evidence is untyped or lacks exactly one selected endpoint.
    """

    constitution: StructureConstitution
    geometry: StructureGeometry
    topology: StructureTopology
    occupancy_signs: tuple[OccupancySign | FieldGap, ...] = field(
        default=(), kw_only=True, repr=False
    )
    ambiguous_formal_charges: frozenset[AtomRef] = field(
        default=frozenset(), kw_only=True
    )
    excluded_coordination_connections: tuple[SourceConnection, ...] = ()
    unresolved_non_polymer_links: tuple[SourceConnection, ...] = field(
        default=(), kw_only=True
    )
    unresolved_polymer_endpoints: frozenset[AtomRef] = field(
        default=frozenset(), kw_only=True
    )
    unresolved_polymer_links: tuple[SourceConnection, ...] = field(
        default=(), kw_only=True
    )
    unverified_polymer_ports: frozenset[AtomRef] = field(
        default=frozenset(), kw_only=True
    )
    deposited_peptide_boundaries: tuple[DepositedPeptideBoundary, ...] = field(
        default=(), kw_only=True
    )
    unresolved_conect_ports: frozenset[AtomRef] = field(
        default=frozenset(), kw_only=True
    )
    _bonds_by_residue: Mapping[ResidueId, tuple[TopologyBond, ...]] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        signs = tuple(self.occupancy_signs)
        if signs and (
            len(signs) != len(self.constitution.atom_slots)
            or not all(isinstance(s, (OccupancySign, FieldGap)) for s in signs)
        ):
            raise ModelInvariantError(
                "occupancy declarations must cover every source atom"
            )
        object.__setattr__(self, "occupancy_signs", signs)
        boundaries = tuple(self.deposited_peptide_boundaries)
        unresolved_ports = frozenset(self.unresolved_conect_ports)
        ports: set[AtomRef] = set()
        for fact in boundaries:
            if not fact.identifies_polymer_in(self.constitution) or fact.port in ports:
                raise ModelInvariantError(
                    "sequence boundary must identify one original polymer port"
                )
            ports.add(fact.port)
        if not unresolved_ports.issubset(ports):
            raise ModelInvariantError(
                "undecodable CONECT evidence must identify deposited boundaries"
            )
        object.__setattr__(self, "deposited_peptide_boundaries", boundaries)
        object.__setattr__(self, "unresolved_conect_ports", unresolved_ports)
        if not self.geometry.is_aligned_to(self.constitution):
            raise ModelInvariantError(
                "observation geometry must match its constitution"
            )
        if not self.topology.is_aligned_to(self.constitution):
            raise ModelInvariantError(
                "observation topology must match its constitution"
            )
        ambiguous = frozenset(self.ambiguous_formal_charges)
        for ref in ambiguous:
            index = self.constitution.resolve_atom_index(ref)
            if index is None or self.topology.formal_charge(index) is not None:
                raise ModelInvariantError(
                    "ambiguous charge requires a selected atom without an assigned charge"
                )
        object.__setattr__(self, "ambiguous_formal_charges", ambiguous)
        for bond in self.topology.bonds:
            reported_order = (
                None
                if bond.source_metadata is None
                else bond.source_metadata.reported_order
            )
            reported_relationship = (
                BondRelationshipType.UNKNOWN
                if bond.source_metadata is None
                else bond.source_metadata.reported_relationship_type
            )
            if (
                bond.provenance is not BondProvenance.SOURCE_EXPLICIT
                or bond.order != reported_order
                or bond.relationship_type is not reported_relationship
                or bond.aromatic
            ):
                raise ModelInvariantError(
                    "observation bonds must contain only source declarations"
                )

        excluded_connections = tuple(
            dict.fromkeys(self.excluded_coordination_connections)
        )
        for connection in excluded_connections:
            if (
                connection.source_metadata.reported_relationship_type
                is not BondRelationshipType.METAL_COORDINATION
            ):
                raise ModelInvariantError(
                    "excluded coordination evidence requires a typed declaration"
                )
            retained_count = sum(
                endpoint.resolve_index(self.constitution, self.geometry) is not None
                for endpoint in connection.endpoint_pair()
            )
            if retained_count != 1:
                raise ModelInvariantError(
                    "excluded coordination evidence requires one selected endpoint"
                )
        object.__setattr__(
            self, "excluded_coordination_connections", excluded_connections
        )
        unresolved = tuple(dict.fromkeys(self.unresolved_non_polymer_links))
        if any(
            link.lone_retained_endpoint(self.constitution, self.geometry) is None
            for link in unresolved
        ):
            raise ModelInvariantError(
                "unresolved non-polymer links require exactly one retained endpoint"
            )
        object.__setattr__(self, "unresolved_non_polymer_links", unresolved)

        polymer_links = tuple(dict.fromkeys(self.unresolved_polymer_links))
        for link in polymer_links:
            kept = link.lone_retained_endpoint(
                self.constitution, self.geometry, role=ResidueRole.POLYMER
            )
            if kept is None or kept.atom_ref not in self.unresolved_polymer_endpoints:
                raise ModelInvariantError(
                    "unresolved polymer links must explain an unresolved endpoint"
                )
        object.__setattr__(self, "unresolved_polymer_links", polymer_links)

        by_residue: dict[ResidueId, list[TopologyBond]] = {}
        for bond in self.topology.bonds:
            first = self.constitution.atom_ref_at(bond.atom_index_1).residue_id
            second = self.constitution.atom_ref_at(bond.atom_index_2).residue_id
            by_residue.setdefault(first, []).append(bond)
            if second != first:
                by_residue.setdefault(second, []).append(bond)
        object.__setattr__(
            self,
            "_bonds_by_residue",
            MappingProxyType(
                {residue_id: tuple(bonds) for residue_id, bonds in by_residue.items()}
            ),
        )

    @classmethod
    def from_source_facets(
        cls,
        *,
        constitution: StructureConstitution,
        geometry: StructureGeometry,
        topology: StructureTopology,
        excluded_coordination_connections: tuple[SourceConnection, ...] = (),
        source_connections: tuple[SourceConnection, ...] = (),
        unverified_polymer_ports: frozenset[AtomRef] = frozenset(),
        unresolved_polymer_endpoints: frozenset[AtomRef] = frozenset(),
        unresolved_polymer_links: tuple[SourceConnection, ...] = (),
        deposited_peptide_boundaries: tuple[DepositedPeptideBoundary, ...] = (),
        unresolved_conect_ports: frozenset[AtomRef] = frozenset(),
        occupancy_signs: tuple[OccupancySign | FieldGap, ...] = (),
        ambiguous_formal_charges: frozenset[AtomRef] = frozenset(),
    ) -> "StructureObservation":
        """Capture source facts before any chemistry-changing transformation.

        Parameters
        ----------
        constitution : StructureConstitution
            Selected source atom address space.
        geometry : StructureGeometry
            Geometry in that address space.
        topology : StructureTopology
            Ingress topology whose atom charges still describe input records.
        excluded_coordination_connections : tuple[SourceConnection, ...]
            Typed declarations incident to a retained metal whose other source
            endpoint was encountered in a policy-excluded residue or chain.
        source_connections : tuple[SourceConnection, ...]
            Decoded declarations before projection to pairs of selected atoms.
        unverified_polymer_ports : frozenset[AtomRef]
            Terminal ports that a declared sequence does not confirm.
        unresolved_polymer_endpoints : frozenset[AtomRef]
            Off-graph polymer endpoint evidence carried through a projection.
        unresolved_polymer_links : tuple[SourceConnection, ...]
            Declarations carried with that evidence. A carried endpoint that
            they do not explain stays unexplained by ``source_connections``.
        deposited_peptide_boundaries : tuple[DepositedPeptideBoundary, ...]
            Original sequence facts; only surviving polymer identities are kept.
        unresolved_conect_ports : frozenset[AtomRef]
            Possible endpoints of unbound PDB declarations before selection.
        occupancy_signs : tuple of OccupancySign or FieldGap
            Signs or gaps for the selected records, independent of reader defaults.
        ambiguous_formal_charges : frozenset[AtomRef]
            Selected atoms with conflicting charge declarations.

        Returns
        -------
        StructureObservation
            Snapshot excluding model-resolved bonds and filled bond semantics.

        Raises
        ------
        ModelInvariantError
            The supplied facets do not share an address space.
        """
        if not topology.is_aligned_to(constitution):
            raise ModelInvariantError(
                "source topology must match observation constitution"
            )
        source_topology = StructureTopology(
            constitution=constitution,
            atom_topologies=topology.atom_topologies,
            bonds=tuple(
                replace(
                    bond,
                    order=(
                        None
                        if bond.source_metadata is None
                        else bond.source_metadata.reported_order
                    ),
                    aromatic=False,
                    relationship_type=(
                        BondRelationshipType.UNKNOWN
                        if bond.source_metadata is None
                        else bond.source_metadata.reported_relationship_type
                    ),
                )
                for bond in topology.bonds
                if bond.provenance is BondProvenance.SOURCE_EXPLICIT
            ),
        )
        excluded = frozenset(excluded_coordination_connections)
        polymer_links = {
            link: endpoint.atom_ref
            for link in (*unresolved_polymer_links, *source_connections)
            if (
                endpoint := link.lone_retained_endpoint(
                    constitution, geometry, role=ResidueRole.POLYMER
                )
            )
            is not None
        }
        unexplained = unresolved_polymer_endpoints.difference(
            polymer_links[link]
            for link in unresolved_polymer_links
            if link in polymer_links
        )
        boundaries = tuple(
            fact
            for fact in deposited_peptide_boundaries
            if fact.identifies_polymer_in(constitution)
        )
        return cls(
            constitution=constitution,
            geometry=geometry,
            topology=source_topology,
            occupancy_signs=occupancy_signs,
            ambiguous_formal_charges=ambiguous_formal_charges,
            excluded_coordination_connections=excluded_coordination_connections,
            unverified_polymer_ports=unverified_polymer_ports,
            deposited_peptide_boundaries=boundaries,
            unresolved_conect_ports=unresolved_conect_ports.intersection(
                f.port for f in boundaries
            ),
            unresolved_polymer_endpoints=unresolved_polymer_endpoints.union(
                polymer_links.values()
            ),
            unresolved_polymer_links=tuple(
                link for link, ref in polymer_links.items() if ref not in unexplained
            ),
            unresolved_non_polymer_links=tuple(
                link
                for link in source_connections
                if link not in excluded
                and link.lone_retained_endpoint(constitution, geometry) is not None
            ),
        )

    def coordination_connections(self) -> tuple[SourceConnection, ...]:
        """Return retained and excluded typed source coordination declarations.

        Returns
        -------
        tuple[SourceConnection, ...]
            Original source identities and metadata, not current or inferred
            chemistry. Conflicting off-graph declarations remain separate evidence.
        """
        retained_connections: list[SourceConnection] = []
        for bond in self.topology.bonds:
            if (
                bond.relationship_type is not BondRelationshipType.METAL_COORDINATION
                or bond.source_metadata is None
            ):
                continue
            identities: list[SourceAtomIdentity] = []
            for index in bond.endpoint_pair():
                atom_ref = self.constitution.atom_ref_at(index)
                residue = self.constitution.residue_or_ligand(atom_ref.residue_id)
                assert residue is not None
                identities.append(
                    SourceAtomIdentity(
                        atom_ref,
                        residue.component_id,
                        self.geometry.atom_geometry(index).altloc,
                    )
                )
            retained_connections.append(
                SourceConnection(*identities, source_metadata=bond.source_metadata)
            )
        return (*retained_connections, *self.excluded_coordination_connections)

    def unrepresented_coordination_connections(
        self,
        constitution: StructureConstitution,
        geometry: StructureGeometry,
    ) -> tuple[SourceConnection, ...]:
        """Compare historical declarations with the current selected atoms.

        Parameters
        ----------
        constitution : StructureConstitution
            Current atom identities, possibly changed since source selection.
        geometry : StructureGeometry
            Current geometry aligned with that constitution.

        Returns
        -------
        tuple[SourceConnection, ...]
            Declarations with exactly one currently represented endpoint. This
            query does not certify a complete site or validate metal physics.
        """
        return tuple(
            connection
            for connection in self.coordination_connections()
            if sum(
                endpoint.resolve_index(constitution, geometry) is not None
                for endpoint in connection.endpoint_pair()
            )
            == 1
        )

    def unrepresented_attachment_endpoints(self) -> frozenset[AtomRef]:
        """Find selected atoms that may be bonded to a partner outside the selection.

        Typed metal coordination does not count. Neither does a discarded conformer
        of an attachment whose two atoms are both represented and bonded.

        Returns
        -------
        frozenset[AtomRef]
            Polymer and retained non-polymer endpoints, including any polymer
            endpoint whose declarations are unknown.
        """
        explained: set[AtomRef] = set()
        attached: set[AtomRef] = set()
        for role, links in (
            (ResidueRole.POLYMER, self.unresolved_polymer_links),
            (ResidueRole.LIGAND, self.unresolved_non_polymer_links),
        ):
            for link in links:
                kept = link.lone_retained_endpoint(
                    self.constitution, self.geometry, role=role
                )
                assert kept is not None
                if role is ResidueRole.POLYMER:
                    explained.add(kept.atom_ref)
                if (
                    link.source_metadata.reported_relationship_type
                    is not BondRelationshipType.METAL_COORDINATION
                    and not self._represents_attachment(link)
                ):
                    attached.add(kept.atom_ref)

        return (self.unresolved_polymer_endpoints - explained) | attached

    def _represents_attachment(self, link: SourceConnection) -> bool:
        """Check for a bond between the same atoms, in whichever conformer was selected."""
        first, second = (
            self.constitution.resolve_atom_index(endpoint.atom_ref)
            for endpoint in link.endpoint_pair()
        )
        if first is None or second is None:
            return False
        bond = self.topology.bond_between(first, second)
        return bond is not None and bond.relationship_type not in (
            BondRelationshipType.HYDROGEN_BOND,
            BondRelationshipType.METAL_COORDINATION,
        )

    def has_unresolved_polymer_boundary(
        self, refs: AbstractSet[AtomRef], *, assumes_free_end: bool
    ) -> bool:
        """Check for an excluded partner, unbound declaration or unsupported free end at these atoms."""
        return (
            not refs.isdisjoint(self.unresolved_polymer_endpoints)
            or not refs.isdisjoint(self.unresolved_conect_ports)
            or any(
                ep.atom_ref in refs
                for link in self.excluded_coordination_connections
                for ep in link.endpoint_pair()
            )
            or (
                assumes_free_end
                and (
                    not refs.isdisjoint(self.unverified_polymer_ports)
                    or any(
                        fact.port in refs
                        and fact.kind is PeptideSequenceBoundary.MISSING_CONTINUATION
                        for fact in self.deposited_peptide_boundaries
                    )
                )
            )
        )

    def formal_charge(self, atom_ref: AtomRef) -> int | None:
        """Return a reported charge, preserving explicit neutral zero.

        Parameters
        ----------
        atom_ref : AtomRef
            Atom identity in the original input, not the current repaired graph.

        Returns
        -------
        int or None
            Reported charge, or None if none can be established. The constitution
            identifies absent atoms. For a present atom, `ambiguous_formal_charges`
            distinguishes conflicting declarations from an unspecified charge.
        """
        atom_index = self.constitution.resolve_atom_index(atom_ref)
        return None if atom_index is None else self.topology.formal_charge(atom_index)

    def heavy_atoms_are_preserved_in(self, residue: ResidueSite) -> bool:
        """Check that original heavy identities survive in a current residue.

        Parameters
        ----------
        residue : ResidueSite
            Current atom inventory, matched to the observation by residue ID.

        Returns
        -------
        bool
            Every observed heavy name and element/isotope identity is retained.
            Additional current atoms are allowed; an unobserved residue supplies
            no contrary evidence. This does not certify scaffold completeness,
            chemistry, geometry or preservation of source hydrogens.
        """
        original = self.constitution.residue_or_ligand(residue.residue_id)
        if original is None:
            return True
        current_identities = {
            (atom.name, atom.element_identity)
            for atom in residue.atom_sites
            if not atom.is_hydrogen()
        }
        return all(
            (atom.name, atom.element_identity) in current_identities
            for atom in original.atom_sites
            if not atom.is_hydrogen()
        )

    def hydrogen_atoms(self, residue_id: ResidueId) -> tuple[AtomRef, ...]:
        """Return observed H/D/T identities for one original residue.

        Parameters
        ----------
        residue_id : ResidueId
            Residue identity in the original input.

        Returns
        -------
        tuple[AtomRef, ...]
            Observed hydrogens in source atom order; empty for an absent residue.
        """
        residue = self.constitution.residue_or_ligand(residue_id)
        if residue is None:
            return ()
        return tuple(
            AtomRef(residue_id, atom.name)
            for atom in residue.atom_sites
            if atom.is_hydrogen()
        )

    def bonds_for_atom(self, atom_ref: AtomRef) -> tuple[TopologyBond, ...]:
        """Return explicit connection evidence without resolving unknown chemistry.

        Parameters
        ----------
        atom_ref : AtomRef
            Atom identity in the original input.

        Returns
        -------
        tuple[TopologyBond, ...]
            Source declarations in this observation's atom address space.
            Relationship types remain distinct: a connectivity-only CONECT is
            not proof of a covalent H attachment. Empty means no declaration,
            not proof of an unbound atom; geometric inference is not performed.
        """
        atom_index = self.constitution.resolve_atom_index(atom_ref)
        if atom_index is None:
            return ()
        return tuple(
            bond
            for bond in self.bonds_for_residue(atom_ref.residue_id)
            if bond.involves(atom_index)
        )

    def bonds_for_residue(self, residue_id: ResidueId) -> tuple[TopologyBond, ...]:
        """Return original bonds touching a residue, including external endpoints.

        Parameters
        ----------
        residue_id : ResidueId
            Identity in the original observation's address space.

        Returns
        -------
        tuple[TopologyBond, ...]
            Source declarations in topology order, each appearing once. Empty for
            an absent residue or no declared bonds. The immutable index is built
            once per observation, not once per chemistry decision.
        """
        return self._bonds_by_residue.get(residue_id, ())
