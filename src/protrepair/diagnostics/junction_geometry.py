"""Junction geometry and evidence for short contacts on the same snapshot."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum, auto
from math import acos, degrees, dist, isfinite

from protrepair.chemistry import ComponentLibrary
from protrepair.chemistry.restraint.junction import (
    JunctionRestraints,
    JunctionTarget,
    ReferenceGap,
)
from protrepair.diagnostics.clash_pair_generation import PreparedAtomSitePairIndex
from protrepair.diagnostics.clashes import (
    ClashDetectionBasis,
    ClashDetectionContext,
    ClashPolicy,
    ClashPoseSeries,
    ClashReport,
    StericClash,
    prepare_clash_detection_context,
)
from protrepair.diagnostics.geometry import GEOMETRY_DEGENERATE_NORM_EPSILON
from protrepair.diagnostics.near_covalent import (
    NearCovalentContact,
    NearCovalentContactBasis,
    NearCovalentContactPolicy,
    detect_near_covalent_contacts_from_context,
)
from protrepair.geometry import Vec3
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.cap_attachment import PEPTIDE_CAP_COMPONENT_IDS
from protrepair.structure.constitution import ResidueRole
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.topology import (
    BondRelationshipType,
    TopologyBond,
    is_covalent_like_relationship,
)

AtomPair = tuple[AtomRef, AtomRef]


def _pair(a: AtomRef, b: AtomRef) -> AtomPair:
    return (a, b) if a < b else (b, a)


def _contact_pair(hit: StericClash | NearCovalentContact) -> AtomPair:
    return _pair(
        AtomRef(hit.left_residue_id, hit.left_atom_name),
        AtomRef(hit.right_residue_id, hit.right_atom_name),
    )


def contact_overlaps_by_pair(
    hits: Iterable[StericClash | NearCovalentContact],
) -> dict[AtomPair, float]:
    """Index the deepest observed penetration for each unordered atom pair.

    Parameters
    ----------
    hits : iterable of StericClash or NearCovalentContact
        Contacts from a single pose and search policy.

    Returns
    -------
    dict
        Penetrations in angstroms, with atom references in canonical order.
    """
    depths: dict[AtomPair, float] = {}
    for hit in hits:
        pair = _contact_pair(hit)
        if pair not in depths or hit.overlap_angstrom > depths[pair]:
            depths[pair] = hit.overlap_angstrom
    return depths


def _outer_pair(left: AtomPair, right: AtomPair) -> AtomPair:
    a, b = set(left).symmetric_difference(right)
    return _pair(a, b)


class BondRole(Enum):
    """Distinguish an inter-residue link from its neighboring arms."""

    JUNCTION = auto()
    SUPPORT_ONLY = auto()


class LinkCause(Enum):
    """Evidence missing from a recorded relationship."""

    UNKNOWN_RELATIONSHIP = auto()
    UNVERIFIED_HYDROGEN_PARENT = auto()


class LengthGap(Enum):
    """Why a pair has no numerical separation."""

    UNAVAILABLE_ENDPOINT = auto()
    NONFINITE_DISTANCE = auto()


class AngleGap(Enum):
    """Why a centered pair of bonds has no numerical angle."""

    BLOCKED_BY_ARMS = auto()
    NONFINITE_ANGLE = auto()


@dataclass(frozen=True, slots=True)
class BondLength:
    """A covalent edge in atom-reference order, measured in angstroms.

    Parameters
    ----------
    ends : AtomPair
        Ordered site identities in this snapshot.
    order : int or None
        Recorded order, which can be unknown on a covalent edge.
    role : BondRole
        Crossing or support for an adjacent angle.
    distance : float or LengthGap
        Measured length or reason the separation is unavailable.
    relationship_type : BondRelationshipType
        Covalent or explicitly typed disulfide relationship.
    aromatic : bool
        Aromatic assignment on the recorded bond.
    reference : JunctionTarget, ReferenceGap or None
        Product target or gap. The ligand contact profile skips lookup.
    """

    ends: AtomPair
    order: int | None
    role: BondRole
    distance: float | LengthGap
    relationship_type: BondRelationshipType
    aromatic: bool
    reference: JunctionTarget | ReferenceGap | None

    def other_end(self, center: AtomRef) -> AtomRef:
        """Return the outer atom of this arm about the given center."""
        first, second = self.ends
        if center == first:
            return second
        if center == second:
            return first
        raise ValueError("angle center is not a bond endpoint")


@dataclass(frozen=True, slots=True)
class BondAngle:
    """An angle in degrees, retaining both arms even if a reading is blocked.

    Parameters
    ----------
    left, right : BondLength
        Arms sharing the center, ordered by their outer atoms.
    angle : float or AngleGap
        Measured angle or reason the direction is unavailable.
    outer_distance : float, LengthGap or None
        Separation in angstroms independent of the center and contact search.
    reference : JunctionTarget, ReferenceGap or None
        Product target or gap. The ligand contact profile skips both the
        outer distance and reference (None).
    """

    left: BondLength
    right: BondLength
    angle: float | AngleGap
    outer_distance: float | LengthGap | None
    reference: JunctionTarget | ReferenceGap | None


@dataclass(frozen=True, slots=True)
class UncertainEdge:
    """A separation that cannot establish a covalent path."""

    ends: AtomPair
    order: int | None
    reason: LinkCause
    distance: float | LengthGap


@dataclass(frozen=True, slots=True)
class Direct:
    """A crossing whose own relationship could not be verified."""

    edge: UncertainEdge


@dataclass(frozen=True, slots=True)
class Via:
    """A verified crossing with an uncertain adjacent arm."""

    junction: BondLength
    edge: UncertainEdge


ContactPath = BondLength | BondAngle | Direct | Via


@dataclass(frozen=True, slots=True)
class BondedGeometryAssessment:
    """Recorded junction paths and all unavailable atoms in the search domain."""

    unavailable: frozenset[AtomRef]
    lengths: tuple[BondLength, ...]
    angles: tuple[BondAngle, ...]
    uncertain: tuple[Direct | Via, ...]

    def touching(self, residue_ids: frozenset[ResidueId]) -> "BondedGeometryAssessment":
        """Select terms with any operand in the focus, keeping both arms of each angle."""

        def selected(ends: AtomPair) -> bool:
            return any(ref.residue_id in residue_ids for ref in ends)

        return BondedGeometryAssessment(
            self.unavailable,
            tuple(row for row in self.lengths if selected(row.ends)),
            tuple(
                row
                for row in self.angles
                if selected(row.left.ends) or selected(row.right.ends)
            ),
            tuple(
                path
                for path in self.uncertain
                if selected(path.edge.ends)
                or (isinstance(path, Via) and selected(path.junction.ends))
            ),
        )

    def _paths_by_pair(self) -> dict[AtomPair, tuple[ContactPath, ...]]:
        paths: dict[AtomPair, list[ContactPath]] = defaultdict(list)
        for length in self.lengths:
            if length.role is BondRole.JUNCTION:
                paths[length.ends].append(length)
        for angle in self.angles:
            paths[_outer_pair(angle.left.ends, angle.right.ends)].append(angle)
        for path in self.uncertain:
            pair = (
                path.edge.ends
                if isinstance(path, Direct)
                else _outer_pair(path.junction.ends, path.edge.ends)
            )
            paths[pair].append(path)
        return {pair: tuple(rows) for pair, rows in paths.items()}


class ContactDisposition(Enum):
    """Junction evidence for a raw hit; unexplained hits retain their steric reading."""

    BONDED_NEIGHBOR = auto()
    UNUSABLE_PATH_WITNESS = auto()
    UNRESOLVED_PATH = auto()
    UNEXPLAINED = auto()


@dataclass(frozen=True, slots=True)
class Contact:
    """A raw hit with every recorded junction path between its endpoints."""

    hit: StericClash
    paths: tuple[ContactPath, ...]

    @property
    def disposition(self) -> ContactDisposition:
        """A measured junction length or angle takes precedence over gaps on other paths."""
        if not self.paths:
            return ContactDisposition.UNEXPLAINED

        result = ContactDisposition.UNRESOLVED_PATH
        for path in self.paths:
            if isinstance(path, BondLength):
                reading = path.distance
            elif isinstance(path, BondAngle):
                reading = path.angle
            else:
                continue
            if isinstance(reading, float):
                return ContactDisposition.BONDED_NEIGHBOR
            result = ContactDisposition.UNUSABLE_PATH_WITNESS
        return result


@dataclass(frozen=True, slots=True)
class ContactAssessment:
    """Hits in search order, with the search policy and full binding's gaps."""

    policy: ClashPolicy
    unavailable: frozenset[AtomRef]
    contacts: tuple[Contact, ...]

    def raw_report(self) -> ClashReport:
        """Return all hits in this view, including those with bonded witnesses."""
        return ClashReport(clashes=tuple(row.hit for row in self.contacts))

    def overlaps_by_pair(self) -> dict[AtomPair, float]:
        """Return the deepest raw steric overlap in angstrom per unordered pair."""
        return contact_overlaps_by_pair(row.hit for row in self.contacts)

    def disposition_counts(self) -> Counter[ContactDisposition]:
        """Count each hit once, even if several paths explain it."""
        return Counter(row.disposition for row in self.contacts)

    def touching(self, residue_ids: frozenset[ResidueId]) -> "ContactAssessment":
        """Select hits by endpoint, regardless of where a path is centered."""
        return ContactAssessment(
            self.policy,
            self.unavailable,
            tuple(
                row
                for row in self.contacts
                if row.hit.left_residue_id in residue_ids
                or row.hit.right_residue_id in residue_ids
            ),
        )


@dataclass(frozen=True, slots=True)
class NearCovalentAssessment:
    """Near-covalent contacts under one cutoff policy on the shared pair domain."""

    policy: NearCovalentContactPolicy
    contacts: tuple[NearCovalentContact, ...]

    def overlaps_by_pair(self) -> dict[AtomPair, float]:
        """Return the deepest near-covalent overlap in angstrom per unordered pair."""
        return contact_overlaps_by_pair(self.contacts)


@dataclass(frozen=True, slots=True)
class FocusedContacts:
    """Evidence touching the requested residues in the intact candidate.

    The near-covalent query is independent of steric overlap. Its absence
    means it was not requested; a search with no hits still records its policy.
    """

    focus_residue_ids: frozenset[ResidueId]
    junctions: BondedGeometryAssessment
    steric: ContactAssessment
    near_covalent: NearCovalentAssessment | None


class _JunctionBinding:
    def __init__(
        self,
        context: ClashDetectionContext,
        *,
        completion: JunctionRestraints | None = None,
    ) -> None:
        self.context = context
        self.completion = completion
        self.constitution = context.constitution
        self.topology = context.topology
        self.parents: dict[ResidueId, Mapping[str, str]] = {}

    def _eligible(self, rid: ResidueId) -> bool:
        index = self.constitution.residue_index(rid)
        return (
            self.constitution.role_at(index) is not ResidueRole.WATER
            and self.constitution.residue_site_at(index).component_id
            not in PEPTIDE_CAP_COMPONENT_IDS
        )

    def _position(self, ref: AtomRef) -> Vec3:
        return self.context.geometry.position(self.constitution.atom_index(ref))

    def _distance(self, a: AtomRef, b: AtomRef) -> float | LengthGap:
        if a in self.context.unavailable or b in self.context.unavailable:
            return LengthGap.UNAVAILABLE_ENDPOINT
        return _separation(self._position(a), self._position(b))

    def _polymer_ports(self, bond: TopologyBond) -> bool:
        i, j = bond.endpoint_pair()
        sites = self.constitution
        return {sites.atom_site_at(i).name, sites.atom_site_at(j).name} == {
            "C",
            "N",
        } and all(
            sites.role_at(sites.residue_index_for_atom_index(index))
            is ResidueRole.POLYMER
            for index in (i, j)
        )

    def _verified_parent(self, hydrogen: AtomRef, parent: AtomRef) -> bool:
        rid = hydrogen.residue_id
        if rid != parent.residue_id:
            return False
        if rid not in self.parents:
            self.parents[rid] = self.topology.residue_hydrogen_anchor_by_name(
                constitution=self.constitution,
                residue_index=self.constitution.residue_index(rid),
            )
        return self.parents[rid].get(hydrogen.atom_name) == parent.atom_name

    def _read_edge(
        self, bond: TopologyBond, role: BondRole
    ) -> BondLength | UncertainEdge | None:
        kind = bond.relationship_type
        if kind is BondRelationshipType.DISULFIDE and self.completion is None:
            return None
        if (
            kind is not BondRelationshipType.UNKNOWN
            and not is_covalent_like_relationship(bond)
        ):
            return None

        i, j = bond.endpoint_pair()
        a, b = self.constitution.atom_ref_at(i), self.constitution.atom_ref_at(j)
        if not self._eligible(a.residue_id) or not self._eligible(b.residue_id):
            return None
        if not self.context.policy.include_hydrogens and any(
            self.constitution.atom_site_at(index).is_hydrogen() for index in (i, j)
        ):
            return None

        ends = _pair(a, b)
        distance = self._distance(a, b)
        if kind is BondRelationshipType.UNKNOWN:
            return UncertainEdge(
                ends, bond.order, LinkCause.UNKNOWN_RELATIONSHIP, distance
            )

        for index, atom, partner in ((i, a, b), (j, b, a)):
            if not self.constitution.atom_site_at(index).is_hydrogen():
                continue
            if not self._verified_parent(atom, partner):
                return UncertainEdge(
                    ends, bond.order, LinkCause.UNVERIFIED_HYDROGEN_PARENT, distance
                )
        return BondLength(
            ends,
            bond.order,
            role,
            distance,
            kind,
            bond.aromatic,
            self.completion.for_term(ends) if self.completion is not None else None,
        )

    def measure(self) -> BondedGeometryAssessment:
        if self.completion is None and (
            not self.context.policy.include_ligands or not self.constitution.ligands
        ):
            return BondedGeometryAssessment(self.context.unavailable, (), (), ())

        residues = (
            self.constitution.ligands
            if self.completion is None
            else self.constitution.iter_residues(include_ligands=True)
        )
        crossings = {
            bond.endpoint_pair(): bond
            for residue in residues
            for bond in self.topology.inter_residue_bonds_for_residue(
                constitution=self.constitution,
                residue_index=self.constitution.residue_index(residue.residue_id),
            )
            if self.completion is None or not self._polymer_ports(bond)
        }
        records = {
            key: self._read_edge(bond, BondRole.JUNCTION)
            for key, bond in crossings.items()
        }
        direct = [
            Direct(row) for row in records.values() if isinstance(row, UncertainEdge)
        ]
        centers = {
            index
            for pair, row in records.items()
            if isinstance(row, BondLength)
            for index in pair
        }

        angles: list[BondAngle] = []
        via: list[Via] = []
        for index in sorted(centers, key=self.constitution.atom_ref_at):
            center = self.constitution.atom_ref_at(index)
            arms: dict[AtomRef, BondLength] = {}
            uncertain: list[UncertainEdge] = []
            for bond in self.topology.incident_bonds_by_atom()[index]:
                key = bond.endpoint_pair()
                if key not in records:
                    records[key] = self._read_edge(bond, BondRole.SUPPORT_ONLY)
                row = records[key]
                if isinstance(row, BondLength):
                    arms[row.other_end(center)] = row
                elif isinstance(row, UncertainEdge):
                    uncertain.append(row)

            junctions = [
                atom for atom, arm in arms.items() if arm.role is BondRole.JUNCTION
            ]
            outer_pairs = {_pair(a, b) for a in junctions for b in arms if a != b}
            angles.extend(
                self._angle(center, arms[a], arms[b]) for a, b in sorted(outer_pairs)
            )
            via.extend(Via(arms[a], edge) for a in junctions for edge in uncertain)

        lengths = [row for row in records.values() if isinstance(row, BondLength)]
        lengths.sort(key=lambda row: row.ends)
        direct.sort(key=lambda path: path.edge.ends)
        via.sort(key=lambda path: (path.junction.ends, path.edge.ends))
        return BondedGeometryAssessment(
            self.context.unavailable, tuple(lengths), tuple(angles), (*direct, *via)
        )

    def _angle(self, center: AtomRef, left: BondLength, right: BondLength) -> BondAngle:
        angle = self._angle_reading(center, left, right)
        if self.completion is None:
            return BondAngle(left, right, angle, None, None)
        a, b = left.other_end(center), right.other_end(center)
        return BondAngle(
            left,
            right,
            angle,
            self._distance(a, b),
            self.completion.for_term((a, center, b)),
        )

    def _angle_reading(
        self, center: AtomRef, left: BondLength, right: BondLength
    ) -> float | AngleGap:
        d1, d2 = left.distance, right.distance
        if (
            not isinstance(d1, float)
            or not isinstance(d2, float)
            or min(d1, d2) <= GEOMETRY_DEGENERATE_NORM_EPSILON
        ):
            return AngleGap.BLOCKED_BY_ARMS

        a = self._position(left.other_end(center))
        b = self._position(right.other_end(center))
        cosine = sum(
            ((x - c) / d1) * ((y - c) / d2)
            for x, c, y in zip(a, self._position(center), b, strict=True)
        )
        if not isfinite(cosine):
            return AngleGap.NONFINITE_ANGLE
        return degrees(acos(max(-1.0, min(1.0, cosine))))


def _separation(a: Vec3, b: Vec3) -> float | LengthGap:
    distance = dist(a, b)
    return distance if isfinite(distance) else LengthGap.NONFINITE_DISTANCE


def assess_junction_geometry(
    structure: ProteinStructure, *, component_library: ComponentLibrary
) -> BondedGeometryAssessment:
    """Measure realized ligand junctions without a proximity cutoff or grade.

    Parameters
    ----------
    structure : ProteinStructure
        Snapshot to bind under the current backbone availability rules.
    component_library : ComponentLibrary
        Component definitions for the ligand-inclusive clash context.

    Returns
    -------
    BondedGeometryAssessment
        Measurements and gaps for the recorded paths in this binding.
    """
    context = prepare_clash_detection_context(
        structure,
        component_library=component_library,
        policy=ClashPolicy(include_ligands=True),
    )
    return _JunctionBinding(context).measure()


def assess_junction_contacts(
    structure: ProteinStructure,
    *,
    component_library: ComponentLibrary,
    focus_residue_ids: frozenset[ResidueId] | None = None,
) -> tuple[BondedGeometryAssessment, ContactAssessment]:
    """Attribute ligand-inclusive steric hits using the same sites as the measurements.

    Parameters
    ----------
    structure : ProteinStructure
        Whole snapshot under the current backbone availability rules.
    component_library : ComponentLibrary
        Component definitions used by the clash search.
    focus_residue_ids : frozenset of ResidueId or None
        Search for hits touching these residues, or all hits when omitted.
        Junction paths and availability still use the entire structure.

    Returns
    -------
    tuple[BondedGeometryAssessment, ContactAssessment]
        All measured and blocked junction paths, and the hits they may explain.
    """
    context = prepare_clash_detection_context(
        structure,
        component_library=component_library,
        policy=ClashPolicy(include_ligands=True),
    )
    return _assess_contacts(context, focus_residue_ids)


def _assess_contacts(
    context: ClashDetectionContext,
    focus: frozenset[ResidueId] | None,
    index: PreparedAtomSitePairIndex | None = None,
    *,
    completion: JunctionRestraints | None = None,
) -> tuple[BondedGeometryAssessment, ContactAssessment]:
    geometry = _JunctionBinding(context, completion=completion).measure()
    report = context.detect_clashes(focus_residue_ids=focus, prepared_pair_index=index)
    paths = geometry._paths_by_pair() if report.clashes else {}

    contacts = []
    for hit in report.clashes:
        contacts.append(Contact(hit, paths.get(_contact_pair(hit), ())))
    return geometry, ContactAssessment(
        context.policy, geometry.unavailable, tuple(contacts)
    )


def assess_completion_junctions(
    structure: ProteinStructure,
    *,
    component_library: ComponentLibrary,
    focus_residue_ids: frozenset[ResidueId],
    references: JunctionRestraints | None = None,
) -> FocusedContacts:
    """Measure completion junctions and raw contacts on the intact candidate.

    Include covalent and disulfide crossings, except polymer C-N ports,
    waters and peptide caps. Report unknown crossings as uncertain paths.
    A measured path explains connectivity without grading the geometry.

    Parameters
    ----------
    structure : ProteinStructure
        Candidate with its realized topology and coordinates.
    component_library : ComponentLibrary
        Definitions for the contact search and reference binding.
    focus_residue_ids : frozenset of ResidueId
        Keep terms and pairs with at least one operand in these residues.
    references : JunctionRestraints or None
        Product references for this snapshot. With no binding, measure
        the same paths and record the reference gaps.

    Returns
    -------
    FocusedContacts
        Bond and angle readings, steric hits and near-covalent contacts.

    Raises
    ------
    ValueError
        References were prepared for a different structure or library.
    """
    if references is None:
        references = JunctionRestraints(structure, component_library=component_library)
    else:
        references.require_snapshot(structure, component_library)
    context = prepare_clash_detection_context(
        structure,
        component_library=component_library,
        policy=ClashPolicy(include_ligands=True, include_hydrogen_hydrogen=True),
    )
    return _focused_contacts(
        structure,
        context,
        frozenset(focus_residue_ids),
        proximity=NearCovalentContactPolicy(),
        completion=references,
    )


def assess_focused_contacts(
    structure: ProteinStructure,
    *,
    focus_residue_ids: frozenset[ResidueId],
    component_library: ComponentLibrary,
    clash_basis: ClashDetectionBasis | ClashPoseSeries,
    proximity: NearCovalentContactPolicy | NearCovalentContactBasis | None = None,
) -> FocusedContacts:
    """Measure a candidate in its full pocket, then select the requested evidence.

    Parameters
    ----------
    structure : ProteinStructure
        Candidate with the same graph as the preparation.
    focus_residue_ids : frozenset of ResidueId
        Include pairs with at least one endpoint here.
    component_library : ComponentLibrary
        Chemistry used by the candidate evaluator.
    clash_basis : ClashDetectionBasis or ClashPoseSeries
        Prepared chemistry and policy, optionally sharing sites within a scan.
    proximity : NearCovalentContactPolicy or NearCovalentContactBasis or None
        A policy requests a streaming search. A prepared basis shares the
        candidate's spatial index between searches. None skips proximity.

    Returns
    -------
    FocusedContacts
        Junction terms and contact evidence on the current usable sites.

    Raises
    ------
    ValueError
        The preparation does not match the graph, library or pair policy.
    """
    focus = frozenset(focus_residue_ids)
    cell_size = clash_basis.candidate_cell_size_angstrom
    prepared = None
    if isinstance(proximity, NearCovalentContactBasis):
        prepared = proximity
        cell_size = max(cell_size, prepared.candidate_cell_size_angstrom)
        proximity = prepared.contact_policy

    context = clash_basis.bind_context(
        structure,
        component_library=component_library,
        candidate_cell_size_angstrom=cell_size,
    )
    return _focused_contacts(
        structure,
        context,
        focus,
        proximity=proximity,
        prepared=prepared,
    )


def _focused_contacts(
    structure: ProteinStructure,
    context: ClashDetectionContext,
    focus: frozenset[ResidueId],
    *,
    proximity: NearCovalentContactPolicy | None,
    prepared: NearCovalentContactBasis | None = None,
    completion: JunctionRestraints | None = None,
) -> FocusedContacts:
    index = (
        PreparedAtomSitePairIndex(
            atom_sites=context.atom_sites, focus_residue_ids=focus
        )
        if prepared is not None
        else None
    )
    geometry, steric = _assess_contacts(context, focus, index, completion=completion)

    near = None
    if proximity is not None:
        hits = detect_near_covalent_contacts_from_context(
            structure,
            context,
            focus_residue_ids=focus,
            policy=proximity,
            basis=prepared,
            prepared_pair_index=index,
        )
        near = NearCovalentAssessment(proximity, hits)
    return FocusedContacts(focus, geometry.touching(focus), steric, near)
