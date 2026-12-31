"""Check polymer attachments and posed hydrogen geometry during completion."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import cos, isfinite, radians
from types import MappingProxyType

from protrepair.chemistry.component.library import ComponentLibrary
from protrepair.chemistry.component.template import ResidueTemplate
from protrepair.chemistry.microstate.polymer import PolymerMicrostateSite
from protrepair.chemistry.polar_contacts import PolarContactChemistry
from protrepair.chemistry.retained_non_polymer.hydrogen_correspondence import (
    source_hydrogen_bond_length_is_compatible,
)
from protrepair.geometry import Vec3
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.backbone_availability import current_positions
from protrepair.structure.constitution import ResidueSite
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.observation import StructureObservation
from protrepair.structure.topology import BondRelationshipType as Rel
from protrepair.structure.topology import TopologyBond
from protrepair.transformer.completion.shared.domain import CompletionResiduePayload

XH_LENGTH = MappingProxyType({"C": 1.09, "N": 1.01, "O": 0.98, "S": 1.34})
XH_ANGLE_TOLERANCE_DEGREES = 15.0


def fits_xh_length(element: str, distance: float) -> bool:
    """Screen an X-H/D/T distance in angstroms during placement."""
    target = XH_LENGTH.get(element)
    return target is not None and target - 0.25 <= distance <= target + 0.12


def fits_xh_angle(
    center: Vec3, h: Vec3, neighbor: Vec3, reference_degrees: float | None
) -> bool:
    """Screen an H-X-neighbor angle against a known parent geometry."""
    a, b = center.distance_to(neighbor), center.distance_to(h)
    if reference_degrees is None or min(a, b) <= 0:
        return False
    cosine = (a * a + b * b - h.distance_to(neighbor) ** 2) / (2 * a * b)
    return (
        cos(radians(reference_degrees + XH_ANGLE_TOLERANCE_DEGREES))
        <= cosine
        <= cos(radians(reference_degrees - XH_ANGLE_TOLERANCE_DEGREES))
    )


def _unavailable(
    residue: CompletionResiduePayload, name: str, positions: frozenset[str]
) -> bool:
    return name not in positions or not all(map(isfinite, residue.position(name)))


@dataclass(frozen=True, slots=True)
class HydrogenFrame:
    """The retained H/D/T and all bonded arms of one affected parent."""

    parent: str
    hydrogens: tuple[str, ...]
    arms: tuple[str, ...]
    angle_degrees: float | None

    def has_only_local_single_bonds(
        self, source: ProteinStructure, residue: CompletionResiduePayload
    ) -> bool:
        """Check for conflicting declarations outside the chain-local trial."""
        for name in (self.parent, *self.hydrogens):
            if residue.formal_charge(name) not in (None, 0):
                return False
            ref = AtomRef(residue.residue_id, name)
            expected = self.arms if name == self.parent else (self.parent,)
            for other, bond in neighbors(source, ref):
                if (
                    other.residue_id != ref.residue_id
                    or other.atom_name not in expected
                    or bond.relationship_type is not Rel.COVALENT
                    or bond.order != 1
                    or bond.aromatic
                ):
                    return False
        return True

    def conflict(
        self,
        residue: CompletionResiduePayload,
        trial_atoms: frozenset[str] | None = None,
        modeled: frozenset[str] = frozenset(),
        *,
        positions: frozenset[str],
    ) -> str | None:
        """Check the trial's terms, or the entire frame when used as evidence."""

        positions = positions | modeled
        x = residue.atom_geometry(self.parent)
        for name in self.hydrogens:
            if _unavailable(residue, self.parent, positions) or _unavailable(
                residue, name, positions
            ):
                return f"unavailable coordinates for {self.parent}-{name}"

        for name in self.hydrogens:
            h = residue.atom_geometry(name)
            check_all = (
                trial_atoms is None or self.parent in trial_atoms or name in modeled
            )
            if check_all and not fits_xh_length(
                residue.atom_site(self.parent).element,
                x.position.distance_to(h.position),
            ):
                return f"incompatible {self.parent}-{name} length"

            for other in self.arms:
                if other == name or (
                    not check_all
                    and trial_atoms is not None
                    and other not in trial_atoms
                    and other not in modeled
                ):
                    continue
                y = residue.atom_geometry(other)
                if _unavailable(residue, other, positions) or not fits_xh_angle(
                    x.position, h.position, y.position, self.angle_degrees
                ):
                    return f"incompatible {name}-{self.parent}-{other} angle"
        return None


def _unattached_operand(
    template: ResidueTemplate,
    residue: CompletionResiduePayload,
    chemistry: PolarContactChemistry,
    fitted: frozenset[str],
) -> str | None:
    """Require template joins and a path from each fitted component to a retained atom."""
    rid = residue.residue_id
    present = frozenset(template.expected_heavy_atom_names()).intersection(
        residue.atom_names()
    )
    if fitted - present:
        return min(fitted - present)
    detached = set(fitted)
    pending = list(present - fitted)
    while pending:
        parent = pending.pop()
        for name in template.definition.bonded_atom_names(parent) & detached:
            detached.remove(name)
            pending.append(name)
    if detached:
        return min(detached)

    for name in sorted(fitted):
        ref = AtomRef(rid, name)
        if (
            residue.atom_site(name).is_hydrogen()
            or chemistry.bond_order_sum(ref) is None
            or any(
                chemistry.bond_hop_distance(ref, AtomRef(rid, neighbor)) != 1
                for neighbor in template.definition.bonded_atom_names(name) & present
            )
        ):
            return name
    return None


@dataclass(frozen=True, slots=True)
class RetainedHydrogenConstraints:
    """Coordinate-independent terms for poses of the same assembled residue."""

    frames: tuple[HydrogenFrame, ...]
    trial_atoms: frozenset[str]
    uncertain: str | None = None
    fitted_positions: frozenset[str] = frozenset()
    retained_positions: frozenset[str] = frozenset()
    observed_directions: frozenset[tuple[str, str]] = frozenset()

    @classmethod
    def bind(
        cls,
        template: ResidueTemplate,
        original: CompletionResiduePayload,
        residue: CompletionResiduePayload,
        chemistry: PolarContactChemistry,
        trial_atoms: frozenset[str],
        *,
        source: ProteinStructure,
    ) -> "RetainedHydrogenConstraints":
        """Bind retained identities before comparing alternative coordinates."""

        rid = residue.residue_id
        anchors = chemistry.hydrogen_anchors(rid)
        parents: dict[str, list[str]] = {}
        for atom in original.atom_sites:
            name = atom.name
            if not atom.is_hydrogen() or not residue.has_atom(name):
                continue
            parent = anchors.get(name)
            if parent is None:
                named = template.polymer_hydrogen_parent_aliases().get(
                    PolymerMicrostateSite.hydrogen_slot_name(atom)
                )
                if (
                    named in trial_atoms
                    or (
                        named is not None
                        and not trial_atoms.isdisjoint(
                            template.definition.bonded_atom_names(named)
                        )
                    )
                    or any(
                        chemistry.bond_hop_distance(
                            AtomRef(rid, name), AtomRef(rid, heavy)
                        )
                        in (1, 2)
                        for heavy in trial_atoms
                    )
                ):
                    return cls((), trial_atoms, name)
                continue
            parents.setdefault(parent, []).append(name)

        frames = []
        for parent, names in parents.items():
            arms = template.definition.bonded_atom_names(parent)
            if parent not in trial_atoms and trial_atoms.isdisjoint(arms):
                continue
            frames.append(
                HydrogenFrame(
                    parent,
                    tuple(sorted(names)),
                    tuple(
                        sorted(
                            a.name
                            for a in residue.atom_sites
                            if anchors.get(a.name) == parent
                            or (not a.is_hydrogen() and a.name in arms)
                        )
                    ),
                    chemistry.hydrogen_angle_reference(AtomRef(rid, parent)),
                )
            )
        fitted: frozenset[str] = frozenset()
        if frames:
            # A reattached fragment can also be in trial_atoms. It is not an addition.
            fitted = trial_atoms.difference(original.atom_names())
            invalid = _unattached_operand(template, residue, chemistry, fitted)
            if invalid is not None:
                return cls((), trial_atoms, invalid)
            # Newly placed H can be angle partners of a retained isotope.
            fitted = fitted.union(
                name
                for frame in frames
                for name in frame.arms
                if not original.has_atom(name) and anchors.get(name) == frame.parent
            )
        if not frames:
            return cls((), trial_atoms)

        # Each retained arm can limit feasibility. Only a separately supported
        # parent-H pair can supply an independent target direction.
        held = current_positions(source, rid)
        inputs = {
            name: held.read(name)
            for name in {n for frame in frames for n in (frame.parent, *frame.arms)}
            if name not in fitted and original.has_atom(name)
        }
        retained = frozenset(
            name for name, point in inputs.items() if point.can_check_position()
        )
        independent = inputs.keys() - trial_atoms
        directions = frozenset(
            (frame.parent, h)
            for frame in frames
            for h in frame.hydrogens
            if frame.parent in independent
            and h in independent
            and inputs[frame.parent].shares_observed_direction(inputs[h])
        )
        return cls(
            tuple(frames),
            trial_atoms,
            fitted_positions=fitted,
            retained_positions=retained,
            observed_directions=directions,
        )

    @property
    def positions(self) -> frozenset[str]:
        """Operands checked by their finite XYZ, independent of direction support."""
        if not self.retained_positions:
            return self.fitted_positions
        return self.fitted_positions | self.retained_positions

    def direction_names(self, frame: HydrogenFrame) -> tuple[str, ...]:
        """Return H arms that can guide a turn after the fixed frame passes."""
        return tuple(
            h for h in frame.hydrogens if (frame.parent, h) in self.observed_directions
        )

    def unavailable(self, residue: CompletionResiduePayload, name: str) -> bool:
        """Check one operand at its current position before generating a turn."""
        return _unavailable(residue, name, self.positions)

    def conflict(
        self,
        residue: CompletionResiduePayload,
        *,
        modeled: frozenset[str] = frozenset(),
    ) -> str | None:
        """Recheck fitted positions and affected terms on this assembly."""

        if self.uncertain is not None:
            return f"uncertain attachment of {self.uncertain} at the placement"
        for name in sorted(self.fitted_positions):
            if not residue.has_atom(name) or self.unavailable(residue, name):
                return f"unavailable fitted coordinates for {name}"
        for frame in self.frames:
            reason = frame.conflict(
                residue, self.trial_atoms, modeled, positions=self.positions
            )
            if reason is not None:
                return reason
        return None


@dataclass(frozen=True, slots=True)
class PreparedHydrogenFrame:
    """Retained isotope constraints on one occurrence after heavy completion.

    Parameters
    ----------
    residue_id : ResidueId
        Occurrence in the checked preparation.
    constraints : RetainedHydrogenConstraints
        Terms affected by the actual heavy additions.
    modeled : frozenset of str
        Supplied zero-occupancy isotopes placed during this preparation.
    """

    residue_id: ResidueId
    constraints: RetainedHydrogenConstraints
    modeled: frozenset[str]

    def conflict(self, pose: ProteinStructure) -> str | None:
        """Check the same terms on a coordinate-only trial of the preparation."""
        return self.constraints.conflict(
            CompletionResiduePayload.from_structure(pose, self.residue_id),
            modeled=self.modeled,
        )


def prepared_hydrogen_frames(
    source: ProteinStructure,
    prepared: ProteinStructure,
    library: ComponentLibrary,
    modeled: frozenset[AtomRef],
) -> tuple[PreparedHydrogenFrame, ...]:
    """Bind retained H checks to additions on the published preparation.

    Parameters
    ----------
    source, prepared : ProteinStructure
        Input and completed polymer, before any force-field move.
    library : ComponentLibrary
        Active component definitions.
    modeled : frozenset of AtomRef
        Supplied isotopes positioned by the accepted placement.

    Returns
    -------
    tuple of PreparedHydrogenFrame
        Only occurrences where a restored heavy arm affects retained H.
    """
    if source.constitution is prepared.constitution:
        return ()
    chemistry = PolarContactChemistry(prepared.constitution, prepared.topology, library)
    frames = []
    for site in source.constitution.residue_slots:
        if site.is_hetero or not any(a.is_hydrogen() for a in site.atom_sites):
            continue
        rid = site.residue_id
        current = prepared.constitution.residue_or_ligand(rid)
        if current is None or library.normalize_component_id(
            current.component_id
        ) != library.normalize_component_id(site.component_id):
            continue
        added = frozenset(
            a.name
            for a in current.atom_sites
            if not a.is_hydrogen() and not site.has_atom_site(a.name)
        )
        if not added:
            continue
        constraints = RetainedHydrogenConstraints.bind(
            library.require(current.component_id),
            CompletionResiduePayload.from_structure(source, rid),
            CompletionResiduePayload.from_structure(prepared, rid),
            chemistry,
            added,
            source=source,
        )
        if constraints.frames or constraints.uncertain is not None:
            frames.append(
                PreparedHydrogenFrame(
                    rid,
                    constraints,
                    frozenset(r.atom_name for r in modeled if r.residue_id == rid),
                )
            )
    return tuple(frames)


def neighbors(
    snapshot: ProteinStructure | StructureObservation, ref: AtomRef
) -> Iterator[tuple[AtomRef, TopologyBond]]:
    """Yield every non-hydrogen-bond neighbor in the original address space."""
    c, t = snapshot.constitution, snapshot.topology
    idx = c.resolve_atom_index(ref)
    if idx is not None:
        for bond in t.incident_bonds_by_atom().get(idx, ()):
            if bond.relationship_type is not Rel.HYDROGEN_BOND:
                a, b = bond.endpoint_pair()
                yield c.atom_ref_at(b if a == idx else a), bond


def amide_hydrogens(
    snapshot: ProteinStructure | StructureObservation,
    residue: ResidueSite,
    template: ResidueTemplate,
) -> tuple[str, ...]:
    """Corroborate local N-H/D/T names against connectivity and bond length."""
    rid = residue.residue_id
    c = snapshot.constitution
    aliases = template.polymer_hydrogen_parent_aliases()
    n_idx = c.resolve_atom_index(AtomRef(rid, "N"))
    names = []
    for atom in residue.atom_sites:
        if not atom.is_hydrogen():
            continue
        ref = AtomRef(rid, atom.name)
        declared = tuple(neighbors(snapshot, ref))
        named = aliases.get(PolymerMicrostateSite.hydrogen_slot_name(atom))
        needs_n = named == "N" or any(a == AtomRef(rid, "N") for a, _ in declared)
        pos = snapshot.geometry.position(c.atom_index(ref))
        near = n_idx is not None and source_hydrogen_bond_length_is_compatible(
            pos.distance_to(snapshot.geometry.position(n_idx)), 1.01
        )
        if needs_n and not declared:
            for other in residue.atom_sites:
                if other.is_hydrogen() or other.name == "N":
                    continue
                typical = {"C": 1.09, "N": 1.01, "O": 0.98, "S": 1.34}.get(
                    other.element
                )
                if typical is not None and source_hydrogen_bond_length_is_compatible(
                    pos.distance_to(
                        snapshot.geometry.position(
                            c.atom_index(AtomRef(rid, other.name))
                        )
                    ),
                    typical,
                ):
                    raise ValueError("ambiguous_n_h_parent")
        if not needs_n:
            if not declared and named is None and near:
                raise ValueError("unknown_h_parent")
            continue
        if (
            snapshot.topology.formal_charge(c.atom_index(ref)) not in (None, 0)
            or any(
                a != AtomRef(rid, "N")
                or b.relationship_type not in (Rel.COVALENT, Rel.UNKNOWN)
                or b.order not in (None, 1)
                or b.aromatic
                for a, b in declared
            )
            or (named is not None and named != "N")
            or not near
        ):
            raise ValueError("incompatible_n_h")
        names.append(atom.name)
    return tuple(names)


def check_unbonded_carbonyl_h(
    snapshot: ProteinStructure | StructureObservation, residue: ResidueSite
) -> None:
    """Refuse an unassigned isotope within bonding distance of carbonyl C or O."""
    c = snapshot.constitution
    rid = residue.residue_id
    for atom in residue.atom_sites:
        if not atom.is_hydrogen():
            continue
        ref = AtomRef(rid, atom.name)
        if any(neighbors(snapshot, ref)):
            continue
        point = snapshot.geometry.position(c.atom_index(ref))
        for name, length in (("C", 1.09), ("O", 0.98)):
            idx = c.resolve_atom_index(AtomRef(rid, name))
            if idx is not None and source_hydrogen_bond_length_is_compatible(
                point.distance_to(snapshot.geometry.position(idx)), length
            ):
                raise ValueError("possible_carbonyl_h")


def require_preserved_amide_hydrogens(
    parent: ProteinStructure,
    obs: StructureObservation,
    port: AtomRef,
    original_h: tuple[str, ...],
    hs: tuple[str, ...],
) -> None:
    """Require each original amide isotope and altloc on the current nitrogen."""
    c = parent.constitution
    for name in original_h:
        ref = AtomRef(port.residue_id, name)
        oi = obs.constitution.atom_index(ref)
        i = c.resolve_atom_index(ref)
        if (
            name not in hs
            or i is None
            or c.atom_site_at(i) != obs.constitution.atom_site_at(oi)
            or parent.geometry.atom_geometry(i).altloc
            != obs.geometry.atom_geometry(oi).altloc
        ):
            raise ValueError("lost_source_h")


def check_graft_port(
    snapshot: ProteinStructure | StructureObservation,
    port: AtomRef,
    template: ResidueTemplate,
) -> tuple[str, ...]:
    """Check local valence before adding one peptide bond, without changing the flank."""
    c, t = snapshot.constitution, snapshot.topology
    site = c.residue_or_ligand(port.residue_id)
    if site is None:
        raise ValueError("missing_flank")
    hs: tuple[str, ...] = ()
    heavy = set(template.expected_heavy_atom_names())
    if port.atom_name == "C":
        if site.has_atom_site("OXT") or site.has_atom_site("OT2"):
            raise ValueError("existing_terminal_oxygen")
        check_unbonded_carbonyl_h(snapshot, site)
        oxygen = AtomRef(port.residue_id, "O")
        if any(
            c.atom_site_at(c.atom_index(ref)).is_hydrogen()
            for ref, _ in neighbors(snapshot, oxygen)
        ):
            raise ValueError("protonated_carbonyl")
        if (oi := c.resolve_atom_index(oxygen)) is None or t.formal_charge(oi) not in (
            None,
            0,
        ):
            raise ValueError("incompatible_carbonyl")
        allowed = {"CA": 1, "O": 2}
    else:
        ns = template.definition.bonded_atom_names("N") & heavy
        if "CA" not in ns or len(ns) not in (1, 2):
            raise ValueError("unqualified_amide")
        hs = amide_hydrogens(snapshot, site, template)
        if len(hs) + len(ns) > 2:
            raise ValueError("surplus_terminal_h")
        allowed = dict.fromkeys((*ns, *hs), 1)

    idx = c.resolve_atom_index(port)
    if (
        idx is None
        or c.atom_site_at(idx).element != port.atom_name
        or t.formal_charge(idx) not in (None, 0)
    ):
        raise ValueError("incompatible_flank_element_or_charge")
    for ref, edge in neighbors(snapshot, port):
        if (
            ref.residue_id != port.residue_id
            or ref.atom_name not in allowed
            or edge.relationship_type not in (Rel.COVALENT, Rel.UNKNOWN)
            or edge.order not in (None, allowed[ref.atom_name])
            or edge.aromatic
        ):
            raise ValueError("occupied_or_incompatible_peptide_port")
    return hs
