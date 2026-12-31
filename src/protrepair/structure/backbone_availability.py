"""Run-local geometry usable after reconstructing selected backbone sites."""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from protrepair.geometry import RigidTransform, Vec3
from protrepair.structure.constitution import ResidueRole
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.positions import ResiduePositions
from protrepair.structure.topology import BondRelationshipType

if TYPE_CHECKING:
    from protrepair.structure.aggregate import ProteinStructure

BACKBONE_COORDINATE_TOLERANCE = 0.002


@dataclass(frozen=True, slots=True)
class BackbonePlacement:
    """Terms checked together, with fitted points and independent anchors distinguished."""

    component: str
    targets: frozenset[str]
    positions: Mapping[AtomRef, Vec3]
    reason: str | None
    group: AtomRef
    fitted: frozenset[AtomRef] = frozenset()
    anchors: frozenset[AtomRef] = frozenset()

    def keeps_fitted_frame(
        self, structure: "ProteinStructure", origin: "ProteinStructure"
    ) -> bool:
        """Test the admitted coordinates against the original backbone reference frame."""
        if self.reason is not None:
            return False
        observed = []
        modeled = []
        moved = False
        for ref, point in self.positions.items():
            site = structure.constitution.residue_or_ligand(ref.residue_id)
            original_site = origin.constitution.residue_or_ligand(ref.residue_id)
            if (
                site is None
                or original_site is None
                or site.component_id != original_site.component_id
                or structure.constitution.role_at(
                    structure.constitution.residue_index(ref.residue_id)
                )
                is not ResidueRole.POLYMER
            ):
                return False
            original_atom = original_site.atom_site(ref.atom_name)
            index = structure.constitution.resolve_atom_index(ref)
            # Hydrogens were checked against the fitted pose, not used to locate it.
            # Packing may drop them; any that are present are rechecked on this branch.
            if original_atom.is_hydrogen() and index is None:
                continue
            if (
                index is None
                or site.atom_site(ref.atom_name).element_identity
                != original_atom.element_identity
            ):
                return False
            if original_atom.is_hydrogen():
                continue
            geometry = structure.geometry.atom_geometry(index)
            original = origin.geometry.atom_geometry(
                origin.constitution.atom_index(ref)
            )
            if (
                (geometry.occupancy is not None and not 0 <= geometry.occupancy <= 1)
                or (
                    ref in self.anchors
                    and not ResiduePositions(structure, ref.residue_id)
                    .read(ref.atom_name)
                    .supports_backbone_fit()
                )
                or original.altloc != geometry.altloc
                or not all(isfinite(v) for v in geometry.position)
            ):
                return False
            # A held side chain must still fit, but repacking it cannot
            # define or invalidate a rigid change of the backbone frame.
            if ref not in self.fitted and ref.atom_name not in {"N", "CA", "C", "O"}:
                continue
            (observed if ref in self.anchors else modeled).append(
                (point, geometry.position)
            )
            moved |= (
                point.distance_to(geometry.position) > BACKBONE_COORDINATE_TOLERANCE
            )
        if not moved:
            return True
        if len(observed) < 3:
            # A partial fit can leave only a line of observed backbone atoms.
            # Use adjacent observed coordinates to recognize a rigid motion,
            # without using the model or a repacked CB to define that motion.
            observed.extend(self._adjacent_frame_points(structure, origin))
            if len(observed) < 3:
                return False
        transform = RigidTransform.fit(
            np.array([p.to_array() for p, _ in observed]),
            np.array([q.to_array() for _, q in observed]),
        )
        return transform is not None and all(
            Vec3.coerce(transform.apply(p)).distance_to(q)
            <= BACKBONE_COORDINATE_TOLERANCE
            for p, q in (*observed, *modeled)
        )

    def _adjacent_frame_points(
        self, structure: "ProteinStructure", origin: "ProteinStructure"
    ) -> Iterator[tuple[Vec3, Vec3]]:
        center = self.group.residue_id
        chain = origin.constitution.chain(center.chain_id)
        slot = chain.residue_ids().index(center)
        for site in chain.residues[max(0, slot - 1) : slot + 2]:
            current = structure.constitution.residue_or_ligand(site.residue_id)
            if current is None or current.component_id != site.component_id:
                continue
            held = ResiduePositions(origin, site.residue_id)
            current_points = ResiduePositions(structure, site.residue_id)
            for name in ("N", "CA", "C", "O"):
                ref = AtomRef(site.residue_id, name)
                if (
                    ref in self.positions
                    or not site.has_atom_site(name)
                    or not current.has_atom_site(name)
                ):
                    continue
                if (
                    site.atom_site(name).element != name[0]
                    or current.atom_site(name).element != name[0]
                ):
                    continue
                old = origin.geometry.atom_geometry(origin.constitution.atom_index(ref))
                new = structure.geometry.atom_geometry(
                    structure.constitution.atom_index(ref)
                )
                if (
                    held.read(name).supports_backbone_fit()
                    and current_points.read(name).supports_backbone_fit()
                    and old.altloc == new.altloc
                    and all(
                        isfinite(value)
                        for p in (old.position, new.position)
                        for value in p
                    )
                ):
                    yield old.position, new.position


@dataclass(frozen=True, slots=True)
class BackboneAvailability:
    """Branch-local view of coordinate usability, keyed by immutable atom identities."""

    source: "ProteinStructure"
    placements: Mapping[ResidueId, tuple[BackbonePlacement, ...]]
    branch_refusals: Callable[["ProteinStructure"], Mapping[AtomRef, str]]

    def _same_input(self, structure: "ProteinStructure") -> bool:
        ingress = structure.provenance.ingress
        original = self.source.provenance.ingress
        return ingress is original or (
            original.observation is not None
            and ingress.observation is original.observation
        )

    def placements_for(
        self, structure: "ProteinStructure", rid: ResidueId
    ) -> tuple[BackbonePlacement, ...]:
        """Keep tracking the polymer slot even if a substitution invalidates its fit."""
        placements = self.placements.get(rid, ())
        if not placements or not self._same_input(structure):
            return ()
        constitution = structure.constitution
        return (
            placements
            if constitution.residue_or_ligand(rid) is not None
            and constitution.role_at(constitution.residue_index(rid))
            is ResidueRole.POLYMER
            else ()
        )

    def placement_refusal(
        self, structure: "ProteinStructure", placement: BackbonePlacement
    ) -> str | None:
        if placement.reason is not None:
            return placement.reason
        if structure is self.source:
            return None
        if not self._same_input(structure):
            return "different source observation"
        return self.branch_refusals(structure).get(placement.group)

    def placement_unresolved(
        self, structure: "ProteinStructure", placement: BackbonePlacement
    ) -> bool:
        return self.placement_refusal(structure, placement) is not None

    def unresolved(self, structure: "ProteinStructure", rid: ResidueId) -> bool:
        return any(
            self.placement_unresolved(structure, p)
            for p in self.placements_for(structure, rid)
        )

    def accepted_position_names(
        self, structure: "ProteinStructure", rid: ResidueId
    ) -> frozenset[str]:
        """Return recorded pose atoms that still pass revalidation.

        Parameters
        ----------
        structure : ProteinStructure
            Carrier on which to check the placement.
        rid : ResidueId
            Residue whose recorded coordinates are of interest.

        Returns
        -------
        frozenset[str]
            Supported names in the current residue, or empty on unrelated carriers.
        """
        return frozenset(
            ref.atom_name
            for placement in self.placements_for(structure, rid)
            if not self.placement_unresolved(structure, placement)
            for ref in placement.positions
            if ref.residue_id == rid
        )


_ACTIVE: ContextVar[BackboneAvailability | None] = ContextVar(
    "backbone_availability", default=None
)


def active_backbone_availability() -> BackboneAvailability | None:
    return _ACTIVE.get()


def current_positions(
    structure: "ProteinStructure", rid: ResidueId
) -> ResiduePositions:
    """Bind a residue after rechecking active backbone placements on this branch."""
    binding = _ACTIVE.get()
    if binding is None or rid not in binding.placements:
        return ResiduePositions(structure, rid)
    fitted = frozenset(
        ref.atom_name
        for placement in binding.placements_for(structure, rid)
        if not binding.placement_unresolved(structure, placement)
        for ref in placement.fitted
        if ref.residue_id == rid
    )
    return ResiduePositions(
        structure,
        rid,
        accepted=fitted,
        unresolved=unresolved_atom_names(structure, rid),
    )


def unresolved_backbone(structure: "ProteinStructure", rid: ResidueId) -> bool:
    binding = _ACTIVE.get()
    return binding is not None and binding.unresolved(structure, rid)


def usable_backbone_targets(structure: "ProteinStructure") -> frozenset[AtomRef]:
    """Return the modeled backbone targets still usable on this branch.

    Parameters
    ----------
    structure : ProteinStructure
        Carrier on which to revalidate the active placements.

    Returns
    -------
    frozenset[AtomRef]
        Accepted targets, including the usable part of a partial fit. Excludes
        supporting anchors and is empty outside a backbone repair run.
    """
    binding = _ACTIVE.get()
    if binding is None:
        return frozenset()
    return frozenset(
        AtomRef(rid, name)
        for rid in binding.placements
        for placement in binding.placements_for(structure, rid)
        if not binding.placement_unresolved(structure, placement)
        for name in placement.targets
    )


def unresolved_atom_names(
    structure: "ProteinStructure", rid: ResidueId
) -> frozenset[str]:
    binding = _ACTIVE.get()
    if binding is None:
        return frozenset()
    blocked = frozenset(
        name
        for placement in binding.placements_for(structure, rid)
        if binding.placement_unresolved(structure, placement)
        for name in placement.targets
    )
    if not blocked:
        return frozenset()
    site = structure.constitution.residue_site_at(
        structure.constitution.residue_index(rid)
    )
    held = ResiduePositions(structure, rid)
    # An H added to a fitted backbone cannot outlive its parent's validation.
    c = structure.constitution
    dependents = set()
    for name in blocked:
        parent = c.resolve_atom_index(AtomRef(rid, name))
        if parent is None:
            continue
        for bond in structure.topology.incident_bonds_by_atom().get(parent, ()):
            if bond.relationship_type is not BondRelationshipType.COVALENT:
                continue
            a, b = bond.endpoint_pair()
            child = b if a == parent else a
            if not c.atom_site_at(child).is_hydrogen():
                continue
            ref = c.atom_ref_at(child)
            if (
                ref.residue_id == rid
                and binding.source.constitution.resolve_atom_index(ref) is None
            ):
                dependents.add(ref.atom_name)
    return (
        frozenset(
            a.name for a in site.atom_sites if held.read(a.name).backbone_target()
        ).difference(binding.accepted_position_names(structure, rid))
        | blocked
        | dependents
    )


def unresolved_atom_refs(structure: "ProteinStructure") -> frozenset[AtomRef]:
    """Return coordinates to leave out of a whole-structure contact search."""
    binding = _ACTIVE.get()
    if binding is None:
        return frozenset()
    return frozenset(
        AtomRef(rid, name)
        for rid in binding.placements
        for name in unresolved_atom_names(structure, rid)
    )


def eligible_geometry_targets(
    structure: "ProteinStructure", requested: frozenset[ResidueId] | None
) -> frozenset[ResidueId] | None:
    binding = _ACTIVE.get()
    if binding is None:
        return requested
    blocked = {rid for rid in binding.placements if binding.unresolved(structure, rid)}
    if not blocked:
        return requested
    return (
        requested
        if requested is not None
        else frozenset(s.residue_id for s in structure.constitution.iter_residues())
    ) - blocked


@contextmanager
def backbone_repair_run(binding: BackboneAvailability | None) -> Iterator[None]:
    token = _ACTIVE.set(binding)
    try:
        yield
    finally:
        _ACTIVE.reset(token)
