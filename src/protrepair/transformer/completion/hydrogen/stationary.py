"""Stationary H inputs to fixed-template placement on the current scaffold."""

from collections.abc import Collection, Mapping

from protrepair.chemistry.polar_contacts import PolarContactChemistry
from protrepair.geometry import Vec3
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.backbone_availability import current_positions
from protrepair.structure.labels import AtomRef
from protrepair.structure.positions import PositionEvidence
from protrepair.transformer.polymer_microstate import MicrostateHydrogenPlacement


def _confirmed(
    point: PositionEvidence,
    entry: MicrostateHydrogenPlacement | None,
) -> bool:
    geometry = point.geometry
    if entry is not None:
        if not entry.matches_position(geometry):
            return False
        if entry.generated_position:
            return True
    return point.can_check_position()


def stationary_hydrogens(
    structure: ProteinStructure,
    chemistry: PolarContactChemistry,
    displaced: Collection[AtomRef],
    settled: Mapping[AtomRef, MicrostateHydrogenPlacement],
) -> tuple[Vec3, ...]:
    """Select retained obstacles after the fixed-template writes are known.

    Parameters
    ----------
    structure : ProteinStructure
        Current scaffold after both microstate passes.
    chemistry : PolarContactChemistry
        Resolved H attachments on this scaffold, including other chains.
    displaced : Collection[AtomRef]
        Existing sites removed or repositioned by successful patches.
    settled : Mapping
        Microstate placements from this call only.

    Returns
    -------
    tuple of Vec3
        Ordered inputs to the search, preserving coincident positions.
    """
    sites: list[Vec3] = []
    for residue in structure.constitution.residue_slots:
        rid = residue.residue_id
        anchors = chemistry.hydrogen_anchors(rid)
        if not anchors:
            continue
        held = current_positions(structure, rid)
        for name, parent in anchors.items():
            ref = AtomRef(rid, name)
            if ref in displaced:
                continue
            point = held.read(name)
            anchor = held.read(parent)
            if (
                point.unresolved
                or anchor.unresolved
                or not point.finite_point()
                or not anchor.finite_point()
            ):
                continue
            if _confirmed(point, settled.get(ref)):
                sites.append(point.geometry.position)
    return tuple(sites)
