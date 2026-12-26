"""Find contact-compatible orientations of newly built three-H groups."""

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import combinations
from math import isfinite, radians

from protrepair.chemistry import ComponentLibrary
from protrepair.chemistry.retained_non_polymer.evidence import SelectedRetainedChemistry
from protrepair.diagnostics.clash_pair_generation import ContactDomain
from protrepair.diagnostics.clash_topology_rules import (
    HYDROGEN_BOND_MAX_DISTANCE_ANGSTROM,
)
from protrepair.diagnostics.clashes import (
    AtomSite,
    ClashDetectionContext,
    clash_for_candidate_pair,
    hydrogen_placement_context,
    probable_hydrogen_bond,
)
from protrepair.errors import (
    RdkitUnavailableError,
    RefinementError,
    UnknownElementRadiusError,
)
from protrepair.geometry import AxisRotation
from protrepair.state.chemistry_observation import StructureChemistryObservation
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.backbone_availability import unresolved_atom_refs
from protrepair.structure.geometry import AtomGeometry
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.slots import AtomIndex
from protrepair.structure.topology import BondRelationshipType
from protrepair.transformer.completion.hydrogen.cleanup import (
    HydrogenContactGrid,
    build_hydrogen_contact_grid,
)
from protrepair.transformer.continuous.pose_energy import local_mmff_energies
from protrepair.transformer.result import TransformationResult

_ANGLES = tuple(sorted(range(-175, 181, 5), key=lambda a: (abs(a), a)))
_ENERGY_TIE_KCAL_MOL = 1e-5
_Pose = tuple[AtomSite, ...]
_PolarPairs = frozenset[tuple[AtomRef, AtomRef]]


@dataclass(frozen=True, slots=True)
class _Rotor:
    parent: AtomRef
    anchor: AtomRef
    hydrogens: tuple[AtomRef, ...]

    def alternatives(
        self,
        structure: ProteinStructure,
        grid: HydrogenContactGrid,
        displaced: set[AtomRef],
        required: _PolarPairs | None = None,
    ) -> Iterator[tuple[_Pose, _PolarPairs]]:
        """Visit clear turns nearest first, preserving named polar contacts."""
        if (
            self.parent in grid.context.unavailable
            or self.anchor in grid.context.unavailable
        ):
            return
        if not grid.context.unavailable.isdisjoint(self.hydrogens):
            return
        initial = tuple(
            grid.hydrogen_sites_by_key[h.residue_id, h.atom_name]
            for h in self.hydrogens
        )
        if required is None:
            blocked, required = _contacts(initial, grid, displaced)
            if not blocked:
                return

        center = structure.geometry.position(
            structure.constitution.atom_index(self.parent)
        )
        anchor = structure.geometry.position(
            structure.constitution.atom_index(self.anchor)
        )
        axis = AxisRotation.from_points(center, anchor)
        points = tuple(h.geometry.position for h in initial)
        for angle in _ANGLES:
            if not angle:
                continue
            positions = axis.rotate_points(
                points, origin=center, theta_radians=radians(angle)
            )
            pose = tuple(
                replace(h, geometry=h.geometry.with_position(x))
                for h, x in zip(initial, positions, strict=True)
            )
            blocked, polar = _contacts(pose, grid, displaced)
            if not blocked and required <= polar:
                yield pose, polar


def _rotors(structure: ProteinStructure, generated: set[AtomRef]) -> Iterator[_Rotor]:
    c = structure.constitution
    incident = structure.topology.incident_bonds_by_atom()
    by_parent: dict[AtomIndex, list[AtomRef]] = defaultdict(list)
    for ref in generated:
        index = c.atom_index(ref)
        bonds = incident.get(index, ())
        if (
            len(bonds) != 1
            or c.atom_site_at(index).element_identity.source_symbol != "H"
        ):
            continue
        a, b = bonds[0].endpoint_pair()
        by_parent[b if a == index else a].append(ref)

    for parent, hs in by_parent.items():
        bonds = incident[parent]
        if len(hs) != 3 or len(bonds) != 4:
            continue
        element = c.atom_site_at(parent).element
        charge = structure.topology.formal_charge(parent) or 0
        if (element, charge) not in {("C", 0), ("N", 1)}:
            continue
        if any(
            bond.relationship_type is not BondRelationshipType.COVALENT
            or bond.aromatic
            or bond.order != 1
            for bond in bonds
        ):
            continue
        heavy = [
            i
            for bond in bonds
            for i in bond.endpoint_pair()
            if i != parent and not c.atom_site_at(i).is_hydrogen()
        ]
        if len(heavy) != 1:
            continue
        p, anchor = c.atom_ref_at(parent), c.atom_ref_at(heavy[0])
        if all(ref.residue_id == p.residue_id for ref in (*hs, anchor)):
            yield _Rotor(p, anchor, tuple(sorted(hs)))


def _contacts(
    pose: _Pose, grid: HydrogenContactGrid, displaced: set[AtomRef]
) -> tuple[bool, _PolarPairs]:
    blocked = False
    polar = set()
    names = {h.atom_name for h in pose}
    cutoff = max(
        grid.context.candidate_cell_size_angstrom, HYDROGEN_BOND_MAX_DISTANCE_ANGSTROM
    )
    for h in pose:
        for other in grid.neighboring_atom_sites(h):
            if other.residue_id == h.residue_id and other.atom_name in names:
                continue
            distance = h.geometry.distance_to(other.geometry)
            if distance > cutoff:
                continue
            if (
                clash_for_candidate_pair(h, other, context=grid.context) is not None
                and other.atom_ref() not in displaced
            ):
                blocked = True
            if (
                other.residue_id != h.residue_id
                and other.domain is not ContactDomain.WATER
                and not other.is_hydrogen()
                and probable_hydrogen_bond(h, other, distance)
            ):
                polar.add((h.atom_ref(), other.atom_ref()))
    return blocked, frozenset(polar)


def _compatible(
    pose: _Pose, others: Iterable[_Pose], context: ClashDetectionContext
) -> bool:
    return not any(
        clash_for_candidate_pair(a, b, context=context) is not None
        for other in others
        for a in pose
        for b in other
    )


def _apply(structure: ProteinStructure, poses: Iterable[_Pose]) -> ProteinStructure:
    edits: dict[ResidueId, list[tuple[str, AtomGeometry]]] = defaultdict(list)
    for pose in poses:
        for h in pose:
            edits[h.residue_id].append((h.atom_name, h.geometry))
    return structure.with_updated_residue_geometries(
        (
            rid,
            structure.residue_geometry(
                structure.constitution.residue_index(rid)
            ).with_atom_geometries(atoms),
        )
        for rid, atoms in edits.items()
    )


def _preferred(
    observation: StructureChemistryObservation,
    hydrogens: tuple[AtomRef, ...],
    poses: tuple[_Pose, ...],
) -> _Pose | None:
    """Return None for no comparison and the incumbent for a tie."""
    if len(poses) == 1:
        return poses[0]
    try:
        scores = local_mmff_energies(
            observation,
            hydrogens,
            tuple(tuple(h.geometry.position for h in pose) for pose in poses),
        )
    except (RefinementError, RdkitUnavailableError):
        return None

    limit = min(scores) + _ENERGY_TIE_KCAL_MOL
    return next(
        pose for pose, score in zip(poses, scores, strict=True) if score <= limit
    )


def admit_hydrogen_trial(
    parent: ProteinStructure,
    result: TransformationResult,
    generated: set[AtomRef],
    library: ComponentLibrary,
    retained: tuple[SelectedRetainedChemistry, ...],
    *,
    prefer_mmff: bool,
) -> TransformationResult:
    """Check contact repairs before considering optional lower-energy turns.

    Parameters
    ----------
    parent : ProteinStructure
        Water baseline before H placement.
    result : TransformationResult
        Trial after all H placement and topology writes.
    generated : set of AtomRef
        New, generated polymer H only. Restored and supplied H stay fixed.
    library : ComponentLibrary
        Active chemistry for the trial and local energy models.
    retained : tuple of SelectedRetainedChemistry
        Retained chemistry selections for the same trial.
    prefer_mmff : bool
        Compare alternative contact-compatible poses after admission.

    Returns
    -------
    TransformationResult
        The checked trial, or the water guard's refusal. An unsuccessful
        local search leaves the conflict visible to ordinary diagnostics.
    """
    structure = result.structure
    rotors = sorted(_rotors(structure, generated), key=lambda r: r.parent)
    if not rotors or any(
        not all(map(isfinite, atom.position))
        for atom in structure.geometry.atom_geometries
    ):
        return result.checked_against_stationary_waters(parent, library)
    try:
        grid = build_hydrogen_contact_grid(
            hydrogen_placement_context(structure, library)
        )
    except UnknownElementRadiusError:
        return result.checked_against_stationary_waters(parent, library)

    # The grid represents stationary atoms. Check turned H at their new
    # positions instead; a previous turn may already have cleared this site.
    fits: dict[_Rotor, _Pose] = {}
    required: dict[_Rotor, _PolarPairs] = {}
    displaced: set[AtomRef] = set()
    for rotor in rotors:
        for pose, polar in rotor.alternatives(structure, grid, displaced):
            if _compatible(pose, fits.values(), grid.context):
                fits[rotor] = pose
                required[rotor] = polar
                displaced.update(rotor.hydrogens)
                break
    if not fits:
        return result.checked_against_stationary_waters(parent, library)
    incumbent = _apply(structure, fits.values())
    unavailable = unresolved_atom_refs(structure)
    if unresolved_atom_refs(incumbent) != unavailable:
        return result.checked_against_stationary_waters(parent, library)

    checked = result.with_structure(incumbent).checked_against_stationary_waters(
        parent, library
    )
    if checked.structure is not incumbent or not prefer_mmff:
        return checked

    # Ranking an H pose never authorizes new retained-compound inference.
    observation = StructureChemistryObservation(
        incumbent,
        component_library=library,
        retained_non_polymer_chemistry_evidence=retained,
        allow_retained_non_polymer_rdkit_fallback=False,
    )

    changes: dict[_Rotor, _Pose] = {}
    for rotor, baseline in fits.items():
        others = tuple(p for r, p in fits.items() if r != rotor)
        options = tuple(
            p
            for p, _ in rotor.alternatives(structure, grid, displaced, required[rotor])
            if p != baseline and _compatible(p, others, grid.context)
        )
        best = _preferred(observation, rotor.hydrogens, (baseline, *options))
        if best is not None and best is not baseline:
            changes[rotor] = best

    return _confirm_turns(parent, checked, grid.context, fits, changes, observation)


def _confirm_turns(
    parent: ProteinStructure,
    checked: TransformationResult,
    context: ClashDetectionContext,
    fits: dict[_Rotor, _Pose],
    changes: dict[_Rotor, _Pose],
    observation: StructureChemistryObservation,
) -> TransformationResult:
    incumbent = checked.structure
    unavailable = unresolved_atom_refs(incumbent)

    # Recenter each comparison on the actual assembly. Withdrawing a turn
    # changes its neighbors' scores too, so repeat with strictly fewer edits.
    while changes:
        conflicts = {
            rotor
            for a, b in combinations(changes, 2)
            if not _compatible(changes[a], (changes[b],), context)
            for rotor in (a, b)
        }
        if conflicts:
            for rotor in conflicts:
                del changes[rotor]
            continue
        trial = _apply(incumbent, changes.values())
        if unresolved_atom_refs(trial) != unavailable:
            return checked
        revised = checked.with_structure(trial).checked_against_stationary_waters(
            parent, observation.component_library
        )
        if revised.structure is not trial:
            return checked
        current = observation.for_structure(trial)
        lost = [
            r
            for r, pose in changes.items()
            if _preferred(current, r.hydrogens, (fits[r], pose)) is not pose
        ]
        if not lost:
            return revised
        for rotor in lost:
            del changes[rotor]
    return checked
