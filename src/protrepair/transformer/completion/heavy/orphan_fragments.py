"""Orphan-fragment policy decisions for atom completion."""

from collections.abc import Collection

import numpy as np
import numpy.typing as npt

from protrepair.chemistry.microstate.polymer import PolymerMicrostateSite
from protrepair.geometry import RigidTransform, Vec3
from protrepair.structure import AtomRef, ProteinStructure
from protrepair.structure.geometry import AtomGeometry
from protrepair.transformer.completion.fragment_matching import ResidueFragmentMatch
from protrepair.transformer.completion.policies import OrphanFragmentPolicy
from protrepair.transformer.completion.shared.domain import CompletionResiduePayload
from protrepair.transformer.completion.shared.peptide_attachment import neighbors

FRAGMENT_REPAIR_ANCHOR_ATOM_NAMES: tuple[str, ...] = ("N", "CA", "C", "O")
FloatArray = npt.NDArray[np.float64]
MAX_SALVAGE_ALIGNMENT_RMSD = 0.35


def applicable_fragment_policy(
    source: ProteinStructure,
    match: ResidueFragmentMatch,
    requested: OrphanFragmentPolicy,
) -> OrphanFragmentPolicy:
    """Keep the fragment fixed when a local trial cannot carry its attachments.

    Parameters
    ----------
    source : ProteinStructure
        Full carrier before projection into a single chain.
    match : ResidueFragmentMatch
        Present fragments in the targeted residue.
    requested : OrphanFragmentPolicy
        Permitted treatment of disconnected template atoms.

    Returns
    -------
    OrphanFragmentPolicy
        Policy for both trial pruning and subsequent rigid reattachment.
    """
    if requested is OrphanFragmentPolicy.PRESERVE or not match.has_missing_atoms():
        return requested
    orphan = match.orphan_atom_names(
        preferred_anchor_atom_names=FRAGMENT_REPAIR_ANCHOR_ATOM_NAMES
    )
    if not orphan:
        return requested

    residue = match.residue
    refs = {AtomRef(residue.residue_id, name) for name in orphan}
    observation = source.provenance.ingress.observation
    if observation is not None and observation.has_unresolved_polymer_boundary(
        refs, assumes_free_end=False
    ):
        return OrphanFragmentPolicy.PRESERVE
    if any(other not in refs for ref in refs for other, _ in neighbors(source, ref)):
        return OrphanFragmentPolicy.PRESERVE

    # Polymer H often have no explicit bond. They are fixed even on REBUILD.
    aliases = match.template.polymer_hydrogen_parent_aliases()
    for atom in residue.atom_sites:
        if (
            atom.is_hydrogen()
            and aliases.get(PolymerMicrostateSite.hydrogen_slot_name(atom)) in orphan
        ):
            return OrphanFragmentPolicy.PRESERVE
    return requested


def prepare_residue_for_fragment_repair(
    residue: CompletionResiduePayload,
    *,
    fragment_match: ResidueFragmentMatch,
    orphan_fragment_policy: OrphanFragmentPolicy,
    preferred_anchor_atom_names: Collection[str] = FRAGMENT_REPAIR_ANCHOR_ATOM_NAMES,
) -> CompletionResiduePayload:
    """Drop orphan template atoms so disconnected fragments can rebuild cleanly."""

    if orphan_fragment_policy is OrphanFragmentPolicy.PRESERVE:
        return residue

    if not fragment_match.has_missing_atoms():
        return residue

    orphan_atom_names = fragment_match.orphan_atom_names(
        preferred_anchor_atom_names=preferred_anchor_atom_names,
    )
    if not orphan_atom_names:
        return residue

    orphan_atom_name_set = frozenset(orphan_atom_names)
    return residue.without_atom_sites(orphan_atom_name_set)


def salvageable_orphan_fragments(
    fragment_match: ResidueFragmentMatch,
    *,
    orphan_fragment_policy: OrphanFragmentPolicy,
    preferred_anchor_atom_names: Collection[str] = FRAGMENT_REPAIR_ANCHOR_ATOM_NAMES,
) -> tuple[tuple[str, ...], ...]:
    """Identify multi-atom orphans before any trial changes the residue.

    Parameters
    ----------
    fragment_match : ResidueFragmentMatch
        Template fragments present in the input.
    orphan_fragment_policy : OrphanFragmentPolicy
        Only SALVAGE_WHEN_SAFE requests rigid reattachment.
    preferred_anchor_atom_names : collection of str
        Anchors identifying the primary fragment, which stays in place.

    Returns
    -------
    tuple of tuple of str
        Atom names grouped by fragment, in template order.
    """

    if orphan_fragment_policy is not OrphanFragmentPolicy.SALVAGE_WHEN_SAFE:
        return ()

    if not fragment_match.has_missing_atoms():
        return ()

    primary_fragment = frozenset(
        fragment_match.primary_repair_fragment(
            preferred_anchor_atom_names=preferred_anchor_atom_names,
        )
    )
    return tuple(
        fragment
        for fragment in fragment_match.present_fragments
        if len(fragment) >= 2 and primary_fragment.isdisjoint(fragment)
    )


def align_orphan_fragment(
    original_residue: CompletionResiduePayload,
    repaired_residue: CompletionResiduePayload,
    fragment: tuple[str, ...],
) -> tuple[tuple[str, AtomGeometry], ...]:
    """Fit one source fragment independently of the other reattachments.

    Parameters
    ----------
    original_residue : CompletionResiduePayload
        Source of the fragment coordinates and atom metadata.
    repaired_residue : CompletionResiduePayload
        Trial providing the alignment targets.
    fragment : tuple of str
        Connected source atoms to move as a rigid unit.

    Returns
    -------
    tuple of (str, AtomGeometry)
        Aligned geometry by atom name, or an empty tuple if alignment failed.
        The join still needs validation in the assembled residue.
    """
    if not all(
        original_residue.has_atom(name) and repaired_residue.has_atom(name)
        for name in fragment
    ):
        return ()

    source_points = _coordinate_matrix(original_residue, fragment)
    target_points = _coordinate_matrix(repaired_residue, fragment)
    transform = RigidTransform.fit(
        source_points,
        target_points,
        minimum_point_count=2,
        minimum_rank=1,
    )
    if transform is None:
        return ()

    transformed_points = transform.apply_many(source_points)
    deltas = transformed_points - target_points
    rmsd = float(np.sqrt(np.mean(np.sum(deltas * deltas, axis=1))))
    if rmsd > MAX_SALVAGE_ALIGNMENT_RMSD:
        return ()

    return tuple(
        (
            name,
            original_residue.atom_geometry(name).with_position(
                Vec3.from_iterable(point)
            ),
        )
        for name, point in zip(fragment, transformed_points, strict=True)
    )


def _coordinate_matrix(
    residue: CompletionResiduePayload,
    atom_names: tuple[str, ...],
) -> FloatArray:
    """Return one coordinate matrix for a tuple of atom names."""

    residue_geometry = residue.residue_geometry
    return np.asarray(
        [
            [
                residue_geometry.position(atom_name).x,
                residue_geometry.position(atom_name).y,
                residue_geometry.position(atom_name).z,
            ]
            for atom_name in atom_names
        ],
        dtype=np.float64,
    )
