"""Conservative inventory proof of missing mandatory polymer hydrogens."""

from collections import Counter
from dataclasses import dataclass

from protrepair.chemistry.microstate.catalog import PeptideLinkage
from protrepair.chemistry.microstate.preparation import AminoAcidSitePreparation
from protrepair.chemistry.microstate.resolution import (
    MicrostateResolution,
    MicrostateResolutionStatus,
)
from protrepair.structure.constitution import ResidueSite
from protrepair.structure.labels import AtomRef


@dataclass(frozen=True, slots=True)
class _SiteInventoryRequirement:
    """Lower bound and the atoms it counts, across all credible states of one site."""

    claimed_atoms: frozenset[str]
    credited_hydrogens: frozenset[str]
    deficit: int


def _observe_site_requirement(
    residue: ResidueSite,
    target: AminoAcidSitePreparation,
) -> _SiteInventoryRequirement | None:
    alternatives = target.resolution.inventory_alternatives
    if not alternatives or target.residue_id != residue.residue_id:
        return None
    heavy_atoms = frozenset(atom.name for graph in alternatives for atom in graph.atoms)
    blocked = _SiteInventoryRequirement(heavy_atoms, frozenset(), 0)
    observation = target.context.source.provenance.ingress.observation
    if observation is not None and observation.has_unresolved_polymer_boundary(
        {AtomRef(residue.residue_id, name) for name in heavy_atoms},
        assumes_free_end=target.site.linkage is PeptideLinkage.FREE,
    ):
        return blocked

    deficits: list[int] = []
    attached_names: list[frozenset[str]] = []
    for graph in alternatives:
        try:
            attachments = target.context.hydrogen_attachments(
                residue.residue_id,
                target.site,
                MicrostateResolution(
                    MicrostateResolutionStatus.RESOLVED,
                    candidates=(graph,),
                    observed_hydrogens=target.resolution.observed_hydrogens,
                ),
            )
        except ValueError:
            return blocked
        attached_names.append(frozenset(attachments))
        site_counts = Counter(attachments.values())
        deficits.append(
            sum(
                max(0, atom.hydrogens - site_counts.get(atom.name, 0))
                for atom in graph.atoms
            )
        )

    return _SiteInventoryRequirement(
        claimed_atoms=heavy_atoms.union(*attached_names),
        credited_hydrogens=frozenset.intersection(*attached_names),
        deficit=min(deficits),
    )


def has_missing_mandatory_polymer_hydrogen(
    residue: ResidueSite,
    targets: tuple[AminoAcidSitePreparation, ...],
) -> bool:
    """Return whether validated disjoint sites prove a missing mandatory hydrogen.

    Parameters
    ----------
    residue : ResidueSite
        Current polymer residue inventory.
    targets : tuple[AminoAcidSitePreparation, ...]
        Prepared polymer microstate targets bound to the current snapshot.

    Returns
    -------
    bool
        True when the summed minimum hydrogen deficit across unblocked,
        non-overlapping sites with validated ``inventory_alternatives`` exceeds
        the residue's remaining unmapped H/D/T count.
    """
    entries = tuple(
        entry
        for target in targets
        if (entry := _observe_site_requirement(residue, target)) is not None
    )
    if not entries:
        return False

    claims = Counter(name for entry in entries for name in entry.claimed_atoms)
    disjoint = tuple(
        entry
        for entry in entries
        if all(claims[name] == 1 for name in entry.claimed_atoms)
    )
    total_deficit = sum(entry.deficit for entry in disjoint)
    if total_deficit <= 0:
        return False

    # Preparation gives every site on this residue the same component naming grammar.
    first = targets[0]
    mapped = first.context.inventory_hydrogen_parents(residue.residue_id, first.site)
    unassigned = {
        atom.name for atom in residue.atom_sites if atom.is_hydrogen()
    } - mapped.keys()
    return total_deficit > len(
        unassigned.difference(*(entry.credited_hydrogens for entry in disjoint))
    )


__all__ = ["has_missing_mandatory_polymer_hydrogen"]
