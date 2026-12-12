"""Shared clash-observation helpers for structure state facts."""

from collections.abc import Iterable
from typing import TYPE_CHECKING

from protrepair.chemistry import ComponentLibrary
from protrepair.diagnostics.clash_pair_generation import ContactDomain
from protrepair.diagnostics.clashes import (
    ClashPolicy,
    StericClash,
    has_clashes_in_residue_projection,
)
from protrepair.state.structure_axes import ClashPresenceState
from protrepair.state.structure_readiness import StructureChemistryReadinessFacts
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.labels import ResidueId

if TYPE_CHECKING:
    from protrepair.state.chemistry_observation import StructureChemistryObservation
    from protrepair.state.domain import ClashState

_RESIDUE_PROJECTION_CLASH_POLICY = ClashPolicy(
    include_hydrogens=True, include_ligands=True
)


def residue_projection_clash_state(
    observation: "StructureChemistryObservation", residue_ids: tuple[ResidueId, ...]
) -> "ClashState":
    """Check the selected residues for clashes, including hydrogens and ligands.

    Parameters
    ----------
    observation : StructureChemistryObservation
        Current coordinates and their bound chemical interpretation.
    residue_ids : tuple[ResidueId, ...]
        Residues selected from that structure.

    Returns
    -------
    ClashState
        Presence or absence of a clash within the projection.
    """
    # The local state module imports the whole-structure projection at startup.
    from protrepair.state.domain import ClashState

    if has_clashes_in_residue_projection(
        observation.context_structure,
        residue_ids=residue_ids,
        component_library=observation.component_library,
        policy=_RESIDUE_PROJECTION_CLASH_POLICY,
        polar_chemistry=observation.polar_contact_chemistry,
    ):
        return ClashState.PRESENT
    return ClashState.NONE


def active_chemistry_readiness_facts(
    structure: ProteinStructure,
    *,
    component_library: ComponentLibrary,
    chemistry_readiness_facts: "StructureChemistryReadinessFacts | None",
) -> "StructureChemistryReadinessFacts":
    """Return chemistry-readiness facts aligned with one structure carrier."""

    if chemistry_readiness_facts is None:
        return StructureChemistryReadinessFacts.from_structure(
            structure,
            component_library=component_library,
        )
    if chemistry_readiness_facts.carrier is not structure:
        raise ValueError(
            "clash observation requires chemistry-readiness facts for the same "
            "structure"
        )
    return chemistry_readiness_facts


def clash_state_from_count(clash_count: int) -> ClashPresenceState:
    """Return one clash state for a non-negative clash count."""

    return ClashPresenceState.PRESENT if clash_count > 0 else ClashPresenceState.NONE


def worst_clash_overlap_angstrom(clashes: Iterable[StericClash]) -> float:
    """Return the maximum overlap across one clash iterable."""

    worst_overlap = 0.0
    for clash in clashes:
        worst_overlap = max(worst_overlap, clash.overlap_angstrom)
    return worst_overlap


def total_clash_overlap_angstrom(clashes: Iterable[StericClash]) -> float:
    """Return the total overlap across one clash iterable."""

    return sum(clash.overlap_angstrom for clash in clashes)


def protein_self_clashes(
    clashes: Iterable[StericClash],
) -> tuple[StericClash, ...]:
    """Return polymer-only clashes from one raw clash iterable."""

    return tuple(
        clash
        for clash in clashes
        if clash.left_domain is ContactDomain.POLYMER
        and clash.right_domain is ContactDomain.POLYMER
    )


def heavy_heavy_clashes(
    structure: ProteinStructure,
    clashes: Iterable[StericClash],
) -> tuple[StericClash, ...]:
    """Return clashes whose endpoints are both non-hydrogen atoms."""

    return tuple(clash for clash in clashes if is_heavy_heavy_clash(structure, clash))


def is_heavy_heavy_clash(structure: ProteinStructure, clash: StericClash) -> bool:
    """Classify both endpoints by chemical element, including H isotopes."""

    return not _clash_endpoint_is_hydrogen(
        structure,
        residue_id=clash.left_residue_id,
        atom_name=clash.left_atom_name,
    ) and not _clash_endpoint_is_hydrogen(
        structure,
        residue_id=clash.right_residue_id,
        atom_name=clash.right_atom_name,
    )


def _clash_endpoint_is_hydrogen(
    structure: ProteinStructure,
    *,
    residue_id: ResidueId,
    atom_name: str,
) -> bool:
    """Return whether one clash endpoint has hydrogen chemical behavior."""

    return structure.constitution.atom_site_at(
        structure.constitution.atom_index_in_residue(
            structure.constitution.residue_index(residue_id),
            atom_name,
        )
    ).is_hydrogen()


def polymer_ligand_clashes(
    clashes: Iterable[StericClash],
) -> tuple[StericClash, ...]:
    """Return polymer-ligand clashes from one raw clash iterable."""

    return tuple(clash for clash in clashes if is_polymer_ligand_clash(clash))


def is_polymer_ligand_clash(clash: StericClash) -> bool:
    """Select pairs with one polymer and one retained non-polymer endpoint."""

    return {clash.left_domain, clash.right_domain} == {
        ContactDomain.POLYMER,
        ContactDomain.RETAINED_NON_POLYMER,
    }


__all__ = [
    "active_chemistry_readiness_facts",
    "clash_state_from_count",
    "heavy_heavy_clashes",
    "is_heavy_heavy_clash",
    "is_polymer_ligand_clash",
    "polymer_ligand_clashes",
    "protein_self_clashes",
    "residue_projection_clash_state",
    "total_clash_overlap_angstrom",
    "worst_clash_overlap_angstrom",
]
