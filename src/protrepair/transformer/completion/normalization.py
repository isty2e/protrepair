"""Residue normalization helpers for completion target derivation."""

from dataclasses import replace

from protrepair.chemistry import ComponentLibrary
from protrepair.chemistry.component.topology import (
    template_resolved_topology_bonds_for_new_atoms,
)
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.constitution import ResidueSite
from protrepair.structure.geometry import StructureGeometry
from protrepair.structure.labels import ResidueId
from protrepair.structure.topology import StructureTopology
from protrepair.transformer.completion.shared.domain import CompletionResiduePayload


def _atom_aliases(site: ResidueSite, component_id: str) -> dict[str, str]:
    if (
        component_id == "ILE"
        and site.has_atom_site("CD")
        and not site.has_atom_site("CD1")
        and site.atom_site("CD").element == "C"
    ):
        return {"CD": "CD1"}
    return {}


def normalize_completion_atom_names(
    structure: ProteinStructure,
    library: ComponentLibrary,
    targets: frozenset[ResidueId] | None,
) -> ProteinStructure:
    """Rename selected atoms before pruning or reordering can change bond indices.

    Parameters
    ----------
    structure : ProteinStructure
        Current structure, including all connections and isotopes.
    library : ComponentLibrary
        Component identities used for interpreting aliases.
    targets : frozenset of ResidueId or None
        Selected occurrences, or all polymer residues.

    Returns
    -------
    ProteinStructure
        Carrier with unchanged slot order and declared bonds.
    """
    renamed = {}
    for site in structure.iter_residue_sites():
        if targets is not None and site.residue_id not in targets:
            continue
        aliases = _atom_aliases(site, library.normalize_component_id(site.component_id))
        if aliases:
            renamed[site.residue_id] = replace(
                site,
                atom_sites=tuple(
                    atom.with_name(aliases[atom.name]) if atom.name in aliases else atom
                    for atom in site.atom_sites
                ),
            )
    if not renamed:
        return structure

    constitution = structure.constitution.with_chains(
        chain.with_residues(
            renamed.get(site.residue_id, site) for site in chain.residues
        )
        for chain in structure.constitution.chains
    )
    # Only names changed. The old slots still identify the exact endpoints,
    # including an explicit connection whose order is unknown.
    inferred = template_resolved_topology_bonds_for_new_atoms(
        source_constitution=structure.constitution,
        target_constitution=constitution,
        component_library=library,
    )
    extra = tuple(
        bond
        for bond in inferred
        if structure.topology.bond_between(*bond.endpoint_pair()) is None
    )
    return ProteinStructure.from_payload(
        constitution=constitution,
        geometry=StructureGeometry(
            constitution=constitution,
            atom_geometries=structure.geometry.atom_geometries,
        ),
        topology=StructureTopology(
            constitution=constitution,
            atom_topologies=structure.topology.atom_topologies,
            bonds=(*structure.topology.bonds, *extra),
        ),
        polymer_blueprint=structure.polymer_blueprint,
        provenance=structure.provenance,
    )


def normalize_residue_inputs(
    residue: CompletionResiduePayload,
    component_library: ComponentLibrary,
) -> tuple[CompletionResiduePayload, str | None]:
    """Normalize supported residue aliases before completion planning."""

    normalized_component_id = component_library.normalize_component_id(
        residue.component_id
    )
    normalized_residue = residue
    normalization_details: str | None = None
    if normalized_component_id != residue.component_id:
        normalized_residue = residue.with_component_id(normalized_component_id)
        normalization_details = (
            f"normalized component {residue.component_id} -> {normalized_component_id}"
        )

    return normalized_residue, normalization_details


def normalized_reference_residue_by_id(
    reference_structure: ProteinStructure | None,
    *,
    chain_id: str,
    component_library: ComponentLibrary,
) -> dict[ResidueId, CompletionResiduePayload]:
    """Return normalized reference residues for one chain keyed by residue id."""

    if reference_structure is None or not reference_structure.has_chain(chain_id):
        return {}

    normalized_residue_by_id: dict[ResidueId, CompletionResiduePayload] = {}
    for residue_site in reference_structure.constitution.chain(chain_id).residues:
        residue_index = reference_structure.constitution.residue_index(
            residue_site.residue_id
        )
        normalized_residue, _ = normalize_residue_inputs(
            CompletionResiduePayload(
                residue_site=residue_site,
                residue_geometry=reference_structure.geometry.residue_geometry(
                    constitution=reference_structure.constitution,
                    residue_index=residue_index,
                ),
                formal_charge_by_atom_name=(
                    reference_structure.topology.residue_formal_charge_by_atom_name(
                        constitution=reference_structure.constitution,
                        residue_index=residue_index,
                    )
                ),
            ),
            component_library,
        )
        aliases = _atom_aliases(residue_site, normalized_residue.component_id)
        normalized_residue_by_id[normalized_residue.residue_id] = (
            normalized_residue.renamed_atoms(aliases) if aliases else normalized_residue
        )

    return normalized_residue_by_id
