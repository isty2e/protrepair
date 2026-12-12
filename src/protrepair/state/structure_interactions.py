"""Ligand-aware interaction facts for canonical structures."""

from dataclasses import dataclass, field

from protrepair.chemistry import ComponentLibrary, build_default_component_library
from protrepair.diagnostics.clashes import ClashPolicy
from protrepair.diagnostics.junction_geometry import (
    Contact,
    assess_junction_contacts,
)
from protrepair.state.structure_axes import (
    ClashObservationMode,
    ClashPresenceState,
    HydrogenCoverageState,
)
from protrepair.state.structure_clash_observation import (
    active_chemistry_readiness_facts,
    clash_state_from_count,
    is_heavy_heavy_clash,
    is_polymer_ligand_clash,
    total_clash_overlap_angstrom,
    worst_clash_overlap_angstrom,
)
from protrepair.state.structure_readiness import StructureChemistryReadinessFacts
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.labels import AtomRef


@dataclass(frozen=True, slots=True)
class PolymerLigandContactObservation:
    """Polymer-ligand hits and the projection selected for this snapshot.

    Parameters
    ----------
    mode : ClashObservationMode
        Projection selected by the polymer hydrogen inventory.
    policy : ClashPolicy
        Search settings, including overlap tolerances.
    unavailable : frozenset of AtomRef
        Atoms unavailable in the full search context, including those outside
        the reported pairs.
    hydrogen_inclusive_contacts : tuple of Contact
        Hits with one polymer and one ligand endpoint, in search order.
        Each carries its original path evidence. The search excludes H-H pairs.
    heavy_atom_contacts : tuple of Contact
        Rows from the same search whose endpoints are both heavy atoms.
    """

    mode: ClashObservationMode
    policy: ClashPolicy
    unavailable: frozenset[AtomRef]
    hydrogen_inclusive_contacts: tuple[Contact, ...]
    heavy_atom_contacts: tuple[Contact, ...]

    @property
    def selected_contacts(self) -> tuple[Contact, ...]:
        """Return the raw hits counted by the interaction state and score."""
        if self.mode.is_complete():
            return self.hydrogen_inclusive_contacts
        return self.heavy_atom_contacts


@dataclass(frozen=True, slots=True)
class StructureInteractionFacts:
    """Whole-structure polymer-ligand contacts and their numeric projections.

    ``from_structure`` always retains the contact observation. Callers that
    supply only aggregate values cannot reconstruct the supporting pairs.
    """

    carrier: ProteinStructure
    ligand_aware_clash_state: ClashPresenceState
    ligand_aware_clash_count: int
    ligand_aware_worst_overlap_angstrom: float
    ligand_aware_total_overlap_angstrom: float
    ligand_aware_clash_observation_mode: ClashObservationMode
    observed_heavy_atom_ligand_clash_count: int
    observed_heavy_atom_ligand_worst_overlap_angstrom: float
    observed_heavy_atom_ligand_total_overlap_angstrom: float
    observed_hydrogen_inclusive_ligand_clash_count: int
    observed_hydrogen_inclusive_ligand_worst_overlap_angstrom: float
    observed_hydrogen_inclusive_ligand_total_overlap_angstrom: float
    ligand_contacts: PolymerLigandContactObservation | None = field(
        default=None, kw_only=True, repr=False
    )

    @classmethod
    def from_structure(
        cls,
        structure: ProteinStructure,
        *,
        component_library: ComponentLibrary | None = None,
        chemistry_readiness_facts: "StructureChemistryReadinessFacts | None" = None,
    ) -> "StructureInteractionFacts":
        """Derive ligand-aware interaction truth from one canonical structure."""

        library = (
            build_default_component_library()
            if component_library is None
            else component_library
        )
        active_chemistry_facts = active_chemistry_readiness_facts(
            structure,
            component_library=library,
            chemistry_readiness_facts=chemistry_readiness_facts,
        )
        _, assessed = assess_junction_contacts(
            structure,
            component_library=library,
            focus_residue_ids=frozenset(
                site.residue_id for site in structure.constitution.ligands
            ),
        )
        mixed = tuple(
            row for row in assessed.contacts if is_polymer_ligand_clash(row.hit)
        )
        contacts = PolymerLigandContactObservation(
            mode=(
                ClashObservationMode.ALL_ATOM_COMPLETE
                if active_chemistry_facts.hydrogen_coverage_state
                is HydrogenCoverageState.COMPLETE
                else ClashObservationMode.HEAVY_ATOM_LOWER_BOUND
            ),
            policy=assessed.policy,
            unavailable=assessed.unavailable,
            hydrogen_inclusive_contacts=mixed,
            heavy_atom_contacts=tuple(
                row for row in mixed if is_heavy_heavy_clash(structure, row.hit)
            ),
        )

        heavy = tuple(row.hit for row in contacts.heavy_atom_contacts)
        inclusive = tuple(row.hit for row in mixed)
        selected = tuple(row.hit for row in contacts.selected_contacts)
        return cls(
            carrier=structure,
            ligand_contacts=contacts,
            ligand_aware_clash_state=clash_state_from_count(len(selected)),
            ligand_aware_clash_count=len(selected),
            ligand_aware_worst_overlap_angstrom=worst_clash_overlap_angstrom(selected),
            ligand_aware_total_overlap_angstrom=total_clash_overlap_angstrom(selected),
            ligand_aware_clash_observation_mode=contacts.mode,
            observed_heavy_atom_ligand_clash_count=len(heavy),
            observed_heavy_atom_ligand_worst_overlap_angstrom=(
                worst_clash_overlap_angstrom(heavy)
            ),
            observed_heavy_atom_ligand_total_overlap_angstrom=(
                total_clash_overlap_angstrom(heavy)
            ),
            observed_hydrogen_inclusive_ligand_clash_count=len(inclusive),
            observed_hydrogen_inclusive_ligand_worst_overlap_angstrom=(
                worst_clash_overlap_angstrom(inclusive)
            ),
            observed_hydrogen_inclusive_ligand_total_overlap_angstrom=(
                total_clash_overlap_angstrom(inclusive)
            ),
        )


__all__ = ["PolymerLigandContactObservation", "StructureInteractionFacts"]
