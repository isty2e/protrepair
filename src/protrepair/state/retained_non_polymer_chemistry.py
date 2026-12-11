"""Retained non-polymer chemistry resolution facts."""

from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from enum import Enum
from itertools import combinations

from protrepair.chemistry.component.graph import BondDefinition
from protrepair.chemistry.component.idealized import IdealizedComponent
from protrepair.chemistry.component.library import ComponentLibrary
from protrepair.chemistry.component.semantics import IdealGeometryHydrogenSemantics
from protrepair.chemistry.component.template import ResidueTemplate
from protrepair.chemistry.component.topology import (
    template_heavy_bond_definitions_for_present_atoms,
    template_hydrogen_bond_definitions_for_names,
)
from protrepair.chemistry.inference.retained_non_polymer_evidence import (
    require_retained_non_polymer_evidence_stereochemistry,
    retained_non_polymer_evidence_coordination_bonds,
    retained_non_polymer_evidence_expected_hydrogen_atom_names,
    retained_non_polymer_evidence_external_bonds,
    retained_non_polymer_evidence_formal_charge_requirements,
    retained_non_polymer_evidence_heavy_atom_elements,
    retained_non_polymer_evidence_heavy_bond_definitions,
    retained_non_polymer_evidence_hydrogen_bond_definitions,
    selected_isolated_hydrogen_parents,
)
from protrepair.chemistry.inference.retained_non_polymer_fallback import (
    infer_retained_non_polymer_rdkit_fallback,
    preferred_retained_non_polymer_expected_hydrogen_atom_names,
)
from protrepair.chemistry.microstate.context import PolymerMicrostateContext
from protrepair.chemistry.microstate.preparation import AminoAcidPreparation
from protrepair.chemistry.retained_non_polymer.coordination import (
    coordinated_component_preparation,
)
from protrepair.chemistry.retained_non_polymer.covalent_context import (
    RetainedCovalentContext,
)
from protrepair.chemistry.retained_non_polymer.definition import (
    MatchedSmiles,
    NamedGraphAssignment,
)
from protrepair.chemistry.retained_non_polymer.evidence import (
    BoundRetainedChemistry,
    RefusedSmiles,
    SelectedRetainedChemistry,
)
from protrepair.chemistry.retained_non_polymer.glycosidic_links import GlycosidicLinks
from protrepair.chemistry.retained_non_polymer.orthophosphate import (
    DepositedOrthophosphate,
)
from protrepair.chemistry.retained_non_polymer.template_binding import (
    RetainedTemplateBinding,
)
from protrepair.chemistry.single_atom_inorganic import RetainedAtomicSite
from protrepair.state.reference_hydrogen import (
    ReferenceHydrogenFailure,
    assess_reference_hydrogens,
)
from protrepair.state.reference_hydrogen import (
    ReferenceHydrogenInventory as RetainedReferenceHydrogenInventory,
)
from protrepair.state.structure_axes import (
    HydrogenApplicabilityState,
    HydrogenCoverageState,
)
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.constitution import ResidueSite
from protrepair.structure.disulfide import disulfide_bonded_cysteine_residue_ids
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.topology import BondRelationshipType


class RetainedNonPolymerChemistryEvidenceSource(str, Enum):
    """Chemistry source for one retained non-polymer resolution axis."""

    TEMPLATE = "template"
    EXTERNAL_OVERRIDE = "external_override"
    CALLER_COMPONENT_DEFINITION = "caller_component_definition"
    SMILES_CORRESPONDENCE = "smiles_correspondence"
    DEPOSITED_CCD_MODEL = "deposited_ccd_model"
    COORDINATION_PREPARATION = "coordination_preparation"
    ATOMIC_INVENTORY = "atomic_inventory"
    AMINO_ACID_PREPARATION = "amino_acid_preparation"
    RDKIT_FALLBACK = "rdkit_fallback"
    UNRESOLVED = "unresolved"

    def is_resolved(self) -> bool:
        """Return whether this axis has concrete chemistry evidence."""

        return self is not RetainedNonPolymerChemistryEvidenceSource.UNRESOLVED


class RetainedNonPolymerChemistryFailureKind(str, Enum):
    """Why an admitted retained-chemistry interpretation is unavailable."""

    NO_ADMITTED_PREPARATION = "no_admitted_preparation"
    CONTEXT_UNRESOLVED = "context_unresolved"
    HYDROGEN_DIRECTION_UNRESOLVED = "hydrogen_direction_unresolved"
    EVIDENCE_REJECTED = "evidence_rejected"
    AMBIGUOUS_CORRESPONDENCE = "ambiguous_correspondence"
    INCOMPATIBLE_CORRESPONDENCE = "incompatible_correspondence"
    UNSUPPORTED_CORRESPONDENCE = "unsupported_correspondence"
    INDETERMINATE_CORRESPONDENCE = "indeterminate_correspondence"
    CORRESPONDENCE_SEARCH_LIMIT = "correspondence_search_limit"
    FALLBACK_DISABLED = "fallback_disabled"
    INFERENCE_FAILED = "inference_failed"
    REFERENCE_INVALID = "reference_invalid"
    REFERENCE_STATE_NOT_COVERED = "reference_state_not_covered"
    HYDROGEN_PARENT_UNRESOLVED = "hydrogen_parent_unresolved"
    SOURCE_CONFLICT = "source_conflict"
    BACKEND_UNAVAILABLE = "backend_unavailable"


@dataclass(frozen=True, slots=True)
class RetainedNonPolymerChemistryFailure:
    """Typed cause and human-readable detail for unresolved retained chemistry.

    Parameters
    ----------
    kind : RetainedNonPolymerChemistryFailureKind
        Machine-readable failure category.
    detail : str
        Explanation of the unavailable or rejected interpretation.
    selected_source : RetainedNonPolymerChemistryEvidenceSource or None
        Identifies a caller-supplied definition even when its graph was refused.
    """

    kind: RetainedNonPolymerChemistryFailureKind
    detail: str
    selected_source: RetainedNonPolymerChemistryEvidenceSource | None = None


@dataclass(frozen=True, slots=True)
class RetainedNonPolymerChemistryResolution:
    """Selected chemistry facts bound to one retained residue and its context."""

    source: RetainedNonPolymerChemistryEvidenceSource
    expected_hydrogen_atom_names: tuple[str, ...] = ()
    expected_heavy_atom_names: tuple[str, ...] = ()
    heavy_bond_definitions: tuple[BondDefinition, ...] = ()
    hydrogen_bond_definitions: tuple[BondDefinition, ...] = ()
    heavy_atom_elements: tuple[str, ...] = ()
    formal_charge_requirements: tuple[tuple[str, int], ...] = ()
    external_bonds: tuple[tuple[AtomRef, AtomRef], ...] = ()
    context_bonds: tuple[tuple[AtomRef, AtomRef], ...] = ()
    coordination_bonds: tuple[tuple[AtomRef, AtomRef], ...] = ()
    failure: RetainedNonPolymerChemistryFailure | None = None
    unresolved_hydrogen_requirement: bool | None = None
    reference_hydrogen_inventory: RetainedReferenceHydrogenInventory | None = None
    hydrogen_updates_pending: bool = False
    rdkit_backend_version: str | None = None
    hydrogen_name_projection_candidate_count: int = 0
    hydrogen_name_projection_candidate_limit: int = 0
    opposite_reference_centers: tuple[str, ...] = ()
    placement_failure: RetainedNonPolymerChemistryFailure | None = None
    hydrogen_inventory_complete: bool | None = None

    @property
    def failure_reason(self) -> str:
        """Return the readable detail of the typed failure, if any."""

        return "" if self.failure is None else self.failure.detail

    def hydrogen_inventory_states(
        self, residue: ResidueSite
    ) -> tuple[HydrogenApplicabilityState, HydrogenCoverageState | None]:
        """Compare the occurrence's H inventory with its established requirement.

        Parameters
        ----------
        residue : ResidueSite
            The retained residue for which this chemistry was resolved.

        Returns
        -------
        tuple[HydrogenApplicabilityState, HydrogenCoverageState | None]
            Whether this residue needs H, and its coverage when comparable.
        """
        present = {atom.name for atom in residue.atom_sites if atom.is_hydrogen()}
        if self.source.is_resolved():
            if not self.expected_hydrogen_atom_names:
                if self.hydrogen_inventory_complete is False:
                    return (
                        HydrogenApplicabilityState.APPLICABLE,
                        HydrogenCoverageState.PARTIAL,
                    )
                return (
                    HydrogenApplicabilityState.NOT_APPLICABLE,
                    HydrogenCoverageState.COMPLETE,
                )
            if not present:
                coverage = HydrogenCoverageState.NONE
            elif (
                self.placement_failure is None
                and self.hydrogen_inventory_complete is not False
                and present.issuperset(self.expected_hydrogen_atom_names)
            ):
                coverage = HydrogenCoverageState.COMPLETE
            else:
                coverage = HydrogenCoverageState.PARTIAL
            return HydrogenApplicabilityState.APPLICABLE, coverage

        need = self.unresolved_hydrogen_requirement
        inventory = self.reference_hydrogen_inventory
        if need is None or (
            inventory is None
            and self.failure is not None
            and self.failure.selected_source
            in {
                RetainedNonPolymerChemistryEvidenceSource.CALLER_COMPONENT_DEFINITION,
                RetainedNonPolymerChemistryEvidenceSource.SMILES_CORRESPONDENCE,
            }
        ):
            # A rejected model describes the query, not this occurrence.
            return HydrogenApplicabilityState.UNKNOWN, None

        applicable = (
            HydrogenApplicabilityState.APPLICABLE
            if need
            else HydrogenApplicabilityState.NOT_APPLICABLE
        )
        if inventory is not None:
            return applicable, inventory.coverage_state()
        if present:
            return applicable, None
        return (
            applicable,
            HydrogenCoverageState.NONE if need else HydrogenCoverageState.COMPLETE,
        )

    @classmethod
    def from_unprepared_reference(
        cls, template: ResidueTemplate | None
    ) -> "RetainedNonPolymerChemistryResolution | None":
        """Refuse inference when the active reference lacks H preparation.

        Parameters
        ----------
        template : ResidueTemplate or None
            Active component definition, including caller-supplied replacements.

        Returns
        -------
        RetainedNonPolymerChemistryResolution or None
            Unresolved reference-backed requirement, or None when this guard
            does not apply. A reference is not itself a preparation capability.
        """
        if template is None or not template.has_unprepared_hydrogen_reference():
            return None
        reference = template.reference_component
        if reference is None:
            return None
        return cls(
            source=RetainedNonPolymerChemistryEvidenceSource.UNRESOLVED,
            unresolved_hydrogen_requirement=bool(reference.hydrogen_atoms()),
            failure=RetainedNonPolymerChemistryFailure(
                RetainedNonPolymerChemistryFailureKind.NO_ADMITTED_PREPARATION,
                "the active component reference has no admitted preparation; "
                "geometry-based chemistry inference is blocked; provide compatible "
                "explicit chemistry or a hydrogen-capable template",
            ),
        )

    @classmethod
    def observe_unprepared_reference(
        cls,
        template: ResidueTemplate | None,
        structure: ProteinStructure,
        residue: ResidueSite,
    ) -> "RetainedNonPolymerChemistryResolution | None":
        """Observe a reference inventory without resolving preparation.

        Parameters
        ----------
        template : ResidueTemplate or None
            Active component authority, including custom replacements.
        structure : ProteinStructure
            Exact snapshot supplying current and original observations.
        residue : ResidueSite
            Retained occurrence in that snapshot.

        Returns
        -------
        RetainedNonPolymerChemistryResolution or None
            Guarded preparation with a comparable inventory or typed cause;
            None when the reference guard does not apply.
        """
        guarded = cls.from_unprepared_reference(template)
        if guarded is None or template is None or template.reference_component is None:
            return guarded
        assessment = _assess_reference_hydrogens(
            structure, residue, template.reference_component
        )
        if isinstance(assessment, RetainedNonPolymerChemistryFailure):
            if not any(atom.is_hydrogen() for atom in residue.atom_sites):
                return guarded
            return replace(guarded, failure=assessment)
        return replace(guarded, reference_hydrogen_inventory=assessment)

    def has_complete_reference_hydrogens(self) -> bool:
        """Return whether read-only reference comparison established complete H.

        Returns
        -------
        bool
            Reference-verified completion, without generation or topology rights.
        """
        inventory = self.reference_hydrogen_inventory
        return (
            inventory is not None
            and inventory.coverage_state() is HydrogenCoverageState.COMPLETE
        )

    def can_generate_hydrogens(self) -> bool:
        """Return whether the selected chemistry admits whole-inventory generation.

        Returns
        -------
        bool
            The generation source is resolved and no required direction is
            withheld. Independent sites may still have pending updates.
        """

        return self.source.is_resolved() and self.placement_failure is None

    def has_expected_heavy_scaffold(self, residue: ResidueSite) -> bool:
        """Check the selected product inventory instead of its isolated precursor.

        Parameters
        ----------
        residue : ResidueSite
            Current retained atom inventory.

        Returns
        -------
        bool
            The complete selected heavy inventory is present without extra names
            and agrees with any recorded element identities.
        """
        present = {atom.name for atom in residue.atom_sites if not atom.is_hydrogen()}
        if present != set(self.expected_heavy_atom_names):
            return False
        return not self.heavy_atom_elements or all(
            residue.atom_site(name).element == element
            for name, element in zip(
                self.expected_heavy_atom_names, self.heavy_atom_elements, strict=True
            )
        )

    def has_context_bond_topology(self, structure: ProteinStructure) -> bool:
        """Check admitted attachments and partner-local product bonds.

        Parameters
        ----------
        structure : ProteinStructure
            Current canonical graph, observed without modification.

        Returns
        -------
        bool
            Whether every required bond is single and non-aromatic. External
            attachments may be covalent or disulfide; partner-local bonds must
            be covalent. Unresolved and missing bonds are not conformance.
        """
        for first, second in (*self.external_bonds, *self.context_bonds):
            indices = tuple(
                structure.constitution.resolve_atom_index(ref)
                for ref in (first, second)
            )
            if indices[0] is None or indices[1] is None:
                return False
            bond = structure.topology.bond_between(indices[0], indices[1])
            if (
                bond is None
                or bond.relationship_type
                not in (BondRelationshipType.COVALENT, BondRelationshipType.DISULFIDE)
                or bond.order != 1
                or bond.aromatic
                or (
                    (first, second) in self.context_bonds
                    and bond.relationship_type is not BondRelationshipType.COVALENT
                )
            ):
                return False
        return True

    def has_formal_charge_topology(
        self, structure: ProteinStructure, residue: ResidueSite
    ) -> bool:
        """Compare realized atom charges with the resolved chemistry.

        Parameters
        ----------
        structure : ProteinStructure
            Current canonical topology, observed without mutation.
        residue : ResidueSite
            Retained residue being checked.

        Returns
        -------
        bool
            Whether all selected charges are realized. Explicit SMILES requires
            an assignment even for zero; a neutral template permits an unknown
            charge but not a contradictory known charge.
        """
        residue_index = structure.constitution.residue_index(residue.residue_id)
        for name, charge in self.formal_charge_requirements:
            if not residue.has_atom_site(name):
                return False
            realized = structure.topology.formal_charge(
                structure.constitution.atom_index_in_residue(residue_index, name)
            )
            if realized == charge:
                continue
            if (
                realized is None
                and charge == 0
                and self.source is RetainedNonPolymerChemistryEvidenceSource.TEMPLATE
            ):
                continue
            return False
        return True

    def has_coordination_topology(self, structure: ProteinStructure) -> bool:
        """Check every required typed physical coordination relationship.

        Parameters
        ----------
        structure : ProteinStructure
            Current graph, whose atom slots may differ from the evidence snapshot.

        Returns
        -------
        bool
            Whether all stable endpoint pairs exist as non-aromatic metal
            coordination without a covalent order. Covalent scaffold completeness
            does not substitute for this relationship check.
        """
        for first, second in self.coordination_bonds:
            indices = tuple(
                structure.constitution.resolve_atom_index(ref)
                for ref in (first, second)
            )
            if indices[0] is None or indices[1] is None:
                return False
            bond = structure.topology.bond_between(indices[0], indices[1])
            if (
                bond is None
                or bond.relationship_type is not BondRelationshipType.METAL_COORDINATION
                or bond.order is not None
                or bond.aromatic
            ):
                return False
        return True

    def has_hydrogen_topology(
        self, structure: ProteinStructure, residue: ResidueSite
    ) -> bool:
        """Compare H attachments without treating source names as chemistry.

        Parameters
        ----------
        structure : ProteinStructure
            Current canonical graph, observed without mutation.
        residue : ResidueSite
            Retained residue on that graph.

        Returns
        -------
        bool
            Whether each present H has exactly one resolved local heavy anchor
            and the anchor multiplicities match admitted chemistry. Equivalent H
            names may differ, but matching a total H count alone is insufficient.
        """
        if not self.source.is_resolved():
            return False
        heavy_names = {
            atom.name for atom in residue.atom_sites if not atom.is_hydrogen()
        }
        expected_anchors: Counter[str] = Counter()
        for bond in self.hydrogen_bond_definitions:
            heavy_endpoints = heavy_names.intersection(
                (bond.atom_name_1, bond.atom_name_2)
            )
            if len(heavy_endpoints) != 1:
                return False
            expected_anchors.update(heavy_endpoints)
        hydrogens = tuple(
            atom.name for atom in residue.atom_sites if atom.is_hydrogen()
        )
        if len(hydrogens) != len(self.expected_hydrogen_atom_names):
            return False
        if sum(expected_anchors.values()) != len(hydrogens):
            return False

        residue_index = structure.constitution.residue_index(residue.residue_id)
        hydrogen_indices = tuple(
            structure.constitution.atom_index_in_residue(residue_index, name)
            for name in hydrogens
        )
        for first, second in combinations(hydrogen_indices, 2):
            bond = structure.topology.bond_between(first, second)
            if bond is not None and bond.relationship_type in {
                BondRelationshipType.UNKNOWN,
                BondRelationshipType.COVALENT,
                BondRelationshipType.DISULFIDE,
            }:
                return False

        observed_anchors: Counter[str] = Counter()
        for hydrogen_index in hydrogen_indices:
            anchors = []
            for heavy_name in heavy_names:
                heavy_index = structure.constitution.atom_index_in_residue(
                    residue_index, heavy_name
                )
                bond = structure.topology.bond_between(hydrogen_index, heavy_index)
                if bond is None or bond.relationship_type not in {
                    BondRelationshipType.UNKNOWN,
                    BondRelationshipType.COVALENT,
                    BondRelationshipType.DISULFIDE,
                }:
                    continue
                if (
                    bond.relationship_type is not BondRelationshipType.COVALENT
                    or bond.order != 1
                    or bond.aromatic
                ):
                    return False
                anchors.append(heavy_name)
            if len(anchors) != 1:
                return False
            observed_anchors.update(anchors)
        return observed_anchors == expected_anchors

    def __post_init__(self) -> None:
        rdkit_backend_version = self.rdkit_backend_version
        if rdkit_backend_version is not None:
            rdkit_backend_version = rdkit_backend_version.strip() or None
            object.__setattr__(
                self,
                "rdkit_backend_version",
                rdkit_backend_version,
            )

        resolved = self.source.is_resolved()
        inventory = self.reference_hydrogen_inventory
        if inventory is not None and (
            resolved
            or self.unresolved_hydrogen_requirement is None
            or self.unresolved_hydrogen_requirement
            != bool(inventory.reference.hydrogen_atoms())
        ):
            raise ValueError("reference inventory must not grant preparation authority")
        if (
            self.source is RetainedNonPolymerChemistryEvidenceSource.ATOMIC_INVENTORY
            and (
                len(self.expected_heavy_atom_names) != 1
                or len(self.heavy_atom_elements) != 1
                or self.expected_hydrogen_atom_names
                or self.heavy_bond_definitions
                or self.hydrogen_bond_definitions
                or self.formal_charge_requirements
                or self.external_bonds
                or self.context_bonds
                or self.hydrogen_inventory_complete is not None
            )
        ):
            raise ValueError(
                "atomic inventory must describe one atom without molecular chemistry"
            )
        if (
            self.source is RetainedNonPolymerChemistryEvidenceSource.UNRESOLVED
            and self.expected_hydrogen_atom_names
        ):
            raise ValueError(
                "unresolved retained non-polymer hydrogen expectation must not "
                "carry expected hydrogen names"
            )
        if not resolved and (
            self.expected_heavy_atom_names
            or self.heavy_bond_definitions
            or self.hydrogen_bond_definitions
            or self.heavy_atom_elements
            or self.formal_charge_requirements
            or self.external_bonds
            or self.context_bonds
            or self.coordination_bonds
            or self.hydrogen_inventory_complete is not None
        ):
            raise ValueError(
                "unresolved retained non-polymer chemistry must not carry "
                "resolved topology or element facts"
            )
        if (
            self.expected_heavy_atom_names
            and self.heavy_atom_elements
            and len(self.expected_heavy_atom_names) != len(self.heavy_atom_elements)
        ):
            raise ValueError("resolved heavy atom names and elements must align")
        if resolved and self.failure is not None:
            raise ValueError(
                "resolved retained non-polymer chemistry must not carry a failure "
                "reason"
            )
        if resolved and self.unresolved_hydrogen_requirement is not None:
            raise ValueError(
                "unprepared reference requirements cannot accompany resolved chemistry"
            )
        if (
            self.source is RetainedNonPolymerChemistryEvidenceSource.RDKIT_FALLBACK
            and rdkit_backend_version is None
        ):
            raise ValueError(
                "RDKit fallback chemistry must carry an RDKit backend version"
            )
        if (
            self.source is not RetainedNonPolymerChemistryEvidenceSource.RDKIT_FALLBACK
            and rdkit_backend_version is not None
        ):
            raise ValueError(
                "RDKit backend version is only valid for RDKit fallback chemistry"
            )
        if self.hydrogen_name_projection_candidate_count < 0:
            raise ValueError(
                "hydrogen_name_projection_candidate_count must not be negative"
            )
        if self.hydrogen_name_projection_candidate_limit < 0:
            raise ValueError(
                "hydrogen_name_projection_candidate_limit must not be negative"
            )
        if (
            self.hydrogen_name_projection_candidate_count
            and not self.hydrogen_name_projection_candidate_limit
        ):
            raise ValueError(
                "hydrogen_name_projection_candidate_limit is required when "
                "candidate_count is present"
            )
        if (
            self.source is not RetainedNonPolymerChemistryEvidenceSource.RDKIT_FALLBACK
            and (
                self.hydrogen_name_projection_candidate_count
                or self.hydrogen_name_projection_candidate_limit
            )
        ):
            raise ValueError(
                "hydrogen name projection diagnostics are only valid for RDKit "
                "fallback chemistry"
            )

    def without_hydrogens_anchored_to(
        self,
        anchor_atom_names: Collection[str],
    ) -> "RetainedNonPolymerChemistryResolution":
        """Return chemistry facts without H atoms bonded to selected anchors."""

        normalized_anchor_names = {
            atom_name.strip().upper() for atom_name in anchor_atom_names
        }
        excluded_hydrogen_names = {
            bonded_atom_name
            for bond_definition in self.hydrogen_bond_definitions
            for anchor_atom_name, bonded_atom_name in (
                (bond_definition.atom_name_1, bond_definition.atom_name_2),
                (bond_definition.atom_name_2, bond_definition.atom_name_1),
            )
            if anchor_atom_name in normalized_anchor_names
        }
        if not excluded_hydrogen_names:
            return self

        return replace(
            self,
            expected_hydrogen_atom_names=tuple(
                atom_name
                for atom_name in self.expected_hydrogen_atom_names
                if atom_name not in excluded_hydrogen_names
            ),
            hydrogen_bond_definitions=tuple(
                bond_definition
                for bond_definition in self.hydrogen_bond_definitions
                if bond_definition.atom_name_1 not in excluded_hydrogen_names
                and bond_definition.atom_name_2 not in excluded_hydrogen_names
            ),
        )


def resolve_retained_non_polymer_chemistry(
    structure: ProteinStructure,
    residue: ResidueSite,
    *,
    component_library: ComponentLibrary,
    evidence: SelectedRetainedChemistry | None = None,
    allow_rdkit_fallback: bool = True,
    disulfide_residue_ids: frozenset[ResidueId] | None = None,
    amino_acid_preparation: AminoAcidPreparation | None = None,
    retained_selections: Mapping[ResidueId, SelectedRetainedChemistry] | None = None,
) -> RetainedNonPolymerChemistryResolution:
    """Resolve selected chemistry against source and current connected context."""

    selections = retained_selections
    if selections is None:
        selections = (
            {}
            if amino_acid_preparation is None
            else amino_acid_preparation.retained_selections
        )
    if evidence is None:
        evidence = selections.get(residue.residue_id)
    elif selections.get(residue.residue_id) is not evidence:
        selections = {**selections, residue.residue_id: evidence}

    if (
        isinstance(evidence, NamedGraphAssignment)
        and evidence.residue_id != residue.residue_id
    ):
        raise ValueError(
            f"{'caller SMILES' if isinstance(evidence, MatchedSmiles) else 'caller CCD'} targets {evidence.residue_id!r}, not {residue.residue_id!r}"
        )
    if isinstance(evidence, RefusedSmiles):
        if residue.residue_id != evidence.residue_id:
            raise ValueError("SMILES assignment targets a different residue")
        return RetainedNonPolymerChemistryResolution(
            source=RetainedNonPolymerChemistryEvidenceSource.UNRESOLVED,
            failure=RetainedNonPolymerChemistryFailure(
                RetainedNonPolymerChemistryFailureKind(evidence.cause.value),
                evidence.detail,
                RetainedNonPolymerChemistryEvidenceSource.SMILES_CORRESPONDENCE,
            ),
            unresolved_hydrogen_requirement=evidence.requires_hydrogens,
        )
    prepared = (
        AminoAcidPreparation(
            PolymerMicrostateContext(structure),
            component_library,
            retained_selections=selections,
        )
        if amino_acid_preparation is None
        else amino_acid_preparation.for_inputs(
            structure,
            component_library,
            retained_selections=selections,
        )
    )
    if evidence is None and prepared.targets_for(residue.residue_id):
        return _amino_acid_chemistry_resolution(structure, residue, prepared)
    resolution = _resolve_retained_non_polymer_chemistry_source(
        structure,
        residue,
        component_library=component_library,
        evidence=evidence,
        allow_rdkit_fallback=allow_rdkit_fallback,
        glycosidic_links=prepared.glycosidic_links,
    )
    if not resolution.source.is_resolved() and not isinstance(
        evidence, NamedGraphAssignment
    ):
        reference = RetainedNonPolymerChemistryResolution.from_unprepared_reference(
            component_library.get(residue.component_id)
        )
        if reference is not None:
            resolution = replace(
                resolution,
                unresolved_hydrogen_requirement=reference.unresolved_hydrogen_requirement,
                failure=resolution.failure or reference.failure,
            )
    active_disulfide_residue_ids = (
        disulfide_bonded_cysteine_residue_ids(structure)
        if disulfide_residue_ids is None
        else disulfide_residue_ids
    )
    if residue.residue_id not in active_disulfide_residue_ids:
        return resolution

    return resolution.without_hydrogens_anchored_to(("SG",))


def _amino_acid_chemistry_resolution(
    structure: ProteinStructure,
    residue: ResidueSite,
    preparation: AminoAcidPreparation,
) -> RetainedNonPolymerChemistryResolution:
    targets = preparation.targets_for(residue.residue_id)
    template = targets[0].site.template
    pending = preparation.has_pending_hydrogen_updates(residue.residue_id)
    failures = [
        "; ".join(target.resolution.details)
        for target in targets
        if target.resolution.graph is None
    ]
    missing_heavy = {*template.expected_polymer_heavy_atom_names(), "OXT"} - set(
        residue.atom_site_names()
    )
    if missing_heavy:
        failures.append(f"missing heavy atoms: {', '.join(sorted(missing_heavy))}")
    fixed_context = preparation.fixed_hydrogen_context(residue.residue_id)
    if fixed_context is not None and fixed_context.unresolved_parent_names:
        failures.append(fixed_context.failure_reason)
    identities = []
    bonds = {
        tuple(sorted((bond.atom_name_1, bond.atom_name_2))): bond
        for bond in template_heavy_bond_definitions_for_present_atoms(
            residue, template=template
        )
    }
    controlled = {
        name for target in targets for name in target.controlled_parent_names()
    }
    charges = {
        name: charge
        for name, charge in template.heavy_atom_charge_requirements()
        if name not in controlled
    }
    try:
        identities.extend(preparation.fixed_hydrogen_atom_sites(residue.residue_id))
        for target in targets:
            if target.resolution.graph is None:
                continue
            identities.extend(target.hydrogen_atom_sites())
            for bond in target.resolution.graph.bonds:
                bonds[tuple(sorted((bond.atom_name_1, bond.atom_name_2)))] = bond
            charges.update(
                (atom.name, atom.charge) for atom in target.resolution.graph.atoms
            )
    except (ValueError, RuntimeError) as error:
        failures.append(str(error))
    if failures:
        return RetainedNonPolymerChemistryResolution(
            source=RetainedNonPolymerChemistryEvidenceSource.UNRESOLVED,
            unresolved_hydrogen_requirement=True,
            hydrogen_updates_pending=pending,
            failure=RetainedNonPolymerChemistryFailure(
                RetainedNonPolymerChemistryFailureKind.CONTEXT_UNRESOLVED,
                "; ".join(dict.fromkeys(failures)),
            ),
        )
    heavy_names = tuple(
        dict.fromkeys((*template.expected_polymer_heavy_atom_names(), "OXT"))
    )
    elements = {
        atom.atom_name: atom.element
        for atom in (
            ()
            if template.reference_component is None
            else template.reference_component.heavy_atoms()
        )
    }
    external_bonds = ()
    if residue.component_id == "CYS":
        covalent_context = RetainedCovalentContext(structure, residue.residue_id)
        if covalent_context.attachments:
            external_bonds = (covalent_context.require_neutral_disulfide_pair(),)
    return RetainedNonPolymerChemistryResolution(
        source=RetainedNonPolymerChemistryEvidenceSource.AMINO_ACID_PREPARATION,
        expected_hydrogen_atom_names=tuple(atom.name for atom, _ in identities),
        expected_heavy_atom_names=heavy_names,
        heavy_atom_elements=tuple(elements.get(name, name[0]) for name in heavy_names),
        heavy_bond_definitions=tuple(bonds.values()),
        hydrogen_bond_definitions=tuple(
            BondDefinition(parent, atom.name, order=1) for atom, parent in identities
        ),
        formal_charge_requirements=tuple(charges.items()),
        external_bonds=external_bonds,
        hydrogen_updates_pending=pending,
    )


def _resolve_retained_non_polymer_chemistry_source(
    structure: ProteinStructure,
    residue: ResidueSite,
    *,
    component_library: ComponentLibrary,
    evidence: BoundRetainedChemistry | None = None,
    allow_rdkit_fallback: bool = True,
    glycosidic_links: GlycosidicLinks | None = None,
) -> RetainedNonPolymerChemistryResolution:
    """Resolve retained chemistry from its template, override, or fallback source."""

    residue_index = structure.constitution.residue_index(residue.residue_id)
    residue_geometry = structure.residue_geometry(residue_index)
    present_hydrogen_atom_names = tuple(
        atom_site.name for atom_site in residue.atom_sites if atom_site.is_hydrogen()
    )
    preparation = None
    if evidence is None:
        try:
            preparation = coordinated_component_preparation(
                structure, residue, component_library
            )
        except (RuntimeError, ValueError) as error:
            return RetainedNonPolymerChemistryResolution(
                source=RetainedNonPolymerChemistryEvidenceSource.UNRESOLVED,
                failure=RetainedNonPolymerChemistryFailure(
                    RetainedNonPolymerChemistryFailureKind.CONTEXT_UNRESOLVED,
                    str(error),
                ),
            )
        if preparation is not None:
            evidence = preparation.hydrogenation_template

    if evidence is not None:
        try:
            parents = selected_isolated_hydrogen_parents(evidence, structure)
            external_bonds = retained_non_polymer_evidence_external_bonds(
                evidence, structure
            )
            coordination_bonds = retained_non_polymer_evidence_coordination_bonds(
                evidence, structure
            )
            require_retained_non_polymer_evidence_stereochemistry(
                evidence,
                residue_geometry,
                hydrogen_attachments=tuple(
                    structure.topology.residue_hydrogen_anchor_by_name(
                        constitution=structure.constitution,
                        residue_index=residue_index,
                    ).items()
                ),
            )
            evidence_expected_hydrogen_atom_names = (
                retained_non_polymer_evidence_expected_hydrogen_atom_names(evidence)
            )
            heavy_bonds = retained_non_polymer_evidence_heavy_bond_definitions(
                evidence,
                bond_order_constraints=structure.topology.residue_source_heavy_bond_orders(
                    constitution=structure.constitution, residue_index=residue_index
                ),
            )
            hydrogen_bond_definitions = (
                retained_non_polymer_evidence_hydrogen_bond_definitions(evidence)
            )
            if isinstance(evidence, NamedGraphAssignment) and parents is not None:
                occupied = {
                    slot: name
                    for name, slot in evidence.definition.occupied_slots(
                        parents
                    ).items()
                }
                evidence_expected_hydrogen_atom_names = tuple(
                    occupied.get(name, name)
                    for name in evidence_expected_hydrogen_atom_names
                )
                hydrogen_bond_definitions = tuple(
                    BondDefinition(parent, occupied.get(h, h))
                    for parent, slots in evidence.definition.hydrogen_slots().items()
                    for h in slots
                )
            heavy_atom_elements = retained_non_polymer_evidence_heavy_atom_elements(
                evidence
            )
            charge_requirements = (
                preparation.formal_charge_requirements()
                if preparation is not None
                else retained_non_polymer_evidence_formal_charge_requirements(evidence)
            )
        except (RuntimeError, ValueError) as error:
            return RetainedNonPolymerChemistryResolution(
                source=RetainedNonPolymerChemistryEvidenceSource.UNRESOLVED,
                failure=RetainedNonPolymerChemistryFailure(
                    RetainedNonPolymerChemistryFailureKind.EVIDENCE_REJECTED,
                    f"{evidence.model_label}: {error}"
                    if isinstance(evidence, NamedGraphAssignment)
                    else str(error),
                    RetainedNonPolymerChemistryEvidenceSource.SMILES_CORRESPONDENCE
                    if isinstance(evidence, MatchedSmiles)
                    else RetainedNonPolymerChemistryEvidenceSource.CALLER_COMPONENT_DEFINITION
                    if isinstance(evidence, NamedGraphAssignment)
                    else None,
                ),
                unresolved_hydrogen_requirement=bool(
                    evidence.definition.hydrogen_slots()
                )
                if isinstance(evidence, NamedGraphAssignment)
                else None,
            )
        return RetainedNonPolymerChemistryResolution(
            source=(
                RetainedNonPolymerChemistryEvidenceSource.COORDINATION_PREPARATION
                if preparation is not None
                else RetainedNonPolymerChemistryEvidenceSource.SMILES_CORRESPONDENCE
                if isinstance(evidence, MatchedSmiles)
                else RetainedNonPolymerChemistryEvidenceSource.CALLER_COMPONENT_DEFINITION
                if isinstance(evidence, NamedGraphAssignment)
                else RetainedNonPolymerChemistryEvidenceSource.DEPOSITED_CCD_MODEL
                if isinstance(evidence, DepositedOrthophosphate)
                else RetainedNonPolymerChemistryEvidenceSource.EXTERNAL_OVERRIDE
            ),
            expected_heavy_atom_names=evidence.heavy_atom_names,
            expected_hydrogen_atom_names=evidence_expected_hydrogen_atom_names
            if isinstance(evidence, NamedGraphAssignment)
            else _preferred_expected_hydrogen_atom_names(
                expected_hydrogen_atom_names=evidence_expected_hydrogen_atom_names,
                present_hydrogen_atom_names=present_hydrogen_atom_names,
            ),
            heavy_bond_definitions=heavy_bonds,
            hydrogen_bond_definitions=hydrogen_bond_definitions,
            heavy_atom_elements=heavy_atom_elements,
            formal_charge_requirements=charge_requirements,
            external_bonds=external_bonds,
            coordination_bonds=coordination_bonds,
        )

    template = component_library.get(residue.component_id)
    if template is not None and template.can_add_hydrogens():
        try:
            binding = RetainedTemplateBinding(
                structure,
                residue,
                template,
                component_library,
                glycosidic_links=glycosidic_links,
            )
        except ValueError as error:
            return RetainedNonPolymerChemistryResolution(
                source=RetainedNonPolymerChemistryEvidenceSource.UNRESOLVED,
                failure=RetainedNonPolymerChemistryFailure(
                    RetainedNonPolymerChemistryFailureKind.CONTEXT_UNRESOLVED,
                    str(error),
                ),
            )
        template = binding.template
        expected_heavy_names = template.expected_heavy_atom_names()
        heavy_elements = ()
        if isinstance(template.hydrogen_semantics, IdealGeometryHydrogenSemantics):
            elements_by_name = {
                atom.atom_name: atom.element
                for atom in template.hydrogen_semantics.component.heavy_atoms()
            }
            heavy_elements = tuple(
                elements_by_name[name] for name in expected_heavy_names
            )
        required_names = (
            _materializable_retained_non_polymer_template_hydrogen_atom_names(
                residue, template=template
            )
        )
        inventory_complete = binding.glycosidic.hydrogen_inventory_complete
        unplaced = binding.unplaced_hydrogens()
        return RetainedNonPolymerChemistryResolution(
            source=RetainedNonPolymerChemistryEvidenceSource.TEMPLATE,
            opposite_reference_centers=binding.opposite_reference_centers(),
            placement_failure=RetainedNonPolymerChemistryFailure(
                RetainedNonPolymerChemistryFailureKind.HYDROGEN_DIRECTION_UNRESOLVED,
                reason,
            )
            if (reason := binding.missing_direction_reason())
            else None,
            hydrogen_updates_pending=bool(
                binding.glycosidic.excess_generated_hydrogen_names()
            )
            or (
                bool(unplaced)
                and len(present_hydrogen_atom_names)
                < len(required_names) - len(unplaced)
            ),
            expected_hydrogen_atom_names=_preferred_expected_hydrogen_atom_names(
                expected_hydrogen_atom_names=required_names,
                present_hydrogen_atom_names=(
                    present_hydrogen_atom_names
                    if inventory_complete is not False
                    else ()
                ),
            ),
            hydrogen_inventory_complete=inventory_complete,
            expected_heavy_atom_names=expected_heavy_names,
            heavy_atom_elements=heavy_elements,
            heavy_bond_definitions=template_heavy_bond_definitions_for_present_atoms(
                residue,
                template=template,
            ),
            hydrogen_bond_definitions=template_hydrogen_bond_definitions_for_names(
                template,
                hydrogen_atom_names=required_names,
            ),
            formal_charge_requirements=template.heavy_atom_charge_requirements(),
            external_bonds=binding.external_bonds,
            coordination_bonds=binding.coordination_bonds,
            context_bonds=()
            if binding.michael is None
            else binding.michael.context_bonds(),
        )

    atomic_site = RetainedAtomicSite(residue)
    try:
        atomic_site.require_unambiguous_hydrogenation()
        if atomic_site.is_monatomic_ion():
            coordination_bonds = atomic_site.require_source_context(structure)
            atom = residue.atom_sites[0]
            return RetainedNonPolymerChemistryResolution(
                source=RetainedNonPolymerChemistryEvidenceSource.ATOMIC_INVENTORY,
                expected_heavy_atom_names=(atom.name,),
                heavy_atom_elements=(atom.element,),
                coordination_bonds=coordination_bonds,
            )
    except ValueError as error:
        return RetainedNonPolymerChemistryResolution(
            source=RetainedNonPolymerChemistryEvidenceSource.UNRESOLVED,
            failure=RetainedNonPolymerChemistryFailure(
                RetainedNonPolymerChemistryFailureKind.CONTEXT_UNRESOLVED,
                str(error),
            ),
        )

    guarded = RetainedNonPolymerChemistryResolution.observe_unprepared_reference(
        template, structure, residue
    )
    if guarded is not None:
        return guarded

    if not allow_rdkit_fallback:
        return RetainedNonPolymerChemistryResolution(
            source=RetainedNonPolymerChemistryEvidenceSource.UNRESOLVED,
            failure=RetainedNonPolymerChemistryFailure(
                RetainedNonPolymerChemistryFailureKind.FALLBACK_DISABLED,
                "RDKit fallback is disabled",
            ),
        )

    try:
        RetainedCovalentContext(structure, residue.residue_id).require_admitted()
        fallback_inference_result = infer_retained_non_polymer_rdkit_fallback(
            residue,
            residue_geometry,
            formal_charge_by_atom_name=dict(
                structure.residue_formal_charge_by_atom_name(residue_index)
            ),
            hydrogen_position_by_name={
                atom_site.name: residue_geometry.position(atom_site.name)
                for atom_site in residue.atom_sites
                if atom_site.is_hydrogen()
            },
            bond_order_constraints=structure.topology.residue_source_heavy_bond_orders(
                constitution=structure.constitution, residue_index=residue_index
            ),
            hydrogen_anchor_by_name=structure.topology.residue_hydrogen_anchor_by_name(
                constitution=structure.constitution,
                residue_index=residue_index,
            ),
        )
        coordination_bonds = fallback_inference_result.coordination_bonds(
            structure, residue.residue_id
        )
    except (RuntimeError, ValueError) as error:
        return RetainedNonPolymerChemistryResolution(
            source=RetainedNonPolymerChemistryEvidenceSource.UNRESOLVED,
            failure=RetainedNonPolymerChemistryFailure(
                RetainedNonPolymerChemistryFailureKind.INFERENCE_FAILED,
                str(error),
            ),
        )

    return RetainedNonPolymerChemistryResolution(
        source=RetainedNonPolymerChemistryEvidenceSource.RDKIT_FALLBACK,
        coordination_bonds=coordination_bonds,
        rdkit_backend_version=fallback_inference_result.rdkit_backend_version,
        expected_hydrogen_atom_names=(fallback_inference_result.hydrogen_atom_names),
        heavy_bond_definitions=fallback_inference_result.heavy_bond_definitions,
        hydrogen_bond_definitions=(fallback_inference_result.hydrogen_bond_definitions),
        hydrogen_name_projection_candidate_count=(
            fallback_inference_result.hydrogen_name_projection_candidate_count
        ),
        hydrogen_name_projection_candidate_limit=(
            fallback_inference_result.hydrogen_name_projection_candidate_limit
        ),
    )


def _assess_reference_hydrogens(
    structure: ProteinStructure,
    residue: ResidueSite,
    reference: IdealizedComponent,
) -> RetainedReferenceHydrogenInventory | RetainedNonPolymerChemistryFailure:
    assessment = assess_reference_hydrogens(structure, residue, reference)
    if isinstance(assessment, ReferenceHydrogenFailure):
        return RetainedNonPolymerChemistryFailure(
            RetainedNonPolymerChemistryFailureKind(assessment.kind), assessment.detail
        )
    return assessment


def _preferred_expected_hydrogen_atom_names(
    *,
    expected_hydrogen_atom_names: tuple[str, ...],
    present_hydrogen_atom_names: tuple[str, ...],
) -> tuple[str, ...]:
    """Normalize expected hydrogen names while preserving present names when sane."""

    if not expected_hydrogen_atom_names:
        return ()

    return preferred_retained_non_polymer_expected_hydrogen_atom_names(
        inferred_hydrogen_count=len(expected_hydrogen_atom_names),
        present_hydrogen_atom_names=present_hydrogen_atom_names,
    )


def _materializable_retained_non_polymer_template_hydrogen_atom_names(
    residue: ResidueSite,
    *,
    template: ResidueTemplate,
) -> tuple[str, ...]:
    """Return template hydrogens whose heavy anchors exist in the retained surface."""

    expected_hydrogen_atom_names = tuple(template.expected_hydrogen_atom_names())
    anchor_by_hydrogen_name = template.template_hydrogen_anchor_by_name(
        expected_hydrogen_atom_names
    )
    present_atom_names = residue.atom_site_names()
    return tuple(
        hydrogen_atom_name
        for hydrogen_atom_name in expected_hydrogen_atom_names
        if anchor_by_hydrogen_name.get(hydrogen_atom_name) in present_atom_names
    )
