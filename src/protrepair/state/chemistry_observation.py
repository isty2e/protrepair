"""Snapshot-bound chemistry observation and projection queries."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from itertools import combinations

from protrepair.chemistry import (
    ComponentLibrary,
    build_default_component_library,
)
from protrepair.chemistry.component.graph import BondDefinition
from protrepair.chemistry.component.topology import (
    template_heavy_bond_definitions_for_present_atoms,
)
from protrepair.chemistry.microstate.catalog import PolymerChemicalSite
from protrepair.chemistry.microstate.context import PolymerChemistryBindings
from protrepair.chemistry.microstate.polymer import PolymerMicrostateSite
from protrepair.chemistry.microstate.preparation import (
    AminoAcidPreparation,
)
from protrepair.chemistry.peptide_caps import LinkedPeptideCap
from protrepair.chemistry.polar_contacts import PolarContactChemistry
from protrepair.chemistry.retained_non_polymer.evidence import (
    SelectedRetainedChemistry,
    evidence_by_residue_id,
)
from protrepair.relation.blueprint import StructureBlueprintCoverage
from protrepair.scope import ResidueSetScope, Scope
from protrepair.state.bonded_geometry import (
    BondedGeometryObservation,
    BondedGeometrySelection,
    ScopedBondedGeometryObservation,
)
from protrepair.state.hydrogen_expectation import (
    StructureHydrogenExpectationModel,
)
from protrepair.state.polymer_mandatory_hydrogen import (
    has_missing_mandatory_polymer_hydrogen,
)
from protrepair.state.retained_non_polymer_chemistry import (
    RetainedNonPolymerChemistryEvidenceSource,
)
from protrepair.state.scoped import CarrierScopedState
from protrepair.state.structure_axes import (
    BackboneHeavyAtomCompletenessState,
    ComponentSupportState,
    HydrogenApplicabilityState,
    HydrogenCoverageState,
    SidechainHeavyAtomCompletenessState,
)
from protrepair.state.structure_interactions import StructureInteractionFacts
from protrepair.state.structure_observation_rules import (
    backbone_heavy_atom_completeness_state,
    component_support_state,
    hydrogen_applicability_state,
    hydrogen_coverage_state,
    sidechain_heavy_atom_completeness_state,
    stereochemistry_state,
)
from protrepair.state.structure_readiness import (
    StructureChemistryReadinessFacts,
    StructureCoverageFacts,
    aggregate_topology_availability_state,
)
from protrepair.state.structure_residue import (
    ResidueChemistryReadinessFacts,
    ResidueCompletionStateFacts,
    ResidueCoverageFacts,
    ResidueProjectionStateFacts,
    RetainedNonPolymerChemistryReadinessFact,
)
from protrepair.state.topology import (
    TopologyAvailabilityState,
    residue_bond_topology_availability_state,
)
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.backbone_availability import unresolved_backbone
from protrepair.structure.constitution import ResidueRole, ResidueSite
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.slots import AtomIndex
from protrepair.structure.topology import BondRelationshipType


@dataclass(slots=True, eq=False)
class _BoundObservations:
    """Keep contact hits and the chemistry that selects them on one binding."""

    bindings: PolymerChemistryBindings = field(default_factory=PolymerChemistryBindings)
    expectations: StructureHydrogenExpectationModel | None = None
    whole: tuple[StructureCoverageFacts, StructureChemistryReadinessFacts] | None = None
    interactions: StructureInteractionFacts | None = None
    bonded_geometry: BondedGeometryObservation | None = None
    bonded_by_scope: dict[tuple[Scope, ...], ScopedBondedGeometryObservation] = field(
        default_factory=dict
    )
    residues: dict[ResidueId, ResidueCompletionStateFacts] = field(default_factory=dict)
    retained: dict[ResidueId, RetainedNonPolymerChemistryReadinessFact] = field(
        default_factory=dict
    )


@dataclass(frozen=True, slots=True, init=False, eq=False)
class StructureChemistryObservation:
    """Chemistry observations under one immutable structure and input binding.

    Parameters
    ----------
    context_structure : ProteinStructure
        Complete context; projecting residues never creates chemical termini.
    component_library : ComponentLibrary or None
        Active component definitions, or the default library.
    retained_non_polymer_chemistry_evidence : tuple
        Explicit retained-component evidence.
    allow_retained_non_polymer_rdkit_fallback : bool
        Whether template-less retained chemistry may use RDKit inference.
    hydrogen_expectation_model : StructureHydrogenExpectationModel or None
        Existing expectations, reused only when their derivation inputs match.
    polar_contact_chemistry : PolarContactChemistry or None
        Existing graph interpretation, reused only for the same constitution,
        topology and component library. It contains no geometric contact results.

    Notes
    -----
    Queries own their projection and derive from the bound context, not injected
    fact tuples. Snapshot facts stay local; graph-only interpretations may be
    shared with observations rebound to the same graph and library.
    Workflow history, preparation requests and score policy are not state facts.
    """

    context_structure: ProteinStructure
    component_library: ComponentLibrary
    retained_non_polymer_chemistry_evidence: tuple[SelectedRetainedChemistry, ...]
    allow_retained_non_polymer_rdkit_fallback: bool
    covalent_like_endpoint_pairs: Collection[tuple[AtomIndex, AtomIndex]]
    retained_non_polymer_evidence_by_residue_id: Mapping[
        ResidueId, SelectedRetainedChemistry
    ]
    _bound: _BoundObservations
    _polar_contact_chemistry: PolarContactChemistry | None
    _external_covalent_attachment_atom_refs: frozenset[AtomRef] | None

    def __init__(
        self,
        context_structure: ProteinStructure,
        *,
        component_library: ComponentLibrary | None = None,
        retained_non_polymer_chemistry_evidence: tuple[
            SelectedRetainedChemistry, ...
        ] = (),
        allow_retained_non_polymer_rdkit_fallback: bool = True,
        hydrogen_expectation_model: StructureHydrogenExpectationModel | None = None,
        polar_contact_chemistry: PolarContactChemistry | None = None,
    ) -> None:
        library = (
            build_default_component_library()
            if component_library is None
            else component_library
        )
        evidence = evidence_by_residue_id(retained_non_polymer_chemistry_evidence)
        canonical_evidence = tuple(evidence.values())
        if (
            hydrogen_expectation_model is not None
            and not hydrogen_expectation_model.matches_inputs(
                context_structure,
                component_library=library,
                retained_non_polymer_chemistry_evidence=canonical_evidence,
                allow_retained_non_polymer_rdkit_fallback=allow_retained_non_polymer_rdkit_fallback,
            )
        ):
            hydrogen_expectation_model = None

        if (
            polar_contact_chemistry is not None
            and not polar_contact_chemistry.matches_inputs(
                context_structure.constitution, context_structure.topology, library
            )
        ):
            polar_contact_chemistry = None

        object.__setattr__(self, "context_structure", context_structure)
        object.__setattr__(self, "component_library", library)
        object.__setattr__(
            self, "retained_non_polymer_chemistry_evidence", canonical_evidence
        )
        object.__setattr__(
            self,
            "allow_retained_non_polymer_rdkit_fallback",
            allow_retained_non_polymer_rdkit_fallback,
        )
        object.__setattr__(
            self, "retained_non_polymer_evidence_by_residue_id", evidence
        )
        object.__setattr__(
            self,
            "covalent_like_endpoint_pairs",
            context_structure.topology.covalent_like_endpoint_pairs(),
        )
        object.__setattr__(
            self, "_bound", _BoundObservations(expectations=hydrogen_expectation_model)
        )
        object.__setattr__(self, "_polar_contact_chemistry", polar_contact_chemistry)
        object.__setattr__(self, "_external_covalent_attachment_atom_refs", None)

    def _current(self) -> _BoundObservations:
        bound = self._bound
        if not bound.bindings.is_current():
            bound = _BoundObservations()
            object.__setattr__(self, "_bound", bound)
        return bound

    def for_structure(
        self, structure: ProteinStructure
    ) -> "StructureChemistryObservation":
        """Observe a carrier under the same library, evidence and policy.

        Parameters
        ----------
        structure : ProteinStructure
            Exact carrier whose facts will be queried.

        Returns
        -------
        StructureChemistryObservation
            This observation for the same carrier; otherwise a new observation.
            Residue facts are never transferred. Existing H expectations are only
            reused after their complete derivation inputs have been checked.
            Existing polar chemistry needs only the same graph and library.
        """
        if structure is self.context_structure:
            return self

        return StructureChemistryObservation(
            structure,
            component_library=self.component_library,
            retained_non_polymer_chemistry_evidence=self.retained_non_polymer_chemistry_evidence,
            allow_retained_non_polymer_rdkit_fallback=self.allow_retained_non_polymer_rdkit_fallback,
            hydrogen_expectation_model=self._current().expectations,
            polar_contact_chemistry=self._polar_contact_chemistry,
        )

    @property
    def interaction_facts(self) -> StructureInteractionFacts:
        """Observe polymer-ligand contacts once while the snapshot and bindings hold."""

        bound = self._current()
        if bound.interactions is None:
            _, readiness = self.whole_structure_facts()
            bound.interactions = StructureInteractionFacts.from_structure(
                self.context_structure,
                component_library=self.component_library,
                chemistry_readiness_facts=readiness,
            )
        return bound.interactions

    @property
    def bonded_geometry(self) -> BondedGeometryObservation:
        """Observe qualified bonded terms on this exact current structure."""

        bound = self._current()
        if bound.bonded_geometry is None:
            bound.bonded_geometry = BondedGeometryObservation.from_structure(
                self.context_structure, component_library=self.component_library
            )
        return bound.bonded_geometry

    def bonded_geometry_for_scopes(
        self, scopes: tuple[Scope, ...]
    ) -> ScopedBondedGeometryObservation:
        """Project a union of goal targets on this snapshot."""

        projections = self._current().bonded_by_scope
        observed = projections.get(scopes)
        if observed is None:
            selection = BondedGeometrySelection.from_scopes(
                self.context_structure.constitution, scopes
            )
            observed = self.bonded_geometry.for_selection(selection)
            projections[scopes] = observed
        return observed

    @property
    def polar_contact_chemistry(self) -> PolarContactChemistry:
        """Interpret graph-bound donor, acceptor and hydrogen-parent chemistry.

        Returns
        -------
        PolarContactChemistry
            Lazily derived interpretation shared by this observation lineage
            while its graph and library remain unchanged. No coordinates or
            geometric contact outcomes are retained.
        """
        chemistry = self._polar_contact_chemistry
        if chemistry is None:
            chemistry = PolarContactChemistry(
                self.context_structure.constitution,
                self.context_structure.topology,
                self.component_library,
            )
            object.__setattr__(self, "_polar_contact_chemistry", chemistry)
        return chemistry

    def require_context(
        self,
        structure: ProteinStructure,
        *,
        component_library: ComponentLibrary | None,
        retained_non_polymer_chemistry_evidence: tuple[
            SelectedRetainedChemistry, ...
        ] = (),
        allow_retained_non_polymer_rdkit_fallback: bool = True,
    ) -> None:
        """Reject consumption under another snapshot or interpretation.

        Parameters
        ----------
        structure : ProteinStructure
            Exact carrier being consumed.
        component_library : ComponentLibrary or None
            Active library, or the default library.
        retained_non_polymer_chemistry_evidence : tuple
            Evidence for the consuming operation.
        allow_retained_non_polymer_rdkit_fallback : bool
            Fallback permission for that operation.

        Raises
        ------
        ValueError
            Any bound input differs. Construct a new observation instead.
        """
        library = (
            build_default_component_library()
            if component_library is None
            else component_library
        )
        if (
            self.context_structure is not structure
            or self.component_library is not library
            or self.retained_non_polymer_chemistry_evidence
            != retained_non_polymer_chemistry_evidence
            or self.allow_retained_non_polymer_rdkit_fallback
            != allow_retained_non_polymer_rdkit_fallback
        ):
            raise ValueError(
                "chemistry observation requires its exact context "
                "and interpretation inputs"
            )

    @property
    def hydrogen_expectation_model(self) -> StructureHydrogenExpectationModel:
        """Return expectations, deriving them on the first chemistry query."""
        bound = self._current()
        if bound.expectations is None:
            bound.expectations = StructureHydrogenExpectationModel(
                self.context_structure,
                component_library=self.component_library,
                retained_non_polymer_chemistry_evidence=self.retained_non_polymer_chemistry_evidence,
                allow_retained_non_polymer_rdkit_fallback=self.allow_retained_non_polymer_rdkit_fallback,
            )
        return bound.expectations

    def _residue(self, residue_id: ResidueId) -> ResidueSite:
        residue = self.context_structure.constitution.residue_or_ligand(residue_id)
        if residue is None:
            raise KeyError(residue_id)
        return residue

    def require_residue(self, residue: ResidueSite) -> None:
        """Reject a supplied scaffold that differs from its context residue.

        Parameters
        ----------
        residue : ResidueSite
            Context residue or an equal-value copy, including its ordered atoms.
            Geometry and topology remain bound to the complete context.

        Raises
        ------
        KeyError
            The residue identity is absent from the context.
        ValueError
            The identity exists, but its scaffold content differs.
        """
        bound_residue = self._residue(residue.residue_id)
        if bound_residue is not residue and bound_residue != residue:
            raise ValueError(
                "chemistry observation residue "
                f"{residue.residue_id.display_token()} does not match its context"
            )

    def whole_structure_facts(
        self,
    ) -> tuple[StructureCoverageFacts, StructureChemistryReadinessFacts]:
        """Observe all residues and blueprint gaps without dropping scope.

        Returns
        -------
        tuple[StructureCoverageFacts, StructureChemistryReadinessFacts]
            Whole-context observations, reused within this owner.
        """
        bound = self._current()
        if bound.whole is None:
            bound.whole = self._projection_facts(
                residues=tuple(
                    self.context_structure.constitution.iter_residues(
                        include_ligands=False
                    )
                ),
                ligands=self.context_structure.constitution.ligands,
                whole_bindings=bound.bindings,
            )
        return bound.whole

    def projected_facts(
        self, residue_ids: tuple[ResidueId, ...]
    ) -> tuple[StructureCoverageFacts, StructureChemistryReadinessFacts]:
        """Observe selected identities within the complete chemical context.

        Parameters
        ----------
        residue_ids : tuple[ResidueId, ...]
            Distinct context identities. An empty tuple selects nothing.

        Returns
        -------
        tuple[StructureCoverageFacts, StructureChemistryReadinessFacts]
            Selected-residue facts, without whole-structure blueprint gaps.

        Raises
        ------
        KeyError
            A selected residue is not present in the context.
        ValueError
            A residue identity is repeated.
        """
        if len(set(residue_ids)) != len(residue_ids):
            raise ValueError(
                "chemistry projection requires distinct residue identities"
            )
        selected = tuple(self._residue(residue_id) for residue_id in residue_ids)
        constitution = self.context_structure.constitution
        return self._projection_facts(
            residues=tuple(
                residue
                for residue in selected
                if constitution.role_at(constitution.residue_index(residue.residue_id))
                is ResidueRole.POLYMER
            ),
            ligands=tuple(
                residue
                for residue in selected
                if constitution.role_at(constitution.residue_index(residue.residue_id))
                is ResidueRole.LIGAND
            ),
            whole_bindings=None,
        )

    def _retained_readiness(
        self, residue: ResidueSite
    ) -> RetainedNonPolymerChemistryReadinessFact:
        retained = self._current().retained
        cached = retained.get(residue.residue_id)
        if cached is None:
            cached = self._derive_retained_non_polymer_chemistry_readiness_fact(residue)
            retained[residue.residue_id] = cached
        return cached

    def _has_external_covalent_attachment(
        self, residue: ResidueSite, *, hydrogens_only: bool
    ) -> bool:
        attached_atom_refs = self._external_covalent_attachment_atom_refs
        if attached_atom_refs is None:
            atom_refs: set[AtomRef] = set()
            constitution = self.context_structure.constitution
            for bond in self.context_structure.topology.bonds:
                if bond.relationship_type not in {
                    BondRelationshipType.UNKNOWN,
                    BondRelationshipType.COVALENT,
                    BondRelationshipType.DISULFIDE,
                }:
                    continue
                endpoints = bond.endpoint_pair()
                references = tuple(
                    constitution.atom_ref_at(index) for index in endpoints
                )
                if references[0].residue_id == references[1].residue_id:
                    continue
                atom_refs.update(references)
            attached_atom_refs = frozenset(atom_refs)
            object.__setattr__(
                self,
                "_external_covalent_attachment_atom_refs",
                attached_atom_refs,
            )
        return any(
            AtomRef(residue.residue_id, atom.name) in attached_atom_refs
            for atom in residue.atom_sites
            if not hydrogens_only or atom.is_hydrogen()
        )

    def _derive_residue_coverage_facts(
        self,
        residue: ResidueSite,
    ) -> ResidueCoverageFacts:
        """Derive coverage-relevant singleton residue facts from one residue."""

        return ResidueCoverageFacts(
            residue_id=residue.residue_id,
            backbone_heavy_atom_completeness_state=(
                BackboneHeavyAtomCompletenessState.INCOMPLETE
                if unresolved_backbone(self.context_structure, residue.residue_id)
                else backbone_heavy_atom_completeness_state(
                    (residue,),
                    component_library=self.component_library,
                )
            ),
            sidechain_heavy_atom_completeness_state=(
                sidechain_heavy_atom_completeness_state(
                    (residue,),
                    component_library=self.component_library,
                )
            ),
        )

    def _derive_residue_chemistry_readiness_facts(
        self,
        residue: ResidueSite,
        *,
        coverage_facts: ResidueCoverageFacts,
    ) -> ResidueChemistryReadinessFacts:
        """Derive chemistry-readiness singleton residue facts from one residue."""

        cap = self.hydrogen_expectation_model.polymer_preparation.linked_peptide_cap(
            residue.residue_id
        )
        if cap is not None:
            return _linked_cap_readiness(residue, cap, self.component_library)
        resolution = self.hydrogen_expectation_model.retained_non_polymer_resolution_by_residue_id.get(
            residue.residue_id
        )
        if resolution is not None:
            retained = self._retained_readiness(residue)
            return ResidueChemistryReadinessFacts(
                residue_id=retained.residue_id,
                component_support_state=retained.component_support_state,
                heavy_atom_topology_availability_state=(
                    retained.heavy_atom_topology_availability_state
                ),
                hydrogen_topology_availability_state=(
                    retained.hydrogen_topology_availability_state
                ),
                hydrogen_applicability_state=retained.hydrogen_applicability_state,
                hydrogen_coverage_state=retained.hydrogen_coverage_state,
                polymer_microstate_targets=(
                    self.hydrogen_expectation_model.polymer_preparation.targets_for(
                        residue.residue_id
                    )
                    if resolution.source.is_resolved()
                    else ()
                ),
            )

        support_state = component_support_state(
            (residue,),
            component_library=self.component_library,
        )
        h_applicability_state = hydrogen_applicability_state(
            (residue,),
            context_structure=self.context_structure,
            component_library=self.component_library,
            expected_hydrogen_atom_names_by_residue=(
                self.hydrogen_expectation_model.expected_hydrogen_atom_names_by_residue
            ),
        )
        h_coverage_state = hydrogen_coverage_state(
            self.context_structure,
            residues=(residue,),
            component_library=self.component_library,
            expected_hydrogen_atom_names_by_residue=(
                self.hydrogen_expectation_model.expected_hydrogen_atom_names_by_residue
            ),
        )
        fixed_context = (
            self.hydrogen_expectation_model.polymer_preparation.fixed_hydrogen_context(
                residue.residue_id
            )
        )
        if fixed_context is not None and (
            fixed_context.unresolved_parent_names
            or any(
                residue.has_atom_site(name)
                for name in fixed_context.removable_alcohol_hydrogen_names
            )
        ):
            h_applicability_state = HydrogenApplicabilityState.APPLICABLE
            h_coverage_state = (
                HydrogenCoverageState.PARTIAL
                if any(atom.is_hydrogen() for atom in residue.atom_sites)
                else HydrogenCoverageState.NONE
            )
        polymer_targets = (
            self.hydrogen_expectation_model.polymer_preparation.targets_for(
                residue.residue_id
            )
        )
        reference_assessment = (
            self.hydrogen_expectation_model.polymer_reference_assessments.get(
                residue.residue_id
            )
        )
        if reference_assessment is not None:
            h_applicability_state = HydrogenApplicabilityState.APPLICABLE
            h_coverage_state = reference_assessment.coverage_state
        elif has_missing_mandatory_polymer_hydrogen(residue, polymer_targets):
            h_applicability_state = HydrogenApplicabilityState.APPLICABLE
            h_coverage_state = (
                HydrogenCoverageState.PARTIAL
                if any(atom.is_hydrogen() for atom in residue.atom_sites)
                else HydrogenCoverageState.NONE
            )
        heavy_atom_topology_availability_state = (
            _polymer_heavy_topology_availability_state(
                self.context_structure,
                residue,
                component_library=self.component_library,
                support_state=support_state,
                coverage_facts=coverage_facts,
                covalent_like_endpoint_pairs=self.covalent_like_endpoint_pairs,
            )
        )
        if reference_assessment is not None:
            attachment_state = TopologyAvailabilityState.UNSUPPORTED
        elif heavy_atom_topology_availability_state.is_unavailable():
            attachment_state = heavy_atom_topology_availability_state
        elif h_applicability_state is HydrogenApplicabilityState.NOT_APPLICABLE:
            attachment_state = TopologyAvailabilityState.NOT_APPLICABLE
        elif h_coverage_state is HydrogenCoverageState.COMPLETE:
            try:
                attachment_state = _polymer_hydrogen_topology_availability_state(
                    residue,
                    component_library=self.component_library,
                    expected_hydrogen_atom_names=(
                        self.hydrogen_expectation_model.expected_hydrogen_atom_names_by_residue.get(
                            residue.residue_id,
                            (),
                        )
                    ),
                    preparation=self.hydrogen_expectation_model.polymer_preparation,
                )
            except ValueError:
                attachment_state = TopologyAvailabilityState.ABSENT
        else:
            attachment_state = TopologyAvailabilityState.ABSENT

        return ResidueChemistryReadinessFacts(
            residue_id=residue.residue_id,
            component_support_state=support_state,
            heavy_atom_topology_availability_state=(
                heavy_atom_topology_availability_state
            ),
            hydrogen_topology_availability_state=attachment_state,
            hydrogen_applicability_state=h_applicability_state,
            hydrogen_coverage_state=h_coverage_state,
            polymer_microstate_targets=polymer_targets,
        )

    def _derive_retained_non_polymer_chemistry_readiness_fact(
        self,
        residue: ResidueSite,
    ) -> RetainedNonPolymerChemistryReadinessFact:
        """Derive chemistry-readiness truth for one retained non-polymer component."""

        cap = self.hydrogen_expectation_model.polymer_preparation.linked_peptide_cap(
            residue.residue_id
        )
        if cap is not None:
            readiness = _linked_cap_readiness(residue, cap, self.component_library)
            source = (
                RetainedNonPolymerChemistryEvidenceSource.TEMPLATE
                if cap.refusal is None
                else RetainedNonPolymerChemistryEvidenceSource.UNRESOLVED
            )
            return RetainedNonPolymerChemistryReadinessFact(
                residue_id=residue.residue_id,
                component_id=residue.component_id,
                component_support_state=readiness.component_support_state,
                heavy_topology_source=source,
                hydrogen_expectation_source=source,
                heavy_atom_topology_availability_state=readiness.heavy_atom_topology_availability_state,
                hydrogen_topology_availability_state=readiness.hydrogen_topology_availability_state,
                hydrogen_applicability_state=readiness.hydrogen_applicability_state,
                hydrogen_coverage_state=readiness.hydrogen_coverage_state,
                hydrogen_generation_supported=cap.link_is_realized(),
                linked_cap=cap,
            )
        evidence = self.retained_non_polymer_evidence_by_residue_id.get(
            residue.residue_id
        )
        hydrogen_expectation_resolution = (
            self.hydrogen_expectation_model.resolution_for_retained_non_polymer(
                residue.residue_id
            )
        )
        template = self.component_library.get(residue.component_id)
        hydrogen_expectation_source = hydrogen_expectation_resolution.source
        selected_expected_hydrogen_atom_names = (
            hydrogen_expectation_resolution.expected_hydrogen_atom_names
        )
        h_applicability_state, h_coverage_state = (
            hydrogen_expectation_resolution.hydrogen_inventory_states(residue)
        )
        reference_inventory = (
            hydrogen_expectation_resolution.reference_hydrogen_inventory
        )
        hydrogen_topology_availability_state = TopologyAvailabilityState.ABSENT
        if (
            hydrogen_expectation_resolution.source
            is RetainedNonPolymerChemistryEvidenceSource.ATOMIC_INVENTORY
        ):
            heavy_topology_source = hydrogen_expectation_resolution.source
            heavy_atom_topology_availability_state = (
                TopologyAvailabilityState.PRESENT
                if hydrogen_expectation_resolution.has_expected_heavy_scaffold(residue)
                else TopologyAvailabilityState.ABSENT
            )
        elif hydrogen_expectation_resolution.source in {
            RetainedNonPolymerChemistryEvidenceSource.AMINO_ACID_PREPARATION,
            RetainedNonPolymerChemistryEvidenceSource.EXTERNAL_OVERRIDE,
            RetainedNonPolymerChemistryEvidenceSource.DEPOSITED_CCD_MODEL,
            RetainedNonPolymerChemistryEvidenceSource.CALLER_COMPONENT_DEFINITION,
            RetainedNonPolymerChemistryEvidenceSource.SMILES_CORRESPONDENCE,
            RetainedNonPolymerChemistryEvidenceSource.COORDINATION_PREPARATION,
        }:
            heavy_topology_source = hydrogen_expectation_resolution.source
            present_heavy_atom_names = {
                atom_site.name
                for atom_site in residue.atom_sites
                if not atom_site.is_hydrogen()
            }
            expected_heavy_atom_elements = (
                hydrogen_expectation_resolution.heavy_atom_elements
            )
            expected_heavy_atom_names = (
                hydrogen_expectation_resolution.expected_heavy_atom_names
            )
            heavy_atom_names_present = set(expected_heavy_atom_names).issubset(
                present_heavy_atom_names
            )
            heavy_atom_elements_match = all(
                residue.atom_site(atom_name).element == expected_element
                for atom_name, expected_element in zip(
                    expected_heavy_atom_names,
                    expected_heavy_atom_elements,
                    strict=True,
                )
                if residue.has_atom_site(atom_name)
            )
            heavy_atom_topology_availability_state = (
                _retained_heavy_bond_topology_availability_state(
                    self.context_structure,
                    residue,
                    expected_bond_definitions=(
                        hydrogen_expectation_resolution.heavy_bond_definitions
                    ),
                    empty_state=TopologyAvailabilityState.PRESENT,
                    covalent_like_endpoint_pairs=self.covalent_like_endpoint_pairs,
                )
                if heavy_atom_names_present and heavy_atom_elements_match
                else TopologyAvailabilityState.ABSENT
            )
        elif evidence is not None:
            heavy_topology_source = RetainedNonPolymerChemistryEvidenceSource.UNRESOLVED
            heavy_atom_topology_availability_state = TopologyAvailabilityState.ABSENT
            hydrogen_topology_availability_state = TopologyAvailabilityState.ABSENT
        elif template is not None:
            heavy_topology_source = RetainedNonPolymerChemistryEvidenceSource.TEMPLATE
            scaffold_matches = template.has_complete_heavy_scaffold(residue)
            expected_bonds = template_heavy_bond_definitions_for_present_atoms(
                residue, template=template
            )
            if hydrogen_expectation_resolution.expected_heavy_atom_names:
                scaffold_matches = (
                    hydrogen_expectation_resolution.has_expected_heavy_scaffold(residue)
                )
                expected_bonds = hydrogen_expectation_resolution.heavy_bond_definitions
            heavy_atom_topology_availability_state = (
                _retained_heavy_bond_topology_availability_state(
                    self.context_structure,
                    residue,
                    expected_bond_definitions=expected_bonds,
                    empty_state=TopologyAvailabilityState.PRESENT,
                    covalent_like_endpoint_pairs=self.covalent_like_endpoint_pairs,
                )
                if scaffold_matches
                else TopologyAvailabilityState.ABSENT
            )
        elif (
            hydrogen_expectation_resolution.source
            is RetainedNonPolymerChemistryEvidenceSource.RDKIT_FALLBACK
        ):
            heavy_topology_source = (
                RetainedNonPolymerChemistryEvidenceSource.RDKIT_FALLBACK
            )
            heavy_atom_topology_availability_state = (
                _retained_heavy_bond_topology_availability_state(
                    self.context_structure,
                    residue,
                    expected_bond_definitions=(
                        hydrogen_expectation_resolution.heavy_bond_definitions
                    ),
                    empty_state=TopologyAvailabilityState.PRESENT,
                    covalent_like_endpoint_pairs=(self.covalent_like_endpoint_pairs),
                )
            )
        else:
            heavy_topology_source = RetainedNonPolymerChemistryEvidenceSource.UNRESOLVED
            heavy_atom_topology_availability_state = TopologyAvailabilityState.ABSENT
            hydrogen_topology_availability_state = TopologyAvailabilityState.ABSENT

        if (
            heavy_atom_topology_availability_state is TopologyAvailabilityState.PRESENT
            and not hydrogen_expectation_resolution.has_formal_charge_topology(
                self.context_structure, residue
            )
        ):
            heavy_atom_topology_availability_state = TopologyAvailabilityState.ABSENT

        if not (
            hydrogen_expectation_resolution.has_context_bond_topology(
                self.context_structure
            )
            and hydrogen_expectation_resolution.has_coordination_topology(
                self.context_structure
            )
        ):
            heavy_atom_topology_availability_state = TopologyAvailabilityState.ABSENT

        if (
            hydrogen_expectation_resolution.formal_charge_requirements
            and not selected_expected_hydrogen_atom_names
            and self._has_external_covalent_attachment(residue, hydrogens_only=False)
        ):
            heavy_atom_topology_availability_state = TopologyAvailabilityState.ABSENT

        h_source_resolved = hydrogen_expectation_source.is_resolved()
        heavy_source_resolved = heavy_topology_source.is_resolved()
        support_state = (
            ComponentSupportState.ALL_SUPPORTED
            if heavy_source_resolved and h_source_resolved
            else ComponentSupportState.UNSUPPORTED_COMPONENTS_PRESENT
        )
        if heavy_source_resolved and h_source_resolved:
            if (
                heavy_atom_topology_availability_state
                is TopologyAvailabilityState.ABSENT
            ):
                hydrogen_topology_availability_state = TopologyAvailabilityState.ABSENT
            elif h_applicability_state is HydrogenApplicabilityState.NOT_APPLICABLE:
                hydrogen_topology_availability_state = (
                    TopologyAvailabilityState.NOT_APPLICABLE
                    if hydrogen_expectation_resolution.has_hydrogen_topology(
                        self.context_structure, residue
                    )
                    else TopologyAvailabilityState.ABSENT
                )
            elif h_coverage_state is HydrogenCoverageState.COMPLETE:
                hydrogen_topology_availability_state = (
                    TopologyAvailabilityState.PRESENT
                    if hydrogen_expectation_resolution.has_hydrogen_topology(
                        self.context_structure, residue
                    )
                    and not self._has_external_covalent_attachment(
                        residue, hydrogens_only=True
                    )
                    else TopologyAvailabilityState.ABSENT
                )
            else:
                hydrogen_topology_availability_state = TopologyAvailabilityState.ABSENT

        return RetainedNonPolymerChemistryReadinessFact(
            residue_id=residue.residue_id,
            component_id=residue.component_id,
            component_support_state=support_state,
            heavy_topology_source=heavy_topology_source,
            hydrogen_expectation_source=hydrogen_expectation_source,
            heavy_atom_topology_availability_state=(
                heavy_atom_topology_availability_state
            ),
            hydrogen_topology_availability_state=(hydrogen_topology_availability_state),
            hydrogen_applicability_state=h_applicability_state,
            hydrogen_coverage_state=h_coverage_state,
            hydrogen_generation_supported=(
                hydrogen_expectation_resolution.can_generate_hydrogens()
            ),
            chemistry_failure=(
                hydrogen_expectation_resolution.failure
                or hydrogen_expectation_resolution.placement_failure
            ),
            reference_hydrogens_verified=reference_inventory is not None,
            hydrogen_updates_pending=hydrogen_expectation_resolution.hydrogen_updates_pending,
        )

    def residue_completion_facts(
        self,
        residue_id: ResidueId,
    ) -> ResidueCompletionStateFacts:
        """Observe coverage and chemistry for one residue in this context.

        Parameters
        ----------
        residue_id : ResidueId
            Identity resolved against the bound structure.

        Returns
        -------
        ResidueCompletionStateFacts
            Joint observation, reused for repeated queries of this residue.

        Raises
        ------
        KeyError
            The residue is not present in the context.
        """
        residues = self._current().residues
        cached = residues.get(residue_id)
        if cached is not None:
            return cached
        residue = self._residue(residue_id)
        coverage_facts = self._derive_residue_coverage_facts(residue)
        chemistry_readiness_facts = self._derive_residue_chemistry_readiness_facts(
            residue,
            coverage_facts=coverage_facts,
        )
        facts = ResidueCompletionStateFacts(
            coverage_facts=coverage_facts,
            chemistry_readiness_facts=chemistry_readiness_facts,
        )
        residues[residue_id] = facts
        return facts

    def residue_facts(
        self,
        residue_id: ResidueId,
    ) -> ResidueProjectionStateFacts:
        """Observe primitive state for one context-resolved residue.

        Parameters
        ----------
        residue_id : ResidueId
            Residue identity in the bound context.

        Returns
        -------
        ResidueProjectionStateFacts
            Singleton facts including stereochemistry.

        Raises
        ------
        KeyError
            The residue is not present in the context.
        """
        residue = self._residue(residue_id)
        completion_facts = self.residue_completion_facts(residue_id)
        residue_scope = ResidueSetScope(residue_ids=(residue.residue_id,))
        stereo_state = stereochemistry_state(
            self.context_structure,
            residues=(residue,),
            component_library=self.component_library,
        )
        return ResidueProjectionStateFacts(
            component_support_fact=CarrierScopedState(
                carrier=self.context_structure,
                scope=residue_scope,
                value=completion_facts.component_support_state,
            ),
            backbone_heavy_atom_completeness_fact=CarrierScopedState(
                carrier=self.context_structure,
                scope=residue_scope,
                value=completion_facts.backbone_heavy_atom_completeness_state,
            ),
            sidechain_heavy_atom_completeness_fact=CarrierScopedState(
                carrier=self.context_structure,
                scope=residue_scope,
                value=completion_facts.sidechain_heavy_atom_completeness_state,
            ),
            hydrogen_applicability_fact=CarrierScopedState(
                carrier=self.context_structure,
                scope=residue_scope,
                value=completion_facts.hydrogen_applicability_state,
            ),
            hydrogen_coverage_fact=CarrierScopedState(
                carrier=self.context_structure,
                scope=residue_scope,
                value=completion_facts.hydrogen_coverage_state,
            ),
            stereochemistry_fact=CarrierScopedState(
                carrier=self.context_structure,
                scope=residue_scope,
                value=stereo_state,
            ),
        )

    def _projection_facts(
        self,
        *,
        residues: tuple[ResidueSite, ...],
        ligands: tuple[ResidueSite, ...],
        whole_bindings: PolymerChemistryBindings | None,
    ) -> tuple[StructureCoverageFacts, StructureChemistryReadinessFacts]:
        # Retain the joint derivation contract even for an empty projection.
        _ = self.hydrogen_expectation_model
        blueprint_coverages = (
            _structure_blueprint_coverages(self.context_structure)
            if whole_bindings is not None
            else ()
        )
        residue_coverage_facts: list[ResidueCoverageFacts] = []
        residue_chemistry_readiness_facts: list[ResidueChemistryReadinessFacts] = []
        retained_non_polymer_chemistry_readiness_facts: list[
            RetainedNonPolymerChemistryReadinessFact
        ] = []
        for residue in residues:
            facts = self.residue_completion_facts(residue.residue_id)
            residue_coverage_facts.append(facts.coverage_facts)
            residue_chemistry_readiness_facts.append(facts.chemistry_readiness_facts)
        for retained_non_polymer in ligands:
            retained_non_polymer_chemistry_readiness_facts.append(
                self._retained_readiness(retained_non_polymer)
            )

        coverage_residue_facts = tuple(residue_coverage_facts)
        chemistry_residue_facts = tuple(residue_chemistry_readiness_facts)
        coverage_facts = StructureCoverageFacts(
            carrier=self.context_structure,
            residue_facts=coverage_residue_facts,
            blueprint_coverages=blueprint_coverages,
            coverage_gaps=tuple(
                coverage_gap
                for coverage in blueprint_coverages
                for coverage_gap in coverage.coverage_gaps
            ),
            backbone_heavy_atom_completeness_state=(
                BackboneHeavyAtomCompletenessState.INCOMPLETE
                if any(
                    residue_fact.requires_backbone_completion()
                    for residue_fact in coverage_residue_facts
                )
                else BackboneHeavyAtomCompletenessState.COMPLETE
            ),
            sidechain_heavy_atom_completeness_state=(
                SidechainHeavyAtomCompletenessState.INCOMPLETE
                if any(
                    residue_fact.requires_sidechain_completion()
                    for residue_fact in coverage_residue_facts
                )
                else SidechainHeavyAtomCompletenessState.COMPLETE
            ),
        )

        component_support = (
            ComponentSupportState.UNSUPPORTED_COMPONENTS_PRESENT
            if any(
                not residue_fact.is_supported()
                for residue_fact in chemistry_residue_facts
            )
            else ComponentSupportState.ALL_SUPPORTED
        )
        heavy_atom_topology_availability_state = aggregate_topology_availability_state(
            residue_fact.heavy_atom_topology_availability_state
            for residue_fact in chemistry_residue_facts
        )
        h_applicability_state = (
            HydrogenApplicabilityState.APPLICABLE
            if any(
                residue_fact.hydrogen_applicability_state
                is HydrogenApplicabilityState.APPLICABLE
                for residue_fact in chemistry_residue_facts
            )
            else HydrogenApplicabilityState.NOT_APPLICABLE
        )
        applicable_residue_facts = tuple(
            residue_fact
            for residue_fact in chemistry_residue_facts
            if residue_fact.hydrogen_applicability_state
            is HydrogenApplicabilityState.APPLICABLE
        )
        h_coverage_state: HydrogenCoverageState | None
        if not applicable_residue_facts:
            h_coverage_state = HydrogenCoverageState.COMPLETE
            hydrogen_topology_availability_state = (
                TopologyAvailabilityState.NOT_APPLICABLE
            )
        else:
            if any(
                fact.hydrogen_coverage_state is None
                for fact in applicable_residue_facts
            ):
                h_coverage_state = None
            elif all(
                residue_fact.hydrogen_coverage_state is HydrogenCoverageState.COMPLETE
                for residue_fact in applicable_residue_facts
            ):
                h_coverage_state = HydrogenCoverageState.COMPLETE
            elif all(
                residue_fact.hydrogen_coverage_state is HydrogenCoverageState.NONE
                for residue_fact in applicable_residue_facts
            ):
                h_coverage_state = HydrogenCoverageState.NONE
            else:
                h_coverage_state = HydrogenCoverageState.PARTIAL

            hydrogen_topology_availability_state = (
                aggregate_topology_availability_state(
                    residue_fact.hydrogen_topology_availability_state
                    for residue_fact in applicable_residue_facts
                )
            )

        chemistry_readiness_facts = StructureChemistryReadinessFacts(
            carrier=self.context_structure,
            _observed_whole=(
                (self.component_library, whole_bindings)
                if whole_bindings is not None
                else None
            ),
            residue_facts=chemistry_residue_facts,
            retained_non_polymer_facts=tuple(
                retained_non_polymer_chemistry_readiness_facts
            ),
            component_support_state=component_support,
            heavy_atom_topology_availability_state=(
                heavy_atom_topology_availability_state
            ),
            hydrogen_topology_availability_state=(hydrogen_topology_availability_state),
            hydrogen_applicability_state=h_applicability_state,
            hydrogen_coverage_state=h_coverage_state,
        )
        return coverage_facts, chemistry_readiness_facts


def _linked_cap_readiness(
    residue: ResidueSite, cap: LinkedPeptideCap, component_library: ComponentLibrary
) -> ResidueChemistryReadinessFacts:
    support = component_support_state((residue,), component_library=component_library)
    heavy = TopologyAvailabilityState.UNSUPPORTED
    if support.is_fully_supported() and cap.refusal is None:
        heavy = (
            TopologyAvailabilityState.PRESENT
            if cap.link_is_realized()
            else TopologyAvailabilityState.ABSENT
        )
    coverage = (
        HydrogenCoverageState.COMPLETE
        if cap.hydrogens_are_complete()
        else HydrogenCoverageState.PARTIAL
        if any(atom.is_hydrogen() for atom in residue.atom_sites)
        else HydrogenCoverageState.NONE
    )
    hydrogen_topology = (
        TopologyAvailabilityState.PRESENT
        if coverage is HydrogenCoverageState.COMPLETE
        else TopologyAvailabilityState.UNSUPPORTED
        if cap.refusal is not None
        else TopologyAvailabilityState.ABSENT
    )
    return ResidueChemistryReadinessFacts(
        residue_id=residue.residue_id,
        component_support_state=support,
        heavy_atom_topology_availability_state=heavy,
        hydrogen_topology_availability_state=hydrogen_topology,
        hydrogen_applicability_state=HydrogenApplicabilityState.APPLICABLE,
        hydrogen_coverage_state=coverage,
        linked_cap=cap,
    )


def _polymer_heavy_topology_availability_state(
    structure: ProteinStructure,
    residue: ResidueSite,
    *,
    component_library: ComponentLibrary,
    support_state: ComponentSupportState,
    coverage_facts: ResidueCoverageFacts,
    covalent_like_endpoint_pairs: Collection[tuple[AtomIndex, AtomIndex]],
) -> TopologyAvailabilityState:
    """Return polymer heavy topology availability from expected template bonds."""

    if not support_state.is_fully_supported():
        return TopologyAvailabilityState.UNSUPPORTED

    if (
        coverage_facts.requires_backbone_completion()
        or coverage_facts.requires_sidechain_completion()
    ):
        return TopologyAvailabilityState.ABSENT

    template = component_library.get(residue.component_id)
    if template is None:
        return TopologyAvailabilityState.UNSUPPORTED

    return residue_bond_topology_availability_state(
        structure,
        residue,
        expected_bond_definitions=template_heavy_bond_definitions_for_present_atoms(
            residue,
            template=template,
        ),
        empty_state=TopologyAvailabilityState.PRESENT,
        covalent_like_endpoint_pairs=covalent_like_endpoint_pairs,
    )


def _polymer_hydrogen_topology_availability_state(
    residue: ResidueSite,
    *,
    component_library: ComponentLibrary,
    expected_hydrogen_atom_names: tuple[str, ...],
    preparation: AminoAcidPreparation,
) -> TopologyAvailabilityState:
    """Check H attachment topology independently of heavy-site conformance."""

    template = component_library.get(residue.component_id)
    if template is None:
        return TopologyAvailabilityState.UNSUPPORTED
    if not expected_hydrogen_atom_names:
        return TopologyAvailabilityState.ABSENT
    present = {atom.name for atom in residue.atom_sites if atom.is_hydrogen()}
    if not present.issuperset(expected_hydrogen_atom_names):
        return TopologyAvailabilityState.ABSENT

    try:
        if preparation.context.hydrogen_topology_updates(
            residue.residue_id,
            PolymerMicrostateSite(template, PolymerChemicalSite.SIDECHAIN),
        ):
            return TopologyAvailabilityState.ABSENT
    except ValueError:
        return TopologyAvailabilityState.ABSENT
    return TopologyAvailabilityState.PRESENT


def _retained_heavy_bond_topology_availability_state(
    structure: ProteinStructure,
    residue: ResidueSite,
    *,
    expected_bond_definitions: tuple[BondDefinition, ...],
    empty_state: TopologyAvailabilityState,
    covalent_like_endpoint_pairs: Collection[tuple[AtomIndex, AtomIndex]],
) -> TopologyAvailabilityState:
    state = residue_bond_topology_availability_state(
        structure,
        residue,
        expected_bond_definitions=expected_bond_definitions,
        empty_state=empty_state,
        covalent_like_endpoint_pairs=covalent_like_endpoint_pairs,
    )
    if state is not TopologyAvailabilityState.PRESENT:
        return state
    residue_index = structure.constitution.residue_index(residue.residue_id)
    expected_pairs: set[tuple[AtomIndex, AtomIndex]] = set()
    for expected in expected_bond_definitions:
        bond = structure.topology.bond_between(
            structure.constitution.atom_index_in_residue(
                residue_index, expected.atom_name_1
            ),
            structure.constitution.atom_index_in_residue(
                residue_index, expected.atom_name_2
            ),
        )
        if (
            bond is None
            or bond.relationship_type is not BondRelationshipType.COVALENT
            or bond.order != expected.order
            or bond.aromatic != expected.aromatic
        ):
            return TopologyAvailabilityState.ABSENT
        expected_pairs.add(bond.endpoint_pair())

    heavy_indices = tuple(
        structure.constitution.atom_index_in_residue(residue_index, atom.name)
        for atom in residue.atom_sites
        if not atom.is_hydrogen()
    )
    for atom_index_1, atom_index_2 in combinations(heavy_indices, 2):
        bond = structure.topology.bond_between(atom_index_1, atom_index_2)
        if (
            bond is not None
            and bond.endpoint_pair() not in expected_pairs
            and bond.relationship_type
            in {
                BondRelationshipType.COVALENT,
                BondRelationshipType.DISULFIDE,
                BondRelationshipType.UNKNOWN,
            }
        ):
            return TopologyAvailabilityState.ABSENT
    return TopologyAvailabilityState.PRESENT


def _structure_blueprint_coverages(
    structure: ProteinStructure,
) -> tuple[StructureBlueprintCoverage, ...]:
    """Return structure-local blueprint coverages for attached blueprint chains."""

    if structure.polymer_blueprint is None:
        return ()

    coverages: list[StructureBlueprintCoverage] = []
    for chain in structure.constitution.chains:
        try:
            coverages.append(
                StructureBlueprintCoverage.from_structure(
                    structure,
                    chain.chain_id,
                )
            )
        except KeyError:
            continue

    return tuple(coverages)
