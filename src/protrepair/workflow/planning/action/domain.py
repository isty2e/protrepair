"""Planner-readable transformer domain admissibility inputs."""

from dataclasses import dataclass, field

from protrepair.chemistry import ComponentLibrary
from protrepair.chemistry.microstate.preparation import AminoAcidPreparation
from protrepair.scope import AtomSetScope
from protrepair.scope.relations import scopes_overlap
from protrepair.state import (
    ResidueCoverageFacts,
    StructureBoundaryStateFacts,
    StructureChemistryReadinessFacts,
    StructureCoverageFacts,
    StructureInteractionFacts,
    StructureIntrinsicGeometryFacts,
    StructureParserCompatibilityFacts,
)
from protrepair.state.chemistry_observation import StructureChemistryObservation
from protrepair.state.structure_residue import ResidueCompletionStateFacts
from protrepair.state.structure_topology import (
    StructureDisulfideHydrogenFacts,
    StructureDisulfideTopologyFacts,
)
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.labels import ResidueId
from protrepair.transformer.continuous.execution import ContinuousRelaxationExecution
from protrepair.transformer.local.projection import (
    LocalContinuousExecutionResidueProjection,
)
from protrepair.workflow.contracts.planning import WorkflowPlanningContext
from protrepair.workflow.contracts.request import (
    RequestedGoalSet,
    WorkflowTransformRequests,
)
from protrepair.workflow.planning.action.attempt import WorkflowActionAttempt
from protrepair.workflow.planning.action.proposals import WorkflowExecutableAction
from protrepair.workflow.planning.assessment.deficits import (
    WorkflowDeficitDisposition,
    WorkflowDeficitObservation,
    WorkflowStateDeficit,
)
from protrepair.workflow.planning.context_projection import (
    planning_context_is_holo_for_structure,
)
from protrepair.workflow.planning.intrinsic_geometry import PlanningIntrinsicGeometry


@dataclass(frozen=True, slots=True)
class WorkflowPlanningMemoryReadView:
    """Planner-memory read view over adopted workflow action families."""

    prior_augmentation: bool = False
    relaxation_executions: tuple[ContinuousRelaxationExecution, ...] = ()
    attempts: tuple[WorkflowActionAttempt, ...] = ()

    def blocks_transformer_attempt(
        self, transformer: WorkflowExecutableAction, *, structure: ProteinStructure
    ) -> bool:
        """Delegate current-input suppression to canonical attempt evidence."""

        return any(attempt.blocks(transformer, structure) for attempt in self.attempts)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "relaxation_executions",
            ContinuousRelaxationExecution.deduplicated(self.relaxation_executions),
        )

    def returned_relaxations_overlapping_scope(
        self, scope: AtomSetScope
    ) -> tuple[ContinuousRelaxationExecution, ...]:
        """Return native facts permitting motion of an endpoint, not fixed context."""

        return tuple(
            execution
            for execution in self.relaxation_executions
            if scopes_overlap(execution.movable_scope, scope)
        )


@dataclass(frozen=True, slots=True)
class WorkflowExplicitRepairReadView:
    """Explicit local-refinement repair read view over request projections."""

    transform_requests: WorkflowTransformRequests
    observation: StructureChemistryObservation
    geometry: PlanningIntrinsicGeometry | None = None
    execution_projection: LocalContinuousExecutionResidueProjection | None = None

    @property
    def intrinsic_geometry_facts(self) -> StructureIntrinsicGeometryFacts | None:
        """Include the orientation answer when the caller requests all facts."""
        return None if self.geometry is None else self.geometry.facts

    def __post_init__(self) -> None:
        if self.execution_projection is not None and not isinstance(
            self.execution_projection,
            LocalContinuousExecutionResidueProjection,
        ):
            raise TypeError(
                "explicit repair views require execution projection to be a "
                "LocalContinuousExecutionResidueProjection or None"
            )

    def is_requested(self) -> bool:
        """Return whether the workflow carries one explicit refinement request."""

        return self.transform_requests.repair_refinement is not None

    def prerequisite_residue_ids(
        self,
    ) -> tuple[ResidueId, ...]:
        """Return polymer residues in the actual local FF included region."""

        projection = self.execution_projection
        if projection is None:
            return ()

        return projection.included_polymer_residue_ids

    def atom_completion_residue_ids(
        self,
    ) -> tuple[ResidueId, ...]:
        """Return explicit-repair residues that still need heavy completion."""

        return tuple(
            residue_facts.residue_id
            for residue_facts in self._completion_facts()
            if _coverage_requires_heavy_completion(residue_facts.coverage_facts)
            and residue_facts.is_supported()
        )

    def hydrogen_missing_residue_ids(
        self,
    ) -> tuple[ResidueId, ...]:
        """Return explicit-repair residues ready for direct hydrogen completion."""

        return tuple(
            residue_facts.residue_id
            for residue_facts in self._completion_facts()
            if (
                not _coverage_requires_heavy_completion(residue_facts.coverage_facts)
                and residue_facts.is_supported()
                and (
                    residue_facts.needs_hydrogenation()
                    or residue_facts.chemistry_readiness_facts.requires_microstate_realization()
                )
            )
        )

    def _completion_facts(self) -> tuple[ResidueCompletionStateFacts, ...]:
        """Project the existing polymer observations in execution-scope order."""

        required = self.prerequisite_residue_ids()
        if not required or (
            self.geometry is not None and self.geometry.stereochemistry_candidate_ids
        ):
            return ()
        return tuple(self.observation.residue_completion_facts(rid) for rid in required)


@dataclass(frozen=True, slots=True)
class WorkflowActionDomain:
    """Planner-readable domain input for one workflow action family."""

    chemistry_observation: StructureChemistryObservation
    requested_goals: RequestedGoalSet
    transform_requests: WorkflowTransformRequests
    planning_context: WorkflowPlanningContext
    deficits: WorkflowDeficitObservation
    boundary_facts: StructureBoundaryStateFacts
    disulfide_topology_facts: StructureDisulfideTopologyFacts
    disulfide_hydrogen_facts: StructureDisulfideHydrogenFacts
    parser_compatibility_facts: StructureParserCompatibilityFacts | None = None
    interaction_facts: StructureInteractionFacts | None = None
    explicit_repair_refinement_execution_projection: (
        LocalContinuousExecutionResidueProjection | None
    ) = None
    memory: WorkflowPlanningMemoryReadView = field(
        default_factory=WorkflowPlanningMemoryReadView
    )
    _observed_preparation: AminoAcidPreparation | None = field(
        default=None, init=False, compare=False, hash=False, repr=False
    )

    def __post_init__(self) -> None:
        if (
            self.explicit_repair_refinement_execution_projection is not None
            and not isinstance(
                self.explicit_repair_refinement_execution_projection,
                LocalContinuousExecutionResidueProjection,
            )
        ):
            raise TypeError(
                "workflow action domains require explicit repair refinement "
                "execution projection to be a "
                "LocalContinuousExecutionResidueProjection or None"
            )
        if self.disulfide_topology_facts.carrier is not self.structure:
            raise ValueError(
                "workflow action domains require disulfide topology facts for "
                "the active structure"
            )
        if self.disulfide_hydrogen_facts.carrier is not self.structure:
            raise ValueError(
                "workflow action domains require disulfide hydrogen facts for "
                "the active structure"
            )
        geometry = self.deficits.geometry
        if geometry is not None and (
            geometry.carrier is not self.structure
            or geometry.component_library is not self.component_library
        ):
            raise ValueError(
                "workflow action domains require geometry for the active "
                "structure and component library"
            )

    def requires_atom_completion(self) -> bool:
        """Return whether a goal or a local repair requires a supported heavy gap."""

        return any(
            deficit.disposition is WorkflowDeficitDisposition.REQUIRED
            and not deficit.blocked_by_component_support
            for deficit in self.deficits.non_geometry.coverage.atom_deficits
        ) or bool(self.explicit_repair.atom_completion_residue_ids())

    @property
    def state_deficit(self) -> WorkflowStateDeficit:
        """Return the complete deficit value, including orientation eligibility."""
        return self.deficits.resolved

    @property
    def geometry(self) -> PlanningIntrinsicGeometry | None:
        return self.deficits.geometry

    @property
    def intrinsic_geometry_facts(self) -> StructureIntrinsicGeometryFacts | None:
        """Include the orientation answer when the caller requests all facts."""
        return None if self.geometry is None else self.geometry.facts

    @property
    def structure(self) -> ProteinStructure:
        """Return the exact carrier bound to the observed chemistry."""
        return self.chemistry_observation.context_structure

    @property
    def component_library(self) -> ComponentLibrary:
        """Return the observation's active component definitions."""
        return self.chemistry_observation.component_library

    @property
    def coverage_facts(self) -> StructureCoverageFacts:
        """Return coverage from the canonical observation."""
        return self.chemistry_observation.whole_structure_facts()[0]

    @property
    def chemistry_readiness_facts(self) -> StructureChemistryReadinessFacts:
        """Return readiness from the canonical observation."""
        return self.chemistry_observation.whole_structure_facts()[1]

    @property
    def observed_preparation(self) -> AminoAcidPreparation:
        """Return observed targets bound once to this exact carrier.

        Returns
        -------
        AminoAcidPreparation
            Current-source placement authority, even when count expectations
            were reusable from an older equal-chemistry snapshot.
        """
        prepared = self._observed_preparation
        if prepared is None:
            model = self.chemistry_observation.hydrogen_expectation_model
            prepared = model.polymer_preparation.for_inputs(
                self.structure, self.component_library
            )
            object.__setattr__(self, "_observed_preparation", prepared)
        return prepared

    def hydrogen_preparation_is_requested(self) -> bool:
        """Include the current local execution projection in H activation.

        Returns
        -------
        bool
            Whether H preparation can contribute to a requested goal or action.
        """
        return self.requested_goals.requests_hydrogen_preparation(
            required_residue_ids=self.explicit_repair.prerequisite_residue_ids()
        )

    @property
    def explicit_repair(self) -> WorkflowExplicitRepairReadView:
        """Return the explicit repair read view."""

        return WorkflowExplicitRepairReadView(
            transform_requests=self.transform_requests,
            observation=self.chemistry_observation,
            geometry=self.geometry,
            execution_projection=self.explicit_repair_refinement_execution_projection,
        )

    def is_holo_context(self) -> bool:
        """Return whether the planning context includes this structure's ligands."""
        return planning_context_is_holo_for_structure(
            self.planning_context, self.structure
        )

    def has_holo_interaction_burden(self) -> bool:
        """Return whether ligand interactions affect the current ranking."""
        interaction = self.deficits.non_geometry.interaction
        return (
            interaction is not None
            and interaction.has_burden()
            and self.is_holo_context()
        )


def _coverage_requires_heavy_completion(
    coverage_facts: ResidueCoverageFacts,
) -> bool:
    """Return whether one residue still requires heavy-atom completion."""

    return (
        coverage_facts.requires_backbone_completion()
        or coverage_facts.requires_sidechain_completion()
    )
