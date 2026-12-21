"""DSL types for correction-state fixture cases."""

from collections.abc import Callable
from dataclasses import dataclass

from protrepair.chemistry import ComponentLibrary
from protrepair.state.domain import (
    BackboneHeavyAtomCompletenessState,
    ClashState,
    ComponentSupportState,
    HydrogenApplicabilityState,
    HydrogenCoverageState,
    SidechainHeavyAtomCompletenessState,
    TopologyAvailabilityAspect,
    TopologyAvailabilityState,
)
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.labels import ResidueId
from protrepair.transformer.local import LocalScopeSpec


@dataclass(frozen=True, slots=True)
class TopologyExpectation:
    """One expected residue-local topology-availability fact."""

    residue_id: ResidueId
    aspect: TopologyAvailabilityAspect
    state: TopologyAvailabilityState


@dataclass(frozen=True, slots=True)
class LocalExpectation:
    """Expected observations and optional discrete candidates on a local scope."""

    scope_spec: LocalScopeSpec
    component_support_state: ComponentSupportState | None = None
    backbone_heavy_atom_completeness_state: (
        BackboneHeavyAtomCompletenessState | None
    ) = None
    sidechain_heavy_atom_completeness_state: (
        SidechainHeavyAtomCompletenessState | None
    ) = None
    hydrogen_applicability_state: HydrogenApplicabilityState | None = None
    hydrogen_coverage_state: HydrogenCoverageState | None = None
    clash_state: ClashState | None = None
    continuous_relaxation_ready: bool | None = None
    topology_expectations: tuple[TopologyExpectation, ...] = ()
    discrete_preparation_applicable: bool | None = None
    discrete_seeding_applicable: bool | None = None


CorrectionStructureFactory = Callable[[ComponentLibrary], ProteinStructure]


@dataclass(frozen=True, slots=True)
class CorrectionStateCase:
    """One structure-backed correction-state regression fixture."""

    case_id: str
    description: str
    structure_factory: CorrectionStructureFactory
    local: LocalExpectation

    def build_structure(
        self,
        component_library: ComponentLibrary,
    ) -> ProteinStructure:
        """Materialize the canonical structure for one correction-state case."""

        return self.structure_factory(component_library)
