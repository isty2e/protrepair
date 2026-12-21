"""Local readiness and candidate detection on real correction inputs."""

import pytest
from tests.support.correction_state_dsl import CorrectionStateCase
from tests.support.correction_state_registry import CORRECTION_STATE_CASES

from protrepair.chemistry import build_default_component_library
from protrepair.scope.observed_atom_scope_lowering import OBSERVED_ATOM_SCOPE_LOWERING
from protrepair.state import AtomScopeObservation
from protrepair.structure.snapshot import (
    ProteinStructureSnapshot,
)
from protrepair.transformer.context import ProteinTransformationContext
from protrepair.transformer.continuous.readiness import (
    DEFAULT_CONTINUOUS_RELAXATION_READINESS_POLICY as READINESS,
)
from protrepair.transformer.continuous.readiness import (
    derive_atom_scope_continuous_relaxation_facts,
)
from protrepair.transformer.discrete import (
    BranchedSidechainSeedTransformer,
    DiscretePreRefinementCorrectionTransformer,
)
from protrepair.transformer.local import atom_input_from_local_scope_spec


@pytest.mark.parametrize(
    "case",
    tuple(CORRECTION_STATE_CASES.values()),
    ids=lambda case: case.case_id,
)
def test_correction_state_cases_preserve_local_classification(
    case: CorrectionStateCase,
) -> None:
    """Check the observation used to admit relaxation and the actual discrete detectors."""

    component_library = build_default_component_library()
    structure = case.build_structure(component_library)
    snapshot = ProteinStructureSnapshot.from_structure(structure)
    atom_input = atom_input_from_local_scope_spec(
        snapshot,
        case.local.scope_spec,
        component_library=component_library,
    )
    atom_scope = OBSERVED_ATOM_SCOPE_LOWERING.lower(
        atom_input.as_scope(),
        carrier=snapshot,
    )
    atom_scope_facts = derive_atom_scope_continuous_relaxation_facts(
        snapshot,
        atom_scope,
        component_library=component_library,
    )
    atom_scope_observation = AtomScopeObservation.from_facts(atom_scope_facts)

    if case.local.component_support_state is not None:
        assert (
            atom_scope_observation.component_support_state
            is case.local.component_support_state
        )
    if case.local.backbone_heavy_atom_completeness_state is not None:
        assert (
            atom_scope_observation.backbone_heavy_atom_completeness_state
            is case.local.backbone_heavy_atom_completeness_state
        )
    if case.local.sidechain_heavy_atom_completeness_state is not None:
        assert (
            atom_scope_observation.sidechain_heavy_atom_completeness_state
            is case.local.sidechain_heavy_atom_completeness_state
        )
    if case.local.hydrogen_applicability_state is not None:
        assert (
            atom_scope_observation.hydrogen_applicability_state
            is case.local.hydrogen_applicability_state
        )
    if case.local.hydrogen_coverage_state is not None:
        assert (
            atom_scope_observation.hydrogen_coverage_state
            is case.local.hydrogen_coverage_state
        )
    if case.local.clash_state is not None:
        assert atom_scope_observation.clash_state is case.local.clash_state
    if case.local.continuous_relaxation_ready is not None:
        assert (
            READINESS.assess_atom_scope_facts(atom_scope_facts).is_ready()
            is case.local.continuous_relaxation_ready
        )

    for topology_expectation in case.local.topology_expectations:
        assert (
            atom_scope_observation.topology_availability.state_for(
                topology_expectation.residue_id,
                aspect=topology_expectation.aspect,
            )
            is topology_expectation.state
        )

    if case.local.discrete_preparation_applicable is not None:
        assert (
            DiscretePreRefinementCorrectionTransformer(component_library).is_applicable(
                ProteinTransformationContext.from_snapshot_atom_input(
                    snapshot,
                    atom_input,
                )
            )
            is case.local.discrete_preparation_applicable
        )
    if case.local.discrete_seeding_applicable is not None:
        assert (
            BranchedSidechainSeedTransformer(component_library).is_applicable(
                ProteinTransformationContext.from_snapshot_atom_input(
                    snapshot,
                    atom_input,
                )
            )
            is case.local.discrete_seeding_applicable
        )
