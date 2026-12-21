"""Default workflow action capability declarations."""

from protrepair.scope import ResidueBoundarySide
from protrepair.state import (
    BackboneHeavyAtomCompletenessState,
    BondedGeometryState,
    HydrogenCoverageState,
    OxtPresenceState,
    SidechainHeavyAtomCompletenessState,
)
from protrepair.state.bonded_geometry import BONDED_GEOMETRY_SCOPE_TYPES
from protrepair.workflow.planning.capability import (
    WorkflowActionCapability,
    WorkflowActionDonorRequirement,
    WorkflowActionEffectClass,
    WorkflowActionLocality,
    WorkflowCapabilityDeficitFamily,
    WorkflowGoalDescriptor,
    residue_boundary_goal_descriptor,
    whole_structure_goal_descriptor,
)

HEAVY_ATOM_COMPLETION_CAPABILITY = WorkflowActionCapability(
    reducible_deficit_families=(WorkflowCapabilityDeficitFamily.ATOM_COVERAGE,),
    blocking_deficit_families=(WorkflowCapabilityDeficitFamily.CHEMISTRY_READINESS,),
    effect_class=WorkflowActionEffectClass.AUGMENTS_ABSENCE,
    supported_localities=(WorkflowActionLocality.RESIDUE_SET,),
    supported_goals=(
        whole_structure_goal_descriptor(BackboneHeavyAtomCompletenessState.COMPLETE),
        whole_structure_goal_descriptor(SidechainHeavyAtomCompletenessState.COMPLETE),
    ),
)

DISULFIDE_TOPOLOGY_RESOLUTION_CAPABILITY = WorkflowActionCapability(
    reducible_deficit_families=(WorkflowCapabilityDeficitFamily.TOPOLOGY_RESOLUTION,),
    effect_class=WorkflowActionEffectClass.AUGMENTS_ABSENCE,
    supported_localities=(WorkflowActionLocality.RESIDUE_SET,),
)

DISULFIDE_HYDROGEN_NORMALIZATION_CAPABILITY = WorkflowActionCapability(
    reducible_deficit_families=(
        WorkflowCapabilityDeficitFamily.CHEMISTRY_CONTRADICTION,
    ),
    effect_class=WorkflowActionEffectClass.REMOVES_PRESENT,
    supported_localities=(WorkflowActionLocality.RESIDUE_SET,),
)

SITE_PROTONATION_CAPABILITY = WorkflowActionCapability(
    reducible_deficit_families=(WorkflowCapabilityDeficitFamily.CHEMISTRY_READINESS,),
    effect_class=WorkflowActionEffectClass.REVISES_CHEMISTRY,
    supported_localities=(WorkflowActionLocality.RESIDUE_SET,),
)

PEPTIDE_CAPPING_CAPABILITY = WorkflowActionCapability(
    reducible_deficit_families=(WorkflowCapabilityDeficitFamily.CHEMISTRY_READINESS,),
    effect_class=WorkflowActionEffectClass.AUGMENTS_ABSENCE,
    supported_localities=(WorkflowActionLocality.RESIDUE_SET,),
)

HYDROGEN_COMPLETION_CAPABILITY = WorkflowActionCapability(
    reducible_deficit_families=(WorkflowCapabilityDeficitFamily.CHEMISTRY_READINESS,),
    effect_class=WorkflowActionEffectClass.REVISES_CHEMISTRY,
    supported_localities=(WorkflowActionLocality.RESIDUE_SET,),
    supported_goals=(whole_structure_goal_descriptor(HydrogenCoverageState.COMPLETE),),
)

POLYMER_HYDROGEN_TOPOLOGY_RESOLUTION_CAPABILITY = WorkflowActionCapability(
    reducible_deficit_families=(WorkflowCapabilityDeficitFamily.CHEMISTRY_READINESS,),
    effect_class=WorkflowActionEffectClass.REVISES_CHEMISTRY,
    supported_localities=(WorkflowActionLocality.RESIDUE_SET,),
    supported_goals=(whole_structure_goal_descriptor(HydrogenCoverageState.COMPLETE),),
)

RETAINED_NON_POLYMER_HYDROGEN_COMPLETION_CAPABILITY = WorkflowActionCapability(
    reducible_deficit_families=(WorkflowCapabilityDeficitFamily.CHEMISTRY_READINESS,),
    effect_class=WorkflowActionEffectClass.AUGMENTS_ABSENCE,
    supported_localities=(WorkflowActionLocality.RESIDUE_SET,),
    supported_goals=(whole_structure_goal_descriptor(HydrogenCoverageState.COMPLETE),),
)

RETAINED_NON_POLYMER_TOPOLOGY_RESOLUTION_CAPABILITY = WorkflowActionCapability(
    reducible_deficit_families=(WorkflowCapabilityDeficitFamily.CHEMISTRY_READINESS,),
    effect_class=WorkflowActionEffectClass.REVISES_CHEMISTRY,
    supported_localities=(WorkflowActionLocality.RESIDUE_SET,),
    supported_goals=(whole_structure_goal_descriptor(HydrogenCoverageState.COMPLETE),),
)

TERMINAL_AUGMENTATION_CAPABILITY = WorkflowActionCapability(
    reducible_deficit_families=(WorkflowCapabilityDeficitFamily.CHEMISTRY_READINESS,),
    effect_class=WorkflowActionEffectClass.AUGMENTS_ABSENCE,
    supported_localities=(WorkflowActionLocality.RESIDUE_SET,),
    supported_goals=(
        whole_structure_goal_descriptor(HydrogenCoverageState.COMPLETE),
        residue_boundary_goal_descriptor(
            side=ResidueBoundarySide.C_TERMINUS,
            value=OxtPresenceState.PRESENT,
        ),
    ),
)

EXTERNAL_SPAN_RECONSTRUCTION_CAPABILITY = WorkflowActionCapability(
    reducible_deficit_families=(WorkflowCapabilityDeficitFamily.COVERAGE_GAP,),
    effect_class=WorkflowActionEffectClass.AUGMENTS_ABSENCE,
    supported_localities=(WorkflowActionLocality.RESIDUE_SPAN,),
    donor_requirement=WorkflowActionDonorRequirement.EXTERNAL_DONOR,
)

COMMITTED_PACKING_CAPABILITY = WorkflowActionCapability(
    reducible_deficit_families=(
        WorkflowCapabilityDeficitFamily.INTRINSIC_GEOMETRY,
        WorkflowCapabilityDeficitFamily.PARSER_COMPATIBILITY,
    ),
    effect_class=WorkflowActionEffectClass.REVISES_PRESENT_GEOMETRY,
    supported_localities=(
        WorkflowActionLocality.WHOLE_STRUCTURE,
        WorkflowActionLocality.RESIDUE_SET,
    ),
)

STEREOCHEMISTRY_CORRECTION_CAPABILITY = WorkflowActionCapability(
    reducible_deficit_families=(WorkflowCapabilityDeficitFamily.INTRINSIC_GEOMETRY,),
    effect_class=WorkflowActionEffectClass.REVISES_PRESENT_GEOMETRY,
    supported_localities=(WorkflowActionLocality.RESIDUE_SET,),
)

LOCAL_REFINEMENT_CAPABILITY = WorkflowActionCapability(
    reducible_deficit_families=(
        WorkflowCapabilityDeficitFamily.INTRINSIC_GEOMETRY,
        WorkflowCapabilityDeficitFamily.PARSER_COMPATIBILITY,
        WorkflowCapabilityDeficitFamily.INTERACTION,
    ),
    effect_class=WorkflowActionEffectClass.REVISES_PRESENT_GEOMETRY,
    supported_localities=(
        WorkflowActionLocality.RESIDUE_SET,
        WorkflowActionLocality.LOCAL_SCOPE,
    ),
)

BONDED_GEOMETRY_CAPABILITY = WorkflowActionCapability(
    reducible_deficit_families=(WorkflowCapabilityDeficitFamily.INTRINSIC_GEOMETRY,),
    effect_class=WorkflowActionEffectClass.REVISES_PRESENT_GEOMETRY,
    supported_localities=(WorkflowActionLocality.LOCAL_SCOPE,),
    supported_goals=tuple(
        WorkflowGoalDescriptor(
            scope_type=scope_type,
            state_type=BondedGeometryState,
            allowed_values=(BondedGeometryState.WITHIN_TOLERANCE,),
        )
        for scope_type in BONDED_GEOMETRY_SCOPE_TYPES
    ),
)

BACKBONE_WINDOW_REFINEMENT_CAPABILITY = WorkflowActionCapability(
    reducible_deficit_families=(
        WorkflowCapabilityDeficitFamily.BACKBONE_WINDOW_OPERATOR,
    ),
    effect_class=WorkflowActionEffectClass.REVISES_PRESENT_GEOMETRY,
    supported_localities=(WorkflowActionLocality.RESIDUE_SPAN,),
)
