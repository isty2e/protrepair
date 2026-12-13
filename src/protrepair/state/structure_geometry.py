"""Intrinsic geometry facts for canonical structures."""

from dataclasses import dataclass, field

from protrepair.chemistry import ComponentLibrary, build_default_component_library
from protrepair.diagnostics import ClashPolicy, detect_sidechain_stereochemistry
from protrepair.diagnostics.clashes import detect_clashes
from protrepair.state.structure_axes import (
    ClashObservationMode,
    ClashPresenceState,
    HydrogenCoverageState,
    OrientationCorrectionEligibilityState,
    StereochemistryState,
)
from protrepair.state.structure_clash_observation import (
    active_chemistry_readiness_facts,
    clash_state_from_count,
    heavy_heavy_clashes,
    protein_self_clashes,
)
from protrepair.state.structure_observation_rules import (
    stereochemistry_state_from_report,
)
from protrepair.state.structure_readiness import (
    StructureChemistryReadinessFacts,
)
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.backbone_availability import unresolved_backbone
from protrepair.structure.labels import ResidueId


@dataclass(frozen=True, slots=True)
class StructureIntrinsicGeometryFacts:
    """Whole-structure intrinsic geometry without ligand-aware axes.

    The stereochemistry state covers every declared side-chain center.
    Candidate IDs identify residues with a measured violation and no unresolved
    backbone placement on this branch. A candidate can still fail correction.
    """

    carrier: ProteinStructure
    protein_self_clash_state: ClashPresenceState
    protein_self_clash_count: int
    protein_self_clash_observation_mode: ClashObservationMode
    observed_heavy_atom_self_clash_count: int
    observed_hydrogen_inclusive_self_clash_count: int | None
    orientation_correction_eligibility_state: OrientationCorrectionEligibilityState
    stereochemistry_state: StereochemistryState
    stereochemistry_candidate_ids: tuple[ResidueId, ...] = field(
        default=(), kw_only=True
    )

    @classmethod
    def from_structure(
        cls,
        structure: ProteinStructure,
        *,
        component_library: ComponentLibrary | None = None,
        chemistry_readiness_facts: "StructureChemistryReadinessFacts | None" = None,
        orientation_correction_eligibility_state: (
            OrientationCorrectionEligibilityState
        ) = OrientationCorrectionEligibilityState.NOT_ELIGIBLE,
    ) -> "StructureIntrinsicGeometryFacts":
        """Derive intrinsic geometry truth from one canonical structure."""
        measurements = IntrinsicGeometryMeasurements.from_structure(
            structure,
            component_library=component_library,
            chemistry_readiness_facts=chemistry_readiness_facts,
        )
        return cls.from_measurements(
            measurements, orientation_correction_eligibility_state
        )

    @classmethod
    def from_measurements(
        cls,
        measurements: "IntrinsicGeometryMeasurements",
        eligibility: OrientationCorrectionEligibilityState,
    ) -> "StructureIntrinsicGeometryFacts":
        """Combine actual geometry with the caller's orientation assessment.

        Parameters
        ----------
        measurements : IntrinsicGeometryMeasurements
            Clashes and stereochemistry on the original pose.
        eligibility : OrientationCorrectionEligibilityState
            Discrete rotation eligibility for that same pose.

        Returns
        -------
        StructureIntrinsicGeometryFacts
            The joint assessment without repeating the geometry checks.
        """
        count = measurements.protein_self_clash_count
        inclusive = measurements.observed_hydrogen_inclusive_self_clash_count
        return cls(
            carrier=measurements.carrier,
            protein_self_clash_state=clash_state_from_count(count),
            protein_self_clash_count=count,
            protein_self_clash_observation_mode=(
                ClashObservationMode.HEAVY_ATOM_LOWER_BOUND
                if inclusive is None
                else ClashObservationMode.ALL_ATOM_COMPLETE
            ),
            observed_heavy_atom_self_clash_count=(
                measurements.observed_heavy_atom_self_clash_count
            ),
            observed_hydrogen_inclusive_self_clash_count=inclusive,
            orientation_correction_eligibility_state=eligibility,
            stereochemistry_state=measurements.stereochemistry_state,
            stereochemistry_candidate_ids=measurements.stereochemistry_candidate_ids,
        )


@dataclass(frozen=True, slots=True)
class IntrinsicGeometryMeasurements:
    """Measurements of the current pose, independent of possible rotations."""

    carrier: ProteinStructure
    observed_heavy_atom_self_clash_count: int
    observed_hydrogen_inclusive_self_clash_count: int | None
    stereochemistry_state: StereochemistryState
    stereochemistry_candidate_ids: tuple[ResidueId, ...]

    @property
    def protein_self_clash_count(self) -> int:
        inclusive = self.observed_hydrogen_inclusive_self_clash_count
        return (
            self.observed_heavy_atom_self_clash_count
            if inclusive is None
            else inclusive
        )

    @classmethod
    def from_structure(
        cls,
        structure: ProteinStructure,
        *,
        component_library: ComponentLibrary | None,
        chemistry_readiness_facts: StructureChemistryReadinessFacts | None,
    ) -> "IntrinsicGeometryMeasurements":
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
        include_hydrogens = (
            active_chemistry_facts.hydrogen_coverage_state
            is HydrogenCoverageState.COMPLETE
        )
        clashes = protein_self_clashes(
            detect_clashes(
                structure,
                component_library=library,
                policy=ClashPolicy(
                    include_hydrogens=include_hydrogens, include_ligands=False
                ),
            ).clashes
        )
        heavy = (
            heavy_heavy_clashes(structure, clashes) if include_hydrogens else clashes
        )

        stereo = detect_sidechain_stereochemistry(structure, component_library=library)
        violated_ids = {violation.residue_id for violation in stereo.violations}

        return cls(
            carrier=structure,
            observed_heavy_atom_self_clash_count=len(heavy),
            observed_hydrogen_inclusive_self_clash_count=(
                len(clashes) if include_hydrogens else None
            ),
            stereochemistry_state=stereochemistry_state_from_report(stereo),
            stereochemistry_candidate_ids=tuple(
                rid
                for rid in sorted(violated_ids)
                if not unresolved_backbone(structure, rid)
            ),
        )


__all__ = ["StructureIntrinsicGeometryFacts"]
