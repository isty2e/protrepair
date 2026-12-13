"""Decision-owned intrinsic geometry facts with action eligibility overlays."""

from dataclasses import InitVar, dataclass, field

from protrepair.chemistry import ComponentLibrary, build_default_component_library
from protrepair.chemistry.microstate.context import PolymerChemistryBindings
from protrepair.diagnostics.clashes import (
    ClashPoseSeries,
    prepare_clash_detection_basis,
)
from protrepair.scope import ResidueSetScope
from protrepair.state import (
    OrientationCorrectionEligibilityState,
    StructureChemistryReadinessFacts,
    StructureIntrinsicGeometryFacts,
)
from protrepair.state.structure_geometry import IntrinsicGeometryMeasurements
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.labels import ResidueId
from protrepair.structure.snapshot import ProteinStructureSnapshot
from protrepair.transformer.atom_input import AtomInput, AtomInputBasis
from protrepair.transformer.discrete.axis_rotation import (
    select_best_discrete_correction_candidate,
    snapshot_has_applicable_axis_rotation_correction,
)


@dataclass(frozen=True, slots=True)
class PlanningIntrinsicGeometry:
    """Measure the actual structure now and evaluate hypothetical rotations on demand."""

    carrier: ProteinStructure
    component_library: ComponentLibrary = field(repr=False)
    chemistry_readiness_facts: InitVar[StructureChemistryReadinessFacts]
    _bindings: PolymerChemistryBindings = field(
        init=False, default_factory=PolymerChemistryBindings, repr=False
    )
    _measured: IntrinsicGeometryMeasurements = field(init=False, repr=False)
    _resolved: StructureIntrinsicGeometryFacts | None = field(
        init=False, default=None, compare=False, repr=False
    )

    def __post_init__(
        self, chemistry_readiness_facts: StructureChemistryReadinessFacts
    ) -> None:
        measured = IntrinsicGeometryMeasurements.from_structure(
            self.carrier,
            component_library=self.component_library,
            chemistry_readiness_facts=chemistry_readiness_facts,
        )
        object.__setattr__(self, "_measured", measured)

    @property
    def stereochemistry_candidate_ids(self) -> tuple[ResidueId, ...]:
        return self._measured.stereochemistry_candidate_ids

    @property
    def protein_self_clash_count(self) -> int:
        return self._measured.protein_self_clash_count

    @property
    def facts(self) -> StructureIntrinsicGeometryFacts:
        """Return full facts only after the orientation search has succeeded."""
        resolved = self._resolved
        if resolved is None:
            with self._bindings.activate():
                eligibility = derive_orientation_correction_eligibility_state(
                    self.carrier, component_library=self.component_library
                )
            resolved = StructureIntrinsicGeometryFacts.from_measurements(
                self._measured, eligibility
            )
            object.__setattr__(self, "_resolved", resolved)
        return resolved


def derive_structure_intrinsic_geometry_facts(
    structure: ProteinStructure,
    *,
    component_library: ComponentLibrary | None = None,
    chemistry_readiness_facts: StructureChemistryReadinessFacts | None = None,
) -> StructureIntrinsicGeometryFacts:
    """Derive intrinsic geometry facts plus correction-action eligibility."""

    active_component_library = (
        build_default_component_library()
        if component_library is None
        else component_library
    )
    return StructureIntrinsicGeometryFacts.from_structure(
        structure,
        component_library=active_component_library,
        chemistry_readiness_facts=chemistry_readiness_facts,
        orientation_correction_eligibility_state=(
            derive_orientation_correction_eligibility_state(
                structure,
                component_library=active_component_library,
            )
        ),
    )


def derive_orientation_correction_eligibility_state(
    structure: ProteinStructure,
    *,
    component_library: ComponentLibrary,
) -> OrientationCorrectionEligibilityState:
    """Return whether one structure admits a discrete orientation correction."""

    snapshot = ProteinStructureSnapshot.from_structure(structure)
    poses: ClashPoseSeries | None = None
    for residue in structure.constitution.iter_residues(include_ligands=False):
        atom_input = AtomInput(
            atom_indices=structure.constitution.atom_indices_for_residue(
                residue.residue_id
            ),
            basis=AtomInputBasis.RESIDUEWISE,
            selected_scope=ResidueSetScope(residue_ids=(residue.residue_id,)),
        )
        if not snapshot_has_applicable_axis_rotation_correction(
            snapshot, atom_input, component_library
        ):
            continue

        if poses is None:
            poses = ClashPoseSeries(
                prepare_clash_detection_basis(
                    structure, component_library=component_library
                )
            )

        if (
            select_best_discrete_correction_candidate(
                snapshot=snapshot,
                atom_input=atom_input,
                structure=structure,
                residue_id=residue.residue_id,
                component_library=component_library,
                clash_basis=poses,
            )
            is not None
        ):
            return OrientationCorrectionEligibilityState.ELIGIBLE

    return OrientationCorrectionEligibilityState.NOT_ELIGIBLE
