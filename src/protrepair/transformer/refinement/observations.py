"""The local and whole-structure checks requested for a refinement pose."""

from dataclasses import dataclass

from protrepair.chemistry.component.library import ComponentLibrary
from protrepair.chemistry.restraint.library import RestraintLibrary
from protrepair.diagnostics.clashes import (
    ClashDetectionBasis,
    ClashPolicy,
    prepare_clash_detection_basis,
)
from protrepair.diagnostics.geometry import HeavyGeometryReport, detect_heavy_geometry
from protrepair.diagnostics.junction_geometry import (
    FocusedContacts,
    assess_focused_contacts,
)
from protrepair.diagnostics.near_covalent import NearCovalentContactPolicy
from protrepair.diagnostics.parser_readability import (
    RDKitNoConectSanitizeReadabilityMetrics,
    measure_rdkit_no_conect_sanitize_readability_metrics,
)
from protrepair.diagnostics.stereochemistry import (
    StereochemistryReport,
    detect_sidechain_stereochemistry,
)
from protrepair.io.pdb_projection import RDKitNoConectPDBBlockProjector
from protrepair.scope import (
    AtomSetScope,
    ResidueSetScope,
    Scope,
    coarsen_atom_scope_to_residue_scope,
)
from protrepair.state.bonded_geometry import FocusedBondedGeometry
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.labels import ResidueId

# Contact coverage is independent of the executing force-field model.
DEFAULT_REFINEMENT_CLASH_POLICY = ClashPolicy(include_ligands=True)


def refinement_focus_residue_ids(selected_scope: Scope) -> tuple[ResidueId, ...]:
    """Identify the residues touched by a local refinement selection.

    Parameters
    ----------
    selected_scope : Scope
        Movable atoms or residues for this proposal.

    Returns
    -------
    tuple of ResidueId
        Residues for local checks and rejection attribution.

    Raises
    ------
    TypeError
        The selection is neither a residue set nor an atom set.
    """
    if isinstance(selected_scope, ResidueSetScope):
        return selected_scope.residue_ids

    if isinstance(selected_scope, AtomSetScope):
        return coarsen_atom_scope_to_residue_scope(selected_scope).residue_ids

    raise TypeError(
        "refinement acceptance requires one residue- or atom-set scope, "
        f"got {selected_scope.kind.value}"
    )


@dataclass(frozen=True, slots=True)
class RefinementObservations:
    """Evidence from one pose before any adoption decision.

    Parameters
    ----------
    contacts : FocusedContacts
        Junctions, steric hits and near-covalent search in the intact pocket.
    geometry : HeavyGeometryReport
        Local restraint-backed and fallback findings.
    stereochemistry : StereochemistryReport
        Side-chain configuration checks for the same residues.
    parser : RDKitNoConectSanitizeReadabilityMetrics
        Whole non-water structure, including an unobserved sanitize result.
    """

    contacts: FocusedContacts
    geometry: HeavyGeometryReport
    stereochemistry: StereochemistryReport
    parser: RDKitNoConectSanitizeReadabilityMetrics


@dataclass(frozen=True, slots=True, kw_only=True)
class RefinementObservationQuery:
    """Bind the same checks to a proposal's fallback and trial poses.

    Parameters
    ----------
    focus_residue_ids : frozenset of ResidueId
        Local geometry and stereo scope. Either endpoint selects a contact.
    component_library : ComponentLibrary
        Chemistry shared by all four checks.
    restraint_library : RestraintLibrary
        Reference values for bonded geometry.
    clash_basis : ClashDetectionBasis or None
        Prepared chemistry and pair policy. By default include ligands.
    pdb_block_projector : RDKitNoConectPDBBlockProjector or None
        Reusable projection for the whole-structure parser check.
    """

    focus_residue_ids: frozenset[ResidueId]
    component_library: ComponentLibrary
    restraint_library: RestraintLibrary
    clash_basis: ClashDetectionBasis | None = None
    pdb_block_projector: RDKitNoConectPDBBlockProjector | None = None

    def observe(
        self,
        structure: ProteinStructure,
        *,
        bonded_geometry: FocusedBondedGeometry | None = None,
    ) -> RefinementObservations:
        """Measure the current pose under its active backbone binding.

        Parameters
        ----------
        structure : ProteinStructure
            Pose with its full contact environment.
        bonded_geometry : FocusedBondedGeometry or None
            Reuse a bonded goal's report only for the same pose, focus,
            libraries and backbone binding.

        Returns
        -------
        RefinementObservations
            Local reports and whole-structure parser evidence.

        Raises
        ------
        ValueError
            The supplied contact basis is incompatible with this query or pose.
        """
        basis = self.clash_basis
        if basis is None:
            basis = prepare_clash_detection_basis(
                structure,
                component_library=self.component_library,
                policy=DEFAULT_REFINEMENT_CLASH_POLICY,
            )
        contacts = assess_focused_contacts(
            structure,
            component_library=self.component_library,
            focus_residue_ids=self.focus_residue_ids,
            clash_basis=basis,
            proximity=NearCovalentContactPolicy(),
        )

        geometry = (
            bonded_geometry.focused_report(
                structure,
                residue_ids=self.focus_residue_ids,
                component_library=self.component_library,
                restraint_library=self.restraint_library,
            )
            if bonded_geometry is not None
            else None
        )
        if geometry is None:
            geometry = detect_heavy_geometry(
                structure,
                component_library=self.component_library,
                restraint_library=self.restraint_library,
                residue_ids=self.focus_residue_ids,
            )

        return RefinementObservations(
            contacts=contacts,
            geometry=geometry,
            stereochemistry=detect_sidechain_stereochemistry(
                structure,
                component_library=self.component_library,
                residue_ids=self.focus_residue_ids,
            ),
            parser=measure_rdkit_no_conect_sanitize_readability_metrics(
                structure.without_waters(),
                component_library=self.component_library,
                pdb_block_projector=self.pdb_block_projector,
            ),
        )
