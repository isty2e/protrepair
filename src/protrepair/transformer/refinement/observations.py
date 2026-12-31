"""The local and whole-structure checks requested for a refinement pose."""

from dataclasses import dataclass, field
from enum import Enum

from protrepair.chemistry.component.library import ComponentLibrary
from protrepair.chemistry.microstate.context import PolymerChemistryBindings
from protrepair.chemistry.restraint.library import RestraintLibrary
from protrepair.chemistry.restraint.template import (
    AngleRestraintTarget,
    BondRestraintTarget,
)
from protrepair.diagnostics.clashes import (
    ClashDetectionBasis,
    ClashDetectionContext,
    ClashPolicy,
    ClashPoseSeries,
    prepare_clash_detection_basis,
    prepare_clash_detection_context,
)
from protrepair.diagnostics.geometry import (
    HeavyGeometryReport,
    ResidueReferenceCoverage,
    assess_heavy_geometry,
    bond_angle_degrees,
    detect_heavy_geometry,
)
from protrepair.diagnostics.junction_geometry import (
    AtomPair,
    FocusedContacts,
    assess_focused_contacts,
    contact_overlaps_by_pair,
)
from protrepair.diagnostics.near_covalent import NearCovalentContactPolicy
from protrepair.diagnostics.parser_readability import (
    RDKitNoConectSanitizeReadabilityMetrics,
    measure_rdkit_no_conect_sanitize_readability_metrics,
)
from protrepair.diagnostics.stereochemistry import (
    StereochemistryReport,
    TetrahedralCenterReport,
    assess_standard_alpha_carbon_chirality,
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
from protrepair.structure.constitution import ResidueRole
from protrepair.structure.labels import AtomRef, ResidueId

# Contact coverage is independent of the executing force-field model.
ALL_ATOM_CONTACTS = ClashPolicy(include_hydrogen_hydrogen=True, include_ligands=True)


class MeasurementGap(Enum):
    """Why a pose cannot supply a value for a geometry term."""

    DIFFERENT_SITE = "no matching residue"
    MISSING_ATOM = "missing atom"
    UNAVAILABLE = "unavailable coordinates"
    UNDEFINED = "undefined angle"


@dataclass(frozen=True, slots=True)
class ContactGeometry:
    """Separation and independent reasons to withhold it for one pair.

    Parameters
    ----------
    missing, unavailable, placeholders : frozenset of AtomRef
        Absent sites, unusable coordinates and explicit comparison exclusions.
        The same site can have more than one exclusion.
    distance : float or None
        Separation in angstroms only when both positions are usable. A
        distance alone does not establish eligibility for the clash test.
    """

    missing: frozenset[AtomRef]
    unavailable: frozenset[AtomRef]
    placeholders: frozenset[AtomRef]
    distance: float | None


@dataclass(frozen=True, slots=True)
class ProductEvidence:
    """Whole-product evidence independent of the proposal's ranking scope.

    Parameters
    ----------
    geometry, coverage : HeavyGeometryReport, tuple of ResidueReferenceCoverage or None
        Heavy outliers and the bound references, including which terms
        were measured. None means verified motion checked coverage separately.
    violations, assessed : frozenset of AtomRef
        Violating and all assessed tetrahedral centers, including alpha carbons.
    overlaps : dict
        Clash depths by atom pair, including H-H contacts.
    unavailable : frozenset of AtomRef
        Sites excluded because coordinates were unavailable.
    pose : ProteinStructure
        The measured snapshot. A trial can expose a term absent from its
        parent's sparse outlier report.
    placeholders : frozenset of AtomRef
        H/D/T explicitly excluded from this pose's contact comparison.
    """

    geometry: HeavyGeometryReport
    coverage: tuple[ResidueReferenceCoverage, ...] | None
    violations: frozenset[AtomRef]
    assessed: frozenset[AtomRef]
    overlaps: dict[AtomPair, float]
    unavailable: frozenset[AtomRef]
    pose: ProteinStructure = field(kw_only=True, repr=False)
    placeholders: frozenset[AtomRef] = field(kw_only=True, default=frozenset())

    def contact_geometry(self, pair: AtomPair) -> ContactGeometry:
        """Read the endpoints only when the caller needs more than hit depth.

        Parameters
        ----------
        pair : AtomPair
            Pair reported on either pose.

        Returns
        -------
        ContactGeometry
            Per-endpoint gaps and the usable separation on this snapshot.
        """
        graph = self.pose.constitution
        missing = frozenset(
            ref for ref in pair if graph.resolve_atom_index(ref) is None
        )
        unavailable = self.unavailable.intersection(pair)
        placeholders = self.placeholders.intersection(pair)
        distance = None
        if not (missing or unavailable or placeholders):
            left, right = (
                self.pose.geometry.atom_geometry(graph.atom_index(ref)) for ref in pair
            )
            distance = left.distance_to(right)
        return ContactGeometry(missing, unavailable, placeholders, distance)

    def measure_term(
        self,
        residue_id: ResidueId,
        component_id: str,
        names: tuple[str, str] | tuple[str, str, str],
    ) -> float | MeasurementGap:
        """Read the same distance or angle without applying the trial's limits.

        Parameters
        ----------
        residue_id, component_id : ResidueId, str
            Polymer occurrence on the other pose.
        names : tuple of str
            Bond endpoints, or an angle with its center in the middle.

        Returns
        -------
        float or MeasurementGap
            Distance in angstroms or angle in degrees, or the reason the
            measurement cannot be made with this snapshot's available sites.
        """
        graph = self.pose.constitution
        residue = graph.residue_or_ligand(residue_id)
        if (
            residue is None
            or residue.component_id != component_id
            or graph.role_at(graph.residue_index(residue_id)) is not ResidueRole.POLYMER
        ):
            return MeasurementGap.DIFFERENT_SITE
        if not all(residue.has_atom_site(name) for name in names):
            return MeasurementGap.MISSING_ATOM
        if any(AtomRef(residue_id, name) in self.unavailable for name in names):
            return MeasurementGap.UNAVAILABLE
        geometry = self.pose.residue_geometry(graph.residue_index(residue_id))
        if len(names) == 2:
            left, right = names
            return geometry.atom_geometry(left).distance_to(
                geometry.atom_geometry(right)
            )
        left, center, right = names
        angle = bond_angle_degrees(
            geometry,
            atom_name_1=left,
            center_atom_name=center,
            atom_name_2=right,
        )
        return MeasurementGap.UNDEFINED if angle is None else angle

    def bound_targets(
        self,
        residue_id: ResidueId,
        component_id: str,
        names: tuple[str, str] | tuple[str, str, str],
    ) -> frozenset[BondRestraintTarget | AngleRestraintTarget] | None:
        """Look up bound references even if a required atom was missing.

        Parameters
        ----------
        residue_id, component_id : ResidueId, str
            Residue and component of the term on the other pose.
        names : tuple of str
            Bond endpoints, or an angle with its center in the middle.

        Returns
        -------
        frozenset of BondRestraintTarget or AngleRestraintTarget, or None
            Empty when the coverage records contain no matching target,
            including when the residue has no coverage row. None when
            the caller checked coverage separately.
        """
        if self.coverage is None:
            return None
        for row in self.coverage:
            if row.residue_id != residue_id or row.component_id != component_id:
                continue
            if len(names) == 2:
                bond = row.reference.bond_target(*names)
                return frozenset() if bond is None else frozenset((bond,))
            left, center, right = names
            return frozenset(
                target
                for target in row.reference.angle_targets_for_center(center)
                if target.matches(
                    atom_name_1=left,
                    center_atom_name=center,
                    atom_name_2=right,
                )
            )
        return frozenset()

    @classmethod
    def observe(
        cls,
        structure: ProteinStructure,
        library: ComponentLibrary,
        references: RestraintLibrary,
        *,
        placeholders: frozenset[AtomRef] = frozenset(),
    ) -> "ProductEvidence":
        """Measure a product without crediting contacts with placeholder coordinates.

        Parameters
        ----------
        structure : ProteinStructure
            Parent or fully assembled trial.
        library, references : ComponentLibrary, RestraintLibrary
            Definitions shared by both poses.
        placeholders : frozenset of AtomRef
            Unplaced input H/D/T before branch preparation.

        Returns
        -------
        ProductEvidence
            Term and contact observations in occurrence space.
        """
        context = prepare_clash_detection_context(
            structure, component_library=library, policy=ALL_ATOM_CONTACTS
        )
        return _MeasuredPose.measure(structure, library, references, context).evidence(
            None, placeholders
        )

    @classmethod
    def for_verified_motion(
        cls,
        pose: ProteinStructure,
        scope: frozenset[ResidueId],
        observations: "RefinementObservations",
    ) -> "ProductEvidence":
        """Reuse a bonded repair's checks after verifying motion and reference coverage.

        Parameters
        ----------
        pose : ProteinStructure
            Structure checked by the bonded repair action.
        scope : frozenset of ResidueId
            All residues that can differ between the two poses.
        observations : RefinementObservations
            Geometry and all-atom contact search for this pose and scope.

        Returns
        -------
        ProductEvidence
            Affected terms only. The action already compares assessed references.

        Raises
        ------
        ValueError
            Search policy omitted required atom pairs.
        """
        contacts = observations.contacts.steric
        if contacts.policy != ALL_ATOM_CONTACTS:
            raise ValueError("bonded repair requires all-atom contact evidence")
        violations, assessed = _stereo_centers(
            (
                assess_standard_alpha_carbon_chirality(pose, residue_ids=scope),
                observations.stereochemistry,
            )
        )
        return cls(
            observations.geometry,
            None,
            violations,
            assessed,
            contacts.overlaps_by_pair(),
            contacts.unavailable,
            pose=pose,
        )


@dataclass(frozen=True, slots=True)
class _MeasuredPose:
    """Full geometry and bound sites, before choosing any contact pairs."""

    pose: ProteinStructure
    context: ClashDetectionContext
    geometry: HeavyGeometryReport
    coverage: tuple[ResidueReferenceCoverage, ...]
    violations: frozenset[AtomRef]
    assessed: frozenset[AtomRef]

    @classmethod
    def measure(
        cls,
        structure: ProteinStructure,
        library: ComponentLibrary,
        references: RestraintLibrary,
        context: ClashDetectionContext,
    ) -> "_MeasuredPose":
        geometry, coverage = assess_heavy_geometry(
            structure, component_library=library, restraint_library=references
        )
        violations, assessed = _stereo_centers(
            (
                assess_standard_alpha_carbon_chirality(structure),
                detect_sidechain_stereochemistry(structure, component_library=library),
            )
        )
        return cls(structure, context, geometry, coverage, violations, assessed)

    def evidence(
        self,
        affected: frozenset[ResidueId] | None,
        placeholders: frozenset[AtomRef] = frozenset(),
    ) -> ProductEvidence:
        overlaps = contact_overlaps_by_pair(
            self.context.detect_clashes(focus_residue_ids=affected).clashes
        )
        if placeholders:
            overlaps = {k: v for k, v in overlaps.items() if placeholders.isdisjoint(k)}
        return ProductEvidence(
            self.geometry,
            self.coverage,
            self.violations,
            self.assessed,
            overlaps,
            self.context.unavailable,
            pose=self.pose,
            placeholders=placeholders,
        )


class CoordinateTrialSeries:
    """Compare coordinate trials against one parent under the current bindings.

    Create a series for one refinement request. Its libraries and contact
    basis stay fixed, even when individual proposals select different atoms.

    Parameters
    ----------
    parent : ProteinStructure
        Checked fallback shared by the trials.
    query : RefinementObservationQuery
        Libraries and contact basis for this scan. The ranking focus does
        not restrict the product checks.
    """

    def __init__(
        self, parent: ProteinStructure, query: "RefinementObservationQuery"
    ) -> None:
        self._parent = parent
        self._query = query
        self._reference: tuple[ClashPoseSeries, _MeasuredPose] | None = None
        self._bindings = PolymerChemistryBindings()

    def matches(self, parent: ProteinStructure) -> bool:
        """Check whether a proposal in this request can use the stored parent.

        Parameters
        ----------
        parent : ProteinStructure
            Fallback for the next proposal in the same request.

        Returns
        -------
        bool
            True for the original object under the original run bindings.
            This check does not compare libraries or contact bases across requests.
        """
        return self._parent is parent and self._bindings.is_current()

    def compare(
        self, trial: ProteinStructure
    ) -> tuple[ProductEvidence, ProductEvidence]:
        """Measure both sides on the contact domain of this particular move.

        If the active chemistry bindings have changed, measure both poses
        afresh and leave this series bound to its original context.

        Parameters
        ----------
        trial : ProteinStructure
            A new pose of the parent's molecular graph.

        Returns
        -------
        tuple of ProductEvidence
            Parent and trial findings, including newly unavailable sites.

        Raises
        ------
        ValueError
            The contact basis is incompatible with a pose or library.
        """
        if not self._bindings.is_current():
            return CoordinateTrialSeries(self._parent, self._query).compare(trial)

        query = self._query
        library = query.component_library
        references = query.restraint_library

        def bind(pose: ProteinStructure) -> ClashDetectionContext:
            return series.bind_context(
                pose,
                component_library=library,
                candidate_cell_size_angstrom=series.candidate_cell_size_angstrom,
            )

        if self._reference is None:
            basis = query.clash_basis
            if basis is None or basis.policy != ALL_ATOM_CONTACTS:
                basis = prepare_clash_detection_basis(
                    self._parent, component_library=library, policy=ALL_ATOM_CONTACTS
                )
            series = ClashPoseSeries(basis)
            left, right = bind(self._parent), bind(trial)
            parent = _MeasuredPose.measure(self._parent, library, references, left)
        else:
            series, parent = self._reference
            left, right = parent.context, bind(trial)

        # A moved donor can change an exemption at two stationary endpoints.
        # The series shares sites only for identical residue bindings.
        affected = None
        if left.unavailable == right.unavailable:
            affected = frozenset(
                a.residue_id
                for a, b in zip(left.atom_sites, right.atom_sites, strict=True)
                if a is not b
            )
        before = parent.evidence(affected)
        after = _MeasuredPose.measure(trial, library, references, right).evidence(
            affected
        )
        self._reference = series, parent
        return before, after


def _stereo_centers(
    stereo: tuple[TetrahedralCenterReport, ...],
) -> tuple[frozenset[AtomRef], frozenset[AtomRef]]:
    violations = frozenset(
        AtomRef(v.residue_id, v.center_atom_name)
        for report in stereo
        for v in report.violations
    )
    assessed = violations.union(*(report.consistent_centers for report in stereo))
    return violations, assessed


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
                policy=ALL_ATOM_CONTACTS,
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
