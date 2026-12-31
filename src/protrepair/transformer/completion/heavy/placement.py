"""Select a residue-local heavy placement after assembling its retained atoms."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, replace
from math import fsum, isfinite

from protrepair.chemistry import ComponentLibrary
from protrepair.chemistry.polar_contacts import PolarContactChemistry
from protrepair.chemistry.restraint.template import BondRestraintTarget
from protrepair.diagnostics.clashes import (
    ClashPolicy,
    detect_clashes_involving_residues,
)
from protrepair.diagnostics.geometry import HeavyGeometryPolicy, assess_heavy_geometry
from protrepair.diagnostics.stereochemistry import (
    assess_residue_stereochemistry,
    assess_standard_alpha_carbon_chirality,
)
from protrepair.errors import UnknownElementRadiusError
from protrepair.structure import AtomRef, ProteinStructure
from protrepair.structure.backbone_availability import current_positions
from protrepair.structure.snapshot import ProteinStructureSnapshot
from protrepair.transformer.completion.atom.outcome import GeometryPlacementOutcome
from protrepair.transformer.completion.fragment_matching import ResidueFragmentMatch
from protrepair.transformer.completion.heavy.hydrogen_fit import (
    hydrogen_guided_placements,
)
from protrepair.transformer.completion.heavy.orphan_fragments import (
    align_orphan_fragment,
    salvageable_orphan_fragments,
)
from protrepair.transformer.completion.policies import OrphanFragmentPolicy
from protrepair.transformer.completion.shared.domain import (
    CompletionResiduePayload,
    ResidueCompletionSite,
)
from protrepair.transformer.completion.shared.peptide_attachment import (
    RetainedHydrogenConstraints,
)
from protrepair.transformer.completion.targets import missing_atoms_for_completion
from protrepair.transformer.refinement.acceptance import (
    SEVERE_RESTRAINT_BACKED_BOND_LENGTH_DEVIATION_ANGSTROM,
)


@dataclass(frozen=True, slots=True)
class _PlacementQuality:
    """Missing atoms, worst excess per diagnostic window and lost fragments."""

    missing_count: int = 0
    length_excess_angstrom: float = 0.0
    angle_excess_degrees: float = 0.0
    unsalvaged_fragments: frozenset[tuple[str, ...]] = frozenset()

    def dominates(self, other: "_PlacementQuality") -> bool:
        """Require a strict improvement without trading one deficit for another."""
        return (
            self != other
            and self.missing_count <= other.missing_count
            and self.length_excess_angstrom <= other.length_excess_angstrom
            and self.angle_excess_degrees <= other.angle_excess_degrees
            and self.unsalvaged_fragments <= other.unsalvaged_fragments
        )


@dataclass(frozen=True, slots=True)
class _AssessedPlacement:
    outcome: GeometryPlacementOutcome
    residue: CompletionResiduePayload
    quality: _PlacementQuality
    squared_source_motion: float

    def improves_on(
        self,
        other: "_AssessedPlacement",
        source: ProteinStructure,
        library: ComponentLibrary,
    ) -> bool:
        """Prefer coverage. Break ties only without extra motion or clashes."""
        if self.quality.missing_count != other.quality.missing_count:
            return self.quality.missing_count < other.quality.missing_count
        if (
            not self.quality.dominates(other.quality)
            or self.squared_source_motion > other.squared_source_motion
        ):
            return False

        try:
            after = _source_clashes(source, self.residue, library)
            if not after:
                return True
            before = _source_clashes(source, other.residue, library)
        except UnknownElementRadiusError:
            return False
        return all(depth <= before.get(pair, 0.0) for pair, depth in after.items())


@dataclass(frozen=True, slots=True)
class _JoinFailure:
    """Only fragments touching this failed term can repair it."""

    atom_names: tuple[str, ...]
    reason: str


def _check_length(
    pair: tuple[str, str],
    observed: float,
    expected: float,
    *,
    fallback_outlier: bool = False,
) -> _JoinFailure | None:
    if not fallback_outlier and (
        abs(observed - expected)
        < SEVERE_RESTRAINT_BACKED_BOND_LENGTH_DEVIATION_ANGSTROM
    ):
        return None
    return _JoinFailure(
        pair, f"{'-'.join(pair)} would be {observed:.3f} A (expected {expected:.3f} A)"
    )


def _check_angle(
    triplet: tuple[str, str, str], observed: float, policy: HeavyGeometryPolicy
) -> _JoinFailure | None:
    if (
        policy.minimum_bond_angle_degrees
        <= observed
        <= policy.maximum_bond_angle_degrees
    ):
        return None
    return _JoinFailure(triplet, f"{'-'.join(triplet)} would be {observed:.1f} degrees")


def _assess_join(
    site: ResidueCompletionSite,
    proposal: GeometryPlacementOutcome,
    residue: CompletionResiduePayload,
    component_library: ComponentLibrary,
    *,
    trial_atoms: frozenset[str],
    motion_references: frozenset[str],
    unsalvaged_fragments: frozenset[tuple[str, ...]],
) -> _AssessedPlacement | _JoinFailure:
    original = site.original_payload
    for name in trial_atoms:
        if not all(map(isfinite, residue.position(name))):
            return _JoinFailure((name,), "non-finite placement coordinates")

    structure = proposal.snapshot.structure
    scope = (residue.residue_id,)
    policy = HeavyGeometryPolicy()
    report, coverage = assess_heavy_geometry(
        structure, component_library=component_library, residue_ids=scope, policy=policy
    )
    # Ungraded terms can rule out a broken join, but have no diagnostic excess to rank.
    for entry in coverage:
        for target, observed in entry.ungraded_measurements:
            left, right = target.atom_name_1, target.atom_name_2
            if isinstance(target, BondRestraintTarget):
                failure = _check_length(
                    (left, right), observed, target.target_distance_angstrom
                )
            else:
                failure = _check_angle(
                    (left, target.center_atom_name, right), observed, policy
                )
            if failure is not None and not trial_atoms.isdisjoint(failure.atom_names):
                return failure

    length_excess = 0.0
    for bond in report.bond_length_outliers:
        pair = (bond.atom_name_1, bond.atom_name_2)
        if trial_atoms.isdisjoint(pair):
            continue
        failure = _check_length(
            pair,
            bond.observed_distance_angstrom,
            bond.expected_distance_angstrom,
            fallback_outlier=not bond.restraint_backed,
        )
        if failure is not None:
            return failure
        length_excess = max(
            length_excess, bond.deviation_angstrom() - bond.tolerance_angstrom
        )

    angle_excess = 0.0
    for angle in report.bond_angle_outliers:
        triplet = (angle.atom_name_1, angle.center_atom_name, angle.atom_name_2)
        if trial_atoms.isdisjoint(triplet):
            continue
        failure = _check_angle(triplet, angle.observed_angle_degrees, policy)
        if failure is not None:
            return failure
        angle_excess = max(angle_excess, angle.deviation_degrees())

    violations = assess_residue_stereochemistry(
        residue.residue_site,
        residue_geometry=residue.residue_geometry,
        template=site.template,
    ).violations
    if "CB" in trial_atoms:
        violations += assess_standard_alpha_carbon_chirality(
            structure, residue_ids=scope
        ).violations
    for center in violations:
        atoms = (center.center_atom_name, *center.ordered_neighbor_atom_names)
        if not trial_atoms.isdisjoint(atoms):
            return _JoinFailure(
                atoms, f"invalid orientation at {center.center_atom_name}"
            )

    missing = missing_atoms_for_completion(residue.residue_site, site.template)
    quality = _PlacementQuality(
        len(missing), length_excess, angle_excess, unsalvaged_fragments
    )
    squared_motion = fsum(
        original.position(name).distance_to(residue.position(name)) ** 2
        for name in trial_atoms.intersection(motion_references)
    )
    return _AssessedPlacement(proposal, residue, quality, squared_motion)


def _source_clashes(
    source: ProteinStructure,
    residue: CompletionResiduePayload,
    library: ComponentLibrary,
) -> dict[frozenset[AtomRef], float]:
    """Compare both poses against the same input, including other chains and ligands."""
    carrier = source.with_updated_residue_facets(
        residue.residue_site,
        residue_geometry=residue.residue_geometry,
        formal_charge_by_atom_name=residue.formal_charge_by_atom_name,
    )
    report = detect_clashes_involving_residues(
        carrier,
        residue_ids=frozenset({residue.residue_id}),
        component_library=library,
        policy=ClashPolicy(include_ligands=True),
    )
    return {
        frozenset(
            (
                AtomRef(pair.left_residue_id, pair.left_atom_name),
                AtomRef(pair.right_residue_id, pair.right_atom_name),
            )
        ): pair.overlap_angstrom
        for pair in report.clashes
    }


def _assess_proposal(
    site: ResidueCompletionSite,
    proposal: GeometryPlacementOutcome,
    placed: CompletionResiduePayload,
    component_library: ComponentLibrary,
    *,
    trial_atoms: frozenset[str],
    motion_references: frozenset[str],
    fragments: tuple[tuple[str, ...], ...],
) -> _AssessedPlacement | _JoinFailure:
    if not fragments:
        return _assess_join(
            site,
            proposal,
            placed,
            component_library,
            trial_atoms=trial_atoms,
            motion_references=motion_references,
            unsalvaged_fragments=frozenset(),
        )

    aligned = {}
    for fragment in fragments:
        atoms = align_orphan_fragment(site.original_payload, placed, fragment)
        if atoms:
            aligned[fragment] = atoms

    # Breadth first: keep as many fragments as possible. A failing term
    # persists in every subset that keeps all its participating fragments.
    eligible = frozenset(fragments)
    pending = deque([frozenset(aligned)])
    seen = set(pending)
    while True:
        retained = pending.popleft()
        outcome = proposal
        residue = placed
        if retained:
            geometry = placed.residue_geometry.with_atom_geometries(
                entry
                for fragment in fragments
                if fragment in retained
                for entry in aligned[fragment]
            )
            residue = replace(placed, residue_geometry=geometry)
            outcome = replace(
                proposal, snapshot=site.replace_residue(proposal.snapshot, residue)
            )

        assessment = _assess_join(
            site,
            outcome,
            residue,
            component_library,
            trial_atoms=trial_atoms,
            motion_references=motion_references,
            unsalvaged_fragments=eligible - retained,
        )
        if isinstance(assessment, _AssessedPlacement):
            return assessment

        failed_atoms = frozenset(assessment.atom_names)
        for fragment in reversed(fragments):
            if fragment not in retained or failed_atoms.isdisjoint(fragment):
                continue
            subset = retained - {fragment}
            if subset not in seen:
                pending.append(subset)
                seen.add(subset)

        if not pending:
            return assessment


def _assemble_placement(
    original: CompletionResiduePayload,
    trial: CompletionResiduePayload,
    targets: tuple[str, ...],
) -> CompletionResiduePayload:
    """Publish trial coordinates onto the current residue, never the trial inventory."""
    result = original
    for name in targets:
        if not trial.has_atom(name):
            continue
        if original.has_atom(name):
            geometry = original.atom_geometry(name).with_position(trial.position(name))
        else:
            geometry = trial.atom_geometry(name)
        result = result.with_atom_payload(
            trial.atom_site(name),
            atom_geometry=geometry,
            formal_charge=original.formal_charge(name),
        )
    return result.reordered(trial.atom_names())


def _fit_branch(
    site: ResidueCompletionSite,
    seed: _AssessedPlacement,
    constraints: RetainedHydrogenConstraints,
    source: ProteinStructure,
    library: ComponentLibrary,
) -> _AssessedPlacement | None:
    if not constraints.trial_atoms.isdisjoint(site.original_payload.atom_names()):
        return None
    if not all(
        frame.has_only_local_single_bonds(source, seed.residue)
        for frame in constraints.frames
    ):
        return None
    for alternative in hydrogen_guided_placements(
        site.template, seed.residue, constraints
    ):
        conflict = constraints.conflict(alternative)
        if conflict is not None:
            continue
        outcome = replace(
            seed.outcome,
            snapshot=site.replace_residue(seed.outcome.snapshot, alternative),
        )
        checked = _assess_join(
            site,
            outcome,
            alternative,
            library,
            trial_atoms=constraints.trial_atoms,
            motion_references=frozenset(),
            unsalvaged_fragments=seed.quality.unsalvaged_fragments,
        )
        if isinstance(checked, _JoinFailure):
            continue
        try:
            clashes = _source_clashes(source, alternative, library)
        except UnknownElementRadiusError:
            return None
        if not any(
            atom.residue_id == alternative.residue_id
            and atom.atom_name in constraints.trial_atoms
            for pair in clashes
            for atom in pair
        ):
            return checked
    return None


def select_heavy_placement(
    site: ResidueCompletionSite,
    proposals: Iterable[GeometryPlacementOutcome],
    *,
    original: ProteinStructureSnapshot,
    source: ProteinStructure,
    fragment_match: ResidueFragmentMatch,
    target_atom_names: tuple[str, ...],
    pruned: bool,
    orphan_fragment_policy: OrphanFragmentPolicy,
    component_library: ComponentLibrary,
    fixed_hydrogens: bool = True,
) -> GeometryPlacementOutcome | None:
    """Choose a usable assembly or restore the unpruned residue on refusal.

    Parameters
    ----------
    site : ResidueCompletionSite
        Occurrence and its original atoms.
    proposals : iterable of GeometryPlacementOutcome
        Independent trials, in tie-break order.
    original : ProteinStructureSnapshot
        Carrier before pruning this residue.
    source : ProteinStructure
        Full stage input for comparing contacts between feasible placements.
    fragment_match : ResidueFragmentMatch
        Connected fragments and missing atoms on that carrier.
    target_atom_names : tuple of str
        Missing atoms after pruning, including any fragments to reattach.
    pruned : bool
        Whether incomplete placement would lose part of a source fragment.
    orphan_fragment_policy : OrphanFragmentPolicy
        Authority to reattach an orphan after placement.
    component_library : ComponentLibrary
        Definitions used to interpret the assembled bonds and angles.
    fixed_hydrogens : bool
        Whether this is the final H pose. Joint H preparation checks its own output.

    Returns
    -------
    GeometryPlacementOutcome or None
        Selected or skipped placement, or None for unsupported construction.
    """
    fragments = salvageable_orphan_fragments(
        fragment_match, orphan_fragment_policy=orphan_fragment_policy
    )
    best: _AssessedPlacement | None = None
    refusal: str | None = None
    has_h = any(a.is_hydrogen() for a in site.original_payload.atom_sites)
    held = current_positions(source, site.original_payload.residue_id)
    motion_references = frozenset(
        name
        for name in target_atom_names
        if site.original_payload.has_atom(name)
        and held.read(name).measured_direction_operand()
    )
    for proposal in proposals:
        placed = site.payload(proposal.snapshot)
        assert placed is not None
        if pruned and (
            proposal.has_skipped_atoms()
            or any(
                not placed.has_atom(atom.name) or placed.atom_site(atom.name) != atom
                for atom in site.original_payload.atom_sites
                if not atom.is_hydrogen()
            )
        ):
            refusal = (
                proposal.failure_reason
                or "fragment rebuild would discard a source atom"
            )
            continue

        # Reattached atoms participate even when the fit reproduces their XYZ exactly.
        trial_atoms = frozenset(target_atom_names).intersection(placed.atom_names())
        # Several generators return a complete residue, including copies
        # of unchanged input rows. Publish only their requested writes.
        placed = _assemble_placement(site.original_payload, placed, target_atom_names)
        proposal = replace(proposal, snapshot=site.replace_residue(original, placed))
        assessment = _assess_proposal(
            site,
            proposal,
            placed,
            component_library,
            trial_atoms=trial_atoms,
            motion_references=motion_references,
            fragments=fragments,
        )
        if isinstance(assessment, _JoinFailure):
            refusal = assessment.reason
            continue
        if fixed_hydrogens and has_h and trial_atoms:
            structure = assessment.outcome.snapshot.structure
            chemistry = PolarContactChemistry(
                structure.constitution, structure.topology, component_library
            )
            constraints = RetainedHydrogenConstraints.bind(
                site.template,
                site.original_payload,
                assessment.residue,
                chemistry,
                trial_atoms,
                source=source,
            )
            conflict = constraints.conflict(assessment.residue)
            if conflict is not None:
                fitted = _fit_branch(
                    site, assessment, constraints, source, component_library
                )
                if fitted is None:
                    refusal = conflict
                    continue
                assessment = fitted
        if best is None or assessment.improves_on(best, source, component_library):
            best = assessment
            if assessment.quality == _PlacementQuality():
                break

    if best is not None:
        return best.outcome
    if refusal is None:
        return None
    return GeometryPlacementOutcome(
        original,
        skipped_atom_names=fragment_match.missing_atom_names,
        failure_reason=refusal,
    )
