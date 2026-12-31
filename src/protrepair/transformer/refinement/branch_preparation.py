"""Jointly stage missing branches and their dependent input hydrogens."""

from collections.abc import Callable, Iterator
from dataclasses import replace

from protrepair.chemistry import ComponentLibrary, build_default_restraint_library
from protrepair.chemistry.polar_contacts import PolarContactChemistry
from protrepair.chemistry.restraint.structure import StructureRestraints
from protrepair.diagnostics import RepairEvent, RepairEventKind
from protrepair.diagnostics.clashes import prepare_clash_detection_context
from protrepair.diagnostics.parser_readability import (
    measure_rdkit_no_conect_sanitize_readability,
)
from protrepair.diagnostics.water_contacts import stationary_water_refusal
from protrepair.geometry import Vec3
from protrepair.state.chemistry_observation import StructureChemistryObservation
from protrepair.state.structure_axes import HydrogenCoverageState
from protrepair.structure import AtomRef, ProteinStructure, ResidueId
from protrepair.structure.backbone_availability import current_positions
from protrepair.transformer.completion.heavy.branch_motion import (
    BranchFrame,
    BranchMotion,
    UnsupportedBranch,
)
from protrepair.transformer.completion.heavy.core import stage_heavy_atoms
from protrepair.transformer.completion.policies import OrphanFragmentPolicy
from protrepair.transformer.completion.shared.domain import CompletionResiduePayload
from protrepair.transformer.completion.shared.peptide_attachment import (
    RetainedHydrogenConstraints,
)
from protrepair.transformer.completion.targets import missing_atoms_for_completion
from protrepair.transformer.refinement.acceptance import (
    BondOutlierPolicy,
    product_regression,
)
from protrepair.transformer.refinement.branch_search import (
    MAX_ALTERNATE_ASSEMBLIES,
    branch_poses,
)
from protrepair.transformer.refinement.observations import (
    ALL_ATOM_CONTACTS,
    ProductEvidence,
)
from protrepair.transformer.result import TransformationResult

PreparedStage = tuple[
    TransformationResult, StructureChemistryObservation, frozenset[AtomRef]
]


def _seed(
    source: ProteinStructure,
    ids: tuple[ResidueId, ...],
    lib: ComponentLibrary,
) -> tuple[TransformationResult, tuple[BranchFrame, ...]] | None:
    placeholders = {}
    for rid in ids:
        positions = current_positions(source, rid)
        names = set()
        for i in source.constitution.atom_indices_for_residue(rid):
            atom = source.constitution.atom_site_at(i)
            if not atom.is_hydrogen():
                continue
            point = positions.read(atom.name)
            if point.unresolved:
                continue
            if point.source_placeholder():
                names.add(atom.name)
        if names:
            placeholders[rid] = frozenset(names)
    targets = frozenset(placeholders)
    while targets:
        heavy = stage_heavy_atoms(
            source,
            component_library=lib,
            reference_structure=None,
            augment_c_terminal_oxt=False,
            target_residue_ids=targets,
            orphan_fragment_policy=OrphanFragmentPolicy.REBUILD,
            local_refinement=None,
            fixed_hydrogens=False,
        )
        trial = heavy.structure
        chem = PolarContactChemistry(trial.constitution, trial.topology, lib)
        branches = []
        for rid in sorted(targets):
            before, after = (
                CompletionResiduePayload.from_structure(source, rid),
                CompletionResiduePayload.from_structure(trial, rid),
            )
            new = frozenset(after.atom_names()).difference(before.atom_names())
            if (
                not new
                or missing_atoms_for_completion(
                    after.residue_site, lib.require(after.component_id)
                )
                or any(
                    not after.has_atom(n)
                    or after.atom_geometry(n) != before.atom_geometry(n)
                    for n in before.atom_names()
                )
            ):
                continue
            constraints = RetainedHydrogenConstraints.bind(
                lib.require(after.component_id),
                before,
                after,
                chem,
                new,
                source=source,
            )
            branch = BranchFrame.bind(
                source, after, constraints, placeholders=placeholders[rid]
            )
            if branch is not None:
                branches.append(branch)
        if len(branches) == len(targets):
            return heavy, tuple(branches)
        # Never publish deferred placements that lack their own frame check.
        targets = frozenset(b.residue_id for b in branches)
    return None


def _pose(
    heavy: TransformationResult,
    branches: tuple[BranchFrame, ...],
    points: dict[AtomRef, Vec3],
) -> TransformationResult:
    geometries = []
    events = []
    for b in branches:
        r = CompletionResiduePayload.from_structure(heavy.structure, b.residue_id)
        geometry = r.residue_geometry.with_atom_geometries(
            (n, r.atom_geometry(n).with_position(points[AtomRef(b.residue_id, n)]))
            for n in (*b.heavy, b.isotope)
            if AtomRef(b.residue_id, n) in points
        )
        geometries.append((b.residue_id, geometry))
        events.append(
            RepairEvent.for_residue(
                kind=RepairEventKind.HYDROGEN_REPOSITIONED,
                residue_id=b.residue_id,
                component_id=r.component_id,
                atom_names=(b.isotope,),
                details=f"zero-occupancy hydrogen placed on {b.frame.parent} for local preparation",
            )
        )
    return replace(
        heavy,
        structure=heavy.structure.with_updated_residue_geometries(geometries),
        repairs=heavy.repairs + tuple(events),
    )


def _alternatives(
    source: ProteinStructure,
    seed: ProteinStructure,
    branches: tuple[BranchFrame, ...],
    lib: ComponentLibrary,
) -> Iterator[dict[AtomRef, Vec3]]:
    ctx = prepare_clash_detection_context(
        seed, component_library=lib, policy=ALL_ATOM_CONTACTS
    )
    targets = StructureRestraints(seed, lib, build_default_restraint_library())
    chemistry = PolarContactChemistry(seed.constitution, seed.topology, lib)
    motions = []
    for b in branches:
        rid = b.residue_id
        r = CompletionResiduePayload.from_structure(seed, rid)
        parents = chemistry.hydrogen_anchors(rid)
        riders = {
            n: p
            for n, p in parents.items()
            if p in b.heavy
            and source.constitution.resolve_atom_site(AtomRef(rid, n)) is None
        }
        motions.append(
            BranchMotion(
                b, r, lib.require(r.component_id), targets.for_residue(rid), riders
            )
        )

    def is_placeholder(ref: AtomRef) -> bool:
        return (
            current_positions(seed, ref.residue_id)
            .read(ref.atom_name)
            .source_placeholder()
        )

    for poses in branch_poses(ctx, tuple(motions), is_placeholder=is_placeholder):
        yield {
            ref: Vec3.from_iterable(point)
            for m in motions
            for ref, point in zip(m.refs, poses[m.branch.residue_id], strict=True)
            if ref.atom_name in m.branch.heavy or ref.atom_name == m.branch.isotope
        }


def _preserved(
    source: ProteinStructure, actual: ProteinStructure, modeled: frozenset[AtomRef]
) -> bool:
    for r in source.constitution.residue_slots:
        for atom in r.atom_sites:
            ref = AtomRef(r.residue_id, atom.name)
            i = actual.constitution.resolve_atom_index(ref)
            if i is None or actual.constitution.atom_site_at(i) != atom:
                return False
            old = source.geometry.atom_geometry(source.constitution.atom_index(ref))
            g = actual.geometry.atom_geometry(i)
            if not g.same_fields(old) or (ref not in modeled and g != old):
                return False
    return True


def _valid_frames(
    source: ProteinStructure,
    actual: ProteinStructure,
    branches: tuple[BranchFrame, ...],
    lib: ComponentLibrary,
) -> bool:
    chem = PolarContactChemistry(actual.constitution, actual.topology, lib)
    for b in branches:
        rid = b.residue_id
        r = CompletionResiduePayload.from_structure(actual, rid)
        if not all(r.has_atom(n) for n in (*b.heavy, b.isotope)):
            return False
        frame = RetainedHydrogenConstraints.bind(
            lib.require(r.component_id),
            CompletionResiduePayload.from_structure(source, rid),
            r,
            chem,
            frozenset(b.heavy),
            source=source,
        )
        if frame.frames != (b.frame,) or not b.frame.has_only_local_single_bonds(
            actual, r
        ):
            return False
        modeled = frozenset({b.isotope})
        conflict = frame.conflict(r, modeled=modeled)
        if conflict:
            return False
    return True


class BranchSearchFailure(ValueError):
    """No publishable pose from this generator. Ordinary completion can still run."""


def prepare_branches(
    source: ProteinStructure,
    ids: tuple[ResidueId, ...],
    lib: ComponentLibrary,
    finish: Callable[[TransformationResult], PreparedStage],
) -> PreparedStage | None:
    """Retry eligible branches from the same parent, never a failed H assembly.

    Parameters
    ----------
    source : ProteinStructure
        Preparation input whose atoms and observed positions must survive.
    ids : tuple of ResidueId
        Residues requiring heavy completion in the requested context.
    lib : ComponentLibrary
        Active templates.
    finish : callable
        Apply the remaining prerequisites to one private heavy placement.

    Returns
    -------
    tuple or None
        Checked result, observation and modeled H/D/T, or no joint repair.

    Raises
    ------
    BranchSearchFailure
        An unsupported pivot or exhausted trials leave no checked preparation.
    """
    seed = _seed(source, ids, lib)
    if seed is None:
        return None
    heavy, branches = seed
    initial = {
        AtomRef(b.residue_id, b.isotope): b.initial_position(
            CompletionResiduePayload.from_structure(heavy.structure, b.residue_id)
        )
        for b in branches
    }
    provisional_pose = _pose(heavy, branches, initial)
    modeled = frozenset(initial)

    provisional = finish(provisional_pose)

    references = build_default_restraint_library()
    baseline = ProductEvidence.observe(source, lib, references, placeholders=modeled)

    def refusal(stage: PreparedStage) -> str | None:
        actual, observation = stage[0].structure, stage[1]
        if not _preserved(source, actual, modeled):
            return "assembly changed other input atoms"
        for b in branches:
            facts = observation.residue_completion_facts(b.residue_id)
            chemistry = facts.chemistry_readiness_facts
            if (
                facts.requires_sidechain_completion()
                or chemistry.hydrogen_coverage_state
                is not HydrogenCoverageState.COMPLETE
                or chemistry.has_unrealized_microstates()
            ):
                return f"incomplete branch chemistry at {b.residue_id.display_token()}"
        if not _valid_frames(source, actual, branches, lib):
            return "incompatible retained hydrogen frame"
        if water := stationary_water_refusal(source, actual, component_library=lib):
            return water.message
        if reason := product_regression(
            baseline,
            ProductEvidence.observe(actual, lib, references),
            policy=BondOutlierPolicy.PRESERVE,
        ):
            return reason
        if (
            measure_rdkit_no_conect_sanitize_readability(actual.without_waters())
            is not True
        ):
            return "assembled product did not pass no-CONECT sanitization"
        return None

    reason = refusal(provisional)
    if reason is None:
        return provisional[0], provisional[1], modeled

    # A withdrawn seed does not supply the coordinates for a search.
    trial = provisional[0].structure
    if any(
        trial.constitution.resolve_atom_site(AtomRef(b.residue_id, n)) is None
        for b in branches
        for n in (*b.frame.arms, b.frame.parent, *b.heavy)
    ):
        raise BranchSearchFailure(reason)

    attempts = 0
    try:
        seen = [provisional_pose.structure.geometry]
        for coords in _alternatives(source, trial, branches, lib):
            pose = _pose(heavy, branches, coords)
            if pose.structure.geometry in seen:
                continue
            seen.append(pose.structure.geometry)
            attempts += 1
            proposal = finish(pose)
            reason = refusal(proposal)
            if reason is None:
                return proposal[0], proposal[1], modeled
            if attempts == MAX_ALTERNATE_ASSEMBLIES:
                break
    except UnsupportedBranch as exc:
        raise BranchSearchFailure(str(exc)) from exc
    raise BranchSearchFailure(
        f"branch preparation declined after {attempts} alternate poses; last check: {reason}"
    )
