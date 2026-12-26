"""Jointly stage missing branches and their dependent input hydrogens."""

from collections.abc import Callable, Iterator
from dataclasses import replace
from itertools import islice

from protrepair.chemistry import ComponentLibrary, build_default_restraint_library
from protrepair.chemistry.polar_contacts import PolarContactChemistry
from protrepair.chemistry.restraint.structure import StructureRestraints
from protrepair.diagnostics import RepairEvent, RepairEventKind
from protrepair.diagnostics.clashes import ClashPolicy, prepare_clash_detection_context
from protrepair.diagnostics.geometry import detect_heavy_geometry
from protrepair.diagnostics.parser_readability import (
    measure_rdkit_no_conect_sanitize_readability,
)
from protrepair.diagnostics.stereochemistry import (
    assess_standard_alpha_carbon_chirality,
    detect_sidechain_stereochemistry,
)
from protrepair.diagnostics.water_contacts import stationary_water_refusal
from protrepair.geometry import Vec3
from protrepair.state.chemistry_observation import StructureChemistryObservation
from protrepair.state.structure_axes import HydrogenCoverageState
from protrepair.structure import AtomRef, ProteinStructure, ResidueId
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
from protrepair.transformer.refinement.branch_search import branch_poses
from protrepair.transformer.result import TransformationResult

_POLICY = ClashPolicy(include_hydrogen_hydrogen=True, include_ligands=True)
PreparedStage = tuple[TransformationResult, StructureChemistryObservation]


def _payload(s: ProteinStructure, rid: ResidueId) -> CompletionResiduePayload:
    i = s.constitution.residue_index(rid)
    return CompletionResiduePayload(
        s.constitution.residue_site_at(i),
        s.residue_geometry(i),
        s.residue_formal_charge_by_atom_name(i),
    )


def _seed(
    source: ProteinStructure, ids: tuple[ResidueId, ...], lib: ComponentLibrary
) -> tuple[TransformationResult, tuple[BranchFrame, ...]] | None:
    targets = frozenset(
        r
        for r in ids
        if any(
            source.constitution.atom_site_at(i).is_hydrogen()
            and source.geometry.atom_geometry(i).occupancy == 0
            for i in source.constitution.atom_indices_for_residue(r)
        )
    )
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
            before, after = _payload(source, rid), _payload(trial, rid)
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
                lib.require(after.component_id), before, after, chem, new
            )
            branch = BranchFrame.bind(source, after, constraints)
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
        r = _payload(heavy.structure, b.residue_id)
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
    ctx = prepare_clash_detection_context(seed, component_library=lib, policy=_POLICY)
    targets = StructureRestraints(seed, lib, build_default_restraint_library())
    chemistry = PolarContactChemistry(seed.constitution, seed.topology, lib)
    motions = []
    for b in branches:
        rid = b.residue_id
        r = _payload(seed, rid)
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
    for poses in branch_poses(ctx, tuple(motions)):
        yield {
            ref: Vec3.from_iterable(point)
            for m in motions
            for ref, point in zip(m.refs, poses[m.branch.residue_id], strict=True)
            if ref.atom_name in m.branch.heavy or ref.atom_name == m.branch.isotope
        }


def _outliers(
    s: ProteinStructure, lib: ComponentLibrary
) -> dict[tuple[ResidueId, tuple[str, ...]], float]:
    # Only compare the same ordered term, never pool distances and angles.
    g = detect_heavy_geometry(s, component_library=lib)
    lengths = {
        (b.residue_id, (b.atom_name_1, b.atom_name_2)): b.deviation_angstrom()
        for b in g.bond_length_outliers
    }
    angles = {
        (
            a.residue_id,
            (a.atom_name_1, a.center_atom_name, a.atom_name_2),
        ): a.deviation_degrees()
        for a in g.bond_angle_outliers
    }
    return {**lengths, **angles}


def _stereo_errors(
    s: ProteinStructure, lib: ComponentLibrary
) -> set[tuple[ResidueId, str]]:
    return {
        (v.residue_id, v.center_atom_name)
        for v in (
            *assess_standard_alpha_carbon_chirality(s).violations,
            *detect_sidechain_stereochemistry(s, component_library=lib).violations,
        )
    }


def _clashes(
    s: ProteinStructure,
    lib: ComponentLibrary,
    exclude: frozenset[AtomRef] = frozenset(),
) -> dict[frozenset[AtomRef], float]:
    ctx = prepare_clash_detection_context(s, component_library=lib, policy=_POLICY)
    return {
        frozenset(
            (
                AtomRef(p.left_residue_id, p.left_atom_name),
                AtomRef(p.right_residue_id, p.right_atom_name),
            )
        ): p.overlap_angstrom
        for p in ctx.detect_clashes().clashes
        if not exclude
        or (
            AtomRef(p.left_residue_id, p.left_atom_name) not in exclude
            and AtomRef(p.right_residue_id, p.right_atom_name) not in exclude
        )
    }


def _regression(
    before: ProteinStructure,
    after: ProteinStructure,
    lib: ComponentLibrary,
    *,
    placeholders: frozenset[AtomRef] = frozenset(),
) -> str | None:
    """Compare the real assembly to its parent, ignoring placeholder credit."""
    if refusal := stationary_water_refusal(before, after, component_library=lib):
        return refusal.message
    new_stereo = _stereo_errors(after, lib) - _stereo_errors(before, lib)
    if new_stereo:
        rid, atom = min(new_stereo)
        return f"new stereochemistry violation at {rid.display_token()}.{atom}"
    defects = _outliers(before, lib)
    for key, severity in _outliers(after, lib).items():
        if severity > defects.get(key, -1):
            return f"worsened geometry at {key[0].display_token()} {'-'.join(key[1])}"
    clashes = _clashes(before, lib, placeholders)
    for pair, overlap in _clashes(after, lib).items():
        if overlap > clashes.get(pair, 0.0) + 1.0e-9:
            names = " / ".join(
                f"{r.residue_id.display_token()}.{r.atom_name}" for r in sorted(pair)
            )
            return f"new or worsened all-atom clash at {names}"
    if measure_rdkit_no_conect_sanitize_readability(after.without_waters()) is not True:
        return "assembled product did not pass no-CONECT sanitization"
    return None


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
            if (g.with_position(old.position) if ref in modeled else g) != old:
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
        r = _payload(actual, rid)
        if not all(r.has_atom(n) for n in (*b.heavy, b.isotope)):
            return False
        frame = RetainedHydrogenConstraints.bind(
            lib.require(r.component_id),
            _payload(source, rid),
            r,
            chem,
            frozenset(b.heavy),
        )
        if (
            frame.frames != (b.frame,)
            or not b.frame.has_only_local_single_bonds(actual, r)
            or frame.conflict(r, modeled=frozenset({b.isotope}))
        ):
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
        Checked result and its observation, or no applicable joint repair.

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
            _payload(heavy.structure, b.residue_id)
        )
        for b in branches
    }
    provisional = finish(_pose(heavy, branches, initial))

    modeled = frozenset(initial)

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
        return _regression(source, actual, lib, placeholders=modeled)

    reason = refusal(provisional)
    if reason is None:
        return provisional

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
        for coords in islice(_alternatives(source, trial, branches, lib), 4):
            attempts += 1
            proposal = finish(_pose(heavy, branches, coords))
            reason = refusal(proposal)
            if reason is None:
                return proposal
    except UnsupportedBranch as exc:
        raise BranchSearchFailure(str(exc)) from exc
    raise BranchSearchFailure(
        f"branch preparation declined after {attempts} alternate poses; last check: {reason}"
    )


def refinement_regression(
    before: ProteinStructure,
    after: ProteinStructure,
    poses: tuple[RepairEvent, ...],
    lib: ComponentLibrary,
) -> str | None:
    """Protect newly established H frames across an otherwise accepted FF move.

    Parameters
    ----------
    before, after : ProteinStructure
        Prepared and refined structures with the same chemistry.
    poses : tuple of RepairEvent
        Supplied isotopes placed in this preparation only.
    lib : ComponentLibrary
        Active chemical definitions.

    Returns
    -------
    str or None
        Diagnostic for retaining the preparation, if any.
    """
    chemistry = PolarContactChemistry(before.constitution, before.topology, lib)
    for event in poses:
        rid = event.residue_id
        assert rid is not None
        site = _payload(before, rid)
        parents = chemistry.hydrogen_anchors(rid)
        constraints = RetainedHydrogenConstraints.bind(
            lib.require(site.component_id),
            site,
            site,
            chemistry,
            frozenset(parents[n] for n in event.atom_names),
        )
        if reason := constraints.conflict(
            _payload(after, rid), modeled=frozenset(event.atom_names)
        ):
            return f"{rid.display_token()}: {reason}"
    return _regression(before, after, lib)
