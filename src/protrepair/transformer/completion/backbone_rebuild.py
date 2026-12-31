"""Rebuild partial selected backbones before downstream geometry consumers run."""

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from protrepair.chemistry.component.library import ComponentLibrary
from protrepair.chemistry.microstate.polymer import PolymerMicrostateSite
from protrepair.chemistry.standard.components import STANDARD_COMPONENT_ATOMS
from protrepair.diagnostics.events import RepairEvent, ValidationIssue
from protrepair.diagnostics.kinds import (
    IssueSeverity,
    RepairEventKind,
    ValidationIssueKind,
)
from protrepair.geometry import GeometryPlacementError, TetrahedralCenter, Vec3
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.backbone_availability import (
    BACKBONE_COORDINATE_TOLERANCE,
    BackboneAvailability,
    BackbonePlacement,
)
from protrepair.structure.constitution import ResidueSite
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.positions import ResiduePositions
from protrepair.structure.provenance import (
    WithheldBackboneHydrogen,
    ZeroOccupancyOmission,
)
from protrepair.structure.source_connection import SourceAtomIdentity
from protrepair.transformer.completion.backbone_environment import BackboneEnvironment
from protrepair.transformer.completion.backbone_fit import BackboneFit
from protrepair.transformer.result import TransformationResult

_BACKBONE = frozenset(("N", "CA", "C", "O"))


@dataclass(slots=True)
class _BackboneProposal:
    """Proposed writes, retained positions and H sites to withhold in one fit."""

    changes: dict[AtomRef, Vec3]
    fixed: dict[AtomRef, Vec3]
    withheld: dict[AtomRef, AtomRef]
    anchors: frozenset[AtomRef]


def _propose(
    fit: BackboneFit,
    env: BackboneEnvironment,
    library: ComponentLibrary,
    *,
    admitted: BackbonePlacement | None = None,
) -> _BackboneProposal:
    c = env.structure.constitution
    for ref in fit.targets:
        rid, k = ref.residue_id, ref.atom_name
        site = c.residue_site_at(c.residue_index(rid))
        if library.get(site.component_id) is None:
            raise GeometryPlacementError("no component template")
        if site.component_id not in STANDARD_COMPONENT_ATOMS or ref in env.protected:
            raise GeometryPlacementError(
                "unsupported or externally bound backbone site"
            )
        if not site.has_atom_site(k) or site.atom_site(k).element != k[0]:
            raise GeometryPlacementError("backbone atom identity mismatch")
        if (k in {"C", "O"} and rid not in env.right) or (
            k == "N" and rid not in env.left
        ):
            raise GeometryPlacementError(
                "unverified peptide link for " + ref.display_token()
            )
        if k == "N" and not env.matches_amide_nitrogen(site):
            raise GeometryPlacementError("incompatible peptide nitrogen chemistry")
        if (
            k == "N"
            and site.component_id == "PRO"
            and (
                env.fixed_position(AtomRef(rid, "CD"), "C") is None
                or not env.can_anchor(AtomRef(rid, "CD"))
            )
        ):
            raise GeometryPlacementError("missing positive proline ring anchor")
        if k == "O" and not env.matches_carbonyl_oxygen(ref):
            raise GeometryPlacementError("incompatible carbonyl oxygen chemistry")
    anchors: dict[AtomRef, Vec3] = {}
    for ref in fit.anchor_refs():
        site = c.residue_site_at(c.residue_index(ref.residue_id))
        if site.component_id not in STANDARD_COMPONENT_ATOMS:
            raise GeometryPlacementError("unverified modified peptide anchor")
        if (
            site.has_atom_site(ref.atom_name)
            and site.atom_site(ref.atom_name).element != ref.atom_name[0]
        ):
            raise GeometryPlacementError("backbone anchor identity mismatch")
        position = env.fixed_position(ref, ref.atom_name[0])
        if position is not None:
            anchors[ref] = position
    locked: dict[AtomRef, Vec3] = {}
    if admitted is not None:
        # Retest the accepted positions, never refit them against reconstructed CB.
        locked = {
            ref: env.structure.geometry.position(c.atom_index(ref))
            for ref in fit.targets
            if ref in admitted.positions
        }
        if len(locked) == len(fit.targets) and all(
            ref in admitted.positions
            for plane in fit.planes
            for ref in (plane[1], plane[3])
        ):
            if not fit.is_plausible(anchors, locked, admitted=admitted.positions):
                raise GeometryPlacementError(
                    "implausible backbone geometry on the current structure"
                )
            return _check_pose(fit, env, anchors, locked, frozenset(locked))
    retained = frozenset(locked)
    refusal = "no admissible coupled placement"
    if admitted is not None:
        refusal = "partial placement no longer fits the coupled observations"
        for ref in fit.targets:
            if (
                ref not in locked
                and (p := env.fixed_position(ref, ref.atom_name[0])) is not None
            ):
                locked[ref] = p
    constraints = {r: p for r, p in anchors.items() if env.can_anchor(r)}
    for hypothesis, supported in fit.placements(constraints, locked=locked):
        # A fixed CB still constrains chirality and bonds outside the objective.
        if len(constraints) != len(anchors) and not fit.is_plausible(
            anchors, hypothesis
        ):
            continue
        if admitted is None and len(supported) == len(fit.targets):
            return _check_pose(fit, env, anchors, hypothesis, frozenset())
        if not retained <= supported:
            continue
        try:
            # A witness establishes feasibility; its undetermined atoms and any H
            # placed from them must not become writes, anchors, or packing context.
            witness = _check_pose(fit, env, anchors, dict(hypothesis), retained)
            if conflict := _collisions({fit: witness}, env):
                raise GeometryPlacementError(conflict[fit])
            publish = retained if admitted is not None else supported
            return _check_pose(
                fit, env, anchors, {k: hypothesis[k] for k in publish}, retained
            )
        except GeometryPlacementError as error:
            refusal = str(error)
    raise GeometryPlacementError(refusal)


def _check_pose(
    fit: BackboneFit,
    env: BackboneEnvironment,
    anchors: dict[AtomRef, Vec3],
    changes: dict[AtomRef, Vec3],
    existing_parents: frozenset[AtomRef],
) -> _BackboneProposal:
    c = env.structure.constitution
    anchors = anchors.copy()
    candidate = _BackboneProposal(
        changes, anchors, {}, frozenset(ref for ref in anchors if env.can_anchor(ref))
    )
    fitted = anchors | changes
    for rid in sorted({ref.residue_id for ref in fit.targets}):
        site = c.residue_site_at(c.residue_index(rid))
        points = {r.atom_name: p for r, p in fitted.items() if r.residue_id == rid}
        if (left := env.left.get(rid)) is not None:
            carbon = AtomRef(left.residue_id, "C")
            if (p := changes.get(carbon, anchors.get(carbon))) is not None:
                points["-C"] = p
        _attached_hydrogens(
            site, candidate, env, points, existing_parents=existing_parents
        )
    for ref, position in changes.items():
        env.check_contacts(ref, position, changes)
    return candidate


def _attached_hydrogens(
    site: ResidueSite,
    candidate: _BackboneProposal,
    env: BackboneEnvironment,
    points: dict[str, Vec3],
    *,
    existing_parents: frozenset[AtomRef],
) -> None:
    s = env.structure
    ca_ref = AtomRef(site.residue_id, "CA")
    alpha_slots = [
        PolymerMicrostateSite.hydrogen_slot_name(a)
        for a in site.atom_sites
        if a.is_hydrogen()
        and env.hydrogen_parent(AtomRef(site.residue_id, a.name)) == ca_ref
    ]
    if ca_ref in candidate.changes and (
        len(alpha_slots) != len(set(alpha_slots))
        or len(alpha_slots) > (2 if site.component_id == "GLY" else 1)
    ):
        raise GeometryPlacementError(
            "multiple hydrogens claim the same alpha-carbon vertex"
        )
    gly_vertices: dict[str, int] = {}
    if site.component_id == "GLY" and ca_ref in candidate.changes:
        labels = set(alpha_slots) & {"HA1", "HA2", "HA3", "1HA", "2HA"}
        if labels & {"1HA", "2HA"}:
            gly_vertices = {"1HA": 0, "2HA": 1}
        elif "HA1" in labels:
            gly_vertices = {"HA1": 0, "HA2": 1}
        elif "HA3" in labels:
            gly_vertices = {"HA2": 0, "HA3": 1}
        if gly_vertices and not labels <= gly_vertices.keys():
            raise GeometryPlacementError("ambiguous glycine alpha-hydrogen names")
    for atom in site.atom_sites:
        if not atom.is_hydrogen():
            continue
        ref = AtomRef(site.residue_id, atom.name)
        slot = PolymerMicrostateSite.hydrogen_slot_name(atom)
        attached = env.hydrogen_parent(ref)
        if attached is None:
            raise GeometryPlacementError("unassigned or ambiguous hydrogen attachment")
        parent = attached.atom_name
        if attached not in candidate.changes:
            continue
        idx = s.constitution.atom_index(ref)
        g = s.geometry.atom_geometry(idx)
        if parent in {"C", "O"}:
            raise GeometryPlacementError("hydrogen attached to a peptide carbonyl")
        point = ResiduePositions(s, site.residue_id).read(atom.name)
        fixed = point.can_check_position() and ref not in env.rechecking
        if fixed or (attached in existing_parents and ref in env.rechecking):
            if not env.fits_hydrogen_parent(
                ref, g.position, attached, points[parent], candidate.changes
            ):
                raise GeometryPlacementError("incompatible retained " + atom.name)
            # A retained H on the CB side of CA can have the right bond length
            # while occupying the wrong tetrahedral vertex.
            if parent == "CA":
                ray = g.position.to_array() - points[parent].to_array()
                if any(
                    float(np.dot(ray, points[k].to_array() - points[parent].to_array()))
                    >= 0
                    for k in ("N", "C", "CB")
                    if k in points
                ):
                    raise GeometryPlacementError(
                        "incompatible retained hydrogen direction"
                    )
            elif parent == "N" and not all(
                key in points
                and env.fits_hydrogen_angle(
                    attached, points[parent], g.position, points[key]
                )
                for key in ("-C", "CA")
            ):
                raise GeometryPlacementError(
                    "incompatible retained amide hydrogen direction"
                )
            if fixed:
                candidate.fixed[ref] = g.position
            else:
                # Already modeled or added during preparation. Check its actual
                # position and contacts, without placing or withholding it again.
                candidate.changes[ref] = g.position
        elif not point.source_placeholder() or ref in env.protected:
            raise GeometryPlacementError("unusable hydrogen with declared attachment")
        elif parent == "CA" and {"N", "C", "CB"} <= points.keys() and slot == "HA":
            ca = points["CA"].to_array()
            directions = np.array([points[k].to_array() - ca for k in ("N", "C", "CB")])
            ray = -np.sum(
                directions / np.linalg.norm(directions, axis=1)[:, None], axis=0
            )
            norm = np.linalg.norm(ray)
            if norm < 1e-6:
                raise GeometryPlacementError("undetermined alpha hydrogen")
            candidate.changes[ref] = Vec3.coerce(ca + 1.09 * ray / norm)
        elif parent == "CA" and slot in gly_vertices and {"C", "N"} <= points.keys():
            pair = TetrahedralCenter(points["C"], points["N"], points["CA"]).pair()
            candidate.changes[ref] = pair[gly_vertices[slot]]
        else:
            obs = s.provenance.local_chemistry_observation(ref.residue_id)
            if s.topology.formal_charge(idx) is not None:
                raise GeometryPlacementError(
                    "cannot withhold hydrogen with declared charge: " + atom.name
                )
            if obs and obs.bonds_for_atom(ref):
                raise GeometryPlacementError(
                    "cannot withhold explicitly bonded " + atom.name
                )
            candidate.withheld[ref] = attached


def _collisions(
    candidates: dict[BackboneFit, _BackboneProposal], env: BackboneEnvironment
) -> dict[BackboneFit, str]:
    failures: dict[BackboneFit, str] = {}
    proposed_cells: dict[tuple[int, ...], list[tuple[BackboneFit, AtomRef, Vec3]]] = (
        defaultdict(list)
    )
    for i, candidate in candidates.items():
        for ref, point in candidate.changes.items():
            cell = env.cell(point)
            for offset in product((-1, 0, 1), repeat=3):
                key = tuple(a + b for a, b in zip(cell, offset, strict=True))
                for j, other, q in proposed_cells.get(key, ()):
                    poses = candidate.changes
                    if j != i:
                        poses = poses | candidates[j].changes
                    if env.clash(ref, point, other, q, poses):
                        failures[i] = failures[j] = (
                            f"colliding backbone placements: {ref.display_token()} and {other.display_token()}"
                        )
            proposed_cells[cell].append((i, ref, point))
    return failures


@dataclass(slots=True)
class _AdmittedBackbones:
    source: ProteinStructure
    library: ComponentLibrary
    targets: frozenset[AtomRef]
    accepted: dict[BackboneFit, BackbonePlacement]
    _last: tuple[ProteinStructure, dict[AtomRef, str]] | None = None

    def branch_refusals(self, structure: ProteinStructure) -> dict[AtomRef, str]:
        # Many planning and reporting consumers ask about the same immutable carrier.
        last = self._last
        if last is not None and last[0] is structure:
            return last[1]
        supported = {
            fit
            for fit, placement in self.accepted.items()
            if placement.keeps_fitted_frame(structure, self.source)
            and all(
                self._same_peer_identity(structure, ref)
                for ref in fit.targets
                if ref not in placement.positions
            )
        }
        failures = {
            fit.targets[0]: "backbone frame or atom identity changed"
            for fit in self.accepted.keys() - supported
        }
        if supported:
            env = BackboneEnvironment(
                structure,
                self.library,
                targets=self.targets,
                rechecking=frozenset(
                    ref for p in self.accepted.values() for ref in p.fitted
                ),
            )
            current = set(
                BackboneFit.connected(
                    self.targets, structure.constitution.iter_residues(), env.right
                )
            )
            for fit in supported - current:
                failures[fit.targets[0]] = "verified peptide path changed"
            candidates: dict[BackboneFit, _BackboneProposal] = {}
            reintroduced = {
                held.parent
                for held in self.source.provenance.withheld_backbone_hydrogens
                if structure.provenance.replacement_for(held.parent.residue_id) is None
                and structure.constitution.resolve_atom_index(
                    held.original.source_identity.atom_ref
                )
                is not None
            }
            for fit, placement in self.accepted.items():
                if fit not in supported or fit not in current:
                    continue
                if any(
                    ref in placement.positions
                    for ref in reintroduced.intersection(fit.targets)
                ):
                    failures[fit.targets[0]] = "withheld backbone hydrogen reintroduced"
                    continue
                try:
                    checked = _propose(fit, env, self.library, admitted=placement)
                    # H added since this fit stays fixed but needs a contact check.
                    for ref in checked.fixed:
                        if ref in env.hydrogens and ref not in placement.positions:
                            env.check_contacts(ref, checked.fixed[ref], checked.changes)
                    candidates[fit] = checked
                except (GeometryPlacementError, np.linalg.LinAlgError) as error:
                    failures[fit.targets[0]] = str(error)
            failures.update(
                (fit.targets[0], reason)
                for fit, reason in _collisions(candidates, env).items()
            )
        self._last = (structure, failures)
        return failures

    def _same_peer_identity(self, structure: ProteinStructure, ref: AtomRef) -> bool:
        source = self.source.constitution
        current = structure.constitution
        site = current.residue_or_ligand(ref.residue_id)
        index = current.resolve_atom_index(ref)
        if (
            site is None
            or index is None
            or site.component_id
            != source.residue_site_at(source.residue_index(ref.residue_id)).component_id
            or current.atom_site_at(index)
            != source.atom_site_at(source.atom_index(ref))
        ):
            return False
        before = self.source.geometry.atom_geometry(source.atom_index(ref))
        now = structure.geometry.atom_geometry(index)
        return now.altloc == before.altloc and (
            now.occupancy is None or 0 <= now.occupancy <= 1
        )


def _propose_backbones(
    structure: ProteinStructure,
    library: ComponentLibrary,
) -> tuple[frozenset[AtomRef], dict[BackboneFit, _BackboneProposal | str]]:
    """Fit and cross-check all groups without publishing coordinates or run state.

    Parameters
    ----------
    structure : ProteinStructure
        Parent with selected backbone placeholders.
    library : ComponentLibrary
        Chemistry for the fit and contact checks.

    Returns
    -------
    tuple
        Selected sites and each group's checked proposal or refusal.
    """
    c = structure.constitution
    selections: dict[ResidueId, frozenset[str]] = {}
    for site in c.iter_residues():
        positions = ResiduePositions(structure, site.residue_id)
        names = frozenset(
            k
            for k in _BACKBONE
            if site.has_atom_site(k) and positions.read(k).backbone_target()
        )
        if names and any(
            not a.is_hydrogen() and positions.read(a.name).supports_backbone_fit()
            for a in site.atom_sites
        ):
            selections[site.residue_id] = names
    if not selections:
        return frozenset(), {}

    targets = frozenset(
        AtomRef(rid, k) for rid, names in selections.items() for k in names
    )
    env = BackboneEnvironment(structure, library, targets=targets)
    fits = tuple(BackboneFit.connected(targets, c.iter_residues(), env.right))
    failures: dict[BackboneFit, str] = {}
    candidates: dict[BackboneFit, _BackboneProposal] = {}
    for fit in fits:
        try:
            candidates[fit] = _propose(fit, env, library)
        except (GeometryPlacementError, np.linalg.LinAlgError) as error:
            failures[fit] = str(error)
    failures.update(_collisions(candidates, env))
    return targets, {
        fit: failures[fit] if fit in failures else candidates[fit] for fit in fits
    }


def rebuild_selected_backbones(
    structure: ProteinStructure,
    library: ComponentLibrary,
) -> tuple[TransformationResult, BackboneAvailability | None]:
    """Stage every proposal on the unchanged carrier; then publish disjoint writes.

    Parameters
    ----------
    structure : ProteinStructure
        Selected coordinates before backbone repair.
    library : ComponentLibrary
        Definitions for the fit and subsequent branch checks.

    Returns
    -------
    tuple
        Repair result and its run binding, absent when no sites were selected.
    """
    targets, proposals = _propose_backbones(structure, library)
    if not targets:
        return TransformationResult(structure=structure, repairs=(), issues=()), None
    c = structure.constitution

    records = {
        r.source_identity: r for r in structure.provenance.original_backbone_coordinates
    }
    hydrogen_history = {
        r.original.source_identity: r
        for r in structure.provenance.withheld_backbone_hydrogens
    }
    events: list[RepairEvent] = []
    issues: list[ValidationIssue] = []
    placements: dict[ResidueId, list[BackbonePlacement]] = defaultdict(list)
    writes: dict[ResidueId, dict[str, Vec3]] = defaultdict(dict)
    withheld: dict[ResidueId, dict[str, AtomRef]] = defaultdict(dict)
    accepted: dict[BackboneFit, BackbonePlacement] = {}
    for fit, candidate in proposals.items():
        local: dict[ResidueId, set[str]] = defaultdict(set)
        for ref in fit.targets:
            local[ref.residue_id].add(ref.atom_name)
        reason = candidate if isinstance(candidate, str) else None
        positions: dict[AtomRef, Vec3] = {}
        fitted: frozenset[AtomRef] = frozenset()
        anchors: frozenset[AtomRef] = frozenset()
        if not isinstance(candidate, str):
            positions = candidate.fixed | candidate.changes
            fitted = frozenset(candidate.changes)
            anchors = candidate.anchors
            for ref, point in candidate.changes.items():
                writes[ref.residue_id][ref.atom_name] = point
            for ref, parent in candidate.withheld.items():
                withheld[ref.residue_id][ref.atom_name] = parent
        for rid, names in local.items():
            site = c.residue_site_at(c.residue_index(rid))
            written = frozenset(
                name for name in names if AtomRef(rid, name) in positions
            )
            if written:
                placement = BackbonePlacement(
                    site.component_id,
                    written,
                    positions,
                    None,
                    fit.targets[0],
                    fitted=fitted,
                    anchors=anchors,
                )
                placements[rid].append(placement)
                accepted[fit] = placement
            if missing := names.difference(written):
                unresolved_reason = (
                    reason
                    or "atom position is not determined by the coupled backbone fit"
                )
                placements[rid].append(
                    BackbonePlacement(
                        site.component_id,
                        frozenset(missing),
                        {},
                        unresolved_reason,
                        fit.targets[0],
                    )
                )
                issues.append(
                    ValidationIssue.for_residue(
                        kind=ValidationIssueKind.BACKBONE_REBUILD_REFUSED,
                        severity=IssueSeverity.WARNING,
                        residue_id=rid,
                        component_id=site.component_id,
                        atom_names=tuple(sorted(missing)),
                        message=unresolved_reason,
                    )
                )
    facets = []
    for rid, changes in writes.items():
        idx = c.residue_index(rid)
        site = c.residue_site_at(idx)
        removed = withheld.get(rid, {})
        old = structure.residue_geometry(idx)
        moved = {
            name
            for name, p in changes.items()
            if p.distance_to(old.position(name)) > BACKBONE_COORDINATE_TOLERANCE
        }
        # Tolerance suppresses a numeric write and its event, not the accepted fit.
        placed = {
            name: old.atom_geometry(name).with_position(
                point if name in moved else old.position(name)
            )
            for name, point in changes.items()
        }
        for k in (*placed, *removed):
            g = old.atom_geometry(k)
            identity = SourceAtomIdentity(AtomRef(rid, k), site.component_id, g.altloc)
            records.setdefault(
                identity,
                ZeroOccupancyOmission(identity, site.atom_site(k).element_identity, g),
            )
            if k in removed:
                parent = removed[k]
                bond = structure.topology.bond_between(
                    c.atom_index(identity.atom_ref), c.atom_index(parent)
                )
                hydrogen_history.setdefault(
                    identity,
                    WithheldBackboneHydrogen(
                        records[identity],
                        parent,
                        None if bond is None else bond.provenance,
                    ),
                )
        after = old.with_atom_geometries(placed.items())
        facets.append(
            (
                site.without_atom_sites(removed),
                after.without_atoms(removed),
                tuple(
                    (k, v)
                    for k, v in structure.residue_formal_charge_by_atom_name(idx)
                    if k not in removed
                ),
            )
        )
        if moved:
            events.append(
                RepairEvent.for_residue(
                    kind=RepairEventKind.BACKBONE_ATOMS_REBUILT,
                    residue_id=rid,
                    component_id=site.component_id,
                    atom_names=tuple(sorted(moved)),
                )
            )
        if removed:
            events.append(
                RepairEvent.for_residue(
                    kind=RepairEventKind.HYDROGENS_REMOVED,
                    residue_id=rid,
                    component_id=site.component_id,
                    atom_names=tuple(sorted(removed)),
                    details="Undetermined zero-occupancy dependent hydrogen",
                )
            )
    result = structure.with_updated_residue_facets_batch(facets)
    provenance = result.provenance
    if facets:
        provenance = replace(
            provenance,
            original_backbone_coordinates=tuple(records.values()),
            withheld_backbone_hydrogens=tuple(hydrogen_history.values()),
        )
        result = result.with_provenance(provenance)

    binding = BackboneAvailability(
        result,
        {rid: tuple(ps) for rid, ps in placements.items()},
        _AdmittedBackbones(result, library, targets, accepted).branch_refusals,
    )

    return TransformationResult(
        structure=result, repairs=tuple(events), issues=tuple(issues)
    ), binding
