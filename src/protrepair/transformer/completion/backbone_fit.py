"""Jointly fit verified peptide planes and the central alpha-carbon template."""

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from itertools import combinations, product
from math import cos, prod, radians, sin

import numpy as np
from numpy.typing import NDArray

from protrepair.diagnostics.peptide_geometry import PeptideJunctionGeometry
from protrepair.geometry import GeometryPlacementError, RigidTransform, Vec3
from protrepair.structure.backbone_availability import BACKBONE_COORDINATE_TOLERANCE
from protrepair.structure.constitution import ResidueSite
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.transformer.completion.backbone_restraints import BackboneRestraints

_Array = NDArray[np.float64]
_CA = np.array((1.525, 0.0, 0.0))
_C = np.zeros(3)
_O = 1.231 * np.array((cos(radians(120.8)), -sin(radians(120.8)), 0.0))
_N = 1.329 * np.array((cos(radians(116.2)), sin(radians(116.2)), 0.0))
_ALPHA = np.array(
    ((-0.525, 1.363, 0), (0, 0, 0), (1.526, 0, 0), (-0.529, -0.774, -1.205))
)
_ALPHA_NAMES = ("N", "CA", "C", "CB")
_BOND_SCALE = 0.032
_MAX_TARGETS_PER_FIT = 32
_MAX_CIS_TRANS_BRANCHES = 64


def _amide(cis: bool, proline: bool) -> _Array:
    axis = -_N / 1.329
    side = _CA - _N
    side -= (side @ axis) * axis
    side *= (1 if cis else -1) / np.linalg.norm(side)
    ca = _N + 1.458 * (cos(radians(121.7)) * axis + sin(radians(121.7)) * side)
    points = [_CA, _C, _O, _N, ca]
    if proline:
        points.append(_N + 1.47 * (cos(radians(126)) * axis - sin(radians(126)) * side))
    return np.array(points)


@dataclass(frozen=True, slots=True)
class _Fragment:
    names: tuple[AtomRef, ...]
    ideal: _Array
    peptide: bool

    def distance_scale(self, a: int, b: int) -> float:
        if self.peptide:
            if (a, b) in ((0, 1), (1, 2), (1, 3), (3, 4), (3, 5)):
                return _BOND_SCALE
            if a in (0, 2) and b >= 4:
                return 0.16
        elif 1 in (a, b):  # alpha carbon bonded to N, C and (except Gly) CB
            return _BOND_SCALE
        return 0.085

    def volume_restraints(
        self, present: tuple[int, ...]
    ) -> tuple[tuple[tuple[int, ...], float, float], ...]:
        if len(present) < 4:
            return ()
        if self.peptide:
            base = (1, 0, 3)
            if not set(base).issubset(present):

                def area(triple: tuple[int, ...]) -> float:
                    a, b, c = self.ideal[list(triple)]
                    return float(np.linalg.norm(np.cross(b - a, c - a)))

                base = max(combinations(present, 3), key=area)
            return tuple(((*base, i), 0.0, 0.16) for i in present if i not in base)
        if len(self.names) == 4:
            a, b, c = self.ideal[1:] - self.ideal[0]
            return (((0, 1, 2, 3), float(a @ np.cross(b, c)), 0.40),)
        return ()

    def observed_span_score(self, anchors: Mapping[AtomRef, _Array]) -> float | None:
        score = 0.0
        for i in (0, 2):
            for j in range(4, len(self.names)):
                a, b = self.names[i], self.names[j]
                if a in anchors and b in anchors:
                    error = abs(
                        np.linalg.norm(anchors[a] - anchors[b])
                        - np.linalg.norm(self.ideal[i] - self.ideal[j])
                    )
                    if error > 0.65:
                        return None
                    score += (error / self.distance_scale(i, j)) ** 2
        return float(score)

    def opposite_seed(
        self,
        seed: _Array,
        targets: tuple[AtomRef, ...],
        anchors: Mapping[AtomRef, _Array],
    ) -> _Array | None:
        fixed = [anchors[k] for k in self.names if k in anchors]
        if len(fixed) != 2:
            return None
        axis = fixed[1] - fixed[0]
        length = np.linalg.norm(axis)
        if length < 1e-6:
            return None
        axis = axis / length
        free = [i for i, k in enumerate(targets) if k in self.names]
        result = seed.copy()
        delta = seed[free] - fixed[0]
        result[free] = fixed[0] + 2 * np.outer(delta @ axis, axis) - delta
        return result


def _restraints(
    fragments: tuple[_Fragment, ...], names: tuple[AtomRef, ...], fixed: _Array
) -> BackboneRestraints | None:
    n = len(names) - len(fixed)
    index = {name: i for i, name in enumerate(names)}
    pairs: dict[tuple[int, int], tuple[float, float]] = {}
    quartets: list[list[int]] = []
    volumes: list[float] = []
    scales: list[float] = []
    for frag in fragments:
        ids = {i: index[k] for i, k in enumerate(frag.names) if k in index}
        for a, b in combinations(ids, 2):
            i, j = sorted((ids[a], ids[b]))
            if i >= n:
                continue
            length = float(np.linalg.norm(frag.ideal[a] - frag.ideal[b]))
            sigma = frag.distance_scale(a, b)
            if (i, j) not in pairs or sigma < pairs[i, j][1]:
                pairs[i, j] = (length, sigma)
        for vertices, volume, scale in frag.volume_restraints(tuple(ids)):
            q = [ids[i] for i in vertices]
            if min(q) < n:
                quartets.append(q)
                volumes.append(volume)
                scales.append(scale)
    if not pairs:
        return None
    p = np.asarray(list(pairs), dtype=np.intp)
    lengths, sigmas = np.asarray(list(pairs.values())).T
    free_columns = np.eye(len(names), n)
    incidence = free_columns[p[:, 0]] - free_columns[p[:, 1]]
    return BackboneRestraints(
        fixed,
        p,
        lengths,
        sigmas,
        sigmas == _BOND_SCALE,
        incidence,
        np.asarray(quartets, dtype=np.intp).reshape(-1, 4),
        np.asarray(volumes),
        np.asarray(scales),
    )


def _axes(fixed: _Array) -> _Array:
    if len(fixed) < 3:
        raise GeometryPlacementError("too few positive anchors to orient the backbone")

    def longest_unit(vectors: _Array) -> _Array:
        direction = vectors[np.argmax(np.linalg.norm(vectors, axis=1))]
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            raise GeometryPlacementError("collinear backbone anchors")
        return direction / norm

    delta = fixed - fixed[0]
    first = longest_unit(delta)
    second = longest_unit(delta - (delta @ first)[:, None] * first)
    return np.array((first, second, np.cross(first, second)), dtype=np.float64)


def _seed(
    fragments: tuple[_Fragment, ...],
    targets: tuple[AtomRef, ...],
    visible: Mapping[AtomRef, _Array],
    axes: _Array,
) -> _Array:
    known = dict(visible)
    for _ in targets:
        best_count = 2
        guess: dict[AtomRef, _Array] = {}
        for frag in fragments:
            ks = frag.names
            ids = [i for i, k in enumerate(ks) if k in known]
            if len(ids) <= best_count or not any(
                k in targets and k not in known for k in ks
            ):
                continue
            source, dest = frag.ideal[ids], np.array([known[ks[i]] for i in ids])
            if (
                np.linalg.matrix_rank(
                    (source - source.mean(axis=0)).T @ (dest - dest.mean(axis=0)),
                    tol=1e-8,
                )
                < 2
            ):
                continue
            fit = RigidTransform.fit(source, dest)
            if fit is not None:
                best_count = len(ids)
                guess = {
                    k: p
                    for k, p in zip(ks, fit.apply_many(frag.ideal), strict=True)
                    if k in targets and k not in known
                }
        if not guess:
            break
        known.update(guess)
    pending = {k: i for i, k in enumerate(targets) if k not in known}
    while pending:
        steps = {}
        for k, i in pending.items():
            neighbors = {
                a
                for frag in fragments
                if k in frag.names
                for a in frag.names
                if a in known
            }
            if neighbors:
                steps[k] = (
                    np.mean([known[a] for a in sorted(neighbors)], axis=0)
                    + 1.2 * axes[i % 3]
                )
        if not steps:
            raise GeometryPlacementError(
                "no positive anchor connected to " + next(iter(pending)).display_token()
            )
        known.update(steps)
        for k in steps:
            del pending[k]
    return np.array([known[k] for k in targets])


@dataclass(frozen=True, slots=True)
class BackboneFit:
    """One connected set of unknowns in the peptide and alpha-carbon templates."""

    targets: tuple[AtomRef, ...]
    planes: tuple[tuple[AtomRef, ...], ...]
    alphas: tuple[tuple[AtomRef, ...], ...]

    @classmethod
    def connected(
        cls,
        targets: frozenset[AtomRef],
        sites: Iterable[ResidueSite],
        following: Mapping[ResidueId, ResidueSite],
    ) -> Iterator["BackboneFit"]:
        """Join fragments only through a target; sharing an observation is harmless."""
        target_ids = {ref.residue_id for ref in targets}
        planes: set[tuple[AtomRef, ...]] = set()
        alphas: set[tuple[AtomRef, ...]] = set()
        for site in sites:
            rid = site.residue_id
            if rid in target_ids:
                names = _ALPHA_NAMES[:3] if site.component_id == "GLY" else _ALPHA_NAMES
                alphas.add(tuple(AtomRef(rid, k) for k in names))
            right = following.get(rid)
            if right is not None and (
                rid in target_ids or right.residue_id in target_ids
            ):
                amide = (
                    ("N", "CA", "CD") if right.component_id == "PRO" else ("N", "CA")
                )
                planes.add(
                    tuple(AtomRef(rid, k) for k in ("CA", "C", "O"))
                    + tuple(AtomRef(right.residue_id, k) for k in amide)
                )

        incident: dict[AtomRef, list[tuple[AtomRef, ...]]] = defaultdict(list)
        for fragment in planes | alphas:
            for ref in targets.intersection(fragment):
                incident[ref].append(fragment)
        visited: set[AtomRef] = set()
        for root in sorted(targets):
            if root in visited:
                continue
            members = {root}
            fragments: set[tuple[AtomRef, ...]] = set()
            queue = [root]
            while queue:
                for fragment in incident[queue.pop()]:
                    if fragment in fragments:
                        continue
                    fragments.add(fragment)
                    added = targets.intersection(fragment) - members
                    queue.extend(added)
                    members.update(added)
            visited.update(members)
            yield cls(
                tuple(sorted(members)),
                tuple(sorted(fragments & planes)),
                tuple(sorted(fragments & alphas)),
            )

    def anchor_refs(self) -> tuple[AtomRef, ...]:
        return tuple(
            sorted(
                {k for frag in (*self.planes, *self.alphas) for k in frag}
                - set(self.targets)
            )
        )

    def place(self, anchors: Mapping[AtomRef, Vec3]) -> dict[AtomRef, Vec3]:
        """Return the best fit unless the search finds distinct admissible placements."""
        if set(self.targets).intersection(anchors):
            raise ValueError("a target cannot supply an anchor")
        if len(self.targets) > _MAX_TARGETS_PER_FIT:
            raise GeometryPlacementError(
                "coupled backbone fit exceeds local search budget"
            )
        keys = tuple(k for k in self.anchor_refs() if k in anchors)
        visible = {k: anchors[k].to_array() for k in keys}
        fixed = np.array(list(visible.values()))
        axes = _axes(fixed)
        drift = 1.8 * np.array(
            [
                axes[(i + 1) % 3] + 0.5 * axes[(i + 2) % 3]
                for i in range(len(self.targets))
            ]
        )
        roots: list[tuple[float, _Array]] = []
        alphas = tuple(_Fragment(a, _ALPHA[: len(a)], False) for a in self.alphas)
        options: list[list[tuple[_Fragment, float]]] = []
        for plane in self.planes:
            # When the amide substituents are absent, cis and trans give
            # identical coordinates for every participating atom.
            states = (
                (False, True)
                if any(k in visible or k in self.targets for k in plane[4:])
                else (False,)
            )
            choices = []
            for cis in states:
                frag = _Fragment(plane, _amide(cis, len(plane) == 6), True)
                if (score := frag.observed_span_score(visible)) is not None:
                    choices.append((frag, score))
            if not choices:
                raise GeometryPlacementError(
                    "observed anchors fit neither cis nor trans"
                )
            options.append(choices)
        if prod(len(choices) for choices in options) > _MAX_CIS_TRANS_BRANCHES:
            raise GeometryPlacementError(
                "coupled backbone fit exceeds local search budget"
            )
        for branch in product(*options):
            fragments = tuple(f for f, _ in branch) + alphas
            fixed_score = sum(score for _, score in branch)
            restraints = _restraints(fragments, self.targets + keys, fixed)
            if restraints is None:
                continue
            seed = _seed(fragments, self.targets, visible, axes)
            # Two observed atoms fix a line, not the orientation about it.
            opposite = [
                p
                for f in fragments
                if (p := f.opposite_seed(seed, self.targets, visible)) is not None
            ]
            for start in (seed, seed + drift, seed - drift, *opposite):
                result = restraints.fit(start)
                if result is not None:
                    score, xyz = result
                    out = {
                        k: Vec3.coerce(v)
                        for k, v in zip(self.targets, xyz, strict=True)
                    }
                    if self.is_plausible(anchors, out):
                        roots.append((score + fixed_score, xyz))
        if not roots:
            raise GeometryPlacementError("no admissible coupled placement")
        _, best = min(roots, key=lambda item: item[0])
        if any(np.linalg.norm(xyz - best, axis=1).max() > 0.35 for _, xyz in roots):
            raise GeometryPlacementError("competing coupled placements")
        return {k: Vec3.coerce(v) for k, v in zip(self.targets, best, strict=True)}

    def is_plausible(
        self,
        anchors: Mapping[AtomRef, Vec3],
        candidate: Mapping[AtomRef, Vec3],
        *,
        admitted: Mapping[AtomRef, Vec3] | None = None,
    ) -> bool:
        """Check a posed template's peptide geometry, handedness and affected bonds."""
        points = {**anchors, **candidate}
        bonds: list[tuple[AtomRef, AtomRef, float]] = []
        for ca, c, o, n, right, *cd in self.planes:
            if not PeptideJunctionGeometry.available_geometry_is_plausible(
                points.get(ca),
                points.get(c),
                points.get(o),
                points.get(n),
                points.get(right),
                tuple(points[k] for k in cd if k in points),
            ):
                return False
            bonds.extend(
                ((ca, c, 1.525), (c, o, 1.231), (c, n, 1.329), (n, right, 1.458))
            )
            if cd:
                bonds.append((n, cd[0], 1.47))
        for n, ca, c, *cb in self.alphas:
            bonds.extend(((ca, c, 1.525), (ca, n, 1.458)))
            if cb:
                bonds.append((ca, cb[0], 1.526))
                if all(k in points for k in (n, ca, c, cb[0])):
                    v, w, b = (
                        points[k].to_array() - points[ca].to_array()
                        for k in (n, c, cb[0])
                    )
                    if np.dot(np.cross(v, w), b) <= 0:
                        return False
        for a, b, ideal in bonds:
            if admitted is None and a not in candidate and b not in candidate:
                continue
            if a not in points or b not in points:
                continue
            length = points[a].distance_to(points[b])
            if abs(length - ideal) <= 0.10:
                continue
            if a in candidate or b in candidate:
                return False
            # A pre-existing strain between fixed anchors survives a rigid change
            # of frame. A new or distorted bond must pass the same length check.
            if admitted is not None and (
                a not in admitted
                or b not in admitted
                or abs(length - admitted[a].distance_to(admitted[b]))
                > BACKBONE_COORDINATE_TOLERANCE
            ):
                return False
        return True
