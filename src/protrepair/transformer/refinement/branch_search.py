"""Bounded torsion search for newly attached branches, before actual H assembly."""

from collections.abc import Callable, Iterator
from itertools import combinations
from math import ceil, prod

import numpy as np
from numpy.typing import NDArray

from protrepair.diagnostics.clash_topology_rules import (
    HYDROGEN_BOND_MIN_DISTANCE_ANGSTROM,
)
from protrepair.diagnostics.clashes import (
    AtomSite,
    ClashDetectionContext,
    should_ignore_pair,
)
from protrepair.structure import AtomRef, ResidueId
from protrepair.transformer.completion.heavy.branch_motion import (
    BranchMotion,
    UnsupportedBranch,
)

_Float = NDArray[np.float64]
_Cloud = dict[ResidueId, _Float]

# Trial allocations, not thresholds for accepting a structure.
MAX_ALTERNATE_ASSEMBLIES = 4
_GRID_LIMIT = 12000
_STARTS = 4
_BATCH = 128


def _cutoff(ctx: ClashDetectionContext, a: AtomSite, b: AtomSite) -> float:
    if should_ignore_pair(a, b, policy=ctx.policy) or ctx.topology_expects_disulfide(
        a, b
    ):
        return 0.0
    d = ctx.allowed_distance_by_element_pair[a.element, b.element]
    if a.is_hydrogen() != b.is_hydrogen():
        h, other = (a, b) if a.is_hydrogen() else (b, a)
        parent = h.context.hydrogen_anchor_by_name.get(h.atom_name)
        chemistry = h.context.polar_chemistry
        # Do not prune a possible polar contact on the unrotated donor angle.
        if (
            parent
            and chemistry.supports_donor(AtomRef(h.residue_id, parent))
            and other.atom_name in chemistry.acceptor_names(other.residue_id)
        ):
            return min(d, HYDROGEN_BOND_MIN_DISTANCE_ANGSTROM)
    return d


class _Pocket:
    """Vectorize only the pairs within reach of the moving atom's pivot."""

    def __init__(
        self,
        ctx: ClashDetectionContext,
        moving: tuple[BranchMotion, ...],
        sites: dict[AtomRef, AtomSite],
        fixed: list[AtomSite],
        pinned: dict[AtomRef, _Float],
    ) -> None:
        self.moving = moving
        self.start = np.concatenate([m.seed for m in moving])
        self.torsions = np.concatenate(
            [np.arange(len(m.seed)) < m.turns for m in moving]
        )
        self.offsets = np.cumsum([len(m.seed) for m in moving])[:-1]
        mobile = [sites[r] for m in moving for r in m.refs]
        pos = np.array(
            [pinned.get(a.atom_ref(), a.geometry.position.to_array()) for a in fixed]
        ).reshape(-1, 3)
        # The angular slack covers three-decimal coordinate rounding of both arms.
        shortest = min(
            float(np.linalg.norm(m.points[n] - m.center))
            for m in moving
            for n in (*m.branch.arms, m.branch.isotope)
        )
        self.pad = 2 * np.degrees(
            np.arcsin(min(1.0, np.sqrt(3) * 0.001 / max(1.0e-12, shortest)))
        )
        i, j, gaps = [], [], []
        offset = 0
        for m in moving:
            radii = np.linalg.norm(pos - m.center, axis=1)
            for ref, reach in zip(m.refs, m.reach, strict=True):
                for idx in np.flatnonzero(
                    radii <= reach + ctx.candidate_cell_size_angstrom
                ):
                    cutoff = _cutoff(ctx, sites[ref], fixed[idx])
                    if cutoff > 0 and radii[idx] <= reach + cutoff + 0.002:
                        i.append(offset)
                        j.append(idx)
                        gaps.append(cutoff)
                offset += 1
        self.left = np.asarray(i, dtype=int)
        self.obstacles = pos[j]
        pairs = [
            (u, v, d)
            for u, a in enumerate(mobile)
            for v in range(u + 1, len(mobile))
            if (d := _cutoff(ctx, a, mobile[v])) > 0
        ]
        self.u = np.array([u for u, _, _ in pairs], dtype=int)
        self.v = np.array([v for _, v, _ in pairs], dtype=int)
        self.cuts = np.array([*gaps, *(d for _, _, d in pairs)])

    def margins(self, q: _Float) -> _Float:
        posed = [
            m.pose(part)
            for m, part in zip(
                self.moving, np.split(q, self.offsets, axis=1), strict=True
            )
        ]
        x = np.concatenate([p for p, _ in posed], axis=1)
        diff = np.concatenate(
            (x[:, self.left] - self.obstacles, x[:, self.u] - x[:, self.v]), axis=1
        )
        clearance = np.sqrt(np.sum(diff * diff, axis=2)) - self.cuts
        # Convert the angular shortfall to arc length at unit radius for the search.
        angles = np.concatenate([a for _, a in posed], axis=1)
        return np.column_stack((clearance, np.deg2rad(angles - self.pad)))

    def cloud(self, q: _Float) -> _Cloud:
        return {
            m.branch.residue_id: m.pose(part[None, :])[0][0]
            for m, part in zip(self.moving, np.split(q, self.offsets), strict=True)
        }

    def fit(self, seed: _Float, *, bend: bool) -> _Float:
        """Reduce squared shortfalls with damped least squares on the active pairs."""
        q = seed.copy()
        scale = np.where(self.torsions, 15.0, float(bend))
        low = np.where(self.torsions, -np.inf, np.minimum(-2.0, self.start))
        high = np.where(self.torsions, np.inf, np.maximum(2.0, self.start))
        step = np.eye(len(q)) * scale * 1.0e-5
        damping = 0.001
        for _ in range(48):
            margins = self.margins(q + np.vstack((np.zeros_like(q), step)))
            gap = np.minimum(margins[0] - 0.002, 0.0)
            if np.min(gap) >= -0.001:
                break
            active = gap < 0
            jac = ((margins[1:, active] - margins[0, active]) / 1.0e-5).T
            direction = np.linalg.solve(
                jac.T @ jac + damping * np.eye(len(q)), -jac.T @ gap[active]
            )
            # Re-solve without columns pressing against a bound.
            blocked = ((q <= low) & (direction < 0)) | ((q >= high) & (direction > 0))
            if blocked.any():
                jac[:, blocked] = 0
                direction = np.linalg.solve(
                    jac.T @ jac + damping * np.eye(len(q)), -jac.T @ gap[active]
                )
            offers = np.clip(
                q + np.exp2(-np.arange(5.0))[:, None] * scale * direction, low, high
            )
            costs = np.sum(np.minimum(self.margins(offers) - 0.002, 0.0) ** 2, axis=1)
            if costs.min() < gap @ gap:
                q = offers[costs.argmin()]
                damping = max(1.0e-8, damping * 0.5)
            else:
                damping *= 10
                if damping > 100:
                    break
        return q


def _turns(spacing: int) -> tuple[int, ...]:
    return (0, *(s * d for d in range(spacing, 180, spacing) for s in (1, -1)), 180)


def _grid(lengths: tuple[int, ...], limit: int = _GRID_LIMIT) -> list[NDArray[np.intp]]:
    """Index a bounded subset of a product without materializing the product."""
    count = prod(lengths)
    n = min(count, limit)
    # Keep the product in Python integers, even when there are many pivots.
    rows = (
        range(n) if n == count else [i * (count - 1) // max(1, n - 1) for i in range(n)]
    )
    result = []
    for size in lengths:
        count //= size
        result.append(
            np.fromiter(((i // count) % size for i in rows), dtype=np.intp, count=n)
        )
    return result


def _menu(pocket: _Pocket) -> Iterator[_Float]:
    """Keep clear turns, or the best near misses if the grid found none."""
    (m,) = pocket.moving
    root_turns, other_turns = _turns(5), np.array(_turns(15))
    roots = np.tile(m.seed, (len(root_turns), 1))
    roots[:, 0] = root_turns
    _, angles = m.pose(roots)
    room = angles.min(axis=1)
    roots = roots[room >= min(pocket.pad, room.max())]
    # Visit each retained root before trying another distal combination.
    lengths = (len(other_turns),) * (m.turns - 1)
    rounds = min(prod(lengths), ceil(_GRID_LIMIT / len(roots)))
    distal = _grid(lengths, rounds)
    root_indices = np.tile(np.arange(len(roots)), rounds)[:_GRID_LIMIT]
    found = False
    best = []
    for start in range(0, len(root_indices), _BATCH):
        batch = slice(start, start + _BATCH)
        q = roots[root_indices[batch]]
        for j, indices in enumerate(distal, 1):
            q[:, j] = other_turns[
                indices[np.arange(start, start + len(q)) // len(roots)]
            ]
        worst = pocket.margins(q).min(axis=1)
        clear = q[worst >= -1.0e-9]
        if len(clear):
            found = True
            best.clear()
            yield clear
        elif not found:
            best.extend(zip(worst, q, strict=True))
    if not found:
        yield np.stack([q for _, q in sorted(best, key=lambda t: -t[0])[:_STARTS]])


def _starts(pocket: _Pocket, menus: list[_Float]) -> Iterator[_Float]:
    columns = _grid(tuple(len(rows) for rows in menus))
    rows = np.column_stack([a[i] for a, i in zip(menus, columns, strict=True)])
    scores = np.concatenate(
        [
            pocket.margins(rows[i : i + _BATCH]).min(axis=1)
            for i in range(0, len(rows), _BATCH)
        ]
    )
    selected: list[_Float] = []
    for idx in np.argsort(-scores, kind="stable"):
        angles = rows[idx, pocket.torsions]
        if all(
            np.linalg.norm((angles - old + 180) % 360 - 180) > 45 for old in selected
        ):
            yield rows[idx]
            selected.append(angles)
            if len(selected) == _STARTS:
                break


def branch_poses(
    ctx: ClashDetectionContext,
    motions: tuple[BranchMotion, ...],
    *,
    is_placeholder: Callable[[AtomRef], bool],
) -> Iterator[dict[ResidueId, NDArray[np.float64]]]:
    """Offer torsion fits before considering changes to supported angles.

    Parameters
    ----------
    ctx : ClashDetectionContext
        Provisional H-bearing structure used only for proposal scoring.
    motions : tuple of BranchMotion
        Independent internal coordinates for each newly attached tree.
    is_placeholder : callable
        Identify unplaced background H on the provisional pose.

    Yields
    ------
    dict
        Per-residue XYZ arrays, including provisional H for scoring only.
    """
    moving = frozenset(r for m in motions for r in m.refs)
    sites = {a.atom_ref(): a for a in ctx.atom_sites}
    if not moving.issubset(sites):
        raise UnsupportedBranch("branch atom unavailable for contact assessment")

    # Pins use the selected pose. Only sites outside all branches read seed XYZ.
    sites = dict(sorted(sites.items()))
    background = {
        r
        for r, site in sites.items()
        if r not in moving and not (site.is_hydrogen() and is_placeholder(r))
    }
    obstacles = [a for r, a in sites.items() if r in background]

    def pocket_for(
        free: tuple[BranchMotion, ...], pins: dict[AtomRef, _Float]
    ) -> _Pocket:
        fixed = obstacles
        if pins:
            fixed = [a for r, a in sites.items() if r in background or r in pins]
        return _Pocket(ctx, free, sites, fixed, pins)

    singles = {m: pocket_for((m,), {}) for m in motions}
    offers = {m: _menu(pocket) for m, pocket in singles.items()}
    first = {m: next(menu) for m, menu in offers.items()}
    chosen = {}
    reopen = set()
    for m, pocket in singles.items():
        q = first[m][0]
        chosen.update(pocket.cloud(q))
        if pocket.margins(q[None, :]).min() < -1.0e-9:
            reopen.add(m)
    for a, b in combinations(motions, 2):
        x, y = chosen[a.branch.residue_id], chosen[b.branch.residue_id]
        d = np.linalg.norm(x[:, None, :] - y, axis=-1)
        if any(
            d[i, j] < _cutoff(ctx, sites[a.refs[i]], sites[b.refs[j]])
            for i, j in zip(
                *np.where(d < ctx.candidate_cell_size_angstrom), strict=True
            )
        ):
            reopen.update((a, b))
    if not reopen:
        yield chosen
        # A real regenerated H can still conflict despite the proxy.
        reopen.update(motions)
    free = tuple(m for m in motions if m in reopen)
    pinned = {
        r: point
        for m in motions
        if m not in reopen
        for r, point in zip(m.refs, chosen[m.branch.residue_id], strict=True)
    }
    # One Jacobian evaluation must fit in a trial batch, including the base pose.
    if sum(len(m.seed) for m in free) + 1 > _BATCH:
        raise UnsupportedBranch("coupled branch fit exceeds the trial batch budget")
    pocket = pocket_for(free, pinned)
    menus = [np.concatenate((first[m], *offers[m])) for m in free]
    starts = tuple(_starts(pocket, menus))
    for bend in (False, True):
        if bend and pocket.torsions.all():
            break
        for seed in starts:
            q = pocket.fit(seed, bend=bend)
            if pocket.margins(q[None, :]).min() >= -1.0e-9:
                yield chosen | pocket.cloud(q)
