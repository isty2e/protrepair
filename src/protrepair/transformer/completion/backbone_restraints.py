"""Fit backbone atoms to distances and signed volumes with fixed observations."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from protrepair.geometry.rigid import FloatArray


@dataclass(frozen=True, slots=True)
class BackboneRestraints:
    """Indexed template restraints; free atoms precede fixed atoms."""

    fixed: FloatArray
    pairs: NDArray[np.intp]
    lengths: FloatArray
    distance_scale: FloatArray
    bonded: NDArray[np.bool_]
    incidence: FloatArray
    quartets: NDArray[np.intp]
    volumes: FloatArray
    volume_scale: FloatArray

    def _residual(self, free: FloatArray) -> tuple[FloatArray, FloatArray]:
        xyz = np.concatenate((free, self.fixed))
        delta = xyz[self.pairs[:, 0]] - xyz[self.pairs[:, 1]]
        length = np.maximum(np.linalg.norm(delta, axis=1), 1e-12)
        r = (length - self.lengths) / self.distance_scale
        unit = delta / (length * self.distance_scale)[:, None]
        jac = (unit[:, None, :] * self.incidence[:, :, None]).reshape(-1, free.size)
        if not len(self.quartets):
            return r, jac

        # Derivatives of the signed tetrahedral volume (without the factor 1/6).
        q = self.quartets
        edges = xyz[q[:, 1:]] - xyz[q[:, :1]]
        gradients = np.cross(edges[:, [1, 2, 0]], edges[:, [2, 0, 1]])
        signed = (edges[:, 0] * gradients[:, 0]).sum(axis=1)
        parts = np.concatenate((-gradients.sum(axis=1)[:, None], gradients), axis=1)
        parts /= self.volume_scale[:, None, None]
        block = np.zeros((len(q), len(free), 3))
        row, col = np.where(q < len(free))
        block[row, q[row, col]] = parts[row, col]
        return (
            np.concatenate((r, (signed - self.volumes) / self.volume_scale)),
            np.concatenate((jac, block.reshape(len(q), free.size))),
        )

    def fit(self, seed: FloatArray) -> tuple[float, FloatArray] | None:
        """Return a converged, locally determined fit, or no candidate."""
        x = seed
        damping = 0.08
        r, jac = self._residual(x)
        cost = r @ r
        for _ in range(42):
            grad = np.einsum("ri,r->i", jac, r)
            if np.max(np.abs(grad)) < 1e-4:
                break
            hessian = np.einsum("ri,rj->ij", jac, jac)
            step = np.linalg.solve(
                hessian + np.diag(damping * np.maximum(hessian.diagonal(), 1)), grad
            )
            if np.max(np.abs(step)) < 1e-6:
                if damping >= 1e4:
                    return None
                break
            trial = x - step.reshape(x.shape)
            nr, nj = self._residual(trial)
            nc = nr @ nr
            if nc < cost:
                x, cost, r, jac = trial, nc, nr, nj
                damping = max(1e-7, damping * 0.28)
            else:
                damping *= 5
        else:
            return None
        sv = np.linalg.svd(jac, compute_uv=False)
        distance_errors = r[: len(self.lengths)] * self.distance_scale
        if (
            len(sv) < x.size
            or sv[-1] <= 0.015 * sv[0]
            or np.max(np.abs(r)) > 5
            or np.any(np.abs(distance_errors[self.bonded]) > 0.10)
        ):
            return None
        return float(cost), x
