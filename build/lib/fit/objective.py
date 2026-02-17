# PUT THIS FILE AT:
#   src/coevoTimeShift/fitting/objective.py
#
# =============================================================================
# OBJECTIVE INTERFACE + PARAMETER TRANSFORMS
# =============================================================================
# This file defines the minimal interface that *all fitting algorithms* will use.
#
# The big idea:
#   - Your optimizers (BFGS, Nelder-Mead, etc.) should NOT know anything about
#     coevolution, ODE solving, time-shifts, etc.
#   - They should only know how to call an "Objective" at parameter values
#     and get back:
#       value (scalar), and optionally metadata (parts, diagnostics).
#
# This lets you reuse the same optimizers for:
#   - coevoTimeShift likelihood fitting
#   - fitting toy distributions (normal mean/variance, logistic regression, etc.)
#
# Key design choices:
#   1) We minimize an objective (usually negative log-likelihood, NLL).
#   2) We keep "parts" as a dict (e.g. hostPart, parasitePart) for reporting.
#   3) We support bounds via a transform:
#        unconstrained z in R^d  <->  constrained theta in bounds
#      so BFGS can run in unconstrained space while respecting bounds.
# =============================================================================

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

Array = np.ndarray


@dataclass(frozen=True)
class ObjValue:
    """
    Return type from Objective.evaluate().

    value:
      The scalar objective value to minimize (e.g. NLL = -loglike).

    parts:
      Optional decomposition dictionary for reporting.
      Example:
        {"hostNll": ..., "parasiteNll": ...}
      or for loglike:
        {"hostPart": ..., "parasitePart": ..., "total": ...}

    extras:
      Optional dict for any other debug info you want to carry.
    """
    value: float
    parts: Dict[str, float]
    extras: Dict[str, float]


class Objective:
    """
    Minimal interface required by fitting algorithms.

    You implement:
      - dim
      - evaluate(theta) -> ObjValue

    Convention:
      theta is a 1D numpy array of length dim, representing the parameter vector
      in *its natural constrained space* (e.g. sH in [0,1], nuW >= 0, etc.)
    """

    @property
    def dim(self) -> int:
        raise NotImplementedError

    def evaluate(self, theta: Array) -> ObjValue:
        raise NotImplementedError


@dataclass(frozen=True)
class Bounds:
    """
    Simple bound specification:
      lower[k] <= theta[k] <= upper[k]
    Use np.inf for an unbounded side.

    Example:
      sH, sP in [0.05, 0.95]
      nuW in [1e-6, 2.0]
    """
    lower: Array
    upper: Array

    def __post_init__(self) -> None:
        lo = np.asarray(self.lower, dtype=float).reshape(-1)
        hi = np.asarray(self.upper, dtype=float).reshape(-1)
        if lo.shape != hi.shape:
            raise ValueError("Bounds: lower and upper must have same shape")
        if np.any(lo > hi):
            raise ValueError("Bounds: must have lower <= upper elementwise")
        object.__setattr__(self, "lower", lo)
        object.__setattr__(self, "upper", hi)

    @property
    def dim(self) -> int:
        return int(self.lower.size)


def packDict(keys: Sequence[str], d: Dict[str, float]) -> Array:
    """
    Pack a dict into a vector in a fixed key order.
    """
    return np.array([float(d[k]) for k in keys], dtype=float)


def unpackDict(keys: Sequence[str], theta: Array) -> Dict[str, float]:
    """
    Unpack a vector into a dict in a fixed key order.
    """
    theta = np.asarray(theta, dtype=float).reshape(-1)
    if theta.size != len(keys):
        raise ValueError("unpackDict: theta size mismatch")
    return {k: float(theta[i]) for i, k in enumerate(keys)}


class LogisticBoxTransform:
    """
    Transform between unconstrained z in R^d and bounded theta in (lo, hi).

      theta = lo + (hi-lo) * sigmoid(z)

    This is extremely convenient for BFGS:
      - optimize z in R^d (unconstrained)
      - map to theta inside bounds automatically
      - no need to rely on box-constrained optimizers

    IMPORTANT:
      This transform requires finite lo and hi for each coordinate.
      If some coordinates are unbounded, do not use this transform for them
      (either use identity, or a different transform).
    """

    def __init__(self, bounds: Bounds, *, eps: float = 1e-12) -> None:
        self.bounds = bounds
        self.eps = float(eps)

        lo = self.bounds.lower
        hi = self.bounds.upper
        if np.any(~np.isfinite(lo)) or np.any(~np.isfinite(hi)):
            raise ValueError("LogisticBoxTransform requires finite bounds for all dims")
        if np.any(hi - lo <= 0.0):
            raise ValueError("LogisticBoxTransform requires hi > lo")

    def toTheta(self, z: Array) -> Array:
        z = np.asarray(z, dtype=float).reshape(-1)
        if z.size != self.bounds.dim:
            raise ValueError("toTheta: dimension mismatch")

        lo = self.bounds.lower
        hi = self.bounds.upper
        # sigmoid in a stable-ish way
        sig = 1.0 / (1.0 + np.exp(-z))
        theta = lo + (hi - lo) * sig
        # keep away from exact endpoints to avoid log(0) etc in downstream calls
        theta = np.minimum(np.maximum(theta, lo + self.eps), hi - self.eps)
        return theta

    def toZ(self, theta: Array) -> Array:
        theta = np.asarray(theta, dtype=float).reshape(-1)
        if theta.size != self.bounds.dim:
            raise ValueError("toZ: dimension mismatch")

        lo = self.bounds.lower
        hi = self.bounds.upper
        # clamp inside open interval to avoid division by zero
        t = np.minimum(np.maximum(theta, lo + self.eps), hi - self.eps)
        u = (t - lo) / (hi - lo)
        # inverse sigmoid: log(u/(1-u))
        return np.log(u) - np.log1p(-u)


class PenalizedObjective(Objective):
    """
    Wrap an objective and add a soft penalty for being outside bounds.
    Useful if you want Nelder-Mead to stay near a feasible region without
    doing transforms.

    penalty(theta) = weight * sum( violation^2 )

    where violation is distance outside [lo,hi].
    """

    def __init__(self, base: Objective, bounds: Bounds, *, weight: float = 1e6) -> None:
        if base.dim != bounds.dim:
            raise ValueError("PenalizedObjective: dim mismatch between base objective and bounds")
        self._base = base
        self._bounds = bounds
        self._weight = float(weight)

    @property
    def dim(self) -> int:
        return self._base.dim

    def evaluate(self, theta: Array) -> ObjValue:
        theta = np.asarray(theta, dtype=float).reshape(-1)
        lo = self._bounds.lower
        hi = self._bounds.upper

        below = np.maximum(lo - theta, 0.0)
        above = np.maximum(theta - hi, 0.0)
        viol = below + above
        pen = self._weight * float(np.sum(viol * viol))

        out = self._base.evaluate(theta)
        parts = dict(out.parts)
        extras = dict(out.extras)
        parts["penalty"] = pen
        return ObjValue(value=float(out.value + pen), parts=parts, extras=extras)