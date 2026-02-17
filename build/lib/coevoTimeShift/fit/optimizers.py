# PUT THIS FILE AT:
#   src/coevoTimeShift/fitting/optimizers.py
#
# =============================================================================
# OPTIMIZER WRAPPERS (BFGS + NELDER-MEAD)
# =============================================================================
# This file implements "classic fitting algorithms" in a way that is:
#   - reusable across objectives
#   - returns consistent outputs:
#       MLE estimate / max loglike (or min objective)
#       convergence flag
#       history
#       number of evaluations
#
# Important conventions:
#   - We MINIMIZE objective.value.
#   - For likelihood fitting, objective.value should be NLL = -loglike.
#
# BFGS:
#   - typically needs unconstrained parameters.
#   - we support bounds by optimizing in unconstrained z-space and mapping
#     z -> theta via LogisticBoxTransform.
#
# Nelder-Mead:
#   - works in original theta space.
#   - you can optionally wrap the objective with PenalizedObjective to keep it
#     within bounds.
# =============================================================================

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from coevoTimeShift.fit.objective import (
    Array,
    Bounds,
    LogisticBoxTransform,
    ObjValue,
    Objective,
    PenalizedObjective,
)


@dataclass(frozen=True)
class FitResult:
    """
    Standardized output from all fitters.

    thetaHat:
      Best parameter vector (in natural theta space).

    objVal:
      Best objective value (minimum found).

    success:
      Whether optimizer claims convergence.

    message:
      Optimizer status message.

    nEval:
      Number of objective evaluations.

    history:
      A list of dicts, each containing:
        - "theta": parameter vector
        - "value": objective scalar
        - optional extra keys for parts/extras
      This is extremely useful for debugging/plots.
    """
    thetaHat: Array
    objVal: float
    success: bool
    message: str
    nEval: int
    history: List[Dict[str, object]]


def fitBfgs(
    *,
    obj: Objective,
    theta0: Array,
    bounds: Bounds,
    maxIter: int = 200,
    tol: float = 1e-6,
) -> FitResult:
    """
    BFGS in unconstrained z-space using LogisticBoxTransform.

    Requirements:
      - finite bounds for each parameter (needed for logistic transform)
      - objective evaluated in theta-space

    Inputs:
      theta0 must be feasible (inside bounds).
    """
    theta0 = np.asarray(theta0, dtype=float).reshape(-1)
    if theta0.size != obj.dim:
        raise ValueError("fitBfgs: theta0 dim mismatch")
    if bounds.dim != obj.dim:
        raise ValueError("fitBfgs: bounds dim mismatch")

    tr = LogisticBoxTransform(bounds)
    z0 = tr.toZ(theta0)

    history: List[Dict[str, object]] = []
    nEval = 0

    def f(z: Array) -> float:
        nonlocal nEval
        theta = tr.toTheta(z)
        out = obj.evaluate(theta)
        nEval += 1
        history.append(
            {
                "theta": theta.copy(),
                "value": float(out.value),
                **{f"part_{k}": float(v) for k, v in out.parts.items()},
                **{f"extra_{k}": float(v) for k, v in out.extras.items()},
            }
        )
        return float(out.value)

    res = minimize(
        fun=f,
        x0=z0,
        method="BFGS",
        options={"maxiter": int(maxIter), "gtol": float(tol), "disp": False},
    )

    thetaHat = tr.toTheta(res.x)
    objVal = float(res.fun)

    return FitResult(
        thetaHat=thetaHat,
        objVal=objVal,
        success=bool(res.success),
        message=str(res.message),
        nEval=int(nEval),
        history=history,
    )


def fitNelderMead(
    *,
    obj: Objective,
    theta0: Array,
    bounds: Optional[Bounds] = None,
    usePenalty: bool = True,
    penaltyWeight: float = 1e6,
    maxIter: int = 400,
    tol: float = 1e-6,
) -> FitResult:
    """
    Nelder-Mead in theta-space.

    If bounds are provided and usePenalty=True:
      we wrap the objective with a soft penalty to discourage leaving bounds.

    This keeps the implementation simple and stable for debugging.
    """
    theta0 = np.asarray(theta0, dtype=float).reshape(-1)
    if theta0.size != obj.dim:
        raise ValueError("fitNelderMead: theta0 dim mismatch")

    history: List[Dict[str, object]] = []
    nEval = 0

    baseObj: Objective = obj
    if bounds is not None and usePenalty:
        baseObj = PenalizedObjective(obj, bounds, weight=float(penaltyWeight))

    def f(theta: Array) -> float:
        nonlocal nEval
        theta = np.asarray(theta, dtype=float).reshape(-1)
        out = baseObj.evaluate(theta)
        nEval += 1
        history.append(
            {
                "theta": theta.copy(),
                "value": float(out.value),
                **{f"part_{k}": float(v) for k, v in out.parts.items()},
                **{f"extra_{k}": float(v) for k, v in out.extras.items()},
            }
        )
        return float(out.value)

    res = minimize(
        fun=f,
        x0=theta0,
        method="Nelder-Mead",
        options={"maxiter": int(maxIter), "xatol": float(tol), "fatol": float(tol), "disp": False},
    )

    thetaHat = np.asarray(res.x, dtype=float).reshape(-1)
    objVal = float(res.fun)

    return FitResult(
        thetaHat=thetaHat,
        objVal=objVal,
        success=bool(res.success),
        message=str(res.message),
        nEval=int(nEval),
        history=history,
    )