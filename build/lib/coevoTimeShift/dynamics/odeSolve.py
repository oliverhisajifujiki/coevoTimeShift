from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp

# src/coevoTimeShift/dynamics/odeSolve.py

Array = np.ndarray


@dataclass
class Trajectory:
    """
    Stores a deterministic trajectory (pH(t), pP(t)) and provides fast evaluation.

    Conventions:
      state(t) = (pH(t), pP(t)) where each is a frequency in [0,1].

    The solver stores values on tGrid and supports linear interpolation via eval(t).
    """
    tGrid: Array
    pH: Array
    pP: Array

    def eval(self, t: float) -> Tuple[float, float]:
        """
        Evaluate (pH(t), pP(t)) by linear interpolation over the stored tGrid.
        """
        tMin = float(self.tGrid[0])
        tMax = float(self.tGrid[-1])

        if t <= tMin:
            return float(self.pH[0]), float(self.pP[0])
        if t >= tMax:
            return float(self.pH[-1]), float(self.pP[-1])

        pHVal = float(np.interp(t, self.tGrid, self.pH))
        pPVal = float(np.interp(t, self.tGrid, self.pP))
        return pHVal, pPVal


def solveDynamics(
    rhsFunc: Callable[[float, Array], Array],
    tGrid: Array,
    y0: Array,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    method: str = "RK45",
    maxStep: Optional[float] = None,
) -> Trajectory:
    """
    Solve y' = rhsFunc(t, y) on the time grid tGrid.

    Inputs:
      rhsFunc: function (t, y) -> dy/dt, already closed over params (use lambda)
      tGrid: 1D array of times (must be increasing)
      y0: initial state array of shape (2,) [pH0, pP0]

    Returns:
      Trajectory with pH and pP arrays aligned to tGrid.
    """
    tGrid = np.asarray(tGrid, dtype=float)
    if tGrid.ndim != 1:
        raise ValueError("tGrid must be a 1D array")
    if tGrid.size < 2:
        raise ValueError("tGrid must have at least two time points")
    if not np.all(np.diff(tGrid) > 0):
        raise ValueError("tGrid must be strictly increasing")

    y0 = np.asarray(y0, dtype=float)
    if y0.shape != (2,):
        raise ValueError(f"y0 must have shape (2,); got {y0.shape}")

    tSpan = (float(tGrid[0]), float(tGrid[-1]))

    solveKwargs = {
        "fun": rhsFunc,
        "t_span": tSpan,
        "y0": y0,
        "t_eval": tGrid,
        "rtol": rtol,
        "atol": atol,
        "method": method,
    }
    if maxStep is not None:
        solveKwargs["max_step"] = float(maxStep)

    sol = solve_ivp(**solveKwargs)

    if not sol.success:
        raise RuntimeError(f"ODE solve failed: {sol.message}")

    pH = sol.y[0, :].astype(float, copy=False)
    pP = sol.y[1, :].astype(float, copy=False)

    return Trajectory(tGrid=tGrid, pH=pH, pP=pP)