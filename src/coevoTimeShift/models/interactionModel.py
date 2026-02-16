from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

# src/coevoTimeShift/models/interactionModel.py

Array = np.ndarray


@dataclass(frozen=True)
class InteractionParams:
    """
    Generic 2-allele host/parasite interaction model driven by alpha.

    Conventions (fixed):
      - allele order is (A, a) for both species
      - host frequency vector:    x = (pH, 1 - pH)
      - parasite frequency vector: y = (pP, 1 - pP)
      - alpha[i, j] = successful infection of host allele i by parasite allele j
        where i, j index (A, a) in that order

    Modeling assumptions (explicit choices):
      - parasite gets benefit from infection success (no explicit penalty for failure):
          wP_j = omegaP * (1 + sP * J_j) - costP_j
      - host is harmed by infection:
          wH_i = omegaH * (1 - sH * I_i) - costH_i
      - costs are additive and tied to allele A:
          costH_A = cH, costH_a = 0
          costP_A = cP, costP_a = 0
    """

    alphaMtrx: Array  # shape (2, 2), rows host (A,a), cols parasite (A,a)
    sH: float
    sP: float
    omegaH: float = 1.0
    omegaP: float = 1.0
    cH: float = 0.0
    cP: float = 0.0


def _clamp01(x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x


def _freqVec(p: float) -> Array:
    """
    Returns (A, a) frequency vector: (p, 1-p).
    """
    return np.array([p, 1.0 - p], dtype=float)


def _validateParams(params: InteractionParams) -> None:
    alpha = np.asarray(params.alphaMtrx, dtype=float)
    if alpha.shape != (2, 2):
        raise ValueError(f"alphaMtrx must have shape (2,2); got {alpha.shape}")

    if params.omegaH < 0.0 or params.omegaP < 0.0:
        raise ValueError("omegaH and omegaP must be nonnegative")

    if params.cH < 0.0 or params.cP < 0.0:
        raise ValueError("cH and cP must be nonnegative")


def infectionPressures(pP: float, params: InteractionParams) -> Array:
    """
    Host-side infection pressures I_i(pP) for i in (A, a).

    I = alpha * y, where y = (pP, 1-pP).
    Returns:
      I[0] = I_A, I[1] = I_a
    """
    alpha = np.asarray(params.alphaMtrx, dtype=float)
    y = _freqVec(pP)  # (A,a)
    return alpha @ y


def infectionSuccesses(pH: float, params: InteractionParams) -> Array:
    """
    Parasite-side infection successes J_j(pH) for j in (A, a).

    J = alpha^T * x, where x = (pH, 1-pH).
    Returns:
      J[0] = J_A, J[1] = J_a
    """
    alpha = np.asarray(params.alphaMtrx, dtype=float)
    x = _freqVec(pH)  # (A,a)
    return alpha.T @ x


def alleleFitnesses(pH: float, pP: float, params: InteractionParams) -> Tuple[Array, Array]:
    """
    Returns (wH, wP) where:
      wH is length-2 array for host alleles (A,a)
      wP is length-2 array for parasite alleles (A,a)
    """
    _validateParams(params)

    pH = _clamp01(float(pH)) 
    pP = _clamp01(float(pP))

    I = infectionPressures(pP, params)   # host infection pressure for (A,a)
    J = infectionSuccesses(pH, params)   # parasite success for (A,a)

    # additive costs tied to allele A
    costH = np.array([params.cH, 0.0], dtype=float)  # (A,a)
    costP = np.array([params.cP, 0.0], dtype=float)  # (A,a)

    # host harmed by infection
    wH = params.omegaH - params.sH * I - costH

    # parasite benefited by infection success
    wP = params.omegaP + params.sP * J - costP

    return wH, wP


def meanFitness(pH: float, pP: float, params: InteractionParams) -> Tuple[float, float]:
    """
    Mean fitnesses (wHbar, wPbar) under allele frequencies (A,a).
    """
    pH = _clamp01(float(pH))
    pP = _clamp01(float(pP))

    x = _freqVec(pH)
    y = _freqVec(pP)

    wH, wP = alleleFitnesses(pH, pP, params)
    wHbar = float(x @ wH)
    wPbar = float(y @ wP)
    return wHbar, wPbar


def rhs(t: float, y: Array, params: InteractionParams) -> Array:
    """
    Right-hand side of the ODE system y' = rhs(t, y, params).

    State:
      y[0] = pH (freq of host allele A)
      y[1] = pP (freq of parasite allele A)

    Dynamics (2-allele replicator form):
      dpH/dt = pH(1-pH) * (wH_A - wH_a)
      dpP/dt = pP(1-pP) * (wP_A - wP_a)
    """
    pH = float(y[0])
    pP = float(y[1])

    pH = _clamp01(pH)
    pP = _clamp01(pP)

    wH, wP = alleleFitnesses(pH, pP, params)

    deltaWH = float(wH[0] - wH[1])  # wH_A - wH_a
    deltaWP = float(wP[0] - wP[1])  # wP_A - wP_a

    dpH = pH * (1.0 - pH) * deltaWH
    dpP = pP * (1.0 - pP) * deltaWP

    return np.array([dpH, dpP], dtype=float)