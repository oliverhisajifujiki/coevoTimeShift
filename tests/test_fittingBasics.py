# PUT THIS FILE AT:
#   tests/test_fittingBasics.py
#
# =============================================================================
# BASIC FITTING TESTS (BFGS + NELDER-MEAD)
# =============================================================================
# The goal here is NOT to prove global optimality.
# The goal is to show that:
#   - our objective interface works end-to-end
#   - our wrappers return sensible outputs
#   - on an "easy" problem, the fit lands near truth
#
# We test two problems:
#
# (A) A toy Normal-mean MLE problem (very easy)
#     This proves optimizers + objective API are usable beyond coevoTimeShift.
#
# (B) A small coevo fit in 2D: fit (sH, sP) with all other params fixed to baseline.
#     This proves the coevo wrapper is wired correctly.
#
# NOTE:
#   This is meant to be fast-ish. If it becomes slow, we can mark the coevo
#   test as @pytest.mark.slow.
# =============================================================================

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pytest

from coevoTimeShift.experiments.timeShift import TimeShiftDesign, TimeShiftExperiment
from coevoTimeShift.fit import Bounds, Objective, ObjValue, fitBfgs, fitNelderMead
from coevoTimeShift.fit.coevoObjective import CoevoBaseline, CoevoTimeShiftNllObjective
from coevoTimeShift.models.interactionModel import InteractionParams


Array = np.ndarray


class NormalMeanNll(Objective):
    """
    Toy objective:
      x_i ~ Normal(mu, 1)
      NLL(mu) = 0.5 * sum (x_i - mu)^2   + const
    We drop constants because optimizers don't care.
    """

    def __init__(self, x: Array) -> None:
        self.x = np.asarray(x, dtype=float).reshape(-1)

    @property
    def dim(self) -> int:
        return 1

    def evaluate(self, theta: Array) -> ObjValue:
        mu = float(np.asarray(theta, dtype=float).reshape(-1)[0])
        val = 0.5 * float(np.sum((self.x - mu) ** 2))
        return ObjValue(value=val, parts={"mu": mu}, extras={})


def alphaMam() -> np.ndarray:
    return np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)


def buildBaselineDesign() -> TimeShiftDesign:
    return TimeShiftDesign.fromDelta(t0=120.0, deltaT=20.0, nEachSide=2, includeZero=True)


def buildDatasetBaseline(seed: int = 0):
    alpha = alphaMam()
    baseParams = InteractionParams(alphaMtrx=alpha, sH=0.6, sP=0.3, cH=0.0, cP=0.0, omegaH=1.0, omegaP=1.0)

    design = buildBaselineDesign()
    expTrue = TimeShiftExperiment(
        params=baseParams,
        pH0=0.3,
        pP0=0.5,
        design=design,
        tMax=400.0,
        nPts=4001,
    )

    rng = np.random.default_rng(int(seed))
    data = expTrue.generate(nLines=20, n=120, nuW=0.05, rng=rng)
    return alpha, design, data


def test_fit_normal_mean_toy() -> None:
    rng = np.random.default_rng(0)
    muTrue = 1.25
    x = rng.normal(loc=muTrue, scale=1.0, size=400)

    obj = NormalMeanNll(x)

    # bounds: mu in [-5, 5] for transform-based BFGS
    bounds = Bounds(lower=np.array([-5.0]), upper=np.array([5.0]))
    theta0 = np.array([0.0])

    resB = fitBfgs(obj=obj, theta0=theta0, bounds=bounds, maxIter=200)
    assert resB.success
    assert abs(resB.thetaHat[0] - float(np.mean(x))) < 1e-2

    resN = fitNelderMead(obj=obj, theta0=theta0, bounds=bounds, usePenalty=True, maxIter=500)
    assert resN.success
    assert abs(resN.thetaHat[0] - float(np.mean(x))) < 1e-2


def test_fit_coevo_sh_sp_2d_smoke() -> None:
    """
    Smoke test: fit (sH, sP) on a small dataset.

    We do not demand extremely tight accuracy because:
      - the likelihood surface can be noisy
      - data are stochastic
    We just want "near-ish" behavior and finiteness.
    """
    alpha, design, data = buildDatasetBaseline(seed=1)

    baseline = CoevoBaseline(
        sH=0.6,
        sP=0.3,
        cH=0.0,
        cP=0.0,
        pH0=0.3,
        pP0=0.5,
        nuW=0.05,
    )

    obj = CoevoTimeShiftNllObjective(
        freeNames=["sH", "sP"],
        baseline=baseline,
        alphaMtrx=alpha,
        design=design,
        tMax=400.0,
        nPts=4001,
        data=data,
    )

    # bounds for sH,sP
    bounds = Bounds(lower=np.array([0.05, 0.05]), upper=np.array([0.95, 0.95]))

    # start away from truth
    theta0 = np.array([0.2, 0.8], dtype=float)

    resB = fitBfgs(obj=obj, theta0=theta0, bounds=bounds, maxIter=120)
    assert np.isfinite(resB.objVal)
    assert resB.thetaHat.shape == (2,)

    resN = fitNelderMead(obj=obj, theta0=theta0, bounds=bounds, usePenalty=True, maxIter=300)
    assert np.isfinite(resN.objVal)
    assert resN.thetaHat.shape == (2,)

    # sanity: best found should not be at boundary in an "easy-ish" case
    # (this can fail in rare cases; if it becomes flaky we can relax/remove)
    assert 0.05 < float(resB.thetaHat[0]) < 0.95
    assert 0.05 < float(resB.thetaHat[1]) < 0.95