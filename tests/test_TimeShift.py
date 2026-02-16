# tests/smokeTestTimeShift.py
#
#
# How to run (from repo root):
#   python tests/smokeTestTimeShift.py
#
# What it tests:
#   1) Basic API works: solve -> expected -> generate
#   2) Shape conventions: obsFit has correct shape and ordering
#   3) Deterministic expected dataset has zero noise and is internally consistent
#   4) nuW=0 in generate() produces WHObs==WHbarTrue and WPObs==WPbarTrue
#   5) Reproducibility: same RNG seed yields identical dataset
#   6) Equilibrium checks:
#        - For MAM alpha=I, (pH,pP)=(1/2,1/2) is an equilibrium (rhs=0)
#        - For GFG alpha=[[1,0],[1,1]], the polymorphic equilibrium matches your thesis
#   7) Omega-invariance check: omegas should not affect replicator rhs (they cancel in deltas)

from __future__ import annotations

import math
import sys

import numpy as np

from coevoTimeShift.experiments.timeShift import TimeShiftDesign, TimeShiftExperiment
from coevoTimeShift.models.interactionModel import InteractionParams, rhs


def assertClose(a, b, tol=1e-10, msg=""):
    a = float(a)
    b = float(b)
    if not math.isfinite(a) or not math.isfinite(b) or abs(a - b) > tol:
        raise AssertionError(f"{msg} | a={a}, b={b}, |a-b|={abs(a-b)}, tol={tol}")


def assertArrayClose(a, b, tol=1e-10, msg=""):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise AssertionError(f"{msg} | shape mismatch: {a.shape} vs {b.shape}")
    diff = np.max(np.abs(a - b))
    if not np.isfinite(diff) or diff > tol:
        raise AssertionError(f"{msg} | max|a-b|={diff}, tol={tol}")


def assertTrue(cond, msg=""):
    if not cond:
        raise AssertionError(msg)


def testDesignFromDeltaBounds():
    # should reject negative-time implied sampling
    try:
        _ = TimeShiftDesign.fromDelta(t0=5.0, deltaT=10.0, nEachSide=1, includeZero=True)
        raise AssertionError("Expected ValueError for t0 - nEachSide*deltaT < 0")
    except ValueError:
        pass


def testOmegaInvariance():
    # Replicator rhs depends on fitness differences. If omega enters additively or
    # as a common multiplicative factor, it cancels in the allele fitness difference.
    alphaMam = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)

    y = np.array([0.23, 0.77], dtype=float)  # (pH, pP)
    t = 0.0

    params1 = InteractionParams(alphaMtrx=alphaMam, sH=0.6, sP=0.6, cH=0.05, cP=0.05, omegaH=1.0, omegaP=1.0)
    params2 = InteractionParams(alphaMtrx=alphaMam, sH=0.6, sP=0.6, cH=0.05, cP=0.05, omegaH=7.5, omegaP=0.2)

    dy1 = rhs(t, y, params1)
    dy2 = rhs(t, y, params2)
    assertArrayClose(dy1, dy2, tol=1e-12, msg="Omega-invariance failed: rhs changed when omegas changed")


def testEquilibriumMAM():
    # For MAM with alpha = I and (no costs), the interior equilibrium is (1/2,1/2).
    alphaMam = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)
    params = InteractionParams(alphaMtrx=alphaMam, sH=0.6, sP=0.6, cH=0.0, cP=0.0, omegaH=1.0, omegaP=1.0)

    yHat = np.array([0.5, 0.5], dtype=float)
    dy = rhs(0.0, yHat, params)

    assertClose(dy[0], 0.0, tol=1e-12, msg="MAM equilibrium check failed for dpH")
    assertClose(dy[1], 0.0, tol=1e-12, msg="MAM equilibrium check failed for dpP")


def testEquilibriumGFGPolymorphic():
    # For GFG (your convention: rows host, cols parasite), your thesis uses:
    #   alphaGfg = [[1,0],
    #              [1,1]]
    # and the polymorphic equilibrium is:
    #   pH* = cP/sP
    #   pP* = (sH - cH)/sH
    alphaGfg = np.array([[1.0, 0.0], [1.0, 1.0]], dtype=float)

    sH = 0.6
    sP = 0.8
    cH = 0.1
    cP = 0.2

    params = InteractionParams(alphaMtrx=alphaGfg, sH=sH, sP=sP, cH=cH, cP=cP, omegaH=1.0, omegaP=1.0)

    pHStar = cP / sP
    pPStar = (sH - cH) / sH

    yHat = np.array([pHStar, pPStar], dtype=float)
    dy = rhs(0.0, yHat, params)

    # allow small tolerance because rhs uses clamps and floating arithmetic
    assertClose(dy[0], 0.0, tol=1e-10, msg="GFG polymorphic equilibrium check failed for dpH")
    assertClose(dy[1], 0.0, tol=1e-10, msg="GFG polymorphic equilibrium check failed for dpP")


def testTimeShiftEndToEnd():
    # MAM as a baseline because it cycles nicely and is stable numerically.
    alphaMam = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)
    params = InteractionParams(alphaMtrx=alphaMam, sH=0.6, sP=0.6, cH=0.05, cP=0.05, omegaH=1.0, omegaP=1.0)

    # design: 3 shifts
    design = TimeShiftDesign.fromDelta(t0=120.0, deltaT=20.0, nEachSide=1, includeZero=True)
    m = int(design.shifts.size)

    expObj = TimeShiftExperiment(
        params=params,
        pH0=0.55,
        pP0=0.55,
        design=design,
        tMax=200.0,
        nPts=2001,
    )

    # --- expected curves ---
    expected = expObj.expected()

    assertTrue(expected.obsFit.shape == (1, 2 * m), "expected.obsFit shape wrong")
    assertTrue(expected.WHObs.shape == (1, m), "expected.WHObs shape wrong")
    assertTrue(expected.WPObs.shape == (1, m), "expected.WPObs shape wrong")

    # expected has no noise, so observed == true
    assertArrayClose(expected.WHObs, expected.WHbarTrue, tol=0.0, msg="expected WHObs != WHbarTrue")
    assertArrayClose(expected.WPObs, expected.WPbarTrue, tol=0.0, msg="expected WPObs != WPbarTrue")

    # --- generate stochastic dataset ---
    rng1 = np.random.default_rng(123)
    data1 = expObj.generate(nLines=50, n=200, nuW=0.0, rng=rng1)

    assertTrue(data1.obsFit.shape == (50, 2 * m), "data1.obsFit shape wrong")
    # nuW=0 implies no fitness noise: observed == true
    assertArrayClose(data1.WHObs, data1.WHbarTrue, tol=0.0, msg="nuW=0 but WHObs != WHbarTrue")
    assertArrayClose(data1.WPObs, data1.WPbarTrue, tol=0.0, msg="nuW=0 but WPObs != WPbarTrue")

    # check column ordering convention in obsFit:
    assertArrayClose(data1.obsFit[:, 0:m], data1.WHObs, tol=0.0, msg="obsFit host block mismatch")
    assertArrayClose(data1.obsFit[:, m:2 * m], data1.WPObs, tol=0.0, msg="obsFit parasite block mismatch")

    # --- reproducibility ---
    rng2 = np.random.default_rng(123)
    data2 = expObj.generate(nLines=50, n=200, nuW=0.0, rng=rng2)
    assertArrayClose(data1.obsFit, data2.obsFit, tol=0.0, msg="same seed did not reproduce identical dataset")

    # --- sanity: sampling stays in [0,1] ---
    assertTrue(np.all((data1.pHObsHost >= 0.0) & (data1.pHObsHost <= 1.0)), "pHObsHost out of bounds")
    assertTrue(np.all((data1.pPObsParasite >= 0.0) & (data1.pPObsParasite <= 1.0)), "pPObsParasite out of bounds")


def testLargeNSamplingApproachesDeterministic():
    # With very large n and many lines, the binomial sampling mean should approach the true p(t).
    alphaMam = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)
    params = InteractionParams(alphaMtrx=alphaMam, sH=0.6, sP=0.6, cH=0.05, cP=0.05)

    design = TimeShiftDesign.fromDelta(t0=120.0, deltaT=20.0, nEachSide=1, includeZero=True)
    expObj = TimeShiftExperiment(params=params, pH0=0.55, pP0=0.55, design=design, tMax=200.0, nPts=2001)

    expected = expObj.expected()
    rng = np.random.default_rng(7)

    # big n and many lines -> sample mean close to deterministic
    data = expObj.generate(nLines=500, n=10000, nuW=0.0, rng=rng)

    # compare mean sampled allele frequencies to deterministic values (host-varying block)
    pHMean = data.pHObsHost.mean(axis=0)  # (m,)
    pPMean = data.pPObsParasite.mean(axis=0)  # (m,)

    # expected trajectories for those times
    pHDet = expected.pHObsHost[0, :]
    pPDet = expected.pPObsParasite[0, :]

    # tolerances: ~sqrt(p(1-p)/nLines/n) ~ sqrt(0.25/(500*1e4)) ~ 0.000223
    assertArrayClose(pHMean, pHDet, tol=0.002, msg="pH sample mean not close to deterministic")
    assertArrayClose(pPMean, pPDet, tol=0.002, msg="pP sample mean not close to deterministic")


def main() -> None:
    tests = [
        testDesignFromDeltaBounds,
        testOmegaInvariance,
        testEquilibriumMAM,
        testEquilibriumGFGPolymorphic,
        testTimeShiftEndToEnd,
        testLargeNSamplingApproachesDeterministic,
    ]

    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")

    print("\nAll time-shift smoke tests passed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[FAIL] {e}")
        sys.exit(1)