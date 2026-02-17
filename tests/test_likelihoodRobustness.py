# tests/test_LikelihoodRobustness.py
#
# Big “pipeline safety” test suite for the likelihood + time-shift experiment.
#
# Covers 6 checks:
#  (1) No NaNs on a small 2D grid (regression for the NaN bug you hit)
#  (2) Likelihood prefers truth (true params > clearly wrong params)
#  (3) Decomposition consistency: total = hostPart + parasitePart
#  (4) Determinism w.r.t. seed (same seed => same data => same ll)
#  (5) nuW sanity sweep (finite + not totally flat)
#  (6) Micro-benchmark (optional; skipped unless RUN_BENCH=1)
#
# Run:
#   pytest -q
#   pytest -q -m slow
#   RUN_BENCH=1 pytest -q -m slow

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np
import pytest

from coevoTimeShift.experiments.timeShift import TimeShiftDesign, TimeShiftExperiment, TimeShiftDataset
from coevoTimeShift.likelihood.logLike import logLikeTimeShiftDatasetFast
from coevoTimeShift.models.interactionModel import InteractionParams


Array = np.ndarray


def alphaMam() -> np.ndarray:
    # Matching-alleles (identity)
    return np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)


def alphaGfg() -> np.ndarray:
    # The same GFG alpha you used in debug script
    return np.array([[1.0, 0.0], [1.0, 1.0]], dtype=float)


@dataclass(frozen=True)
class Baseline:
    # “true” model params
    sH: float = 0.6
    sP: float = 0.3
    cH: float = 0.0
    cP: float = 0.0
    pH0: float = 0.3
    pP0: float = 0.5
    nuW: float = 0.05

    # design
    t0: float = 120.0
    deltaT: float = 20.0
    nEachSide: int = 2

    # deterministic solve window
    tMax: float = 400.0
    nPts: int = 4001

    # dataset
    nLines: int = 25
    n: int = 200


def buildDesign(b: Baseline) -> TimeShiftDesign:
    return TimeShiftDesign.fromDelta(
        t0=float(b.t0),
        deltaT=float(b.deltaT),
        nEachSide=int(b.nEachSide),
        includeZero=True,
    )


def buildParams(alpha: np.ndarray, *, sH: float, sP: float, cH: float, cP: float) -> InteractionParams:
    return InteractionParams(
        alphaMtrx=np.asarray(alpha, dtype=float),
        sH=float(sH),
        sP=float(sP),
        cH=float(cH),
        cP=float(cP),
        omegaH=1.0,
        omegaP=1.0,
    )


def buildExperiment(
    *,
    params: InteractionParams,
    pH0: float,
    pP0: float,
    design: TimeShiftDesign,
    tMax: float,
    nPts: int,
) -> TimeShiftExperiment:
    return TimeShiftExperiment(
        params=params,
        pH0=float(pH0),
        pP0=float(pP0),
        design=design,
        tMax=float(tMax),
        nPts=int(nPts),
    )


def makeDataset(
    *,
    alpha: np.ndarray,
    b: Baseline,
    seed: int,
    override_cH: float | None = None,
    override_cP: float | None = None,
    override_nuW: float | None = None,
) -> Tuple[TimeShiftExperiment, TimeShiftDataset]:
    cH = b.cH if override_cH is None else float(override_cH)
    cP = b.cP if override_cP is None else float(override_cP)
    nuW = b.nuW if override_nuW is None else float(override_nuW)

    design = buildDesign(b)
    trueParams = buildParams(alpha, sH=b.sH, sP=b.sP, cH=cH, cP=cP)

    expTrue = buildExperiment(
        params=trueParams,
        pH0=b.pH0,
        pP0=b.pP0,
        design=design,
        tMax=b.tMax,
        nPts=b.nPts,
    )

    rng = np.random.default_rng(int(seed))
    data = expTrue.generate(
        nLines=int(b.nLines),
        n=int(b.n),
        nuW=float(nuW),
        rng=rng,
    )
    return expTrue, data


def evalLL(
    *,
    alpha: np.ndarray,
    b: Baseline,
    data: TimeShiftDataset,
    sH: float,
    sP: float,
    cH: float,
    cP: float,
    pH0: float,
    pP0: float,
    nuW: float,
) -> Tuple[float, float, float]:
    design = buildDesign(b)
    params = buildParams(alpha, sH=sH, sP=sP, cH=cH, cP=cP)
    exp = buildExperiment(params=params, pH0=pH0, pP0=pP0, design=design, tMax=b.tMax, nPts=b.nPts)

    res = logLikeTimeShiftDatasetFast(expObj=exp, data=data, params=params, nuW=float(nuW))
    return float(res.total), float(res.hostPart), float(res.parasitePart)


def assertFiniteTriplet(total: float, host: float, parasite: float) -> None:
    assert np.isfinite(total), f"total not finite: {total}"
    assert np.isfinite(host), f"hostPart not finite: {host}"
    assert np.isfinite(parasite), f"parasitePart not finite: {parasite}"


@pytest.mark.parametrize("modelName,alpha", [("mam", alphaMam()), ("gfg", alphaGfg())])
def test_1_no_nans_on_small_grid_regression(modelName: str, alpha: np.ndarray) -> None:
    """
    (1) Regression test:
    On a small grid around the problematic region, ensure no NaNs/infs.
    We deliberately include the known-bad-ish cost settings (cH=0.25,cP=0.15,nuW=0.25).
    """
    b = Baseline()

    # The “bad” settings you observed in debugNanLikelihoodSurface
    cH = 0.25
    cP = 0.15
    nuW = 0.25

    expTrue, data = makeDataset(alpha=alpha, b=b, seed=0, override_cH=cH, override_cP=cP, override_nuW=nuW)

    # Tiny grid (fast) intentionally includes small s values like 0.05
    grid = np.array([0.05, 0.10, 0.15], dtype=float)

    # Evaluate total/parts for each point
    for sH in grid:
        for sP in grid:
            total, host, parasite = evalLL(
                alpha=alpha,
                b=b,
                data=data,
                sH=float(sH),
                sP=float(sP),
                cH=cH,
                cP=cP,
                pH0=b.pH0,
                pP0=b.pP0,
                nuW=nuW,
            )
            assertFiniteTriplet(total, host, parasite)


@pytest.mark.parametrize("modelName,alpha", [("mam", alphaMam()), ("gfg", alphaGfg())])
def test_2_likelihood_prefers_truth(modelName: str, alpha: np.ndarray) -> None:
    """
    (2) “Likelihood prefers truth” sanity:
      ll(true) > ll(wrong) for a clearly wrong parameter set.
    """
    b = Baseline()
    expTrue, data = makeDataset(alpha=alpha, b=b, seed=1)

    llTrue, hTrue, pTrue = evalLL(
        alpha=alpha,
        b=b,
        data=data,
        sH=b.sH,
        sP=b.sP,
        cH=b.cH,
        cP=b.cP,
        pH0=b.pH0,
        pP0=b.pP0,
        nuW=b.nuW,
    )
    assertFiniteTriplet(llTrue, hTrue, pTrue)

    # obviously-wrong: swap to a very different selection
    llWrong, hWrong, pWrong = evalLL(
        alpha=alpha,
        b=b,
        data=data,
        sH=0.2,
        sP=0.8,
        cH=b.cH,
        cP=b.cP,
        pH0=b.pH0,
        pP0=b.pP0,
        nuW=b.nuW,
    )
    assertFiniteTriplet(llWrong, hWrong, pWrong)

    assert llTrue > llWrong, f"[{modelName}] expected ll(true) > ll(wrong), got {llTrue} <= {llWrong}"


@pytest.mark.parametrize("modelName,alpha", [("mam", alphaMam()), ("gfg", alphaGfg())])
def test_3_decomposition_consistency(modelName: str, alpha: np.ndarray) -> None:
    """
    (3) total = hostPart + parasitePart, for several random parameter draws.
    """
    b = Baseline()
    _, data = makeDataset(alpha=alpha, b=b, seed=2)

    rng = np.random.default_rng(123)
    for _ in range(10):
        sH = float(rng.uniform(0.05, 0.95))
        sP = float(rng.uniform(0.05, 0.95))

        total, host, parasite = evalLL(
            alpha=alpha,
            b=b,
            data=data,
            sH=sH,
            sP=sP,
            cH=b.cH,
            cP=b.cP,
            pH0=b.pH0,
            pP0=b.pP0,
            nuW=b.nuW,
        )
        assertFiniteTriplet(total, host, parasite)
        assert total == pytest.approx(host + parasite, abs=1e-9), (
            f"[{modelName}] total != host+parasite: total={total}, host={host}, parasite={parasite}"
        )


@pytest.mark.parametrize("modelName,alpha", [("mam", alphaMam()), ("gfg", alphaGfg())])
def test_4_determinism_wrt_seed(modelName: str, alpha: np.ndarray) -> None:
    """
    (4) Determinism checks:
      - same seed => identical dataset => identical likelihood at a fixed theta
      - different seed => likelihood typically differs (not required always, but very likely)
    """
    b = Baseline()

    _, dataA = makeDataset(alpha=alpha, b=b, seed=10)
    _, dataB = makeDataset(alpha=alpha, b=b, seed=10)  # same seed
    _, dataC = makeDataset(alpha=alpha, b=b, seed=11)  # different seed

    theta = dict(sH=b.sH, sP=b.sP, cH=b.cH, cP=b.cP, pH0=b.pH0, pP0=b.pP0, nuW=b.nuW)

    llA, hA, pA = evalLL(alpha=alpha, b=b, data=dataA, **theta)
    llB, hB, pB = evalLL(alpha=alpha, b=b, data=dataB, **theta)
    llC, hC, pC = evalLL(alpha=alpha, b=b, data=dataC, **theta)

    assertFiniteTriplet(llA, hA, pA)
    assertFiniteTriplet(llB, hB, pB)
    assertFiniteTriplet(llC, hC, pC)

    assert llA == pytest.approx(llB, abs=0.0)
    assert hA == pytest.approx(hB, abs=0.0)
    assert pA == pytest.approx(pB, abs=0.0)

    # This is probabilistic; don’t make it a hard failure if you want zero flakiness.
    # We instead assert "very likely different", but allow equality.
    # If you want it strict, switch to: assert llA != llC
    if llA == llC:
        # still ensure arrays differ in dataset, as a sanity check
        assert not np.array_equal(dataA.obsFit, dataC.obsFit), "different seeds produced identical obsFit unexpectedly"


@pytest.mark.parametrize("modelName,alpha", [("mam", alphaMam()), ("gfg", alphaGfg())])
def test_5_nuW_sanity_sweep(modelName: str, alpha: np.ndarray) -> None:
    """
    (5) nuW sanity:
      - loglike is finite for a range of nuW
      - profile over nuW is not perfectly flat (should change with nuW)
    """
    b = Baseline()
    _, data = makeDataset(alpha=alpha, b=b, seed=3)

    nuWs = np.array([0.01, 0.05, 0.10, 0.25], dtype=float)
    vals = []

    for nuW in nuWs:
        total, host, parasite = evalLL(
            alpha=alpha,
            b=b,
            data=data,
            sH=b.sH,
            sP=b.sP,
            cH=b.cH,
            cP=b.cP,
            pH0=b.pH0,
            pP0=b.pP0,
            nuW=float(nuW),
        )
        assertFiniteTriplet(total, host, parasite)
        vals.append(total)

    vals = np.asarray(vals, dtype=float)

    # not flat
    assert float(vals.max() - vals.min()) > 1e-8, f"[{modelName}] nuW sweep seems flat; vals={vals}"


@pytest.mark.parametrize("modelName,alpha", [("mam", alphaMam()), ("gfg", alphaGfg())])
def test_6_micro_benchmark_optional(modelName: str, alpha: np.ndarray) -> None:
    """
    (6) Micro-benchmark (optional, not a strict performance gate):
      - skipped unless RUN_BENCH=1
      - times 50 likelihood evaluations at baseline settings
      - asserts only that results are finite
    """
    if os.environ.get("RUN_BENCH", "0") != "1":
        pytest.skip("Set RUN_BENCH=1 to run benchmark")

    b = Baseline()
    _, data = makeDataset(alpha=alpha, b=b, seed=4)

    # 50 evals at random (sH,sP) around baseline
    rng = np.random.default_rng(999)
    nEvals = 50
    t0 = time.perf_counter()

    last = None
    for _ in range(nEvals):
        sH = float(np.clip(b.sH + rng.normal(scale=0.05), 0.05, 0.95))
        sP = float(np.clip(b.sP + rng.normal(scale=0.05), 0.05, 0.95))

        total, host, parasite = evalLL(
            alpha=alpha,
            b=b,
            data=data,
            sH=sH,
            sP=sP,
            cH=b.cH,
            cP=b.cP,
            pH0=b.pH0,
            pP0=b.pP0,
            nuW=b.nuW,
        )
        assertFiniteTriplet(total, host, parasite)
        last = total

    t1 = time.perf_counter()
    sec = float(t1 - t0)
    evalsPerSec = nEvals / max(sec, 1e-12)

    # Not a hard threshold (avoids flakiness), but prints helpful info:
    print(f"[{modelName}] benchmark: {nEvals} evals in {sec:.3f}s => {evalsPerSec:.2f} eval/s (last={last})")