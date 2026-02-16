import numpy as np
import pytest

from coevoTimeShift.experiments.timeShift import TimeShiftDesign, TimeShiftExperiment
from coevoTimeShift.models.interactionModel import InteractionParams
from coevoTimeShift.likelihood.logLike import (
    logLikeTimeShiftDatasetFast,
    LogLikeResult,
)

def makeExpAndData(*, seed: int = 0):
    alpha = np.array([[1.0, 0.0],
                      [0.0, 1.0]], dtype=float)

    params = InteractionParams(
        alphaMtrx=alpha,
        sH=0.6,
        sP=0.6,
        cH=0.05,
        cP=0.05,
        omegaH=1.0,
        omegaP=1.0,
    )

    design = TimeShiftDesign.fromDelta(t0=80.0, deltaT=10.0, nEachSide=2, includeZero=True)

    expObj = TimeShiftExperiment(
        params=params,
        pH0=0.55,
        pP0=0.55,
        design=design,
        tMax=120.0,
        nPts=1201,
    )

    rng = np.random.default_rng(seed)
    data = expObj.generate(nLines=4, n=30, nuW=0.25, rng=rng)
    return expObj, data, params


def test_loglike_is_finite():
    expObj, data, params = makeExpAndData(seed=1)
    res = logLikeTimeShiftDatasetFast(expObj=expObj, data=data, params=params, nuW=0.25)
    assert np.isfinite(res.total)
    assert np.isfinite(res.hostPart)
    assert np.isfinite(res.parasitePart)


def test_loglike_deterministic_given_data():
    expObj, data, params = makeExpAndData(seed=2)
    r1 = logLikeTimeShiftDatasetFast(expObj=expObj, data=data, params=params, nuW=0.25)
    r2 = logLikeTimeShiftDatasetFast(expObj=expObj, data=data, params=params, nuW=0.25)
    assert r1.total == pytest.approx(r2.total, rel=0.0, abs=0.0)


def test_loglike_prefers_truth_over_bad_params():
    expObj, data, paramsTrue = makeExpAndData(seed=3)

    # true-ish evaluation
    rTrue = logLikeTimeShiftDatasetFast(expObj=expObj, data=data, params=paramsTrue, nuW=0.25)

    # wrong params: distort selection/cost
    paramsBad = InteractionParams(
        alphaMtrx=paramsTrue.alphaMtrx,
        sH=0.2,
        sP=0.9,
        cH=0.25,
        cP=0.01,
        omegaH=1.0,
        omegaP=1.0,
    )

    rBad = logLikeTimeShiftDatasetFast(expObj=expObj, data=data, params=paramsBad, nuW=0.25)

    assert rTrue.total > rBad.total


def test_loglike_nuW_penalizes_too_small_noise():
    expObj, data, params = makeExpAndData(seed=4)

    # evaluate at a very small nuW vs the generating nuW
    rSmall = logLikeTimeShiftDatasetFast(expObj=expObj, data=data, params=params, nuW=0.02)
    rMatch = logLikeTimeShiftDatasetFast(expObj=expObj, data=data, params=params, nuW=0.25)

    # not a theorem, but usually the matched nuW is higher likelihood
    assert rMatch.total > rSmall.total