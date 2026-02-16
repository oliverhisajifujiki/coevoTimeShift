# tests/test_logLike_math.py
#
# Math-level tests for likelihood correctness.
#
# These are the two highest-value checks:
#   A) closed-form micro-case: brute-force the latent (kH,kP) sum and compare to fast loglike
#   D) additivity across lines: duplicating lines doubles the log-likelihood
#
# Run:
#   pytest -q

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import binom

from coevoTimeShift.experiments.timeShift import TimeShiftDesign
from coevoTimeShift.likelihood.logLike import logLikeTimeShiftDatasetFast
from coevoTimeShift.models.interactionModel import InteractionParams, meanFitness
from coevoTimeShift.experiments.timeShift import TimeShiftExperiment


def _logNormalPdf(x: float, mu: float, sigma: float) -> float:
    z = (x - mu) / sigma
    return float(-0.5 * z * z - np.log(sigma) - 0.5 * np.log(2.0 * np.pi))


def _sigmaFromNuW(mu: float, nuW: float, eps: float = 1e-12) -> float:
    return float(nuW) * max(abs(float(mu)), eps)


def _bruteForceOneObs(
    *,
    whObs: float,
    wpObs: float,
    n: int,
    pHShift: float,
    pPShift: float,
    pH0: float,
    pP0: float,
    params: InteractionParams,
    nuW: float,
) -> tuple[float, float]:
    """
    Brute-force the exact latent-count mixture for ONE line and ONE shift (m=1).

    Returns
    -------
    (hostLogLike, parasiteLogLike)
      host mixture uses Bin(kH|pHShift) * Bin(kP|pP0) and Normal centered at muH(kH/n,kP/n)
      parasite mixture uses Bin(kH|pH0) * Bin(kP|pPShift) and Normal centered at muP(kH/n,kP/n)
    """
    n = int(n)
    kGrid = np.arange(n + 1, dtype=int)

    # precompute binomial logpmf vectors
    logBinHShift = binom.logpmf(kGrid, n, float(pHShift))
    logBinPShift = binom.logpmf(kGrid, n, float(pPShift))
    logBinH0 = binom.logpmf(kGrid, n, float(pH0))
    logBinP0 = binom.logpmf(kGrid, n, float(pP0))

    # accumulate host mixture over (kH,kP)
    hostTerms = []
    parasiteTerms = []

    for kH in kGrid:
        for kP in kGrid:
            pH = kH / float(n)
            pP = kP / float(n)

            muH, muP = meanFitness(float(pH), float(pP), params)

            sigH = _sigmaFromNuW(muH, nuW=nuW)
            sigP = _sigmaFromNuW(muP, nuW=nuW)

            # host-varying term (host at shift, parasite at t0)
            hostTerms.append(
                logBinHShift[kH]
                + logBinP0[kP]
                + _logNormalPdf(float(whObs), float(muH), float(sigH))
            )

            # parasite-varying term (host at t0, parasite at shift)
            parasiteTerms.append(
                logBinH0[kH]
                + logBinPShift[kP]
                + _logNormalPdf(float(wpObs), float(muP), float(sigP))
            )

    return float(logsumexp(hostTerms)), float(logsumexp(parasiteTerms))


def _makeTinyExperiment(*, alpha: np.ndarray, params: InteractionParams, t0: float, tMax: float) -> TimeShiftExperiment:
    # m=1 shift design: only contemporaneous point, easiest to reason about
    design = TimeShiftDesign(t0=t0, shifts=np.array([0.0], dtype=float))
    return TimeShiftExperiment(
        params=params,
        pH0=0.55,
        pP0=0.55,
        design=design,
        tMax=tMax,
        nPts=int(tMax * 20) + 1,  # plenty dense for interpolation
    )


def test_closedForm_microCase_matchesFastLogLike():
    """
    A) Closed-form micro-case:
      - nLines=1
      - m=1 (shift=0)
      - brute-force latent (kH,kP) mixture exactly and compare to fast loglike
    """
    alpha = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)  # MAM identity (simple)
    params = InteractionParams(alphaMtrx=alpha, sH=0.6, sP=0.6, cH=0.05, cP=0.05, omegaH=1.0, omegaP=1.0)

    t0 = 20.0
    expObj = _makeTinyExperiment(alpha=alpha, params=params, t0=t0, tMax=40.0)

    n = 3
    nuW = 0.25

    # generate a dataset with ONE line (so we have a concrete obsFit to evaluate)
    rng = np.random.default_rng(123)
    data = expObj.generate(nLines=1, n=n, nuW=nuW, rng=rng)

    # fast likelihood
    fast = logLikeTimeShiftDatasetFast(expObj=expObj, data=data, params=params, nuW=nuW)

    # brute-force likelihood using the actual deterministic p's at the needed times
    traj = expObj.solve()
    pH0 = float(traj.pHAt(np.array([t0], dtype=float))[0])
    pP0 = float(traj.pPAt(np.array([t0], dtype=float))[0])

    # because shift=0, "shift" and "t0" are same time
    pHShift = pH0
    pPShift = pP0

    whObs = float(data.obsFit[0, 0])  # host block, m=1
    wpObs = float(data.obsFit[0, 1])  # parasite block, m=1

    bruteH, bruteP = _bruteForceOneObs(
        whObs=whObs,
        wpObs=wpObs,
        n=n,
        pHShift=pHShift,
        pPShift=pPShift,
        pH0=pH0,
        pP0=pP0,
        params=params,
        nuW=nuW,
    )

    bruteTotal = bruteH + bruteP

    assert np.isfinite(fast.total)
    assert np.isfinite(bruteTotal)

    # tight tolerance: they should match essentially exactly (floating error only)
    assert abs(fast.hostPart - bruteH) < 1e-10
    assert abs(fast.parasitePart - bruteP) < 1e-10
    assert abs(fast.total - bruteTotal) < 1e-10


def test_logLike_additivity_acrossLines():
    """
    D) Additivity across lines:
      log L(product over lines) = sum over lines log L(line).
    So duplicating identical lines should double the log-likelihood.
    """
    alpha = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)
    params = InteractionParams(alphaMtrx=alpha, sH=0.6, sP=0.6, cH=0.05, cP=0.05, omegaH=1.0, omegaP=1.0)

    t0 = 25.0
    design = TimeShiftDesign.fromDelta(t0=t0, deltaT=5.0, nEachSide=1, includeZero=True)  # shifts [-5,0,5]
    expObj = TimeShiftExperiment(params=params, pH0=0.55, pP0=0.55, design=design, tMax=60.0, nPts=1201)

    n = 10
    nuW = 0.3
    rng = np.random.default_rng(999)

    data1 = expObj.generate(nLines=1, n=n, nuW=nuW, rng=rng)
    ll1 = logLikeTimeShiftDatasetFast(expObj=expObj, data=data1, params=params, nuW=nuW).total

    # duplicate the single line into a two-line dataset without regenerating anything
    data2 = expObj.generate(nLines=1, n=n, nuW=nuW, rng=np.random.default_rng(999))  # regenerate same line
    # stack: (2, 2*m)
    data2.obsFit = np.vstack([data1.obsFit, data2.obsFit])  # type: ignore[attr-defined]
    # update metadata fields that depend on nLines (not strictly required for logLike, but nice to keep consistent)
    data2.WHObs = np.vstack([data1.WHObs, data2.WHObs])      # type: ignore[attr-defined]
    data2.WPObs = np.vstack([data1.WPObs, data2.WPObs])      # type: ignore[attr-defined]

    ll2 = logLikeTimeShiftDatasetFast(expObj=expObj, data=data2, params=params, nuW=nuW).total

    assert np.isfinite(ll1)
    assert np.isfinite(ll2)
    assert abs(ll2 - 2.0 * ll1) < 1e-9