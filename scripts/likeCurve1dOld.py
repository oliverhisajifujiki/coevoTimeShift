# scripts/likeCurve1d.py
#
# Purpose
# -------
# Compute 1D log-likelihood profiles (sH and sP) for a fixed TimeShiftDataset,
# and plot SIX curves:
#
#   1) sH profile using hostPart
#   2) sP profile using hostPart
#   3) sH profile using parasitePart
#   4) sP profile using parasitePart
#   5) sH profile using total
#   6) sP profile using total
#
# Notes
# -----
# - We generate ONE synthetic dataset under "true" parameters, then hold it fixed.
# - For each candidate sH or sP value, we rebuild a candidate TimeShiftExperiment
#   (because pH(t), pP(t) depend on parameters via the ODE), and evaluate:
#       result = logLikeTimeShiftDatasetFast(expObj=candExp, data=data, params=candParams, nuW=nuW)
#   then use result.hostPart / result.parasitePart / result.total.
#
# Defaults match your baseline:
#   sH=0.6, sP=0.3, cH=0, cP=0, pH0=0.3, pP0=0.5, nuW=0.05
#   alpha = identity (MAM), nEachSide=2
#
# Run
# ---
#   python scripts/likeCurve1d.py
#
# Optional flags
# --------------
#   --seed 123
#   --nLines 30 --n 200
#   --t0 120 --deltaT 20 --nEachSide 2
#   --tMax 200 --nPts 2001
#   --gridPts 61
#   --sHMin 0 --sHMax 1
#   --sPMin 0 --sPMax 1

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from coevoTimeShift.experiments.timeShift import TimeShiftDesign, TimeShiftExperiment
from coevoTimeShift.likelihood.logLike import logLikeTimeShiftDatasetFast
from coevoTimeShift.models.interactionModel import InteractionParams

def _crossing_x(x0, y0, x1, y1, yTarget):
    # linear interpolation for y(x)=yTarget between (x0,y0) and (x1,y1)
    if y1 == y0:
        return 0.5 * (x0 + x1)
    t = (yTarget - y0) / (y1 - y0)
    return x0 + t * (x1 - x0)

def max_and_ci_drop2(xGrid: np.ndarray, ll: np.ndarray):
    """
    Returns:
      xMax, llMax, (xLo, xHi) where CI is { ll >= llMax - 2 } around the peak.
    If one side never crosses, returns None for that bound.
    """
    xGrid = np.asarray(xGrid, dtype=float).reshape(-1)
    ll = np.asarray(ll, dtype=float).reshape(-1)
    if xGrid.size != ll.size or xGrid.size < 3:
        raise ValueError("xGrid and ll must be same length and >= 3")

    iMax = int(np.argmax(ll))
    xMax = float(xGrid[iMax])
    llMax = float(ll[iMax])
    thresh = llMax - 2.0

    # search left for first segment that crosses upward past thresh
    xLo = None
    for i in range(iMax - 1, -1, -1):
        if (ll[i] - thresh) * (ll[i + 1] - thresh) <= 0:
            xLo = float(_crossing_x(xGrid[i], ll[i], xGrid[i + 1], ll[i + 1], thresh))
            break

    # search right
    xHi = None
    for i in range(iMax, xGrid.size - 1):
        if (ll[i] - thresh) * (ll[i + 1] - thresh) <= 0:
            xHi = float(_crossing_x(xGrid[i], ll[i], xGrid[i + 1], ll[i + 1], thresh))
            break

    return xMax, llMax, xLo, xHi


def buildAlphaMam() -> np.ndarray:
    return np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)


def makeTrueParams(alpha: np.ndarray) -> InteractionParams:
    return InteractionParams(
        alphaMtrx=alpha,
        sH=0.6,
        sP=0.3,
        cH=0.0,
        cP=0.0,
        omegaH=1.0,
        omegaP=1.0,
    )


def makeExperiment(
    *,
    params: InteractionParams,
    pH0: float,
    pP0: float,
    t0: float,
    deltaT: float,
    nEachSide: int,
    tMax: float,
    nPts: int,
) -> TimeShiftExperiment:
    design = TimeShiftDesign.fromDelta(
        t0=float(t0),
        deltaT=float(deltaT),
        nEachSide=int(nEachSide),
        includeZero=True,
    )
    return TimeShiftExperiment(
        params=params,
        pH0=float(pH0),
        pP0=float(pP0),
        design=design,
        tMax=float(tMax),
        nPts=int(nPts),
    )


def evalProfile(
    *,
    data,
    alpha: np.ndarray,
    pH0: float,
    pP0: float,
    t0: float,
    deltaT: float,
    nEachSide: int,
    tMax: float,
    nPts: int,
    nuW: float,
    vary: str,
    grid: np.ndarray,
    fixed: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (hostPart, parasitePart, total) arrays along grid.
    vary: "sH" or "sP"
    fixed contains the other parameter values (including the one not varied).
    """
    hostVals = np.empty_like(grid, dtype=float)
    parasiteVals = np.empty_like(grid, dtype=float)
    totalVals = np.empty_like(grid, dtype=float)

    for idx, val in enumerate(grid):
        if vary == "sH":
            sH = float(val)
            sP = float(fixed["sP"])
        elif vary == "sP":
            sH = float(fixed["sH"])
            sP = float(val)
        else:
            raise ValueError("vary must be 'sH' or 'sP'")

        candParams = InteractionParams(
            alphaMtrx=alpha,
            sH=sH,
            sP=sP,
            cH=float(fixed["cH"]),
            cP=float(fixed["cP"]),
            omegaH=float(fixed["omegaH"]),
            omegaP=float(fixed["omegaP"]),
        )

        candExp = makeExperiment(
            params=candParams,
            pH0=pH0,
            pP0=pP0,
            t0=t0,
            deltaT=deltaT,
            nEachSide=nEachSide,
            tMax=tMax,
            nPts=nPts,
        )

        res = logLikeTimeShiftDatasetFast(
            expObj=candExp,
            data=data,
            params=candParams,
            nuW=nuW,
        )

        hostVals[idx] = res.hostPart
        parasiteVals[idx] = res.parasitePart
        totalVals[idx] = res.total

    return hostVals, parasiteVals, totalVals


def plotSingle(xGrid, ll, xlabel, title):

    xGrid = np.asarray(xGrid, dtype=float)
    ll = np.asarray(ll, dtype=float)

    fig, ax = plt.subplots(figsize=(6, 4))

    # --- main curve ---
    ax.plot(xGrid, ll)

    # --- compute MLE + CI ---
    xMax, llMax, xLo, xHi = max_and_ci_drop2(xGrid, ll)

    # vertical line at MLE
    ax.axvline(xMax, linestyle="--", linewidth=1.5)

    # horizontal drop-2 line
    ax.axhline(llMax - 2.0, linestyle=":", linewidth=1.2)

    # CI region
    if xLo is not None and xHi is not None:
        ax.axvline(xLo, linestyle=":", linewidth=1.2)
        ax.axvline(xHi, linestyle=":", linewidth=1.2)
        ax.axvspan(xLo, xHi, alpha=0.15)

    ax.set_xlabel(xlabel)
    ax.set_ylabel("log-likelihood")
    ax.set_title(title)
    ax.grid(False)

    plt.tight_layout()
    plt.show()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)

    ap.add_argument("--nLines", type=int, default=30)
    ap.add_argument("--n", type=int, default=200)

    ap.add_argument("--t0", type=float, default=120.0)
    ap.add_argument("--deltaT", type=float, default=20.0)
    ap.add_argument("--nEachSide", type=int, default=2)

    ap.add_argument("--tMax", type=float, default=200.0)
    ap.add_argument("--nPts", type=int, default=2001)

    ap.add_argument("--gridPts", type=int, default=81)
    ap.add_argument("--sHMin", type=float, default=0.1)
    ap.add_argument("--sHMax", type=float, default=0.9)
    ap.add_argument("--sPMin", type=float, default=0.1)
    ap.add_argument("--sPMax", type=float, default=0.9)

    # baseline ICs + noise
    ap.add_argument("--pH0", type=float, default=0.3)
    ap.add_argument("--pP0", type=float, default=0.5)
    ap.add_argument("--nuW", type=float, default=0.2)

    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    alpha = buildAlphaMam()
    trueParams = makeTrueParams(alpha)

    # ---- generate ONE dataset under true parameters ----
    trueExp = makeExperiment(
        params=trueParams,
        pH0=args.pH0,
        pP0=args.pP0,
        t0=args.t0,
        deltaT=args.deltaT,
        nEachSide=args.nEachSide,
        tMax=args.tMax,
        nPts=args.nPts,
    )

    data = trueExp.generate(
        nLines=args.nLines,
        n=args.n,
        nuW=args.nuW,
        rng=rng,
    )

    # fixed values for non-varied parameters
    fixed = dict(
        sH=trueParams.sH,
        sP=trueParams.sP,
        cH=trueParams.cH,
        cP=trueParams.cP,
        omegaH=trueParams.omegaH,
        omegaP=trueParams.omegaP,
    )

    # ---- grids ----
    sHGrid = np.linspace(args.sHMin, args.sHMax, int(args.gridPts), dtype=float)
    sPGrid = np.linspace(args.sPMin, args.sPMax, int(args.gridPts), dtype=float)

    # ---- evaluate profiles ----
    sH_host, sH_par, sH_tot = evalProfile(
        data=data,
        alpha=alpha,
        pH0=args.pH0,
        pP0=args.pP0,
        t0=args.t0,
        deltaT=args.deltaT,
        nEachSide=args.nEachSide,
        tMax=args.tMax,
        nPts=args.nPts,
        nuW=args.nuW,
        vary="sH",
        grid=sHGrid,
        fixed=fixed,
    )

    sP_host, sP_par, sP_tot = evalProfile(
        data=data,
        alpha=alpha,
        pH0=args.pH0,
        pP0=args.pP0,
        t0=args.t0,
        deltaT=args.deltaT,
        nEachSide=args.nEachSide,
        tMax=args.tMax,
        nPts=args.nPts,
        nuW=args.nuW,
        vary="sP",
        grid=sPGrid,
        fixed=fixed,
    )

    # ---- plot six figures ----
    plotSingle(
        sHGrid,
        sH_host,
        xlabel="sH",
        title="sH log-likelihood profile (hostPart)",
    )
    plotSingle(
        sPGrid,
        sP_host,
        xlabel="sP",
        title="sP log-likelihood profile (hostPart)",
    )
    plotSingle(
        sHGrid,
        sH_par,
        xlabel="sH",
        title="sH log-likelihood profile (parasitePart)",
    )
    plotSingle(
        sPGrid,
        sP_par,
        xlabel="sP",
        title="sP log-likelihood profile (parasitePart)",
    )
    plotSingle(
        sHGrid,
        sH_tot,
        xlabel="sH",
        title="sH log-likelihood profile (total)",
    )
    plotSingle(
        sPGrid,
        sP_tot,
        xlabel="sP",
        title="sP log-likelihood profile (total)",
    )


if __name__ == "__main__":
    main()