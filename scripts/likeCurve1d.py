# scripts/likeCurve1d.py
#
# 1D likelihood profiles for TWO chosen parameters (paramA, paramB),
# with:
#   - model switch (MAM vs GFG)
#   - choose which decompositions to plot (host / parasite / total)
#   - optional saving of computed profiles to outputs/ as .npy
#   - optional lightweight progress printing
#
# What it does:
#   1) Generate ONE synthetic dataset under a fixed "true" parameter set.
#   2) For paramA: evaluate 1D log-likelihood profile over a grid (hostPart / parasitePart / total).
#   3) For paramB: same.
#   4) Plot requested figures (up to 6 = 2 params × 3 parts), each with:
#        - vertical line at grid MLE
#        - horizontal drop line at (max - drop)
#        - CI interval (where ll >= max - drop)
#
# Example:
#   python scripts/likeCurve1d.py \
#       --model mam \
#       --paramA sH --paramB sP \
#       --gridMin 0.1 --gridMax 0.9 --gridStep 0.01 \
#       --drop 2.0 \
#       --plots host parasite total
#
# Swap to (pH0, pP0):
#   python scripts/likeCurve1d.py --model mam --paramA pH0 --paramB pP0 --gridMin 0.05 --gridMax 0.95 --gridStep 0.01
#
# Notes:
#   - Allowed scan parameters:
#       InteractionParams: sH, sP, cH, cP, omegaH, omegaP
#       Initial conditions: pH0, pP0
#       Noise (likelihood only): nuW
#   - If you scan nuW, it changes ONLY the likelihood noise model (sigma = nuW*|mu|),
#     not the deterministic trajectory.

from __future__ import annotations

import argparse
import time
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from coevoTimeShift.experiments.timeShift import TimeShiftDesign, TimeShiftExperiment
from coevoTimeShift.likelihood.logLike import logLikeTimeShiftDatasetFast
from coevoTimeShift.models.interactionModel import InteractionParams


ALLOWED_PARAMS = {
    "sH",
    "sP",
    "cH",
    "cP",
    "omegaH",
    "omegaP",
    "pH0",
    "pP0",
    "nuW",
}


def buildAlphaMam() -> np.ndarray:
    return np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)


def buildAlphaGfg() -> np.ndarray:
    # Your GFG alpha choice (consistent with earlier): [[1,0],[1,1]]
    return np.array([[1.0, 0.0], [1.0, 1.0]], dtype=float)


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


def max_and_ci_drop(
    xGrid: np.ndarray,
    ll: np.ndarray,
    drop: float,
) -> Tuple[float, float, float | None, float | None]:
    xGrid = np.asarray(xGrid, dtype=float)
    ll = np.asarray(ll, dtype=float)

    idxMax = int(np.argmax(ll))
    xMax = float(xGrid[idxMax])
    llMax = float(ll[idxMax])

    thresh = llMax - float(drop)
    ok = ll >= thresh
    if not np.any(ok):
        return xMax, llMax, None, None

    idx = np.where(ok)[0]
    xLo = float(xGrid[idx[0]])
    xHi = float(xGrid[idx[-1]])
    return xMax, llMax, xLo, xHi


def plotSingle(
    xGrid: np.ndarray,
    ll: np.ndarray,
    *,
    xlabel: str,
    title: str,
    drop: float,
) -> None:
    xGrid = np.asarray(xGrid, dtype=float)
    ll = np.asarray(ll, dtype=float)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xGrid, ll)

    xMax, llMax, xLo, xHi = max_and_ci_drop(xGrid, ll, drop=drop)

    ax.axvline(xMax, linestyle="--", linewidth=1.5)
    ax.axhline(llMax - float(drop), linestyle=":", linewidth=1.2)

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


def _build_candidate_from_base(
    *,
    base: Dict[str, float],
    alpha: np.ndarray,
    varyName: str,
    varyVal: float,
) -> Tuple[InteractionParams, float, float, float]:
    """
    Returns:
      (params, pH0, pP0, nuW_for_likelihood)
    """
    d = dict(base)
    d[varyName] = float(varyVal)

    params = InteractionParams(
        alphaMtrx=alpha,
        sH=float(d["sH"]),
        sP=float(d["sP"]),
        cH=float(d["cH"]),
        cP=float(d["cP"]),
        omegaH=float(d["omegaH"]),
        omegaP=float(d["omegaP"]),
    )
    pH0 = float(d["pH0"])
    pP0 = float(d["pP0"])
    nuW = float(d["nuW"])
    return params, pH0, pP0, nuW


def evalProfile(
    *,
    data,
    alpha: np.ndarray,
    base: Dict[str, float],
    t0: float,
    deltaT: float,
    nEachSide: int,
    tMax: float,
    nPts: int,
    vary: str,
    grid: np.ndarray,
    progressEvery: int,
    label: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    grid = np.asarray(grid, dtype=float)

    hostVals = np.empty_like(grid)
    parasiteVals = np.empty_like(grid)
    totalVals = np.empty_like(grid)

    nGrid = int(grid.size)
    tStart = time.perf_counter()

    for idx, v in enumerate(grid):
        candParams, candPH0, candPP0, candNuW = _build_candidate_from_base(
            base=base,
            alpha=alpha,
            varyName=vary,
            varyVal=float(v),
        )

        expTest = makeExperiment(
            params=candParams,
            pH0=candPH0,
            pP0=candPP0,
            t0=t0,
            deltaT=deltaT,
            nEachSide=nEachSide,
            tMax=tMax,
            nPts=nPts,
        )

        res = logLikeTimeShiftDatasetFast(
            expObj=expTest,
            data=data,
            params=candParams,
            nuW=candNuW,
        )

        hostVals[idx] = res.hostPart
        parasiteVals[idx] = res.parasitePart
        totalVals[idx] = res.total

        if progressEvery > 0 and ((idx + 1) % progressEvery == 0 or (idx + 1) == nGrid):
            elapsed = time.perf_counter() - tStart
            print(f"[{label}] {vary}: {idx+1}/{nGrid}  elapsed={elapsed:.1f}s")

    return hostVals, parasiteVals, totalVals


def _parsePlotsList(values: List[str]) -> List[str]:
    allowed = {"host", "parasite", "total"}
    out: List[str] = []
    for v in values:
        vv = str(v).strip().lower()
        if vv not in allowed:
            raise ValueError(f"--plots entries must be in {sorted(allowed)}; got {v}")
        out.append(vv)
    # keep order but unique
    seen = set()
    uniq = []
    for v in out:
        if v not in seen:
            seen.add(v)
            uniq.append(v)
    return uniq


def main() -> None:
    ap = argparse.ArgumentParser()

    # model
    ap.add_argument("--model", type=str, default="mam", choices=["mam", "gfg"])

    # which parameters to profile
    ap.add_argument("--paramA", type=str, default="sH")
    ap.add_argument("--paramB", type=str, default="sP")

    # grid
    ap.add_argument("--gridMin", type=float, default=0.1)
    ap.add_argument("--gridMax", type=float, default=0.9)
    ap.add_argument("--gridStep", type=float, default=0.01)
    ap.add_argument("--drop", type=float, default=2.0)

    # choose which decompositions to plot
    ap.add_argument(
        "--plots",
        nargs="+",
        default=["host", "parasite", "total"],
        help="Which profiles to plot: host parasite total",
    )

    # dataset generation
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--nLines", type=int, default=30)
    ap.add_argument("--n", type=int, default=200)

    # experiment design
    ap.add_argument("--t0", type=float, default=120.0)
    ap.add_argument("--deltaT", type=float, default=20.0)
    ap.add_argument("--nEachSide", type=int, default=2)

    # deterministic solve window
    ap.add_argument("--tMax", type=float, default=400.0)
    ap.add_argument("--nPts", type=int, default=4001)

    # baseline "true" values (defaults to your baseline)
    ap.add_argument("--trueSH", type=float, default=0.6)
    ap.add_argument("--trueSP", type=float, default=0.3)
    ap.add_argument("--trueCH", type=float, default=0.0)
    ap.add_argument("--trueCP", type=float, default=0.0)
    ap.add_argument("--truePH0", type=float, default=0.3)
    ap.add_argument("--truePP0", type=float, default=0.5)
    ap.add_argument("--trueOmegaH", type=float, default=1.0)
    ap.add_argument("--trueOmegaP", type=float, default=1.0)
    ap.add_argument("--trueNuW", type=float, default=0.05)

    # output saving
    ap.add_argument("--outDir", type=str, default="outputs")
    ap.add_argument("--save", action="store_true", help="If set, save profiles as .npy into outDir")

    # progress printing
    ap.add_argument(
        "--progressEvery",
        type=int,
        default=0,
        help="If >0, print progress every this many grid points per profile",
    )

    args = ap.parse_args()

    paramA = str(args.paramA)
    paramB = str(args.paramB)
    if paramA not in ALLOWED_PARAMS:
        raise ValueError(f"paramA must be one of {sorted(ALLOWED_PARAMS)}")
    if paramB not in ALLOWED_PARAMS:
        raise ValueError(f"paramB must be one of {sorted(ALLOWED_PARAMS)}")

    plots = _parsePlotsList(list(args.plots))

    if args.gridStep <= 0:
        raise ValueError("gridStep must be positive")
    if args.gridMax < args.gridMin:
        raise ValueError("gridMax must be >= gridMin")

    # inclusive grid
    nGrid = int(np.floor((args.gridMax - args.gridMin) / args.gridStep + 0.5)) + 1
    grid = args.gridMin + args.gridStep * np.arange(nGrid, dtype=float)

    rng = np.random.default_rng(args.seed)

    # alpha selection
    if args.model == "mam":
        alpha = buildAlphaMam()
    else:
        alpha = buildAlphaGfg()

    # base "true" dictionary (used both for data generation and for filling fixed params)
    baseTrue = dict(
        sH=float(args.trueSH),
        sP=float(args.trueSP),
        cH=float(args.trueCH),
        cP=float(args.trueCP),
        omegaH=float(args.trueOmegaH),
        omegaP=float(args.trueOmegaP),
        pH0=float(args.truePH0),
        pP0=float(args.truePP0),
        nuW=float(args.trueNuW),
    )

    # ---- generate ONE dataset under the true parameters ----
    trueParams = InteractionParams(
        alphaMtrx=alpha,
        sH=baseTrue["sH"],
        sP=baseTrue["sP"],
        cH=baseTrue["cH"],
        cP=baseTrue["cP"],
        omegaH=baseTrue["omegaH"],
        omegaP=baseTrue["omegaP"],
    )

    trueExp = makeExperiment(
        params=trueParams,
        pH0=baseTrue["pH0"],
        pP0=baseTrue["pP0"],
        t0=args.t0,
        deltaT=args.deltaT,
        nEachSide=args.nEachSide,
        tMax=args.tMax,
        nPts=args.nPts,
    )

    data = trueExp.generate(
        nLines=int(args.nLines),
        n=int(args.n),
        nuW=float(baseTrue["nuW"]),
        rng=rng,
    )

    # ---- evaluate profiles ----
    tAll0 = time.perf_counter()

    aHost, aPar, aTot = evalProfile(
        data=data,
        alpha=alpha,
        base=baseTrue,
        t0=args.t0,
        deltaT=args.deltaT,
        nEachSide=args.nEachSide,
        tMax=args.tMax,
        nPts=args.nPts,
        vary=paramA,
        grid=grid,
        progressEvery=int(args.progressEvery),
        label=f"{args.model}|A",
    )

    bHost, bPar, bTot = evalProfile(
        data=data,
        alpha=alpha,
        base=baseTrue,
        t0=args.t0,
        deltaT=args.deltaT,
        nEachSide=args.nEachSide,
        tMax=args.tMax,
        nPts=args.nPts,
        vary=paramB,
        grid=grid,
        progressEvery=int(args.progressEvery),
        label=f"{args.model}|B",
    )

    tAll1 = time.perf_counter()
    print(f"[likeCurve1d] compute time: {tAll1 - tAll0:.2f} seconds")
    print(f"[likeCurve1d] model={args.model}  paramA={paramA}  paramB={paramB}  nGrid={nGrid}")
    print(f"[likeCurve1d] data: nLines={args.nLines}  n={args.n}  seed={args.seed}  nuW={baseTrue['nuW']}")

    # ---- optional save ----
    if bool(args.save):
        outBase = f"{args.outDir}/likeProfile_{args.model}"
        np.save(f"{outBase}_{paramA}_hostPart.npy", aHost)
        np.save(f"{outBase}_{paramA}_parasitePart.npy", aPar)
        np.save(f"{outBase}_{paramA}_total.npy", aTot)

        np.save(f"{outBase}_{paramB}_hostPart.npy", bHost)
        np.save(f"{outBase}_{paramB}_parasitePart.npy", bPar)
        np.save(f"{outBase}_{paramB}_total.npy", bTot)

        np.save(f"{outBase}_grid.npy", grid)

        print("[likeCurve1d] saved profiles to:", args.outDir)

    # ---- plot requested figures ----
    if "host" in plots:
        plotSingle(grid, aHost, xlabel=paramA, title=f"{paramA} log-likelihood profile (hostPart) [{args.model}]", drop=args.drop)
        plotSingle(grid, bHost, xlabel=paramB, title=f"{paramB} log-likelihood profile (hostPart) [{args.model}]", drop=args.drop)

    if "parasite" in plots:
        plotSingle(grid, aPar, xlabel=paramA, title=f"{paramA} log-likelihood profile (parasitePart) [{args.model}]", drop=args.drop)
        plotSingle(grid, bPar, xlabel=paramB, title=f"{paramB} log-likelihood profile (parasitePart) [{args.model}]", drop=args.drop)

    if "total" in plots:
        plotSingle(grid, aTot, xlabel=paramA, title=f"{paramA} log-likelihood profile (total) [{args.model}]", drop=args.drop)
        plotSingle(grid, bTot, xlabel=paramB, title=f"{paramB} log-likelihood profile (total) [{args.model}]", drop=args.drop)


if __name__ == "__main__":
    main()