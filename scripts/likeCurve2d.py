# scripts/likeCurve2d.py
#
# 2D likelihood profile over (xParam, yParam).
#
# Example:
#   (1) sH vs sP (MAM):
#       python scripts/likeCurve2d.py --model mam --xParam sH --yParam sP --gridMin 0.1 --gridMax 0.9 --gridStep 0.01
#
#   (2) sH vs sP (GFG):
#       python scripts/likeCurve2d.py --model gfg --xParam sH --yParam sP --gridMin 0.1 --gridMax 0.9 --gridStep 0.01
#
#   (3) pH0 vs pP0, save only (no plots):
#       python scripts/likeCurve2d.py --model mam --xParam pH0 --yParam pP0 --gridMin 0.05 --gridMax 0.95 --gridStep 0.01 --plots none
#
#   (4) Make all three plots:
#       python scripts/likeCurve2d.py --trueCH 0.25 --trueCP 0.15 --model mam --xParam sH --yParam sP --plots host parasite total
#
# What it does:
#   1) Generate ONE dataset from the "true" baseline.
#   2) For each grid point, override only xParam and yParam, compute loglike.
#   3) Save hostPart / parasitePart / total as .npy surfaces.
#   4) Plot any subset of {host, parasite, total} with dashed contour at (max - drop).

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from typing import Dict, Tuple, List

import matplotlib.pyplot as plt
import numpy as np

from coevoTimeShift.experiments.timeShift import TimeShiftDesign, TimeShiftExperiment
from coevoTimeShift.likelihood.logLike import logLikeTimeShiftDatasetFast
from coevoTimeShift.models.interactionModel import InteractionParams

_ALLOWED_PARAMS_2D = {"sH", "sP", "cH", "cP", "pH0", "pP0", "nuW"}
_ALLOWED_MODELS = {"mam", "gfg"}
_ALLOWED_PLOTS = {"host", "parasite", "total", "none"}


def buildArgParser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()

    # model choice
    ap.add_argument("--model", type=str, default="mam", choices=sorted(_ALLOWED_MODELS))

    # which parameters to grid over
    ap.add_argument("--xParam", type=str, required=True, choices=sorted(_ALLOWED_PARAMS_2D))
    ap.add_argument("--yParam", type=str, required=True, choices=sorted(_ALLOWED_PARAMS_2D))

    # grid
    ap.add_argument("--gridMin", type=float, default=0.05)
    ap.add_argument("--gridMax", type=float, default=0.95)
    ap.add_argument("--gridStep", type=float, default=0.01)

    # which surfaces to plot immediately
    # examples:
    #   --plots host
    #   --plots host parasite total
    #   --plots none
    ap.add_argument(
        "--plots",
        type=str,
        nargs="+",
        default=["host"],
        choices=sorted(_ALLOWED_PLOTS),
        help="Which surfaces to plot: host parasite total, or 'none'.",
    )

    # dashed contour at (max - drop)
    ap.add_argument("--drop", type=float, default=2.0)

    # experiment design
    ap.add_argument("--t0", type=float, default=120.0)
    ap.add_argument("--deltaT", type=float, default=20.0)
    ap.add_argument("--nEachSide", type=int, default=2)

    # deterministic solve window
    ap.add_argument("--tMax", type=float, default=400.0)
    ap.add_argument("--nPts", type=int, default=4001)

    # dataset generation
    ap.add_argument("--nLines", type=int, default=25)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)

    # baseline "true" params (your defaults)
    ap.add_argument("--trueSH", type=float, default=0.6)
    ap.add_argument("--trueSP", type=float, default=0.3)
    ap.add_argument("--trueCH", type=float, default=0.0)
    ap.add_argument("--trueCP", type=float, default=0.0)
    ap.add_argument("--truePH0", type=float, default=0.3)
    ap.add_argument("--truePP0", type=float, default=0.5)
    ap.add_argument("--trueNuW", type=float, default=0.25)

    # outputs
    ap.add_argument("--outDir", type=str, default="outputs")

    return ap


def makeAlpha(model: str) -> np.ndarray:
    model = str(model).lower()
    if model == "mam":
        return np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)
    if model == "gfg":
        # your current GFG alpha
        return np.array([[1.0, 0.0], [1.0, 1.0]], dtype=float)
    raise ValueError(f"Unknown model '{model}'")


def _makeGrid(gridMin: float, gridMax: float, gridStep: float) -> np.ndarray:
    if gridStep <= 0:
        raise ValueError("gridStep must be positive")
    if gridMax <= gridMin:
        raise ValueError("gridMax must be > gridMin")

    # inclusive grid
    nGrid = int(np.floor((gridMax - gridMin) / gridStep + 0.5)) + 1
    return gridMin + gridStep * np.arange(nGrid, dtype=float)


def _baselineDict(args: argparse.Namespace) -> Dict[str, float]:
    return {
        "sH": float(args.trueSH),
        "sP": float(args.trueSP),
        "cH": float(args.trueCH),
        "cP": float(args.trueCP),
        "pH0": float(args.truePH0),
        "pP0": float(args.truePP0),
        "nuW": float(args.trueNuW),
    }


def _buildParamsAndIC(alpha: np.ndarray, base: Dict[str, float]) -> Tuple[InteractionParams, float, float]:
    params = InteractionParams(
        alphaMtrx=alpha,
        sH=float(base["sH"]),
        sP=float(base["sP"]),
        cH=float(base["cH"]),
        cP=float(base["cP"]),
        omegaH=1.0,
        omegaP=1.0,
    )
    return params, float(base["pH0"]), float(base["pP0"])


def _plotSurface(
    *,
    sGrid: np.ndarray,
    Z: np.ndarray,
    drop: float,
    xLabel: str,
    yLabel: str,
    title: str,
    trueXY: Tuple[float, float],
    outPng: str,
) -> Tuple[float, float, float]:
    """
    Returns (mleX, mleY, maxVal) for logging.
    """
    Z = np.asarray(Z, dtype=float)

    flatIdx = int(np.argmax(Z))
    iMax, jMax = np.unravel_index(flatIdx, Z.shape)
    mleX = float(sGrid[iMax])
    mleY = float(sGrid[jMax])
    maxVal = float(Z[iMax, jMax])

    fig, ax = plt.subplots(figsize=(8, 6))

    contour = ax.contourf(sGrid, sGrid, Z.T, levels=20)

    confLevel = maxVal - float(drop)
    ax.contour(
        sGrid,
        sGrid,
        Z.T,
        levels=[confLevel],
        colors="red",
        linestyles="dashed",
        linewidths=2,
    )

    ax.set_xlabel(f"${xLabel}$")
    ax.set_ylabel(f"${yLabel}$")
    ax.set_title(title)

    cbar = fig.colorbar(contour, ax=ax)
    cbar.ax.tick_params(labelsize=10)

    ax.plot(mleX, mleY, marker="o", markersize=8, linestyle="None", label="MLE (grid)")
    ax.plot(float(trueXY[0]), float(trueXY[1]), marker="o", markersize=8, linestyle="None", label="true")

    ax.legend(loc="upper left", fontsize=10)
    plt.tight_layout()
    plt.savefig(outPng, dpi=400, transparent=True)
    plt.show()

    return mleX, mleY, maxVal


def _normalizePlots(plots: List[str]) -> List[str]:
    plots = [str(p).lower() for p in plots]
    if "none" in plots:
        return ["none"]
    # de-dupe but keep order
    out = []
    for p in plots:
        if p not in {"host", "parasite", "total"}:
            continue
        if p not in out:
            out.append(p)
    if not out:
        return ["none"]
    return out


def main() -> None:
    args = buildArgParser().parse_args()
    tStart = time.perf_counter()

    if args.xParam == args.yParam:
        raise ValueError("xParam and yParam must be different for a 2D grid")

    plots = _normalizePlots(args.plots)

    sGrid = _makeGrid(args.gridMin, args.gridMax, args.gridStep)
    nGrid = int(sGrid.size)

    alpha = makeAlpha(args.model)
    base = _baselineDict(args)

    # ---- generate ONE dataset from the baseline "true" model ----
    trueParams, truePH0, truePP0 = _buildParamsAndIC(alpha, base)

    design = TimeShiftDesign.fromDelta(
        t0=float(args.t0),
        deltaT=float(args.deltaT),
        nEachSide=int(args.nEachSide),
        includeZero=True,
    )

    expTrue = TimeShiftExperiment(
        params=trueParams,
        pH0=truePH0,
        pP0=truePP0,
        design=design,
        tMax=float(args.tMax),
        nPts=int(args.nPts),
    )

    rng = np.random.default_rng(int(args.seed))
    data = expTrue.generate(
        nLines=int(args.nLines),
        n=int(args.n),
        nuW=float(base["nuW"]),
        rng=rng,
    )

    # ---- evaluate surfaces ----
    likeHost = np.empty((nGrid, nGrid), dtype=float)
    likeParasite = np.empty((nGrid, nGrid), dtype=float)
    likeTotal = np.empty((nGrid, nGrid), dtype=float)

    for i, xVal in enumerate(sGrid):
        for j, yVal in enumerate(sGrid):
            test = dict(base)
            test[args.xParam] = float(xVal)
            test[args.yParam] = float(yVal)

            testParams, testPH0, testPP0 = _buildParamsAndIC(alpha, test)

            expTest = TimeShiftExperiment(
                params=testParams,
                pH0=testPH0,
                pP0=testPP0,
                design=design,
                tMax=float(args.tMax),
                nPts=int(args.nPts),
            )

            res = logLikeTimeShiftDatasetFast(
                expObj=expTest,
                data=data,
                params=testParams,
                nuW=float(test["nuW"]),
            )

            likeHost[i, j] = res.hostPart
            likeParasite[i, j] = res.parasitePart
            likeTotal[i, j] = res.total

    tCompute = time.perf_counter()
    print(f"Likelihood compute time: {tCompute - tStart:.2f} seconds")

    # ---- save surfaces ----
    # include model in filename to avoid confusion later
    outHost = f"{args.outDir}/likeSurfaceHostPart_{args.model}_{args.xParam}_{args.yParam}.npy"
    outParasite = f"{args.outDir}/likeSurfaceParasitePart_{args.model}_{args.xParam}_{args.yParam}.npy"
    outTotal = f"{args.outDir}/likeSurfaceTotal_{args.model}_{args.xParam}_{args.yParam}.npy"

    np.save(outHost, likeHost)
    np.save(outParasite, likeParasite)
    np.save(outTotal, likeTotal)

    print("saved:", outHost)
    print("saved:", outParasite)
    print("saved:", outTotal)

    # ---- optional plotting ----
    trueXY = (float(base[args.xParam]), float(base[args.yParam]))

    if plots != ["none"]:
        if "host" in plots:
            outPng = f"{args.outDir}/likeSurface_host_{args.model}_{args.xParam}_{args.yParam}.png"
            mleX, mleY, maxVal = _plotSurface(
                sGrid=sGrid,
                Z=likeHost,
                drop=float(args.drop),
                xLabel=args.xParam,
                yLabel=args.yParam,
                title=f"HostPart log-likelihood surface ({args.model.upper()})",
                trueXY=trueXY,
                outPng=outPng,
            )
            print(f"[host] MLE(grid): {args.xParam}={mleX:.4f}, {args.yParam}={mleY:.4f}, max={maxVal:.6f}")
            print("saved:", outPng)

        if "parasite" in plots:
            outPng = f"{args.outDir}/likeSurface_parasite_{args.model}_{args.xParam}_{args.yParam}.png"
            mleX, mleY, maxVal = _plotSurface(
                sGrid=sGrid,
                Z=likeParasite,
                drop=float(args.drop),
                xLabel=args.xParam,
                yLabel=args.yParam,
                title=f"ParasitePart log-likelihood surface ({args.model.upper()})",
                trueXY=trueXY,
                outPng=outPng,
            )
            print(f"[parasite] MLE(grid): {args.xParam}={mleX:.4f}, {args.yParam}={mleY:.4f}, max={maxVal:.6f}")
            print("saved:", outPng)

        if "total" in plots:
            outPng = f"{args.outDir}/likeSurface_total_{args.model}_{args.xParam}_{args.yParam}.png"
            mleX, mleY, maxVal = _plotSurface(
                sGrid=sGrid,
                Z=likeTotal,
                drop=float(args.drop),
                xLabel=args.xParam,
                yLabel=args.yParam,
                title=f"Total log-likelihood surface ({args.model.upper()})",
                trueXY=trueXY,
                outPng=outPng,
            )
            print(f"[total] MLE(grid): {args.xParam}={mleX:.4f}, {args.yParam}={mleY:.4f}, max={maxVal:.6f}")
            print("saved:", outPng)

    # ---- summary ----
    tEnd = time.perf_counter()
    print(f"Total wall time (including plotting): {tEnd - tStart:.2f} seconds")
    print(f"grid n={nGrid} (min={args.gridMin}, max={args.gridMax}, step={args.gridStep})")
    print("model:", args.model)
    print("true baseline:", base)
    print("design:", asdict(design))
    print("data:", {"nLines": args.nLines, "n": args.n, "seed": args.seed})


if __name__ == "__main__":
    main()