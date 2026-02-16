# scripts/debugNanLikelihoodSurface.py
#
# Purpose:
#   Debug NaNs / infs in 2D likelihood surfaces.
#
# Run example:
#   python scripts/debugNanLikelihoodSurface.py --model mam --trueCH 0.25 --trueCP 0.15 --trueNuW 0.25 \
#       --gridMin 0.05 --gridMax 0.95 --gridStep 0.01 --xParam sH --yParam sP
#
# What it prints:
#   - min/max of interpolated pH,pP values at sample times and at t0
#   - counts of out-of-range p-values (outside [0,1])
#   - scan statistics: how many grid points produce non-finite loglike
#   - first offending (xParam,yParam) and which piece is non-finite

from __future__ import annotations

import argparse
import numpy as np

from coevoTimeShift.experiments.timeShift import TimeShiftDesign, TimeShiftExperiment
from coevoTimeShift.likelihood.logLike import logLikeTimeShiftDatasetFast
from coevoTimeShift.models.interactionModel import InteractionParams


def alphaMam() -> np.ndarray:
    return np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)


def alphaGfg() -> np.ndarray:
    # consistent with your earlier deterministic script
    return np.array([[1.0, 0.0], [1.0, 1.0]], dtype=float)


_ALLOWED = {"sH", "sP", "cH", "cP", "pH0", "pP0", "nuW"}


def make_grid(gridMin: float, gridMax: float, gridStep: float) -> np.ndarray:
    nGrid = int(np.floor((gridMax - gridMin) / gridStep + 0.5)) + 1
    return gridMin + gridStep * np.arange(nGrid, dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="mam", choices=["mam", "gfg"])

    ap.add_argument("--xParam", type=str, required=True, choices=sorted(_ALLOWED))
    ap.add_argument("--yParam", type=str, required=True, choices=sorted(_ALLOWED))

    ap.add_argument("--gridMin", type=float, default=0.05)
    ap.add_argument("--gridMax", type=float, default=0.95)
    ap.add_argument("--gridStep", type=float, default=0.01)

    ap.add_argument("--t0", type=float, default=120.0)
    ap.add_argument("--deltaT", type=float, default=20.0)
    ap.add_argument("--nEachSide", type=int, default=2)

    ap.add_argument("--tMax", type=float, default=400.0)
    ap.add_argument("--nPts", type=int, default=4001)

    ap.add_argument("--nLines", type=int, default=25)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--trueSH", type=float, default=0.6)
    ap.add_argument("--trueSP", type=float, default=0.3)
    ap.add_argument("--trueCH", type=float, default=0.25)
    ap.add_argument("--trueCP", type=float, default=0.15)
    ap.add_argument("--truePH0", type=float, default=0.3)
    ap.add_argument("--truePP0", type=float, default=0.5)
    ap.add_argument("--trueNuW", type=float, default=0.25)

    args = ap.parse_args()

    if args.xParam == args.yParam:
        raise ValueError("xParam and yParam must be different")

    alpha = alphaMam() if args.model == "mam" else alphaGfg()

    base = dict(
        sH=float(args.trueSH),
        sP=float(args.trueSP),
        cH=float(args.trueCH),
        cP=float(args.trueCP),
        pH0=float(args.truePH0),
        pP0=float(args.truePP0),
        nuW=float(args.trueNuW),
    )

    design = TimeShiftDesign.fromDelta(
        t0=float(args.t0),
        deltaT=float(args.deltaT),
        nEachSide=int(args.nEachSide),
        includeZero=True,
    )

    # ---- build true exp + dataset ----
    trueParams = InteractionParams(
        alphaMtrx=alpha,
        sH=base["sH"],
        sP=base["sP"],
        cH=base["cH"],
        cP=base["cP"],
        omegaH=1.0,
        omegaP=1.0,
    )

    expTrue = TimeShiftExperiment(
        params=trueParams,
        pH0=base["pH0"],
        pP0=base["pP0"],
        design=design,
        tMax=float(args.tMax),
        nPts=int(args.nPts),
    )

    rng = np.random.default_rng(int(args.seed))
    data = expTrue.generate(
        nLines=int(args.nLines),
        n=int(args.n),
        nuW=base["nuW"],
        rng=rng,
    )

    # ---- check p-values coming from interpolation (LIKELIHOOD PATH) ----
    traj = expTrue.solve()
    shifts = np.asarray(design.shifts, dtype=float)
    sampleTimes = float(design.t0) + shifts

    pHShift = np.asarray(traj.pHAt(sampleTimes), dtype=float)
    pPShift = np.asarray(traj.pPAt(sampleTimes), dtype=float)
    pH0 = float(traj.pHAt(np.array([design.t0], dtype=float))[0])
    pP0 = float(traj.pPAt(np.array([design.t0], dtype=float))[0])

    def out_of_range(x: np.ndarray) -> int:
        return int(np.sum((x < 0.0) | (x > 1.0)))

    print("---- interpolation sanity ----")
    print("pHShift: min/max =", float(pHShift.min()), float(pHShift.max()), "oor =", out_of_range(pHShift))
    print("pPShift: min/max =", float(pPShift.min()), float(pPShift.max()), "oor =", out_of_range(pPShift))
    print("pH0    :", pH0, "oor =", int((pH0 < 0.0) or (pH0 > 1.0)))
    print("pP0    :", pP0, "oor =", int((pP0 < 0.0) or (pP0 > 1.0)))
    print()

    # ---- grid scan: detect first non-finite likelihood ----
    grid = make_grid(args.gridMin, args.gridMax, args.gridStep)
    nGrid = int(grid.size)

    nBad = 0
    firstBad = None

    for i, xVal in enumerate(grid):
        for j, yVal in enumerate(grid):
            test = dict(base)
            test[args.xParam] = float(xVal)
            test[args.yParam] = float(yVal)

            testParams = InteractionParams(
                alphaMtrx=alpha,
                sH=float(test["sH"]),
                sP=float(test["sP"]),
                cH=float(test["cH"]),
                cP=float(test["cP"]),
                omegaH=1.0,
                omegaP=1.0,
            )

            expTest = TimeShiftExperiment(
                params=testParams,
                pH0=float(test["pH0"]),
                pP0=float(test["pP0"]),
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

            ok = np.isfinite(res.total) and np.isfinite(res.hostPart) and np.isfinite(res.parasitePart)
            if not ok:
                nBad += 1
                if firstBad is None:
                    firstBad = dict(
                        i=i,
                        j=j,
                        x=float(xVal),
                        y=float(yVal),
                        host=float(res.hostPart),
                        parasite=float(res.parasitePart),
                        total=float(res.total),
                        test=test,
                    )

    print("---- grid scan ----")
    print(f"grid n={nGrid}x{nGrid} = {nGrid*nGrid}")
    print("non-finite count:", nBad)

    if firstBad is not None:
        print("\nFIRST BAD GRID POINT:")
        print(firstBad)

        # extra: check the interpolation p-values for THIS candidate trajectory too
        traj2 = expTrue.solve()  # true traj is not relevant; we need candidate traj
        traj2 = expTest.solve()  # last expTest in scope at failure point? not safe; rebuild:
        paramsBad = InteractionParams(
            alphaMtrx=alpha,
            sH=float(firstBad["test"]["sH"]),
            sP=float(firstBad["test"]["sP"]),
            cH=float(firstBad["test"]["cH"]),
            cP=float(firstBad["test"]["cP"]),
            omegaH=1.0,
            omegaP=1.0,
        )
        expBad = TimeShiftExperiment(
            params=paramsBad,
            pH0=float(firstBad["test"]["pH0"]),
            pP0=float(firstBad["test"]["pP0"]),
            design=design,
            tMax=float(args.tMax),
            nPts=int(args.nPts),
        )
        trajBad = expBad.solve()
        pHShiftB = np.asarray(trajBad.pHAt(sampleTimes), dtype=float)
        pPShiftB = np.asarray(trajBad.pPAt(sampleTimes), dtype=float)
        pH0B = float(trajBad.pHAt(np.array([design.t0], dtype=float))[0])
        pP0B = float(trajBad.pPAt(np.array([design.t0], dtype=float))[0])

        print("\nBAD-CANDIDATE interpolation:")
        print("pHShift: min/max =", float(pHShiftB.min()), float(pHShiftB.max()), "oor =", out_of_range(pHShiftB))
        print("pPShift: min/max =", float(pPShiftB.min()), float(pPShiftB.max()), "oor =", out_of_range(pPShiftB))
        print("pH0    :", pH0B, "oor =", int((pH0B < 0.0) or (pH0B > 1.0)))
        print("pP0    :", pP0B, "oor =", int((pP0B < 0.0) or (pP0B > 1.0)))


if __name__ == "__main__":
    main()