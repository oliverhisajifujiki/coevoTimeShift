# PUT THIS FILE AT:
#   scripts/fit2d.py
#
# =============================================================================
# FIT 2D (sH, sP) ON ONE SYNTHETIC DATASET USING TOTAL LOG-LIKELIHOOD ONLY
# =============================================================================
# This script:
#   1) builds ONE TimeShiftDataset from "true" params
#   2) defines an Objective that returns NLL = -loglike_total
#   3) runs multi-start BFGS or Nelder-Mead over (sH, sP)
#   4) writes outputs to JSON (human-readable) + NPZ (arrays/history)
#
# Example:
#   python scripts/fit2d.py --model mam --algo bfgs   --nStarts 8
#   python scripts/fit2d.py --model gfg --algo nelder --nStarts 12
#
# Notes:
#   - objective is CoevoTimeShiftNllObjective, which uses logLikeTimeShiftDatasetFast internally
#   - we ALWAYS minimize NLL (negative log-likelihood)
#   - fitting is ONLY on total via nll_total returned by the objective
# =============================================================================

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict

import numpy as np

from coevoTimeShift.experiments.timeShift import TimeShiftDesign, TimeShiftExperiment
from coevoTimeShift.models.interactionModel import InteractionParams

# Import directly from the fit submodules so we don't depend on __init__.py exports.
from coevoTimeShift.fit.objective import Bounds, LogisticBoxTransform, unpackDict
from coevoTimeShift.fit.optimizers import fitBfgs, fitNelderMead
from coevoTimeShift.fit.coevoObjective import CoevoBaseline, CoevoTimeShiftNllObjective


def alphaMam() -> np.ndarray:
    return np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)


def alphaGfg() -> np.ndarray:
    return np.array([[1.0, 0.0], [1.0, 1.0]], dtype=float)


def buildParser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()

    ap.add_argument("--model", type=str, default="mam", choices=["mam", "gfg"])
    ap.add_argument("--algo", type=str, default="bfgs", choices=["bfgs", "nelder"])

    # multi-start
    ap.add_argument("--nStarts", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)

    # bounds for sH,sP
    ap.add_argument("--lo", type=float, default=0.05)
    ap.add_argument("--hi", type=float, default=0.95)

    # design + dataset
    ap.add_argument("--t0", type=float, default=120.0)
    ap.add_argument("--deltaT", type=float, default=20.0)
    ap.add_argument("--nEachSide", type=int, default=2)
    ap.add_argument("--tMax", type=float, default=400.0)
    ap.add_argument("--nPts", type=int, default=4001)
    ap.add_argument("--nLines", type=int, default=25)
    ap.add_argument("--n", type=int, default=200)

    # true baseline (data-generation) params
    ap.add_argument("--trueSH", type=float, default=0.6)
    ap.add_argument("--trueSP", type=float, default=0.3)
    ap.add_argument("--trueCH", type=float, default=0.0)
    ap.add_argument("--trueCP", type=float, default=0.0)
    ap.add_argument("--truePH0", type=float, default=0.3)
    ap.add_argument("--truePP0", type=float, default=0.5)
    ap.add_argument("--trueNuW", type=float, default=0.05)

    # fixed values during fitting (not free unless you later add them to freeNames)
    ap.add_argument("--fitCH", type=float, default=0.0)
    ap.add_argument("--fitCP", type=float, default=0.0)
    ap.add_argument("--fitPH0", type=float, default=0.3)
    ap.add_argument("--fitPP0", type=float, default=0.5)
    ap.add_argument("--fitNuW", type=float, default=0.05)

    # outputs
    ap.add_argument("--outPrefix", type=str, default="outputs/fit2d")

    return ap


def main() -> None:
    args = buildParser().parse_args()

    # choose alpha
    alpha = alphaMam() if args.model == "mam" else alphaGfg()

    # design
    design = TimeShiftDesign.fromDelta(
        t0=float(args.t0),
        deltaT=float(args.deltaT),
        nEachSide=int(args.nEachSide),
        includeZero=True,
    )

    # =============================================================================
    # (1) Generate ONE dataset under TRUE parameters
    # =============================================================================
    trueParams = InteractionParams(
        alphaMtrx=np.asarray(alpha, dtype=float),
        sH=float(args.trueSH),
        sP=float(args.trueSP),
        cH=float(args.trueCH),
        cP=float(args.trueCP),
        omegaH=1.0,
        omegaP=1.0,
    )

    expTrue = TimeShiftExperiment(
        params=trueParams,
        pH0=float(args.truePH0),
        pP0=float(args.truePP0),
        design=design,
        tMax=float(args.tMax),
        nPts=int(args.nPts),
    )

    rng = np.random.default_rng(int(args.seed))
    data = expTrue.generate(
        nLines=int(args.nLines),
        n=int(args.n),
        nuW=float(args.trueNuW),
        rng=rng,
    )

    # =============================================================================
    # (2) Objective: fit ONLY (sH, sP); all else fixed at fit* values
    # =============================================================================
    freeNames = ["sH", "sP"]

    baseline = CoevoBaseline(
        sH=float(args.trueSH),   # baseline values are placeholders for free params; they get overwritten by theta
        sP=float(args.trueSP),
        cH=float(args.fitCH),
        cP=float(args.fitCP),
        pH0=float(args.fitPH0),
        pP0=float(args.fitPP0),
        nuW=float(args.fitNuW),
    )

    obj = CoevoTimeShiftNllObjective(
        freeNames=freeNames,
        baseline=baseline,
        alphaMtrx=np.asarray(alpha, dtype=float),
        design=design,
        tMax=float(args.tMax),
        nPts=int(args.nPts),
        data=data,
    )

    bounds = Bounds(
        lower=np.array([float(args.lo), float(args.lo)], dtype=float),
        upper=np.array([float(args.hi), float(args.hi)], dtype=float),
    )

    # =============================================================================
    # (3) Multi-start optimization
    # =============================================================================
    tStart = time.perf_counter()

    best = None
    startsRng = np.random.default_rng(int(args.seed) + 12345)

    for k in range(int(args.nStarts)):
        theta0 = np.array(
            [startsRng.uniform(args.lo, args.hi), startsRng.uniform(args.lo, args.hi)],
            dtype=float,
        )

        if args.algo == "bfgs":
            res = fitBfgs(obj=obj, theta0=theta0, bounds=bounds)
        else:
            res = fitNelderMead(obj=obj, theta0=theta0, bounds=bounds)

        if (best is None) or (float(res.objVal) < float(best.objVal)):
            best = res
            
        thetaDict = unpackDict(obj.freeNames, np.asarray(res.thetaHat, dtype=float))
        bestDict = unpackDict(obj.freeNames, np.asarray(best.thetaHat, dtype=float))

        print(
            f"[{k+1:02d}/{args.nStarts}] "
            f"bestNLL={float(best.objVal):.6f} thisNLL={float(res.objVal):.6f} success={bool(res.success)}"
            f"sH={thetaDict['sH']:.4f} "
            f"sP={thetaDict['sP']:.4f} "
            f"   bestSoFar NLL={float(best.objVal):.6f} "
            f"sH={bestDict['sH']:.4f} "
            f"sP={bestDict['sP']:.4f}"
        )

    tEnd = time.perf_counter()
    assert best is not None

    thetaHatVec = np.asarray(best.thetaHat, dtype=float).reshape(-1)
    thetaHatDict = unpackDict(freeNames, thetaHatVec)

    # report max loglike if you want (since best.objVal is NLL)
    maxLogLike = -float(best.objVal)

    # =============================================================================
    # (4) Save outputs
    # =============================================================================
    meta = dict(
        model=str(args.model),
        algo=str(args.algo),
        freeNames=freeNames,
        bounds=dict(lo=float(args.lo), hi=float(args.hi)),
        runtimeSeconds=float(tEnd - tStart),
        nEvals=int(best.nEval),
        success=bool(best.success),
        message=str(best.message),
        thetaHatDict=thetaHatDict,
        thetaHatVec=thetaHatVec.tolist(),
        maxLogLike=float(maxLogLike),
        design=asdict(design),
        data=dict(nLines=int(args.nLines), n=int(args.n), seed=int(args.seed)),
        trueBaseline=dict(
            sH=float(args.trueSH),
            sP=float(args.trueSP),
            cH=float(args.trueCH),
            cP=float(args.trueCP),
            pH0=float(args.truePH0),
            pP0=float(args.truePP0),
            nuW=float(args.trueNuW),
        ),
        fixedDuringFit=dict(
            cH=float(args.fitCH),
            cP=float(args.fitCP),
            pH0=float(args.fitPH0),
            pP0=float(args.fitPP0),
            nuW=float(args.fitNuW),
        ),
    )

    def _jsonify(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, dict):
            return {k: _jsonify(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_jsonify(v) for v in x]
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        return x

    outJson = f"{args.outPrefix}_{args.model}_{args.algo}.json"
    with open(outJson, "w", encoding="utf-8") as f:
        json.dump(_jsonify(meta), f, indent=2)

    outNpz = f"{args.outPrefix}_{args.model}_{args.algo}.npz"
    np.savez(
        outNpz,
        thetaHat=thetaHatVec,
        history=np.array(best.history, dtype=object),
    )

    print("saved:", outJson)
    print("saved:", outNpz)
    print("thetaHat:", thetaHatDict)
    print("maxLogLike:", float(maxLogLike))
    print("runtimeSeconds:", float(meta["runtimeSeconds"]))
    print("nEvals:", int(meta["nEvals"]))


if __name__ == "__main__":
    main()