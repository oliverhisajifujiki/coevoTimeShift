# scripts/plotLikeSurface2d.py
#
# Plot a saved 2D log-likelihood surface (.npy) with:
#   - filled contours
#   - dashed confidence contour at (max - drop), default drop=3
#   - markers for the grid MLE and the true value (optional)
#
# Example:
#   python scripts/plotLikeSurface2d.py \
#       --npyPath outputs/likeSurfaceHostPart_sH_sP.npy \
#       --gridMin 0.05 --gridMax 0.95 --gridStep 0.01 \
#       --drop 3.0 \
#       --trueX 0.6 --trueY 0.3
#
# Notes:
#   - This assumes your .npy array is indexed [iX, iY] where x=sH and y=sP,
#     matching how likeCurve2d.py filled likeHost[i, j].
#   - We transpose for contourf so x-axis is sH and y-axis is sP.

from __future__ import annotations

import argparse
import numpy as np
import matplotlib.pyplot as plt


def buildArgParser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npyPath", type=str, required=True)

    ap.add_argument("--gridMin", type=float, default=0.1)
    ap.add_argument("--gridMax", type=float, default=0.9)
    ap.add_argument("--gridStep", type=float, default=0.01)

    ap.add_argument("--drop", type=float, default=3.0)

    ap.add_argument("--xLabel", type=str, default=r"$s_H$")
    ap.add_argument("--yLabel", type=str, default=r"$s_P$")
    ap.add_argument("--title", type=str, default="HostPart log-likelihood surface")

    ap.add_argument("--levels", type=int, default=25)

    ap.add_argument("--trueX", type=float, default=None)
    ap.add_argument("--trueY", type=float, default=None)

    ap.add_argument("--outPng", type=str, default=None)
    ap.add_argument("--dpi", type=int, default=400)

    return ap


def makeGrid(gridMin: float, gridMax: float, gridStep: float) -> np.ndarray:
    if gridStep <= 0:
        raise ValueError("gridStep must be positive")
    if gridMax <= gridMin:
        raise ValueError("gridMax must be > gridMin")

    nGrid = int(np.floor((gridMax - gridMin) / gridStep + 0.5)) + 1
    return gridMin + gridStep * np.arange(nGrid, dtype=float)


def main() -> None:
    args = buildArgParser().parse_args()

    Z = np.load(args.npyPath)  # shape (nX, nY)
    if Z.ndim != 2:
        raise ValueError("Expected a 2D array in the .npy file")

    xVals = makeGrid(args.gridMin, args.gridMax, args.gridStep)
    yVals = makeGrid(args.gridMin, args.gridMax, args.gridStep)

    nX, nY = Z.shape
    if nX != xVals.size or nY != yVals.size:
        raise ValueError(
            f"Grid mismatch: Z.shape={Z.shape} but grid sizes are "
            f"(x={xVals.size}, y={yVals.size}). Check gridMin/gridMax/gridStep."
        )

    # MLE on the grid
    flatIdx = int(np.argmax(Z))
    iMax, jMax = np.unravel_index(flatIdx, Z.shape)
    mleX = float(xVals[iMax])
    mleY = float(yVals[jMax])
    maxVal = float(Z[iMax, jMax])

    fig, ax = plt.subplots(figsize=(8, 6))

    # transpose so contourf(xVals, yVals, Z.T) matches axes (x horizontal, y vertical)
    contour = ax.contourf(xVals, yVals, Z.T, levels=int(args.levels))

    # dashed confidence contour at (max - drop)
    confLevel = maxVal - float(args.drop)
    ax.contour(
        xVals,
        yVals,
        Z.T,
        levels=[confLevel],
        colors="red",
        linestyles="dashed",
        linewidths=2,
    )

    # mark MLE
    ax.plot(mleX, mleY, marker="o", markersize=8, linestyle="None", label="MLE (grid)")

    # mark true value if provided
    if args.trueX is not None and args.trueY is not None:
        ax.plot(float(args.trueX), float(args.trueY), marker="o", markersize=8, linestyle="None", label="true")

    ax.set_xlabel(args.xLabel)
    ax.set_ylabel(args.yLabel)
    ax.set_title(args.title)

    cbar = fig.colorbar(contour, ax=ax)
    cbar.ax.tick_params(labelsize=10)

    ax.legend(loc="upper left", fontsize=10)
    plt.tight_layout()

    print(f"loaded: {args.npyPath}")
    print(f"grid nX={nX}, nY={nY} (min={args.gridMin}, max={args.gridMax}, step={args.gridStep})")
    print(f"MLE(grid): x={mleX:.4f}, y={mleY:.4f}, max={maxVal:.6f}")
    print(f"conf contour: max - {float(args.drop)} = {confLevel:.6f}")

    if args.outPng:
        plt.savefig(args.outPng, dpi=int(args.dpi), transparent=True)
        print("saved:", args.outPng)

    plt.show()


if __name__ == "__main__":
    main()