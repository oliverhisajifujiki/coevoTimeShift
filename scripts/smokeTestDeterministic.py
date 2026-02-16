from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider

from coevoTimeShift.dynamics.odeSolve import solveDynamics
from coevoTimeShift.models.interactionModel import InteractionParams, rhs
from coevoTimeShift.viz.interactivePlotting import attachHotkeys


def makeTimeGrid(tMax: float, nPts: int) -> np.ndarray:
    return np.linspace(0.0, float(tMax), int(nPts), dtype=float)


def addPhaseArrowsArcLength(ax, pH, pP, nArrows=20, arrowFrac=0.06, color="C2"):
    pH = np.asarray(pH, dtype=float)
    pP = np.asarray(pP, dtype=float)

    if pH.size < 3 or pH.size != pP.size or nArrows <= 0:
        return

    dx = np.diff(pH)
    dy = np.diff(pP)
    ds = np.sqrt(dx * dx + dy * dy)

    totalLen = float(ds.sum())
    if not np.isfinite(totalLen) or totalLen <= 0.0:
        return

    s = np.concatenate(([0.0], np.cumsum(ds)))
    targets = np.linspace(0.05 * totalLen, 0.95 * totalLen, nArrows)

    xRange = float(pH.max() - pH.min())
    yRange = float(pP.max() - pP.min())
    scale = max(xRange, yRange)
    if not np.isfinite(scale) or scale <= 0.0:
        return

    baseArrowLen = arrowFrac * scale
    capFrac = 0.8

    for st in targets:
        k = int(np.searchsorted(s, st) - 1)
        if k < 0 or k >= len(ds) or ds[k] <= 0:
            continue

        u = (st - s[k]) / ds[k]
        x0 = pH[k] + u * dx[k]
        y0 = pP[k] + u * dy[k]

        tx = dx[k] / ds[k]
        ty = dy[k] / ds[k]

        arrowLen = min(baseArrowLen, capFrac * ds[k])
        x1 = x0 + arrowLen * tx
        y1 = y0 + arrowLen * ty

        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(arrowstyle="->", linewidth=1.2, color=color),
        )


def solveWithParams(alphaMtrx: np.ndarray, tGrid: np.ndarray, y0: np.ndarray, sH, sP, omegaH, omegaP, cH, cP):
    params = InteractionParams(
        alphaMtrx=alphaMtrx,
        sH=float(sH),
        sP=float(sP),
        omegaH=float(omegaH),
        omegaP=float(omegaP),
        cH=float(cH),
        cP=float(cP),
    )
    rhsFunc = lambda t, y: rhs(t, y, params)
    return solveDynamics(rhsFunc=rhsFunc, tGrid=tGrid, y0=y0)


def main() -> None:
    alphaMam = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)
    alphaGfg = np.array([[1.0, 0.0], [1.0, 1.0]], dtype=float)

    modelState = {"name": "MAM"}  # default

    def getAlpha():
        return alphaMam if modelState["name"] == "MAM" else alphaGfg

    tGrid = makeTimeGrid(tMax=200.0, nPts=2001)

    init = dict(
        pH0=0.55,
        pP0=0.55,
        sH=0.6,
        sP=0.6,
        omegaH=1.0,
        omegaP=1.0,
        cH=0.05,
        cP=0.05,
    )

    y0 = np.array([init["pH0"], init["pP0"]], dtype=float)
    traj = solveWithParams(getAlpha(), tGrid, y0, init["sH"], init["sP"], init["omegaH"], init["omegaP"], init["cH"], init["cP"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 8))
    plt.subplots_adjust(top=0.9, bottom=0.50)

    axTime, axPhase = axes

    linePH, = axTime.plot(traj.tGrid, traj.pH, label="pH(t)")
    linePP, = axTime.plot(traj.tGrid, traj.pP, label="pP(t)")
    axTime.set_xlabel("t")
    axTime.set_ylabel("allele frequency")
    axTime.set_ylim(-0.02, 1.02)
    axTime.legend(frameon=True)
    axTime.grid(False)

    linePhase, = axPhase.plot(traj.pH, traj.pP, label="trajectory", color="C2")
    axPhase.set_xlabel("pH")
    axPhase.set_ylabel("pP")
    axPhase.set_xlim(-0.02, 1.02)
    axPhase.set_ylim(-0.02, 1.02)
    axPhase.legend(frameon=True)
    axPhase.grid(False)

    arrowAnnots = []

    def redrawArrows():
        nonlocal arrowAnnots
        for a in arrowAnnots:
            try:
                a.remove()
            except Exception:
                pass
        arrowAnnots = []

        before = len(axPhase.texts)
        addPhaseArrowsArcLength(axPhase, traj.pH, traj.pP, nArrows=18, arrowFrac=0.06, color="C2")
        after = len(axPhase.texts)
        arrowAnnots = axPhase.texts[before:after]

    redrawArrows()

    # sliders
    left = 0.10
    width = 0.80
    h = 0.028
    gap = 0.012
    yTop = 0.40

    def addSlider(rowIndex, label, vmin, vmax, vinit):
        y = yTop - rowIndex * (h + gap)
        ax = fig.add_axes([left, y, width, h])
        return Slider(ax, label, vmin, vmax, valinit=vinit)

    sPH0 = addSlider(0, "pH0", 0.0, 1.0, init["pH0"])
    sPP0 = addSlider(1, "pP0", 0.0, 1.0, init["pP0"])
    sSH = addSlider(2, "sH", 0.0, 1.0, init["sH"])
    sSP = addSlider(3, "sP", 0.0, 1.0, init["sP"])
    sCH = addSlider(4, "cH", 0.0, 1.0, init["cH"])
    sCP = addSlider(5, "cP", 0.0, 1.0, init["cP"])
    sOH = addSlider(6, "omegaH", 0.1, 3.0, init["omegaH"])
    sOP = addSlider(7, "omegaP", 0.1, 3.0, init["omegaP"])

    debounceMs = 150

    def updateNow():
        nonlocal traj
        y0New = np.array([sPH0.val, sPP0.val], dtype=float)

        traj = solveWithParams(
            getAlpha(),
            tGrid,
            y0New,
            sH=sSH.val,
            sP=sSP.val,
            omegaH=sOH.val,
            omegaP=sOP.val,
            cH=sCH.val,
            cP=sCP.val,
        )

        linePH.set_ydata(traj.pH)
        linePP.set_ydata(traj.pP)
        linePhase.set_xdata(traj.pH)
        linePhase.set_ydata(traj.pP)

        redrawArrows()
        fig.canvas.draw_idle()

    updateTimer = fig.canvas.new_timer(interval=debounceMs)
    updateTimer.add_callback(updateNow)

    def scheduleUpdate(_):
        if debounceMs <= 0:
            updateNow()
            return
        updateTimer.stop()
        updateTimer.start()

    # --- horizontal model toggle (compact) ---
    axMam = fig.add_axes([0.40, 0.95, 0.10, 0.03])
    axGfg = fig.add_axes([0.52, 0.95, 0.10, 0.03])

    btnMam = Button(axMam, "MAM")
    btnGfg = Button(axGfg, "GFG")

    def setButtonStyles():
        activeBg = plt.rcParams['axes.prop_cycle'].by_key()['color'][0]  # default C0 blue
        inactiveBg = "#e6e6e6"  # light grey

        if modelState["name"] == "MAM":
            axMam.set_facecolor(activeBg)
            axGfg.set_facecolor(inactiveBg)
            btnMam.label.set_color("white")
            btnGfg.label.set_color("black")
        else:
            axMam.set_facecolor(inactiveBg)
            axGfg.set_facecolor(activeBg)
            btnMam.label.set_color("black")
            btnGfg.label.set_color("white")

        fig.canvas.draw_idle()

    def onMam(event):
        modelState["name"] = "MAM"
        setButtonStyles()
        scheduleUpdate(None)

    def onGfg(event):
        modelState["name"] = "GFG"
        setButtonStyles()
        scheduleUpdate(None)

    btnMam.on_clicked(onMam)
    btnGfg.on_clicked(onGfg)

    setButtonStyles()

    for sld in [sPH0, sPP0, sSH, sSP, sCH, sCP, sOH, sOP]:
        sld.on_changed(scheduleUpdate)

    attachHotkeys(fig)
    plt.show()


if __name__ == "__main__":
    main()