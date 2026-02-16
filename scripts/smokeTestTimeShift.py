# scripts/smokeTestTimeShift.py
#
# Visual + interactive smoke test:
#   Left:
#     - true deterministic allele frequencies pH(t), pP(t)  (C0/C1)
#     - expected time-shift fitness curves as functions of TIME t = t0 + δ (C2/C3)
#       (same expected curves as the right panel, just reparameterized by time)
#     - sampling-time markers (vertical dotted lines)
#
#   Right:
#     - expected time-shift fitness curves as functions of shift δ (C2/C3), NOT labeled
#     - observed time-shift fitness (means across replicate lines) as dots+line (C0/C1), labeled
#
# Run:
#   python scripts/smokeTestTimeShift.py

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

from coevoTimeShift.experiments.timeShift import TimeShiftDesign, TimeShiftExperiment
from coevoTimeShift.models.interactionModel import InteractionParams, meanFitness
from coevoTimeShift.viz.interactivePlotting import attachHotkeys


def main() -> None:
    # ----------------------------
    # Model (MAM gives clean V-shapes)
    # ----------------------------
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

    # ----------------------------
    # Deterministic solve
    # ----------------------------
    tMax = 220.0
    nPts = 2201
    pH0, pP0 = 0.55, 0.55

    baseDesign = TimeShiftDesign.fromDelta(
        t0=120.0,
        deltaT=20.0,
        nEachSide=3,
        includeZero=True,
    )

    expObj = TimeShiftExperiment(
        params=params,
        pH0=pH0,
        pP0=pP0,
        design=baseDesign,
        tMax=tMax,
        nPts=nPts,
    )

    traj = expObj.solve()

    # ----------------------------
    # Plot setup
    # ----------------------------
    fig, (axDyn, axTS) = plt.subplots(1, 2, figsize=(13, 5))
    plt.subplots_adjust(bottom=0.28)

    # Colors:
    #   True allele-frequency trajectories: C0/C1
    #   Expected fitness curves: C2/C3
    #   Observed fitness curves (right): C0/C1
    colTrueH, colTrueP = "C0", "C1"
    colExpH, colExpP = "C2", "C3"

    # --------------------------------
    # LEFT PANEL:
    #   true pH(t), pP(t)  + expected fitness curves vs time (t = t0 + δ)
    # --------------------------------
    truePH, = axDyn.plot(traj.tGrid, traj.pH, color=colTrueH, linewidth=2.0, label="true pH(t)")
    truePP, = axDyn.plot(traj.tGrid, traj.pP, color=colTrueP, linewidth=2.0, label="true pP(t)")

    t0Line = axDyn.axvline(baseDesign.t0, linestyle="--", linewidth=1.2, color="0.2")

    # Expected fitness vs TIME (smooth, same values as right expected curves)
    expWHTime, = axDyn.plot([], [], color=colExpH, linewidth=2.0, label="expected host fitness (time-shift)")
    expWPTime, = axDyn.plot([], [], color=colExpP, linewidth=2.0, label="expected parasite fitness (time-shift)")

    axDyn.set_xlabel("t")
    axDyn.set_ylabel("allele frequency / mean fitness")
    axDyn.grid(False)
    axDyn.legend(frameon=True)

    sampleVLines = []

    # --------------------------------
    # RIGHT PANEL:
    #   expected fitness vs δ + observed means vs δ
    # --------------------------------
    axTS.set_xlabel(r"shift $\delta$")
    axTS.set_ylabel("mean fitness")
    axTS.grid(False)

    # Expected smooth curves vs δ (not labeled here)
    expWHDelta, = axTS.plot([], [], color=colExpH, linewidth=2.0, label="_nolegend_")
    expWPDelta, = axTS.plot([], [], color=colExpP, linewidth=2.0, label="_nolegend_")

    # Observed sampled means vs δ (C0/C1, labeled)
    obsWH, = axTS.plot([], [], marker="o", linestyle="-", color=colTrueH, linewidth=1.5, label="observed host fitness")
    obsWP, = axTS.plot([], [], marker="o", linestyle="-", color=colTrueP, linewidth=1.5, label="observed parasite fitness")

    axTS.legend(frameon=True)

    # --------------------------------
    # Sliders
    # --------------------------------
    axT0 = plt.axes([0.15, 0.18, 0.7, 0.03])
    axDelta = plt.axes([0.15, 0.13, 0.7, 0.03])
    axN = plt.axes([0.15, 0.08, 0.7, 0.03])

    sT0 = Slider(axT0, "t0", 20.0, 200.0, valinit=120.0)
    sDelta = Slider(axDelta, "deltaT", 5.0, 50.0, valinit=20.0)
    sN = Slider(axN, "nEachSide", 1, 8, valinit=3, valstep=1)

    rng = np.random.default_rng()

    # --------------------------------
    # Update
    # --------------------------------
    def update(_):
        t0 = float(sT0.val)
        deltaT = float(sDelta.val)
        nEachSide = int(sN.val)

        design = TimeShiftDesign.fromDelta(
            t0=t0,
            deltaT=deltaT,
            nEachSide=nEachSide,
            includeZero=True,
        )

        minTime = t0 + float(design.shifts.min())
        maxTime = t0 + float(design.shifts.max())
        if minTime < 0.0 or maxTime > tMax:
            return

        expObj.design = design
        shifts = design.shifts

        # vertical sampling markers on left
        sampleTimes = t0 + shifts
        for ln in sampleVLines:
            try:
                ln.remove()
            except Exception:
                pass
        sampleVLines.clear()
        for tt in sampleTimes:
            sampleVLines.append(axDyn.axvline(tt, linestyle=":", linewidth=0.9, alpha=0.4, color="0.3"))

        t0Line.set_xdata([t0, t0])

        # ----------------------------
        # Expected curves (smooth) on a fine δ grid
        # ----------------------------
        deltaFine = np.linspace(float(shifts.min()), float(shifts.max()), 401)
        timesFine = t0 + deltaFine

        pHFine = traj.pHAt(timesFine)
        pPFine = traj.pPAt(timesFine)

        pHCont = float(traj.pHAt(np.array([t0], dtype=float))[0])
        pPCont = float(traj.pPAt(np.array([t0], dtype=float))[0])

        expWH = np.empty_like(deltaFine, dtype=float)
        expWP = np.empty_like(deltaFine, dtype=float)

        for i in range(deltaFine.size):
            # host-varying: host from time t0+δ vs parasite at t0
            wHbar, _ = meanFitness(float(pHFine[i]), pPCont, params)
            expWH[i] = wHbar

            # parasite-varying: parasite from time t0+δ vs host at t0
            _, wPbar = meanFitness(pHCont, float(pPFine[i]), params)
            expWP[i] = wPbar

        # Right panel expected vs δ
        expWHDelta.set_data(deltaFine, expWH)
        expWPDelta.set_data(deltaFine, expWP)

        # Left panel expected vs TIME (same values, x-axis is t = t0+δ)
        expWHTime.set_data(timesFine, expWH)
        expWPTime.set_data(timesFine, expWP)

        # ----------------------------
        # Observed data on the sampled δ values
        # ----------------------------
        data = expObj.generate(
            nLines=25,
            n=200,
            nuW=0.4,
            rng=rng,
        )

        hostMean = data.WHObs.mean(axis=0)
        parasiteMean = data.WPObs.mean(axis=0)

        obsWH.set_data(shifts, hostMean)
        obsWP.set_data(shifts, parasiteMean)

        # autoscale right
        axTS.relim()
        axTS.autoscale_view()

        # autoscale left y to include both allele freqs (0..1) and fitness
        # (keep it stable and readable)
                # ----------------------------
        # Autoscale both panels properly
        # ----------------------------

        # LEFT: includes true trajectories + expected fitness curves
        axDyn.relim()
        axDyn.autoscale_view()

        # RIGHT: includes expected + observed curves
        axTS.relim()
        axTS.autoscale_view()

        fig.canvas.draw_idle()

        fig.canvas.draw_idle()

    sT0.on_changed(update)
    sDelta.on_changed(update)
    sN.on_changed(update)

    update(None)

    attachHotkeys(fig)
    plt.show()


if __name__ == "__main__":
    main()