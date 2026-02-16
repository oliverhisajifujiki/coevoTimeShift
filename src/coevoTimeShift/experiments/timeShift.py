# src/coevoTimeShift/experiments/timeShift.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from coevoTimeShift.dynamics.odeSolve import solveDynamics
from coevoTimeShift.models.interactionModel import InteractionParams, rhs, meanFitness

Array = np.ndarray


def clamp01Arr(x: Array) -> Array:
    """
    Clamp values into [0, 1]. Useful because numerical solvers can produce
    tiny overshoots like -1e-12 or 1+1e-12.
    """
    return np.clip(np.asarray(x, dtype=float), 0.0, 1.0)


@dataclass(frozen=True)
class TimeShiftDesign:
    """
    A time-shift design is defined by:
      - a central reference time t0
      - a list of shifts (delta values) around t0

    Example:
      t0 = 120
      shifts = [-20, 0, 20]
    implies sampling at times:
      [100, 120, 140].

    NOTE:
      This object does not know anything about ODE solver settings (tMax, nPts),
      so we only enforce the constraints that do not depend on the ODE grid.
      (We enforce t0+shifts within [0, tMax] inside TimeShiftExperiment.)
    """

    t0: float
    shifts: Array  # shape (m,)

    def __post_init__(self) -> None:
        # Ensure shifts is a 1D float array (m,)
        s = np.asarray(self.shifts, dtype=float).reshape(-1)
        object.__setattr__(self, "shifts", s)
        object.__setattr__(self, "t0", float(self.t0))

    @staticmethod
    def fromDelta(
        t0: float,
        deltaT: float,
        nEachSide: int,
        includeZero: bool = True,
    ) -> "TimeShiftDesign":
        """
        Convenience constructor for symmetric shifts.

        Parameters
        ----------
        t0 : float
            Central time.
        deltaT : float
            Step size between shifts.
        nEachSide : int
            Number of shifts on each side. Example: nEachSide=2 produces
            [-2*deltaT, -deltaT, 0, deltaT, 2*deltaT] (if includeZero).
        includeZero : bool
            Whether to include the contemporaneous point shift=0.

        IMPORTANT CHECK:
          We enforce that the smallest time (t0 - nEachSide*deltaT) is >= 0.
          This matters because our ODE is solved from t=0 forward.
        """
        t0 = float(t0)
        deltaT = float(deltaT)
        nEachSide = int(nEachSide)

        if nEachSide < 0:
            raise ValueError("nEachSide must be nonnegative")
        if deltaT <= 0.0:
            raise ValueError("deltaT must be positive")

        # Ensure earliest sampling time is not negative.
        minTime = t0 - nEachSide * deltaT
        if minTime < 0.0:
            raise ValueError("t0 - nEachSide*deltaT must be >= 0 so all sampling times are >= 0")

        # Build shifts: negative side then (optional) zero then positive side.
        # Example nEachSide=2, deltaT=5:
        #   neg = [-10, -5], pos = [5, 10]
        neg = -deltaT * np.arange(nEachSide, 0, -1, dtype=float)
        pos = deltaT * np.arange(1, nEachSide + 1, dtype=float)

        if includeZero:
            shifts = np.concatenate([neg, np.array([0.0], dtype=float), pos])
        else:
            shifts = np.concatenate([neg, pos])

        return TimeShiftDesign(t0=t0, shifts=shifts)


@dataclass
class DeterministicTrajectory:
    """
    Output of solving the deterministic ODE once.

    tGrid : array of time points
    pH    : array of p_H(t) values at those time points
    pP    : array of p_P(t) values at those time points

    The helpers pHAt(t), pPAt(t) interpolate the solution to arbitrary times.
    """

    tGrid: Array
    pH: Array
    pP: Array

    def _checkTimesInRange(self, t: Array) -> None:
        """
        We prefer failing loudly if you request interpolation outside the solved time window.
        np.interp otherwise will silently clamp to endpoints, which can hide bugs.
        """
        t = np.asarray(t, dtype=float)
        if np.any(t < self.tGrid[0]) or np.any(t > self.tGrid[-1]):
            raise ValueError("Requested time outside solved ODE interval")

    def pHAt(self, t: Array) -> Array:
        """
        Return p_H(t) by interpolating the solved trajectory.

        The name 'pHAt' literally means "pH at time t".
        """
        t = np.asarray(t, dtype=float)
        self._checkTimesInRange(t)
        return np.interp(t, self.tGrid, self.pH)

    def pPAt(self, t: Array) -> Array:
        """
        Return p_P(t) by interpolating the solved trajectory.
        """
        t = np.asarray(t, dtype=float)
        self._checkTimesInRange(t)
        return np.interp(t, self.tGrid, self.pP)


@dataclass
class TimeShiftDataset:
    """
    Output of a time-shift experiment.

    Column convention (IMPORTANT):
      Let m = len(shifts).
      Then obsFit has shape (nLines, 2*m) with:

        obsFit[:, 0:m]    = observed host mean fitness values (host-varying experiment)
                            evaluated at shifts in the order given
        obsFit[:, m:2m]   = observed parasite mean fitness values (parasite-varying experiment)
                            evaluated at shifts in the order given

    More explicitly:

      Host-varying fitness at shift delta:
        - sample host allele frequency at time (t0 + delta)
        - sample parasite allele frequency at time t0 (contemporary)
        - compute mean host fitness with those sampled freqs
        - add observation noise in fitness space

      Parasite-varying fitness at shift delta:
        - sample parasite allele frequency at time (t0 + delta)
        - sample host allele frequency at time t0 (contemporary)
        - compute mean parasite fitness with those sampled freqs
        - add observation noise in fitness space
    """

    # design metadata
    t0: float
    shifts: Array

    # sampling / noise parameters for this dataset
    n: int
    nuW: float

    # likelihood-facing output
    obsFit: Array  # shape (nLines, 2*m)

    # explicit times used (mostly for plotting/debugging)
    sampleTimes: Array  # t0 + shifts, shape (m,)

    # raw sampled allele frequencies used to generate obsFit
    pHObsHost: Array      # (nLines, m): pH sampled at t0+shifts
    pPObsHost: Array      # (nLines, m): pP sampled at t0 (broadcast across shifts)

    pHObsParasite: Array  # (nLines, m): pH sampled at t0 (broadcast across shifts)
    pPObsParasite: Array  # (nLines, m): pP sampled at t0+shifts

    # "true" mean fitness computed from sampled allele frequencies (before noise)
    WHbarTrue: Array      # (nLines, m)
    WPbarTrue: Array      # (nLines, m)

    # observed fitness after noise
    WHObs: Array          # (nLines, m)
    WPObs: Array          # (nLines, m)


def meanFitnessBatch(pHArr: Array, pPArr: Array, params: InteractionParams) -> tuple[Array, Array]:
    """
    Vectorized-ish helper for meanFitness, returning arrays of mean fitness values.

    Inputs must have same shape (nLines, m) or (m,), etc.
    Returns:
      wHbar array, wPbar array (same shape).
    """
    pHArr = np.asarray(pHArr, dtype=float)
    pPArr = np.asarray(pPArr, dtype=float)
    if pHArr.shape != pPArr.shape:
        raise ValueError("pHArr and pPArr must have the same shape")

    wH = np.empty_like(pHArr, dtype=float)
    wP = np.empty_like(pPArr, dtype=float)

    # We iterate explicitly for clarity. This is not a bottleneck unless
    # you're doing extremely large datasets.
    it = np.nditer(pHArr, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        wH[idx], wP[idx] = meanFitness(float(pHArr[idx]), float(pPArr[idx]), params)
        it.iternext()

    return wH, wP


class TimeShiftExperiment:
    """
    Main experiment class:

      - stores the interaction model parameters and initial conditions
      - solves the deterministic ODE ONCE and caches it
      - generates time-shift observations by sampling allele frequencies and fitness

    This matches your notebook structure:
      deterministic pH(t), pP(t)  -> sample at times -> compute fitness -> add noise
    """

    def __init__(
        self,
        *,
        params: InteractionParams,
        pH0: float,
        pP0: float,
        design: TimeShiftDesign,
        tMax: float,
        nPts: int,
    ) -> None:
        self.params = params
        self.pH0 = float(pH0)
        self.pP0 = float(pP0)
        self.design = design

        self.tMax = float(tMax)
        self.nPts = int(nPts)

        if self.tMax <= 0.0:
            raise ValueError("tMax must be positive")
        if self.nPts < 3:
            raise ValueError("nPts must be at least 3")

        # We cache the deterministic solution so repeated dataset generation
        # is cheap (only binomial sampling + fitness eval + noise).
        self._traj: Optional[DeterministicTrajectory] = None

    def makeTimeGrid(self) -> Array:
        """
        Construct the time grid for the ODE solver.
        """
        return np.linspace(0.0, self.tMax, self.nPts, dtype=float)

    def _checkDesignWithinSolveWindow(self) -> None:
        """
        Ensure that all sampling times implied by the design lie inside [0, tMax].
        """
        shifts = np.asarray(self.design.shifts, dtype=float)
        t0 = float(self.design.t0)

        minTime = t0 + float(shifts.min())
        maxTime = t0 + float(shifts.max())

        if minTime < 0.0:
            raise ValueError("Time-shift design implies sampling times < 0; increase t0 or reduce shifts")
        if maxTime > self.tMax:
            raise ValueError("Time-shift design implies sampling times > tMax; increase tMax or reduce shifts")

    def solve(self) -> DeterministicTrajectory:
        """
        Solve the deterministic ODE (if not already solved) and cache it.
        """
        if self._traj is not None:
            return self._traj

        self._checkDesignWithinSolveWindow()

        tGrid = self.makeTimeGrid()
        y0 = np.array([self.pH0, self.pP0], dtype=float)

        # rhs(t, y, params) is defined in interactionModel.py
        rhsFunc = lambda t, y: rhs(t, y, self.params)

        sol = solveDynamics(rhsFunc=rhsFunc, tGrid=tGrid, y0=y0)

        traj = DeterministicTrajectory(tGrid=sol.tGrid, pH=sol.pH, pP=sol.pP)
        self._traj = traj
        return traj

    def expected(self) -> TimeShiftDataset:
        """
        Deterministic expected time-shift curves (no binomial sampling, no noise).

        Returns a dataset with nLines=1, n=0, nuW=0.0 so it is clearly "expected".
        Useful for plotting expected curves on top of noisy data.
        """
        traj = self.solve()

        t0 = float(self.design.t0)
        shifts = np.asarray(self.design.shifts, dtype=float)
        m = shifts.size

        sampleTimes = t0 + shifts  # (m,)

        # Deterministic allele freqs at sample times
        pHShift = clamp01Arr(traj.pHAt(sampleTimes))[None, :]  # (1, m)
        pPShift = clamp01Arr(traj.pPAt(sampleTimes))[None, :]  # (1, m)

        # Deterministic contemporary freqs at t0 (one value each)
        pH0 = float(clamp01Arr(np.array([traj.pHAt(t0)]))[0])
        pP0 = float(clamp01Arr(np.array([traj.pPAt(t0)]))[0])

        # Build the two time-shift pairing structures
        # Host-varying: host at t0+shift, parasite at t0
        pPCont = np.full((1, m), pP0, dtype=float)

        # Parasite-varying: parasite at t0+shift, host at t0
        pHCont = np.full((1, m), pH0, dtype=float)

        # Compute true mean fitness for those pairings
        WHbarTrue, _ = meanFitnessBatch(pHShift, pPCont, self.params)
        _, WPbarTrue = meanFitnessBatch(pHCont, pPShift, self.params)

        # No noise in expected curves
        WHObs = WHbarTrue.copy()
        WPObs = WPbarTrue.copy()

        obsFit = np.concatenate([WHObs, WPObs], axis=1)

        return TimeShiftDataset(
            t0=t0,
            shifts=shifts,
            n=0,
            nuW=0.0,
            obsFit=obsFit,
            sampleTimes=sampleTimes,
            pHObsHost=pHShift,
            pPObsHost=pPCont,
            pHObsParasite=pHCont,
            pPObsParasite=pPShift,
            WHbarTrue=WHbarTrue,
            WPbarTrue=WPbarTrue,
            WHObs=WHObs,
            WPObs=WPObs,
        )

    def generate(
        self,
        *,
        nLines: int,
        n: int,
        nuW: float,
        rng: np.random.Generator,
    ) -> TimeShiftDataset:
        """
        Generate a synthetic dataset.

        Parameters
        ----------
        nLines : int
            Number of independent replicate lines (rows).
        n : int
            Binomial sampling size used for allele frequency sampling.
            (This corresponds to your sampling depth / population sample size.)
        nuW : float
            Coefficient of variation for fitness observation noise.
            Observation model:
                WObs ~ Normal(WbarTrue, (nuW * |WbarTrue|)^2)
            Note: nuW does NOT affect the deterministic ODE. It only affects the measurement noise.
        rng : np.random.Generator
            Random number generator.

        Returns
        -------
        TimeShiftDataset
            Contains obsFit plus all intermediate sampled allele frequencies and true fitness values.
        """
        traj = self.solve()

        nLines = int(nLines)
        n = int(n)
        nuW = float(nuW)

        if nLines <= 0:
            raise ValueError("nLines must be positive")
        if n <= 0:
            raise ValueError("n must be positive")
        if nuW < 0.0:
            raise ValueError("nuW must be nonnegative")

        t0 = float(self.design.t0)
        shifts = np.asarray(self.design.shifts, dtype=float)
        m = shifts.size

        sampleTimes = t0 + shifts

        # True deterministic allele frequencies at times needed
        pHTrueShift = clamp01Arr(traj.pHAt(sampleTimes))  # (m,)
        pPTrueShift = clamp01Arr(traj.pPAt(sampleTimes))  # (m,)

        pHTrue0 = float(clamp01Arr(np.array([traj.pHAt(t0)]))[0])
        pPTrue0 = float(clamp01Arr(np.array([traj.pPAt(t0)]))[0])

        # --- Binomial sampling of allele frequencies ---
        # Host-varying:
        #   pH sampled at t0+shifts
        #   pP sampled at t0 and then broadcast across shifts
        kHShift = rng.binomial(n=n, p=pHTrueShift, size=(nLines, m))
        pHObsHost = kHShift / float(n)

        kP0ForHost = rng.binomial(n=n, p=pPTrue0, size=(nLines, 1))
        pPObsHost = np.repeat(kP0ForHost / float(n), repeats=m, axis=1)

        # Parasite-varying:
        #   pP sampled at t0+shifts
        #   pH sampled at t0 and then broadcast across shifts
        kPShift = rng.binomial(n=n, p=pPTrueShift, size=(nLines, m))
        pPObsParasite = kPShift / float(n)

        kH0ForParasite = rng.binomial(n=n, p=pHTrue0, size=(nLines, 1))
        pHObsParasite = np.repeat(kH0ForParasite / float(n), repeats=m, axis=1)

        # --- Compute mean fitness (before observation noise) ---
        # Host-varying fitness values
        WHbarTrue, _ = meanFitnessBatch(pHObsHost, pPObsHost, self.params)

        # Parasite-varying fitness values
        _, WPbarTrue = meanFitnessBatch(pHObsParasite, pPObsParasite, self.params)

        # --- Observation noise in fitness space ---
        if nuW == 0.0:
            WHObs = WHbarTrue.copy()
            WPObs = WPbarTrue.copy()
        else:
            # Use |WbarTrue| to define scale even if WbarTrue is negative.
            # eps avoids sigma=0 if WbarTrue happens to be exactly 0.
            eps = 1e-12
            sigmaH = nuW * np.maximum(np.abs(WHbarTrue), eps)
            sigmaP = nuW * np.maximum(np.abs(WPbarTrue), eps)

            WHObs = rng.normal(loc=WHbarTrue, scale=sigmaH)
            WPObs = rng.normal(loc=WPbarTrue, scale=sigmaP)

        # --- Final stacked output for likelihood ---
        obsFit = np.concatenate([WHObs, WPObs], axis=1)

        return TimeShiftDataset(
            t0=t0,
            shifts=shifts,
            n=n,
            nuW=nuW,
            obsFit=obsFit,
            sampleTimes=sampleTimes,
            pHObsHost=pHObsHost,
            pPObsHost=pPObsHost,
            pHObsParasite=pHObsParasite,
            pPObsParasite=pPObsParasite,
            WHbarTrue=WHbarTrue,
            WPbarTrue=WPbarTrue,
            WHObs=WHObs,
            WPObs=WPObs,
        )