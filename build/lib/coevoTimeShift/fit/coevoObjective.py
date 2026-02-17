# PUT THIS FILE AT:
#   src/coevoTimeShift/fitting/coevoObjective.py
#
# =============================================================================
# COEVO-TIMESHIFT OBJECTIVE WRAPPER (NEGATIVE LOG-LIKELIHOOD)
# =============================================================================
# This is the "likelihood wrapper" / "fitting wrapper" for your specific problem.
#
# It converts:
#   free parameter vector theta  ->  InteractionParams + ICs + nuW
# and then calls:
#   logLikeTimeShiftDatasetFast(...)
#
# We output:
#   objective.value = NLL = - loglike_total
# and we keep parts for reporting:
#   - total loglike
#   - hostPart loglike
#   - parasitePart loglike
#   - (and corresponding NLL parts if you want)
#
# IMPORTANT:
#   This wrapper should be the ONLY place that "knows" about:
#     - InteractionParams
#     - TimeShiftExperiment construction
#     - which parameters are free vs fixed
# =============================================================================

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from coevoTimeShift.experiments.timeShift import TimeShiftDesign, TimeShiftExperiment, TimeShiftDataset
from coevoTimeShift.fit.objective import Array, ObjValue, Objective, unpackDict
from coevoTimeShift.likelihood.logLike import logLikeTimeShiftDatasetFast
from coevoTimeShift.models.interactionModel import InteractionParams


_ALLOWED_FREE = {"sH", "sP", "cH", "cP", "pH0", "pP0", "nuW"}


@dataclass(frozen=True)
class CoevoBaseline:
    """
    Holds the fixed/default values for parameters not being fit.
    """
    sH: float
    sP: float
    cH: float
    cP: float
    pH0: float
    pP0: float
    nuW: float


class CoevoTimeShiftNllObjective(Objective):
    """
    Objective for fitting time-shift data:
      value(theta) = - logLike(theta)

    freeNames:
      ordered list of parameter names we will fit
      example: ["sH", "sP"] or ["pH0", "pP0"] or ["sH","sP","pH0","pP0"]

    baseline:
      provides default values for parameters not in freeNames

    alphaMtrx:
      fixed interaction matrix (MAM or GFG)

    design, tMax, nPts:
      fixed experiment design + deterministic grid settings

    data:
      the observed dataset we are fitting to
    """

    def __init__(
        self,
        *,
        freeNames: Sequence[str],
        baseline: CoevoBaseline,
        alphaMtrx: Array,
        design: TimeShiftDesign,
        tMax: float,
        nPts: int,
        data: TimeShiftDataset,
    ) -> None:
        freeNames = list(freeNames)
        if len(freeNames) == 0:
            raise ValueError("freeNames cannot be empty")
        if any(name not in _ALLOWED_FREE for name in freeNames):
            raise ValueError(f"freeNames must be subset of {_ALLOWED_FREE}, got {freeNames}")
        if len(set(freeNames)) != len(freeNames):
            raise ValueError("freeNames contains duplicates")

        self._freeNames = freeNames
        self._baseline = baseline
        self._alpha = np.asarray(alphaMtrx, dtype=float)
        self._design = design
        self._tMax = float(tMax)
        self._nPts = int(nPts)
        self._data = data

    @property
    def dim(self) -> int:
        return int(len(self._freeNames))

    @property
    def freeNames(self) -> List[str]:
        return list(self._freeNames)

    def _assembleAllParams(self, theta: Array) -> Dict[str, float]:
        """
        Merge baseline + free parameters.
        """
        theta = np.asarray(theta, dtype=float).reshape(-1)
        if theta.size != self.dim:
            raise ValueError("theta dim mismatch in _assembleAllParams")

        dFree = unpackDict(self._freeNames, theta)

        allParams: Dict[str, float] = {
            "sH": float(self._baseline.sH),
            "sP": float(self._baseline.sP),
            "cH": float(self._baseline.cH),
            "cP": float(self._baseline.cP),
            "pH0": float(self._baseline.pH0),
            "pP0": float(self._baseline.pP0),
            "nuW": float(self._baseline.nuW),
        }
        allParams.update(dFree)
        return allParams

    def evaluate(self, theta: Array) -> ObjValue:
        """
        Return NLL and parts.

        parts are recorded in both loglike-space and nll-space for convenience.
        """
        p = self._assembleAllParams(theta)

        params = InteractionParams(
            alphaMtrx=self._alpha,
            sH=float(p["sH"]),
            sP=float(p["sP"]),
            cH=float(p["cH"]),
            cP=float(p["cP"]),
            omegaH=1.0,
            omegaP=1.0,
        )

        expObj = TimeShiftExperiment(
            params=params,
            pH0=float(p["pH0"]),
            pP0=float(p["pP0"]),
            design=self._design,
            tMax=self._tMax,
            nPts=self._nPts,
        )

        res = logLikeTimeShiftDatasetFast(
            expObj=expObj,
            data=self._data,
            params=params,
            nuW=float(p["nuW"]),
        )

        # Objective is negative loglike
        nllTotal = -float(res.total)
        nllHost = -float(res.hostPart)
        nllParasite = -float(res.parasitePart)

        parts = {
            "loglike_total": float(res.total),
            "loglike_host": float(res.hostPart),
            "loglike_parasite": float(res.parasitePart),
            "nll_total": float(nllTotal),
            "nll_host": float(nllHost),
            "nll_parasite": float(nllParasite),
        }

        extras = {}
        return ObjValue(value=float(nllTotal), parts=parts, extras=extras)