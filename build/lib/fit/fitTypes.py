from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Array = np.ndarray


@dataclass(frozen=True)
class FitConfig:
    model: str                    # "mam" or "gfg"
    paramsToFit: Tuple[str, ...]  # e.g. ("sH","sP") or ("sH","sP","pH0","pP0")
    part: str                     # "host" | "parasite" | "total"
    bounds: Dict[str, Tuple[float, float]]  # bounds for each fitted param


@dataclass(frozen=True)
class FitPoint:
    theta: Dict[str, float]
    total: float
    hostPart: float
    parasitePart: float
    nll: float                    # -total
    ok: bool


@dataclass(frozen=True)
class FitResult:
    thetaHat: Dict[str, float]
    maxLogLike: float
    converged: bool
    nEvals: int
    history: List[FitPoint]
    message: str = ""