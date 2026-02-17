# src/coevoTimeShift/fit/fitTypes.py
#
# =============================================================================
# FIT TYPES (HELPERS ONLY)
# =============================================================================
#
# Why this file exists:
#   The *optimizers* module is the “source of truth” for running algorithms.
#   It returns a single canonical result object:
#
#       coevoTimeShift.fit.optimizers.FitResult
#
#   That FitResult is intentionally algorithm-focused:
#     - thetaHat is a numeric numpy vector (Array)
#     - history is a list of dicts with raw numeric fields
#     - it is fast and universal across algorithms
#
# What NOT to do:
#   Do NOT define another dataclass called FitResult here.
#   Having two different FitResult types causes import collisions and confusion
#   (and will break tests / downstream code when the "wrong" FitResult is imported).
#
# What this file SHOULD do:
#   Provide *optional* convenience types for:
#     - human-readable history (typed FitPoint)
#     - “pretty” summaries with thetaHat as a dict keyed by parameter names
#     - conversions suitable for JSON / saving to disk
#
# Recommended pattern:
#   - Keep FitPoint here (if you like)
#   - Define FitSummary (or PrettyFitResult) here
#   - Provide a conversion function:
#
#       toFitSummary(fitResult: optimizers.FitResult, names: list[str]) -> FitSummary
#
# This keeps the system clean:
#   algorithms -> return optimizers.FitResult
#   scripts    -> optionally convert to FitSummary for saving/printing
#
# =============================================================================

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
