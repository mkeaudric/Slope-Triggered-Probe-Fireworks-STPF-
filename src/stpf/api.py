"""Convenience interface over the frozen research policies.

Each callable receives two lattice coordinates x, y in [0, width-1].
The original engines maximize fitness; loss is negated only for minimize().
No new search logic or evaluations are introduced by this interface.
"""
from dataclasses import dataclass
from numbers import Integral
from typing import Callable, Literal
import numpy as np

from .fireworks import Config, optimize
from .adaptive_fireworks import AdaptiveConfig, optimize_adaptive
from .curvature_fireworks import CurvatureConfig, optimize_curvature
from .spatial_fireworks import SpatialConfig, optimize_spatial
from .sharing_fireworks import SharingConfig, optimize_sharing
from .adaptive_sharing import MetaConfig, optimize_meta

METHODS = (
    "f01", "f02a-radius", "f02a-step", "f02a-both",
    "f02b-qcompass", "f02b-glattice", "f02b-qlattice", "f02b-qlattice-peak",
    "f02c", "f02d-relay", "f02d-transport", "f02d-consensus", "f02d-hybrid",
    "f02e-phase", "f02e-gated", "f02e-credit",
)

@dataclass(frozen=True)
class GridResult:
    """Best solution, incumbent history, and all evaluated coordinates."""
    x: tuple[int, int]
    fun: float
    history: np.ndarray
    evaluated: np.ndarray
    nfev: int
    stats: dict
    method: str
    direction: str
    trace: list | None = None

def _engine(method: str):
    if method == "f01":
        return optimize, Config()
    if method.startswith("f02a-"):
        variant = method.removeprefix("f02a-")
        return optimize_adaptive, AdaptiveConfig(
            adaptive_radius=variant in ("radius", "both"),
            adaptive_step=variant in ("step", "both"),
        )
    if method.startswith("f02b-"):
        name = method.removeprefix("f02b-")
        mode = {"qcompass": "compass", "glattice": "gradient_lattice",
                "qlattice": "quadratic_lattice", "qlattice-peak": "quadratic_lattice"}[name]
        return optimize_curvature, CurvatureConfig(mode=mode, peak_model=name.endswith("-peak"))
    if method == "f02c":
        return optimize_spatial, SpatialConfig(dense_frontier=True)
    if method.startswith("f02d-"):
        return optimize_sharing, SharingConfig(sharing=method.removeprefix("f02d-"))
    return optimize_meta, MetaConfig(policy=method.removeprefix("f02e-"))

def optimize_grid(
    objective: Callable[[int, int], float], *, width: int = 100, budget: int = 500,
    seed: int = 0, method: str = "f02e-credit",
    direction: Literal["minimize", "maximize"] = "minimize", trace: bool = False,
) -> GridResult:
    """Optimize a finite deterministic objective on a square integer grid.

    Requires width >= 4 and 1 <= budget <= width**2. Every run consumes exactly
    budget distinct objective evaluations. history uses the original objective
    sense; trace events, when requested, retain the engines' internal fitness.
    Only the selected method's original configuration is used.
    """
    if not callable(objective):
        raise TypeError("objective must be callable")
    if not isinstance(width, Integral) or isinstance(width, bool) or width < 4:
        raise ValueError("width must be an integer >= 4")
    if not isinstance(budget, Integral) or isinstance(budget, bool) or not 1 <= budget <= width*width:
        raise ValueError("budget must be an integer in [1, width**2]")
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {METHODS}")
    if direction not in ("minimize", "maximize"):
        raise ValueError("direction must be minimize or maximize")
    width, budget, seed = int(width), int(budget), int(seed)
    sign = -1 if direction == "minimize" else 1
    def oracle(z):
        return sign * float(objective(int(z % width), int(z // width)))
    engine, config = _engine(method)
    history, state = engine(width, oracle, budget, seed, config, trace)
    ids = state.ids[:state.t]
    return GridResult(
        (int(state.best_id % width), int(state.best_id // width)),
        sign * float(state.best), sign * history,
        np.column_stack((ids % width, ids // width)), state.t,
        dict(state.stats), method, direction, state.trace,
    )

def minimize(objective: Callable[[int, int], float], **kwargs) -> GridResult:
    """Minimize a deterministic callable on the integer grid."""
    return optimize_grid(objective, direction="minimize", **kwargs)

def maximize(objective: Callable[[int, int], float], **kwargs) -> GridResult:
    """Maximize a deterministic callable on the integer grid."""
    return optimize_grid(objective, direction="maximize", **kwargs)
