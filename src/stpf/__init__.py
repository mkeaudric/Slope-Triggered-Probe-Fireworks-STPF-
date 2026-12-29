"""Slope-Triggered Probe Fireworks (STPF), research implementation."""
from .api import optimize_grid, minimize, maximize, GridResult, METHODS
from .fireworks import Config, ProbeFireworks, optimize
from .adaptive_fireworks import AdaptiveConfig, optimize_adaptive
from .curvature_fireworks import CurvatureConfig, optimize_curvature
from .spatial_fireworks import SpatialConfig, optimize_spatial
from .sharing_fireworks import SharingConfig, optimize_sharing
from .adaptive_sharing import MetaConfig, optimize_meta

__version__ = "0.1.0"
__all__ = [
    "GridResult", "METHODS", "optimize_grid", "minimize", "maximize",
    "Config", "ProbeFireworks", "optimize", "AdaptiveConfig", "optimize_adaptive",
    "CurvatureConfig", "optimize_curvature", "SpatialConfig", "optimize_spatial",
    "SharingConfig", "optimize_sharing", "MetaConfig", "optimize_meta",
]
