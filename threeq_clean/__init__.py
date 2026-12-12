"""Clean, modular PyTorch implementation of the 3Q / Predictive Dendrite Model (PDM)."""

from .activations import ActivationSpec, get_activation_spec
from .diagnostics import (
    CollapseDiagnostics,
    LayerActivityMetrics,
    WeightAlignmentMetrics,
    compute_collapse_diagnostics,
    compute_weight_alignment,
)
from .model import AntiCollapseHook, ThreeQConfig, ThreeQNetwork

__all__ = [
    "ActivationSpec",
    "AntiCollapseHook",
    "CollapseDiagnostics",
    "LayerActivityMetrics",
    "ThreeQConfig",
    "ThreeQNetwork",
    "WeightAlignmentMetrics",
    "compute_collapse_diagnostics",
    "compute_weight_alignment",
    "get_activation_spec",
]
