"""Mechanistic interpretability library for Legion TD 2 RL agents."""

from ltd2_interp.hooks import (
    DecomposedForward,
    SteeringContext,
    attribute_action_type_diff,
    decompose_forward,
    sample_orthogonal_controls,
)
from ltd2_interp.ir import (
    CounterfactualBranchRecord,
    LeakCalibrationRecord,
    SubsystemLogitAttribution,
    TrajectoryPoint,
    WorkerSweepPoint,
    extract_self_scalars,
    load_jsonl,
    load_wave_recommended_values,
    save_jsonl,
)

__all__ = [
    "CounterfactualBranchRecord",
    "DecomposedForward",
    "LeakCalibrationRecord",
    "SteeringContext",
    "SubsystemLogitAttribution",
    "TrajectoryPoint",
    "WorkerSweepPoint",
    "attribute_action_type_diff",
    "decompose_forward",
    "extract_self_scalars",
    "load_jsonl",
    "load_wave_recommended_values",
    "sample_orthogonal_controls",
    "save_jsonl",
]
