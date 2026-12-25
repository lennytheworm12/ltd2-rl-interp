"""Explicit, JSONL-serializable intermediate representations and invariant verifiers.

Every experiment stage reads and emits these records so individual stages can be
dumped, diffed, inspected, and tested independently of the live simulator.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, TypeVar
import xml.etree.ElementTree as ET

import numpy as np

T = TypeVar("T")

# Standard Legion TD 2 wave recommended fighter values (fallback if waves.xml is absent).
DEFAULT_WAVE_RECOMMENDED_VALUES: dict[int, int] = {
    1: 150,
    2: 150,
    3: 215,
    4: 270,
    5: 335,
    6: 445,
    7: 570,
    8: 700,
    9: 820,
    10: 1075,
    11: 1380,
    12: 1570,
    13: 1920,
    14: 2200,
    15: 2800,
    16: 3350,
    17: 4050,
    18: 5000,
    19: 6100,
    20: 7350,
    21: 9000,
}

# Fixed observation offsets inside the Self block (`global_len + offset`).
SELF_GOLD_IDX = 0
SELF_MYTHIUM_IDX = 1
SELF_TOTAL_MYTHIUM_IDX = 2
SELF_WORKERS_IDX = 3
SELF_INCOME_IDX = 4
SELF_VALUE_IDX = 5
SELF_FOOD_USED_IDX = 6
SELF_FOOD_CAP_IDX = 7
SELF_FOOD_FREE_IDX = 8
SELF_TRAINING_QUEUE_IDX = 9


def _check_finite(name: str, val: float) -> None:
    if not math.isfinite(val):
        raise ValueError(f"non-finite value for {name}: {val}")


def _check_prob(name: str, val: float, eps: float = 1e-5) -> None:
    _check_finite(name, val)
    if val < -eps or val > 1.0 + eps:
        raise ValueError(f"probability {name} out of [0, 1]: {val}")


def load_wave_recommended_values(map_dir: str | Path | None) -> dict[int, int]:
    """Loads per-wave recommended fighter values from `waves.xml`, with public fallback."""
    if map_dir is None:
        return dict(DEFAULT_WAVE_RECOMMENDED_VALUES)
    xml_path = Path(map_dir) / "waves.xml"
    if not xml_path.exists():
        return dict(DEFAULT_WAVE_RECOMMENDED_VALUES)
    tree = ET.parse(xml_path)
    out: dict[int, int] = {}
    for elem in tree.getroot().findall("wave"):
        raw_lvl = (elem.findtext("levelnum") or "").split(":::")[-1].strip()
        raw_rv = (elem.findtext("recommendedvalue") or "").split(":::")[-1].strip()
        if raw_lvl.isdigit() and raw_rv.isdigit():
            lvl = int(raw_lvl)
            if lvl >= 1:
                out[lvl] = int(raw_rv)
    return out if out else dict(DEFAULT_WAVE_RECOMMENDED_VALUES)


def extract_self_scalars(obs_row: np.ndarray, global_len: int = 56) -> dict[str, float]:
    """Decodes human-scale economic & wave scalars from one flattened observation vector."""
    arr = np.asarray(obs_row, dtype=np.float32)
    if arr.ndim != 1 or arr.shape[0] < global_len + 10:
        raise ValueError(f"expected 1D obs with len >= {global_len + 10}, got shape {arr.shape}")
    phase_oh = arr[1:5]
    phase_idx = int(np.argmax(phase_oh))
    s = global_len
    return {
        "wave": float(round(float(arr[0]) * 21.0)),
        "phase_idx": float(phase_idx),
        "remaining_ms": float(arr[5]) * 35_000.0,
        "gold": float(arr[s + SELF_GOLD_IDX]) * 500.0,
        "mythium": float(arr[s + SELF_MYTHIUM_IDX]) * 500.0,
        "total_mythium": float(arr[s + SELF_TOTAL_MYTHIUM_IDX]) * 2000.0,
        "workers": float(arr[s + SELF_WORKERS_IDX]) * 50.0,
        "income": float(arr[s + SELF_INCOME_IDX]) * 300.0,
        "fighter_value": float(arr[s + SELF_VALUE_IDX]) * 5000.0,
        "food_used": float(arr[s + SELF_FOOD_USED_IDX]) * 300.0,
        "food_cap": float(arr[s + SELF_FOOD_CAP_IDX]) * 300.0,
        "food_free": float(arr[s + SELF_FOOD_FREE_IDX]) * 300.0,
        "training_queue_len": float(arr[s + SELF_TRAINING_QUEUE_IDX]) * 10.0,
    }


@dataclass(frozen=True)
class SubsystemLogitAttribution:
    """Exact additive decomposition of a linear action-type logit gap across the 4 streams."""

    bias: float
    trunk: float
    spatial: float
    entity: float
    wave_history: float
    total: float
    trunk_norm: float
    spatial_norm: float
    entity_norm: float
    wave_history_norm: float
    h_norm: float

    def verify(self, tol: float = 1e-2) -> None:
        for k, v in asdict(self).items():
            _check_finite(k, float(v))
        for k in ("trunk_norm", "spatial_norm", "entity_norm", "wave_history_norm", "h_norm"):
            if getattr(self, k) < 0.0:
                raise ValueError(f"negative norm {k}={getattr(self, k)}")
        reconstructed = self.bias + self.trunk + self.spatial + self.entity + self.wave_history
        if abs(reconstructed - self.total) > tol:
            raise ValueError(
                f"additive logit mismatch: sum={reconstructed:.6f} vs total={self.total:.6f} (tol={tol})"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SubsystemLogitAttribution":
        obj = cls(**{k: float(d[k]) for k in cls.__dataclass_fields__})
        obj.verify()
        return obj


@dataclass(frozen=True)
class TrajectoryPoint:
    """Longitudinal behavioral summary for one checkpoint evaluated against an opponent."""

    label: str
    ckpt_path: str
    stage: str
    update: int
    opponent: str
    games: int
    win_rate: float
    avg_wave: float
    mean_workers_by_wave: dict[str, float] = field(default_factory=dict)
    opp_mean_workers_by_wave: dict[str, float] = field(default_factory=dict)
    p_worker_by_bucket: dict[str, float] = field(default_factory=dict)
    click_worker_rate_by_bucket: dict[str, float] = field(default_factory=dict)
    count_by_bucket: dict[str, int] = field(default_factory=dict)
    overbuild_ratio_by_wave: dict[str, float] = field(default_factory=dict)
    mean_leak_by_wave: dict[str, float] = field(default_factory=dict)

    def verify(self) -> None:
        if self.games <= 0:
            raise ValueError(f"games must be > 0, got {self.games}")
        _check_prob("win_rate", self.win_rate)
        _check_finite("avg_wave", self.avg_wave)
        for mname in ("mean_workers_by_wave", "opp_mean_workers_by_wave", "overbuild_ratio_by_wave"):
            for k, v in getattr(self, mname).items():
                _check_finite(f"{mname}[{k}]", float(v))
                if float(v) < 0.0:
                    raise ValueError(f"{mname}[{k}] must be >= 0, got {v}")
        for mname in ("p_worker_by_bucket", "click_worker_rate_by_bucket"):
            for k, v in getattr(self, mname).items():
                _check_prob(f"{mname}[{k}]", float(v))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TrajectoryPoint":
        obj = cls(**d)
        obj.verify()
        return obj


@dataclass(frozen=True)
class LeakCalibrationRecord:
    """One decision state paired with predicted `aux_leak_head` probs and ground-truth wave leak."""

    seed: int
    wave: int
    phase: int
    slot: int
    opponent_kind: str
    workers: float
    fighter_value: float
    rec_value: float
    value_ratio: float
    pred_own_leak: float
    pred_enemy_leak: float
    actual_own_leak: float
    actual_enemy_leak: float

    def verify(self) -> None:
        if self.wave < 1:
            raise ValueError(f"wave must be >= 1, got {self.wave}")
        if self.workers < 0.0 or self.fighter_value < 0.0 or self.rec_value <= 0.0:
            raise ValueError("invalid economic fields")
        _check_prob("pred_own_leak", self.pred_own_leak)
        _check_prob("pred_enemy_leak", self.pred_enemy_leak)
        _check_finite("actual_own_leak", self.actual_own_leak)
        _check_finite("actual_enemy_leak", self.actual_enemy_leak)
        if self.actual_own_leak < -1e-5 or self.actual_enemy_leak < -1e-5:
            raise ValueError("actual leaks must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LeakCalibrationRecord":
        obj = cls(**d)
        obj.verify()
        return obj


@dataclass(frozen=True)
class CounterfactualBranchRecord:
    """Matched-state counterfactual fork comparing TrainWorker vs Build/Upgrade vs Pass vs Greedy-Econ."""

    state_id: int
    seed: int
    wave: int
    phase: int
    slot: int
    opponent_kind: str
    workers: float
    gold: float
    mythium: float
    income: float
    fighter_value: float
    rec_value: float
    value_ratio: float
    p_train_worker: float
    p_build: float
    p_upgrade: float
    p_pass: float
    logit_worker_minus_build: float
    chosen_atype: int
    v_before: float
    pred_leak_before: float
    v_after_worker: float
    v_after_build: float
    v_after_pass: float
    pred_leak_after_worker: float
    pred_leak_after_build: float
    mc_win_worker: float
    mc_win_build: float
    mc_win_pass: float
    mc_win_econ: float
    next_leak_worker: float
    next_leak_build: float
    next_leak_pass: float
    end_workers_worker: float
    end_workers_build: float
    end_workers_econ: float
    end_wave_worker: int
    end_wave_build: int
    end_wave_econ: int
    attrib_worker_vs_build: SubsystemLogitAttribution

    def verify(self) -> None:
        if self.wave < 1:
            raise ValueError(f"wave must be >= 1, got {self.wave}")
        for p_name in ("p_train_worker", "p_build", "p_upgrade", "p_pass"):
            _check_prob(p_name, getattr(self, p_name))
        for p_name in ("pred_leak_before", "pred_leak_after_worker", "pred_leak_after_build"):
            _check_prob(p_name, getattr(self, p_name))
        for r_name in ("mc_win_worker", "mc_win_build", "mc_win_pass", "mc_win_econ"):
            v = getattr(self, r_name)
            _check_finite(r_name, v)
            if v < -1e-5 or v > 1.0 + 1e-5:
                raise ValueError(f"{r_name} must be in [0, 1], got {v}")
        for v_name in ("v_before", "v_after_worker", "v_after_build", "v_after_pass"):
            v = getattr(self, v_name)
            _check_finite(v_name, v)
            if v < -1.05 or v > 1.05:
                raise ValueError(f"{v_name} out of [-1, 1]: {v}")
        self.attrib_worker_vs_build.verify()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["attrib_worker_vs_build"] = self.attrib_worker_vs_build.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CounterfactualBranchRecord":
        d2 = dict(d)
        d2["attrib_worker_vs_build"] = SubsystemLogitAttribution.from_dict(
            d2["attrib_worker_vs_build"]
        )
        obj = cls(**d2)
        obj.verify()
        return obj


@dataclass(frozen=True)
class WorkerSweepPoint:
    """Aggregated response when perturbing only `obs[workers]` across matched real game states."""

    target_workers: int
    n_states: int
    mean_p_train_worker: float
    mean_p_build: float
    mean_logit_w_minus_b: float
    mean_critic_v: float
    mean_pred_own_leak: float
    mean_attrib_bias: float
    mean_attrib_trunk: float
    mean_attrib_spatial: float
    mean_attrib_entity: float
    mean_attrib_history: float

    def verify(self, tol: float = 1e-2) -> None:
        if self.n_states <= 0:
            raise ValueError(f"n_states must be > 0, got {self.n_states}")
        _check_prob("mean_p_train_worker", self.mean_p_train_worker)
        _check_prob("mean_p_build", self.mean_p_build)
        _check_prob("mean_pred_own_leak", self.mean_pred_own_leak)
        s = (
            self.mean_attrib_bias
            + self.mean_attrib_trunk
            + self.mean_attrib_spatial
            + self.mean_attrib_entity
            + self.mean_attrib_history
        )
        if abs(s - self.mean_logit_w_minus_b) > tol:
            raise ValueError(
                f"sweep additive mismatch: sum={s:.5f} vs logit={self.mean_logit_w_minus_b:.5f}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WorkerSweepPoint":
        obj = cls(**d)
        obj.verify()
        return obj


def save_jsonl(path: str | Path, records: list[Any]) -> None:
    """Verifies every record and writes deterministic JSON Lines."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for rec in records:
        if hasattr(rec, "verify"):
            rec.verify()
        lines.append(json.dumps(rec.to_dict(), sort_keys=True))
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_jsonl(path: str | Path, cls: type[T]) -> list[T]:
    """Loads and verifies JSON Lines into typed IR records."""
    p = Path(path)
    records: list[T] = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        records.append(cls.from_dict(json.loads(line)))  # type: ignore[attr-defined]
    return records
