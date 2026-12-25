"""Experiment 0: Five-hypothesis mechanistic & counterfactual diagnosis of the 9-worker ceiling.

Tests five competing explanations for why the RL champion (`u=300`) stops pushing workers
around 9 and overbuilds defenses:
  H1: Hasn't learned the long-term economic value of workers/income.
  H2: Understands economic value, but overestimates immediate leak danger (Fear miscalibration).
  H3: Training opponents never sufficiently punished defensive play (local equilibrium).
  H4: Initial imitation learning introduced a conservative actor bias.
  H5: Critic systematically undervalues delayed economic rewards.

Stages:
  Part A: Longitudinal worker-ceiling trajectory from BC init (u=0) through Phase 1 & Phase 2.
  Part B: Fear calibration of `aux_leak_head` vs ground-truth simulator wave leaks.
  Part C: Exact deterministic `snapshot_env` counterfactual branching (W1 vs B1 vs P1 vs W_econ)
          across Self-Play, Platinum, Diamond (+10), and Expert (+20).
  Part D: Exact 4-subsystem additive logit attribution + synthetic `obs[workers/income/value]`
          causal sensitivity curves on matched real game states.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import ltd2_env_rs
import numpy as np
import torch
import torch.nn.functional as F

from ltd2_rl.action_codec import ActionType
from ltd2_rl.model import (
    V2_EXTRA_KEYS,
    LazyMaskProvider,
    Ltd2ActorCritic,
    _safe_masked_logits,
    load_checkpoint,
    v2_extras_np_to_torch,
)

from ltd2_interp.hooks import attribute_action_type_diff, decompose_forward
from ltd2_interp.ir import (
    SELF_INCOME_IDX,
    SELF_VALUE_IDX,
    SELF_WORKERS_IDX,
    CounterfactualBranchRecord,
    LeakCalibrationRecord,
    TrajectoryPoint,
    WorkerSweepPoint,
    extract_self_scalars,
    load_wave_recommended_values,
)

ENEMY_TARGET_2V2: dict[int, int] = {1: 5, 2: 6, 5: 2, 6: 1}
PHASE_BUILD = 0
OPPONENT_BONUS_INCOME: dict[str, int] = {
    "selfplay": 0,
    "platinum": 0,
    "diamond": 10,
    "expert": 20,
}

WORKER_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("w2_4", 0.0, 5.0),
    ("w5_6", 5.0, 7.0),
    ("w7_8", 7.0, 9.0),
    ("w9_10", 9.0, 11.0),
    ("w11_13", 11.0, 14.0),
    ("w14p", 14.0, 1e9),
)

TRACKED_WAVES: tuple[int, ...] = (3, 5, 8, 10, 12, 15)


def select_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _worker_bucket(workers: float) -> str:
    for name, lo, hi in WORKER_BUCKETS:
        if lo <= workers < hi:
            return name
    return WORKER_BUCKETS[-1][0]


def _same_team(slot_a: int, slot_b: int) -> bool:
    return (slot_a <= 4) == (slot_b <= 4)


def _win_score_for_slot(winner: int, slot: int) -> float:
    if winner == 0:
        return 0.5
    is_west = slot <= 4
    if (winner == 1 and is_west) or (winner == -1 and not is_west):
        return 1.0
    return 0.0


def _amp_context(dev: torch.device, use_amp: bool) -> Any:
    if use_amp and dev.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _make_vec_env(
    map_dir: str | Path,
    num_envs: int,
    base_seed: int,
    opponent: str,
    policy_is_west: bool,
    half_tile: bool = False,
    max_waves: int = 21,
    num_threads: int = 8,
) -> Any:
    bonus = OPPONENT_BONUS_INCOME[opponent]
    kw: dict[str, Any] = {}
    if half_tile:
        kw["half_tile"] = True
    if bonus > 0 and opponent != "selfplay":
        if policy_is_west:
            kw["starting_income_east"] = bonus
        else:
            kw["starting_income_west"] = bonus
    return ltd2_env_rs.PyVecEnv(
        str(map_dir),
        mode="2v2",
        num_envs=num_envs,
        base_seed=base_seed,
        max_waves=max_waves,
        auto_reset=False,
        num_threads=min(num_threads, max(1, num_envs)),
        **kw,
    )


def _obs_global_len(map_dir: str | Path) -> int:
    bridge = ltd2_env_rs.EnvBridge(str(map_dir))
    return int(bridge.obs_layout()["global_len"])


def _masked_at_probs(at_logits: torch.Tensor, mask_at: torch.Tensor) -> torch.Tensor:
    masked, _ = _safe_masked_logits(at_logits, mask_at, temperature=1.0)
    return F.softmax(masked, dim=-1)


@torch.no_grad()
def run_trajectory_eval(
    model: Ltd2ActorCritic,
    *,
    label: str,
    ckpt_path: str,
    stage: str,
    update: int,
    map_dir: str | Path,
    opponent: str = "platinum",
    games: int = 16,
    base_seed: int = 20000,
    device: str = "auto",
    deterministic: bool = True,
    use_amp: bool = True,
    num_threads: int = 8,
    max_steps: int = 15_000,
) -> TrajectoryPoint:
    """Evaluates one checkpoint and measures per-wave worker counts, overbuild, and push probabilities."""
    if opponent not in OPPONENT_BONUS_INCOME:
        raise ValueError(f"unknown opponent '{opponent}'")
    dev = select_device(device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    model = model.to(dev).eval()
    rec_values = load_wave_recommended_values(map_dir)
    global_len = _obs_global_len(map_dir)
    amp_ctx = _amp_context(dev, use_amp)
    obs_dt = torch.bfloat16 if (use_amp and dev.type == "cuda") else torch.float32

    pol_workers_by_wave: dict[int, list[float]] = {w: [] for w in TRACKED_WAVES}
    opp_workers_by_wave: dict[int, list[float]] = {w: [] for w in TRACKED_WAVES}
    overbuild_by_wave: dict[int, list[float]] = {w: [] for w in TRACKED_WAVES}
    leaks_by_wave: dict[int, list[float]] = {w: [] for w in TRACKED_WAVES}
    p_worker_buckets: dict[str, list[float]] = {b[0]: [] for b in WORKER_BUCKETS}
    click_worker_buckets: dict[str, list[float]] = {b[0]: [] for b in WORKER_BUCKETS}

    wins = 0
    draws = 0
    total_games = 0
    all_term_waves: list[int] = []

    sides: list[tuple[int, np.ndarray, int, bool]]
    bonus = OPPONENT_BONUS_INCOME[opponent]
    if opponent == "selfplay":
        sides = [(games, np.ones(games, dtype=bool), base_seed, True)]
    elif bonus == 0:
        n_west = (games + 1) // 2
        pol_w = np.array([i < n_west for i in range(games)], dtype=bool)
        sides = [(games, pol_w, base_seed, True)]
    else:
        n_west = (games + 1) // 2
        n_east = games - n_west
        sides = []
        if n_west > 0:
            sides.append((n_west, np.ones(n_west, dtype=bool), base_seed, True))
        if n_east > 0:
            sides.append((n_east, np.zeros(n_east, dtype=bool), base_seed + n_west, False))

    for n_games, policy_west_arr, side_seed, env_pol_west in sides:
        vec = _make_vec_env(
            map_dir,
            num_envs=n_games,
            base_seed=side_seed,
            opponent=opponent,
            policy_is_west=env_pol_west,
            half_tile=model.cfg.half_tile,
            num_threads=num_threads,
        )
        state = vec.reset_all()
        done_flags = np.zeros(n_games, dtype=bool)
        winners = np.zeros(n_games, dtype=np.int8)
        term_waves = np.zeros(n_games, dtype=np.int32)
        last_seen_wave = np.zeros(n_games, dtype=np.int32)
        recorded_build_end: set[tuple[int, int, int]] = set()

        step = 0
        while not bool(done_flags.all()) and step < max_steps:
            obs_np = state["obs"]
            slots = state["current_slots"]
            waves = state["waves"]
            phases = state["phases"]
            at_masks_np = state["action_types"]

            active_mask = ~done_flags
            if opponent == "selfplay":
                pol_turn = active_mask
                opp_turn = np.zeros(n_games, dtype=bool)
            else:
                slot_west = slots <= 4
                pol_turn = active_mask & (slot_west == policy_west_arr)
                opp_turn = active_mask & (slot_west != policy_west_arr)

            at_np = np.zeros(n_games, dtype=np.uint8)
            a0_np = np.zeros(n_games, dtype=np.int32)
            a1_np = np.zeros(n_games, dtype=np.int32)

            if pol_turn.any():
                pos_p = np.flatnonzero(pol_turn)
                obs_t = torch.from_numpy(np.ascontiguousarray(obs_np[pos_p])).to(
                    device=dev, dtype=obs_dt, non_blocking=True
                )
                extras_t = v2_extras_np_to_torch(
                    {k: state[k][pos_p] for k in V2_EXTRA_KEYS if k in state}, dev
                )
                masks_t = LazyMaskProvider(state, pos_p, dev)
                with torch.inference_mode(), amp_ctx:
                    at_t, a0_t, a1_t, _, _, _ = model.act(
                        obs_t,
                        masks_t,
                        deterministic=deterministic,
                        need_entropy=False,
                        extras=extras_t,
                    )
                act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
                at_np[pos_p] = act_cpu[:, 0].astype(np.uint8)
                a0_np[pos_p] = act_cpu[:, 1].astype(np.int32)
                a1_np[pos_p] = act_cpu[:, 2].astype(np.int32)

                # Compute masked P(TRAIN_WORKER) only on Build rows where TRAIN_WORKER is legal.
                w_legal_local = [
                    li
                    for li, ei in enumerate(pos_p)
                    if int(phases[ei]) == PHASE_BUILD
                    and bool(at_masks_np[ei, int(ActionType.TRAIN_WORKER)])
                ]
                if w_legal_local:
                    loc_idx = torch.as_tensor(w_legal_local, device=dev, dtype=torch.long)
                    sub_obs = obs_t[loc_idx]
                    sub_ext = {k: v[loc_idx] for k, v in extras_t.items()}
                    sub_mask = masks_t["action_types"][loc_idx]
                    with torch.inference_mode(), amp_ctx:
                        h_sub, _ = model.encode_with_spatial(sub_obs, extras=sub_ext)
                        probs_sub = _masked_at_probs(
                            model.action_type_head(h_sub).float(), sub_mask
                        ).cpu().numpy()
                    for j, li in enumerate(w_legal_local):
                        ei = int(pos_p[li])
                        sc = extract_self_scalars(obs_np[ei], global_len=global_len)
                        bkt = _worker_bucket(sc["workers"])
                        p_worker_buckets[bkt].append(float(probs_sub[j, int(ActionType.TRAIN_WORKER)]))
                        click_worker_buckets[bkt].append(
                            1.0 if int(at_np[ei]) == int(ActionType.TRAIN_WORKER) else 0.0
                        )

                for env_i in pos_p:
                    ei = int(env_i)
                    w = int(waves[ei])
                    ph = int(phases[ei])
                    sl = int(slots[ei])
                    chosen = int(at_np[ei])
                    if ph == PHASE_BUILD and chosen == int(ActionType.PASS) and w in pol_workers_by_wave:
                        key = (ei, w, sl)
                        if key not in recorded_build_end:
                            recorded_build_end.add(key)
                            sc = extract_self_scalars(obs_np[ei], global_len=global_len)
                            pol_workers_by_wave[w].append(sc["workers"])
                            rv = float(rec_values.get(w, 1000))
                            overbuild_by_wave[w].append(sc["fighter_value"] / max(1.0, rv))

            if opp_turn.any():
                p_at, p_a0, p_a1 = vec.platinum_actions()
                pos_o = np.flatnonzero(opp_turn)
                at_np[pos_o] = p_at[pos_o]
                a0_np[pos_o] = p_a0[pos_o]
                a1_np[pos_o] = p_a1[pos_o]
                for env_i in pos_o:
                    ei = int(env_i)
                    w = int(waves[ei])
                    ph = int(phases[ei])
                    sl = int(slots[ei])
                    if (
                        ph == PHASE_BUILD
                        and int(at_np[ei]) == int(ActionType.PASS)
                        and w in opp_workers_by_wave
                    ):
                        key = (ei, w, sl)
                        if key not in recorded_build_end:
                            recorded_build_end.add(key)
                            sc = extract_self_scalars(obs_np[ei], global_len=global_len)
                            opp_workers_by_wave[w].append(sc["workers"])

            state = vec.step_all(at_np, a0_np, a1_np)
            cw_arr = state.get("last_completed_waves")
            wl_arr = state.get("last_wave_leaks")
            if cw_arr is not None and wl_arr is not None:
                for ei in range(n_games):
                    cw = int(cw_arr[ei])
                    if cw > int(last_seen_wave[ei]):
                        last_seen_wave[ei] = cw
                        if cw in leaks_by_wave:
                            pol_slots = (
                                (1, 2, 5, 6)
                                if opponent == "selfplay"
                                else ((1, 2) if bool(policy_west_arr[ei]) else (5, 6))
                            )
                            for sl in pol_slots:
                                lk = float(wl_arr[ei, sl])
                                if lk >= 0.0:
                                    leaks_by_wave[cw].append(min(1.0, max(0.0, lk)))

            newly_done = state["dones"] & (~done_flags)
            if newly_done.any():
                winners = np.where(newly_done, state["winners"], winners)
                tw = state.get("terminal_waves", state["waves"])
                term_waves = np.where(newly_done, tw, term_waves)
                done_flags |= newly_done
            step += 1

        for ei in range(n_games):
            total_games += 1
            all_term_waves.append(int(term_waves[ei]))
            w_val = int(winners[ei])
            if opponent == "selfplay":
                if w_val == 1:
                    wins += 1
                elif w_val == 0:
                    draws += 1
            else:
                if w_val == 0:
                    draws += 1
                elif (w_val == 1 and bool(policy_west_arr[ei])) or (
                    w_val == -1 and not bool(policy_west_arr[ei])
                ):
                    wins += 1

    pt = TrajectoryPoint(
        label=label,
        ckpt_path=ckpt_path,
        stage=stage,
        update=int(update),
        opponent=opponent,
        games=total_games,
        win_rate=float((wins + 0.5 * draws) / max(1, total_games)),
        avg_wave=float(np.mean(all_term_waves)) if all_term_waves else 0.0,
        mean_workers_by_wave={
            str(w): float(np.mean(v)) for w, v in pol_workers_by_wave.items() if v
        },
        opp_mean_workers_by_wave={
            str(w): float(np.mean(v)) for w, v in opp_workers_by_wave.items() if v
        },
        p_worker_by_bucket={
            k: float(np.mean(v)) for k, v in p_worker_buckets.items() if v
        },
        click_worker_rate_by_bucket={
            k: float(np.mean(v)) for k, v in click_worker_buckets.items() if v
        },
        count_by_bucket={k: len(v) for k, v in p_worker_buckets.items()},
        overbuild_ratio_by_wave={
            str(w): float(np.mean(v)) for w, v in overbuild_by_wave.items() if v
        },
        mean_leak_by_wave={
            str(w): float(np.mean(v)) for w, v in leaks_by_wave.items() if v
        },
    )
    pt.verify()
    return pt


@torch.no_grad()
def collect_leak_calibration(
    model: Ltd2ActorCritic,
    *,
    map_dir: str | Path,
    opponent: str = "platinum",
    games: int = 16,
    base_seed: int = 30000,
    device: str = "auto",
    deterministic: bool = True,
    use_amp: bool = True,
    num_threads: int = 8,
    max_steps: int = 15_000,
) -> list[LeakCalibrationRecord]:
    """Pairs final pre-combat `aux_leak_head` predictions with actual simulator wave leaks."""
    if model.aux_leak_head is None:
        return []
    dev = select_device(device)
    model = model.to(dev).eval()
    rec_values = load_wave_recommended_values(map_dir)
    global_len = _obs_global_len(map_dir)
    amp_ctx = _amp_context(dev, use_amp)
    obs_dt = torch.bfloat16 if (use_amp and dev.type == "cuda") else torch.float32

    records: list[LeakCalibrationRecord] = []
    sides: list[tuple[int, bool, int]]
    if opponent == "selfplay":
        sides = [(games, True, base_seed)]
    else:
        n_west = (games + 1) // 2
        n_east = games - n_west
        sides = [(n_west, True, base_seed)] + ([(n_east, False, base_seed + n_west)] if n_east > 0 else [])

    for n_games, policy_is_west, side_seed in sides:
        vec = _make_vec_env(
            map_dir,
            num_envs=n_games,
            base_seed=side_seed,
            opponent=opponent,
            policy_is_west=policy_is_west,
            half_tile=model.cfg.half_tile,
            num_threads=num_threads,
        )
        state = vec.reset_all()
        done_flags = np.zeros(n_games, dtype=bool)
        last_seen_wave = np.zeros(n_games, dtype=np.int32)
        pending_by_env_wave: dict[tuple[int, int], list[dict[str, Any]]] = {}

        step = 0
        while not bool(done_flags.all()) and step < max_steps:
            obs_np = state["obs"]
            slots = state["current_slots"]
            waves = state["waves"]
            phases = state["phases"]
            active_mask = ~done_flags
            if opponent == "selfplay":
                pol_turn = active_mask
                opp_turn = np.zeros(n_games, dtype=bool)
            else:
                slot_west = slots <= 4
                pol_turn = active_mask & (slot_west == policy_is_west)
                opp_turn = active_mask & (slot_west != policy_is_west)

            at_np = np.zeros(n_games, dtype=np.uint8)
            a0_np = np.zeros(n_games, dtype=np.int32)
            a1_np = np.zeros(n_games, dtype=np.int32)

            if pol_turn.any():
                pos_p = np.flatnonzero(pol_turn)
                obs_t = torch.from_numpy(np.ascontiguousarray(obs_np[pos_p])).to(
                    device=dev, dtype=obs_dt, non_blocking=True
                )
                extras_t = v2_extras_np_to_torch(
                    {k: state[k][pos_p] for k in V2_EXTRA_KEYS if k in state}, dev
                )
                masks_t = LazyMaskProvider(state, pos_p, dev)
                with torch.inference_mode(), amp_ctx:
                    at_t, a0_t, a1_t, _, _, _ = model.act(
                        obs_t,
                        masks_t,
                        deterministic=deterministic,
                        need_entropy=False,
                        extras=extras_t,
                    )
                act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
                at_np[pos_p] = act_cpu[:, 0].astype(np.uint8)
                a0_np[pos_p] = act_cpu[:, 1].astype(np.int32)
                a1_np[pos_p] = act_cpu[:, 2].astype(np.int32)

                pass_local = [
                    li
                    for li, ei in enumerate(pos_p)
                    if int(phases[ei]) == PHASE_BUILD and int(at_np[ei]) == int(ActionType.PASS)
                ]
                if pass_local:
                    loc_idx = torch.as_tensor(pass_local, device=dev, dtype=torch.long)
                    sub_obs = obs_t[loc_idx]
                    sub_ext = {k: v[loc_idx] for k, v in extras_t.items()}
                    with torch.inference_mode(), amp_ctx:
                        h_sub, _ = model.encode_with_spatial(sub_obs, extras=sub_ext)
                        leak_probs_sub = torch.sigmoid(model.aux_leak_head(h_sub).float()).cpu().numpy()
                    for j, li in enumerate(pass_local):
                        ei = int(pos_p[li])
                        w = int(waves[ei])
                        sl = int(slots[ei])
                        sc = extract_self_scalars(obs_np[ei], global_len=global_len)
                        rv = float(rec_values.get(w, 1000))
                        pending_by_env_wave.setdefault((ei, w), []).append(
                            {
                                "seed": int(side_seed + ei),
                                "wave": w,
                                "phase": PHASE_BUILD,
                                "slot": sl,
                                "workers": sc["workers"],
                                "fighter_value": sc["fighter_value"],
                                "rec_value": rv,
                                "value_ratio": sc["fighter_value"] / max(1.0, rv),
                                "pred_own_leak": float(leak_probs_sub[j, 0]),
                                "pred_enemy_leak": float(leak_probs_sub[j, 1]),
                            }
                        )

            if opp_turn.any():
                p_at, p_a0, p_a1 = vec.platinum_actions()
                pos_o = np.flatnonzero(opp_turn)
                at_np[pos_o] = p_at[pos_o]
                a0_np[pos_o] = p_a0[pos_o]
                a1_np[pos_o] = p_a1[pos_o]

            state = vec.step_all(at_np, a0_np, a1_np)
            cw_arr = state.get("last_completed_waves")
            wl_arr = state.get("last_wave_leaks")
            if cw_arr is not None and wl_arr is not None:
                for ei in range(n_games):
                    cw = int(cw_arr[ei])
                    if cw > int(last_seen_wave[ei]):
                        last_seen_wave[ei] = cw
                        items = pending_by_env_wave.pop((ei, cw), [])
                        for it in items:
                            sl = int(it["slot"])
                            esl = ENEMY_TARGET_2V2[sl]
                            own_l = float(wl_arr[ei, sl])
                            en_l = float(wl_arr[ei, esl])
                            if own_l >= 0.0 and en_l >= 0.0:
                                rec = LeakCalibrationRecord(
                                    seed=int(it["seed"]),
                                    wave=int(it["wave"]),
                                    phase=int(it["phase"]),
                                    slot=sl,
                                    opponent_kind=opponent,
                                    workers=float(it["workers"]),
                                    fighter_value=float(it["fighter_value"]),
                                    rec_value=float(it["rec_value"]),
                                    value_ratio=float(it["value_ratio"]),
                                    pred_own_leak=float(it["pred_own_leak"]),
                                    pred_enemy_leak=float(it["pred_enemy_leak"]),
                                    actual_own_leak=min(1.0, max(0.0, own_l)),
                                    actual_enemy_leak=min(1.0, max(0.0, en_l)),
                                )
                                rec.verify()
                                records.append(rec)

            done_flags |= state["dones"]
            step += 1

    return records


def summarize_leak_calibration(records: list[LeakCalibrationRecord]) -> dict[str, Any]:
    """Pure statistical calibration summary for `aux_leak_head` vs actual simulator leaks."""
    if not records:
        return {"n": 0}

    def _group_stats(recs: list[LeakCalibrationRecord]) -> dict[str, Any]:
        if not recs:
            return {"n": 0}
        p_own = np.array([r.pred_own_leak for r in recs], dtype=np.float64)
        a_own = np.array([r.actual_own_leak for r in recs], dtype=np.float64)
        p_en = np.array([r.pred_enemy_leak for r in recs], dtype=np.float64)
        a_en = np.array([r.actual_enemy_leak for r in recs], dtype=np.float64)
        corr_own = (
            float(np.corrcoef(p_own, a_own)[0, 1])
            if (p_own.std() > 1e-9 and a_own.std() > 1e-9)
            else 0.0
        )
        corr_en = (
            float(np.corrcoef(p_en, a_en)[0, 1])
            if (p_en.std() > 1e-9 and a_en.std() > 1e-9)
            else 0.0
        )
        return {
            "n": len(recs),
            "mean_pred_own": float(p_own.mean()),
            "mean_actual_own": float(a_own.mean()),
            "bias_own": float((p_own - a_own).mean()),
            "mae_own": float(np.abs(p_own - a_own).mean()),
            "corr_own": corr_own,
            "frac_actual_leak_gt5pct": float((a_own > 0.05).mean()),
            "mean_pred_enemy": float(p_en.mean()),
            "mean_actual_enemy": float(a_en.mean()),
            "bias_enemy": float((p_en - a_en).mean()),
            "corr_enemy": corr_en,
        }

    ratio_bins = [
        ("<0.95", lambda r: r.value_ratio < 0.95),
        ("0.95-1.10", lambda r: 0.95 <= r.value_ratio < 1.10),
        ("1.10-1.30", lambda r: 1.10 <= r.value_ratio < 1.30),
        ("1.30-1.50", lambda r: 1.30 <= r.value_ratio < 1.50),
        (">=1.50", lambda r: r.value_ratio >= 1.50),
    ]
    worker_bins = [
        ("w<6", lambda r: r.workers < 6.0),
        ("w6_8", lambda r: 6.0 <= r.workers < 9.0),
        ("w9_10", lambda r: 9.0 <= r.workers < 11.0),
        ("w>=11", lambda r: r.workers >= 11.0),
    ]
    opps = sorted({r.opponent_kind for r in records})

    return {
        "overall": _group_stats(records),
        "by_value_ratio": {
            name: _group_stats([r for r in records if fn(r)]) for name, fn in ratio_bins
        },
        "by_workers": {
            name: _group_stats([r for r in records if fn(r)]) for name, fn in worker_bins
        },
        "by_opponent": {
            opp: _group_stats([r for r in records if r.opponent_kind == opp]) for opp in opps
        },
    }


@dataclass
class CollectedDecisionState:
    """In-memory snapshot + raw observation tensors for matched-state counterfactual experiments."""

    state_id: int
    seed: int
    wave: int
    phase: int
    slot: int
    opponent_kind: str
    policy_is_west: bool
    snapshot: Any
    obs: np.ndarray
    extras: dict[str, np.ndarray]
    masks: dict[str, np.ndarray]


@torch.no_grad()
def collect_ceiling_decision_states(
    model: Ltd2ActorCritic,
    *,
    map_dir: str | Path,
    opponent: str,
    games: int = 24,
    max_states: int = 48,
    min_workers: float = 8.0,
    wave_min: int = 7,
    wave_max: int = 14,
    max_per_game: int = 2,
    base_seed: int = 40000,
    device: str = "auto",
    deterministic: bool = True,
    use_amp: bool = True,
    num_threads: int = 8,
    max_steps: int = 15_000,
) -> list[CollectedDecisionState]:
    """Collects matched mid-game snapshots at the worker ceiling where TrainWorker & Build/Upgrade are legal."""
    dev = select_device(device)
    model = model.to(dev).eval()
    global_len = _obs_global_len(map_dir)
    amp_ctx = _amp_context(dev, use_amp)
    obs_dt = torch.bfloat16 if (use_amp and dev.type == "cuda") else torch.float32

    collected: list[CollectedDecisionState] = []
    mask_keys = (
        "action_types",
        "variants",
        "build_fighters",
        "build_cells",
        "upgrade_targets",
        "sell_towers",
        "downgrade_towers",
        "mercs",
        "king_researches",
        "tower_abilities",
        "spells",
        "champion_towers",
        "reroll_modes",
    )

    sides: list[tuple[int, bool, int]]
    if opponent == "selfplay":
        sides = [(games, True, base_seed)]
    else:
        n_west = (games + 1) // 2
        n_east = games - n_west
        sides = [(n_west, True, base_seed)] + ([(n_east, False, base_seed + n_west)] if n_east > 0 else [])

    for n_games, policy_is_west, side_seed in sides:
        if len(collected) >= max_states:
            break
        vec = _make_vec_env(
            map_dir,
            num_envs=n_games,
            base_seed=side_seed,
            opponent=opponent,
            policy_is_west=policy_is_west,
            half_tile=model.cfg.half_tile,
            num_threads=num_threads,
        )
        state = vec.reset_all()
        done_flags = np.zeros(n_games, dtype=bool)
        game_taken_waves: list[set[int]] = [set() for _ in range(n_games)]
        mid_wave = (wave_min + wave_max) // 2
        early_span = max(1, mid_wave - wave_min + 1)
        late_span = max(1, wave_max - mid_wave)
        target_early = [wave_min + (i % early_span) for i in range(n_games)]
        target_late = [mid_wave + 1 + (i % late_span) for i in range(n_games)]

        step = 0
        while not bool(done_flags.all()) and len(collected) < max_states and step < max_steps:
            obs_np = state["obs"]
            slots = state["current_slots"]
            waves = state["waves"]
            phases = state["phases"]
            at_masks_np = state["action_types"]

            active_mask = ~done_flags
            if opponent == "selfplay":
                pol_turn = active_mask
                opp_turn = np.zeros(n_games, dtype=bool)
            else:
                slot_west = slots <= 4
                pol_turn = active_mask & (slot_west == policy_is_west)
                opp_turn = active_mask & (slot_west != policy_is_west)

            # Inspect eligible policy states before stepping (stratified across early & late ceiling waves).
            for ei in np.flatnonzero(pol_turn):
                if len(collected) >= max_states:
                    break
                ei_int = int(ei)
                taken = game_taken_waves[ei_int]
                if len(taken) >= max_per_game:
                    continue
                w = int(waves[ei_int])
                ph = int(phases[ei_int])
                if ph != PHASE_BUILD or not (wave_min <= w <= wave_max):
                    continue
                if w in taken:
                    continue
                need_min_w = target_early[ei_int] if len(taken) == 0 else target_late[ei_int]
                if w < need_min_w:
                    continue
                can_w = bool(at_masks_np[ei_int, int(ActionType.TRAIN_WORKER)])
                can_def = bool(
                    at_masks_np[ei_int, int(ActionType.BUILD)]
                    or at_masks_np[ei_int, int(ActionType.UPGRADE)]
                )
                if not (can_w and can_def):
                    continue
                sc = extract_self_scalars(obs_np[ei_int], global_len=global_len)
                if sc["workers"] < min_workers:
                    continue

                game_taken_waves[ei_int].add(w)
                snap = vec.snapshot_env(ei_int)
                collected.append(
                    CollectedDecisionState(
                        state_id=len(collected),
                        seed=int(side_seed + ei_int),
                        wave=w,
                        phase=ph,
                        slot=int(slots[ei_int]),
                        opponent_kind=opponent,
                        policy_is_west=policy_is_west if opponent != "selfplay" else (int(slots[ei_int]) <= 4),
                        snapshot=snap,
                        obs=np.array(obs_np[ei_int], copy=True),
                        extras={k: np.array(state[k][ei_int], copy=True) for k in V2_EXTRA_KEYS if k in state},
                        masks={k: np.array(state[k][ei_int], copy=True) for k in mask_keys if k in state},
                    )
                )

            at_np = np.zeros(n_games, dtype=np.uint8)
            a0_np = np.zeros(n_games, dtype=np.int32)
            a1_np = np.zeros(n_games, dtype=np.int32)
            if pol_turn.any():
                pos_p = np.flatnonzero(pol_turn)
                obs_t = torch.from_numpy(np.ascontiguousarray(obs_np[pos_p])).to(
                    device=dev, dtype=obs_dt, non_blocking=True
                )
                extras_t = v2_extras_np_to_torch(
                    {k: state[k][pos_p] for k in V2_EXTRA_KEYS if k in state}, dev
                )
                masks_t = LazyMaskProvider(state, pos_p, dev)
                with torch.inference_mode(), amp_ctx:
                    at_t, a0_t, a1_t, _, _, _ = model.act(
                        obs_t, masks_t, deterministic=deterministic, need_entropy=False, extras=extras_t
                    )
                act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
                at_np[pos_p] = act_cpu[:, 0].astype(np.uint8)
                a0_np[pos_p] = act_cpu[:, 1].astype(np.int32)
                a1_np[pos_p] = act_cpu[:, 2].astype(np.int32)
            if opp_turn.any():
                p_at, p_a0, p_a1 = vec.platinum_actions()
                pos_o = np.flatnonzero(opp_turn)
                at_np[pos_o] = p_at[pos_o]
                a0_np[pos_o] = p_a0[pos_o]
                a1_np[pos_o] = p_a1[pos_o]

            state = vec.step_all(at_np, a0_np, a1_np)
            done_flags |= state["dones"]
            step += 1

    return collected


@torch.no_grad()
def run_counterfactual_branching(
    model: Ltd2ActorCritic,
    states: list[CollectedDecisionState],
    *,
    map_dir: str | Path,
    device: str = "auto",
    deterministic: bool = True,
    use_amp: bool = True,
    num_threads: int = 8,
    econ_target_workers: float = 14.0,
    econ_min_value_ratio: float = 0.90,
    econ_max_wave: int = 16,
    max_steps: int = 15_000,
) -> list[CounterfactualBranchRecord]:
    """Forks each matched snapshot into 4 deterministic branches: W1, B1, P1, and sustained W_econ."""
    if not states:
        return []
    dev = select_device(device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    model = model.to(dev).eval()
    rec_values = load_wave_recommended_values(map_dir)
    global_len = _obs_global_len(map_dir)
    amp_ctx = _amp_context(dev, use_amp)
    obs_dt = torch.bfloat16 if (use_amp and dev.type == "cuda") else torch.float32

    k_states = len(states)
    n_branches = 4 * k_states  # [W1, B1, P1, W_econ] per collected state

    # 1. Pre-action decomposition & attribution in fp32 for exact verification.
    obs_pre_np = np.stack([s.obs for s in states], axis=0)
    obs_pre_t = torch.from_numpy(obs_pre_np).to(device=dev, dtype=torch.float32)
    extras_pre_np = {
        k: np.stack([s.extras[k] for s in states], axis=0) for k in states[0].extras
    }
    extras_pre_t = v2_extras_np_to_torch(extras_pre_np, dev)
    at_mask_pre_t = torch.from_numpy(
        np.stack([s.masks["action_types"] for s in states], axis=0)
    ).to(device=dev, dtype=torch.bool)

    dec_pre = decompose_forward(model, obs_pre_t, extras=extras_pre_t, verify=True)
    probs_pre = _masked_at_probs(dec_pre.at_logits, at_mask_pre_t).cpu().numpy()
    chosen_pre = (
        torch.argmax(_safe_masked_logits(dec_pre.at_logits, at_mask_pre_t)[0], dim=-1)
        .cpu()
        .numpy()
    )
    v_before_np = dec_pre.value_scalar.cpu().numpy()
    leak_before_np = (
        dec_pre.aux_leak_probs[:, 0].cpu().numpy()
        if dec_pre.aux_leak_probs is not None
        else np.zeros(k_states, dtype=np.float32)
    )
    attribs = attribute_action_type_diff(
        model, dec_pre, int(ActionType.TRAIN_WORKER), int(ActionType.BUILD), verify=True
    )

    # 2. Spawn 4 exact clones per snapshot in one parallel PyVecEnv.
    all_snaps: list[Any] = []
    for s in states:
        all_snaps.extend([s.snapshot, s.snapshot, s.snapshot, s.snapshot])
    vec = ltd2_env_rs.PyVecEnv.from_snapshots(
        all_snaps, auto_reset=False, num_threads=min(num_threads, max(1, n_branches))
    )
    state = vec.observe_all()

    # Compute the policy's preferred defensive action (BUILD or UPGRADE) on branch B1 (4*k + 1).
    b1_idx = np.array([4 * k + 1 for k in range(k_states)], dtype=np.int64)
    def_state = dict(state)
    def_at_mask = np.zeros_like(state["action_types"])
    def_at_mask[:, int(ActionType.BUILD)] = state["action_types"][:, int(ActionType.BUILD)]
    def_at_mask[:, int(ActionType.UPGRADE)] = state["action_types"][:, int(ActionType.UPGRADE)]
    def_state["action_types"] = def_at_mask

    obs_b1 = torch.from_numpy(np.ascontiguousarray(state["obs"][b1_idx])).to(
        device=dev, dtype=torch.float32
    )
    extras_b1 = v2_extras_np_to_torch(
        {k: state[k][b1_idx] for k in V2_EXTRA_KEYS if k in state}, dev
    )
    masks_b1 = LazyMaskProvider(def_state, b1_idx, dev)
    at_b1, a0_b1, a1_b1, _, _, _ = model.act(
        obs_b1, masks_b1, deterministic=True, need_entropy=False, extras=extras_b1
    )
    act_b1_cpu = torch.stack([at_b1, a0_b1, a1_b1], dim=-1).cpu().numpy()

    # Step 0: apply the 4 forced initial actions.
    at0 = np.zeros(n_branches, dtype=np.uint8)
    a00 = np.zeros(n_branches, dtype=np.int32)
    a10 = np.zeros(n_branches, dtype=np.int32)
    for k in range(k_states):
        # 4*k + 0: W1 (TrainWorker)
        at0[4 * k + 0] = int(ActionType.TRAIN_WORKER)
        # 4*k + 1: B1 (Best Build/Upgrade)
        at0[4 * k + 1] = int(act_b1_cpu[k, 0])
        a00[4 * k + 1] = int(act_b1_cpu[k, 1])
        a10[4 * k + 1] = int(act_b1_cpu[k, 2])
        # 4*k + 2: P1 (Pass)
        at0[4 * k + 2] = int(ActionType.PASS)
        # 4*k + 3: W_econ (starts with TrainWorker, then sustained greed override)
        at0[4 * k + 3] = int(ActionType.TRAIN_WORKER)

    state = vec.step_all(at0, a00, a10)

    # Evaluate immediate 1-step post-action Critic V and aux_leak on W1, B1, P1.
    eval_idx = np.array(
        [4 * k + off for k in range(k_states) for off in (0, 1, 2)], dtype=np.int64
    )
    obs_post = torch.from_numpy(np.ascontiguousarray(state["obs"][eval_idx])).to(
        device=dev, dtype=torch.float32
    )
    extras_post = v2_extras_np_to_torch(
        {k: state[k][eval_idx] for k in V2_EXTRA_KEYS if k in state}, dev
    )
    dec_post = decompose_forward(model, obs_post, extras=extras_post, verify=False)
    v_post_all = dec_post.value_scalar.cpu().numpy()
    leak_post_all = (
        dec_post.aux_leak_probs[:, 0].cpu().numpy()
        if dec_post.aux_leak_probs is not None
        else np.zeros(len(eval_idx), dtype=np.float32)
    )

    v_after_w = np.zeros(k_states, dtype=np.float32)
    v_after_b = np.zeros(k_states, dtype=np.float32)
    v_after_p = np.zeros(k_states, dtype=np.float32)
    leak_after_w = np.zeros(k_states, dtype=np.float32)
    leak_after_b = np.zeros(k_states, dtype=np.float32)

    for k, s in enumerate(states):
        for off, v_arr, lk_arr in (
            (0, v_after_w, leak_after_w),
            (1, v_after_b, leak_after_b),
            (2, v_after_p, None),
        ):
            bi = 4 * k + off
            pi = 3 * k + off
            if bool(state["dones"][bi]):
                w_val = int(state["winners"][bi])
                v_arr[k] = 2.0 * _win_score_for_slot(w_val, s.slot) - 1.0
                if lk_arr is not None:
                    lk_arr[k] = float(leak_before_np[k])
            else:
                cur_sl = int(state["current_slots"][bi])
                raw_v = float(v_post_all[pi])
                v_arr[k] = raw_v if _same_team(cur_sl, s.slot) else -raw_v
                if lk_arr is not None:
                    lk_arr[k] = (
                        float(leak_post_all[pi])
                        if cur_sl == s.slot
                        else float(leak_before_np[k])
                    )

    # 3. Roll out all 4*K forked snapshots deterministically to terminal GameOver.
    done_flags = np.array(state["dones"], dtype=bool)
    winners = np.array(state["winners"], dtype=np.int8)
    term_waves = np.array(state.get("terminal_waves", state["waves"]), dtype=np.int32)
    last_seen_wave = np.array(
        state.get("last_completed_waves", np.zeros(n_branches, dtype=np.int32)), dtype=np.int32
    )
    next_wave_leak = np.full(n_branches, -1.0, dtype=np.float32)
    max_workers_seen = np.zeros(n_branches, dtype=np.float32)

    orig_slot_arr = np.array([s.slot for s in states for _ in range(4)], dtype=np.int32)
    orig_wave_arr = np.array([s.wave for s in states for _ in range(4)], dtype=np.int32)
    pol_west_arr = np.array([s.policy_is_west for s in states for _ in range(4)], dtype=bool)
    is_selfplay_arr = np.array(
        [s.opponent_kind == "selfplay" for s in states for _ in range(4)], dtype=bool
    )
    is_econ_branch = np.array([(i % 4) == 3 for i in range(n_branches)], dtype=bool)

    for k, s in enumerate(states):
        w0 = extract_self_scalars(s.obs, global_len=global_len)["workers"]
        for off in range(4):
            max_workers_seen[4 * k + off] = w0 + (1.0 if off in (0, 3) else 0.0)

    def _record_completed_leaks(st: dict[str, np.ndarray]) -> None:
        cw_arr = st.get("last_completed_waves")
        wl_arr = st.get("last_wave_leaks")
        if cw_arr is None or wl_arr is None:
            return
        for bi in range(n_branches):
            cw = int(cw_arr[bi])
            if cw > int(last_seen_wave[bi]):
                last_seen_wave[bi] = cw
                if next_wave_leak[bi] < 0.0 and cw >= int(orig_wave_arr[bi]):
                    lk = float(wl_arr[bi, int(orig_slot_arr[bi])])
                    if lk >= 0.0:
                        next_wave_leak[bi] = min(1.0, max(0.0, lk))

    _record_completed_leaks(state)

    step = 0
    while not bool(done_flags.all()) and step < max_steps:
        obs_np = state["obs"]
        slots = state["current_slots"]
        waves = state["waves"]
        phases = state["phases"]
        at_masks_np = state["action_types"]

        active = ~done_flags
        slot_west = slots <= 4
        pol_turn = active & (is_selfplay_arr | (slot_west == pol_west_arr))
        opp_turn = active & (~pol_turn)

        # Track workers whenever the target slot acts.
        target_acting = active & (slots == orig_slot_arr)
        for bi in np.flatnonzero(target_acting):
            w_cur = float(obs_np[bi, global_len + SELF_WORKERS_IDX]) * 50.0
            if w_cur > max_workers_seen[bi]:
                max_workers_seen[bi] = w_cur

        # Sustained greed override on W_econ branch when target slot is up.
        econ_force = np.zeros(n_branches, dtype=bool)
        for bi in np.flatnonzero(target_acting & is_econ_branch):
            bi_i = int(bi)
            w_num = int(waves[bi_i])
            if (
                int(phases[bi_i]) == PHASE_BUILD
                and w_num <= econ_max_wave
                and bool(at_masks_np[bi_i, int(ActionType.TRAIN_WORKER)])
            ):
                cur_w = float(obs_np[bi_i, global_len + SELF_WORKERS_IDX]) * 50.0
                cur_val = float(obs_np[bi_i, global_len + SELF_VALUE_IDX]) * 5000.0
                rv = float(rec_values.get(w_num, 1000))
                if cur_w < econ_target_workers and cur_val >= econ_min_value_ratio * rv:
                    econ_force[bi_i] = True

        at_np = np.zeros(n_branches, dtype=np.uint8)
        a0_np = np.zeros(n_branches, dtype=np.int32)
        a1_np = np.zeros(n_branches, dtype=np.int32)

        need_nn = pol_turn & (~econ_force)
        if need_nn.any():
            pos_p = np.flatnonzero(need_nn)
            obs_t = torch.from_numpy(np.ascontiguousarray(obs_np[pos_p])).to(
                device=dev, dtype=obs_dt, non_blocking=True
            )
            extras_t = v2_extras_np_to_torch(
                {k: state[k][pos_p] for k in V2_EXTRA_KEYS if k in state}, dev
            )
            masks_t = LazyMaskProvider(state, pos_p, dev)
            with torch.inference_mode(), amp_ctx:
                at_t, a0_t, a1_t, _, _, _ = model.act(
                    obs_t, masks_t, deterministic=deterministic, need_entropy=False, extras=extras_t
                )
            act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
            at_np[pos_p] = act_cpu[:, 0].astype(np.uint8)
            a0_np[pos_p] = act_cpu[:, 1].astype(np.int32)
            a1_np[pos_p] = act_cpu[:, 2].astype(np.int32)

        if econ_force.any():
            at_np[econ_force] = int(ActionType.TRAIN_WORKER)

        if opp_turn.any():
            p_at, p_a0, p_a1 = vec.platinum_actions()
            pos_o = np.flatnonzero(opp_turn)
            at_np[pos_o] = p_at[pos_o]
            a0_np[pos_o] = p_a0[pos_o]
            a1_np[pos_o] = p_a1[pos_o]

        state = vec.step_all(at_np, a0_np, a1_np)
        _record_completed_leaks(state)
        newly_done = state["dones"] & (~done_flags)
        if newly_done.any():
            winners = np.where(newly_done, state["winners"], winners)
            tw = state.get("terminal_waves", state["waves"])
            term_waves = np.where(newly_done, tw, term_waves)
            done_flags |= newly_done
        step += 1

    # 4. Pack verified CounterfactualBranchRecord IR.
    records: list[CounterfactualBranchRecord] = []
    for k, s in enumerate(states):
        sc = extract_self_scalars(s.obs, global_len=global_len)
        rv = float(rec_values.get(s.wave, 1000))
        bw, bb, bp, be = 4 * k + 0, 4 * k + 1, 4 * k + 2, 4 * k + 3
        rec = CounterfactualBranchRecord(
            state_id=s.state_id,
            seed=s.seed,
            wave=s.wave,
            phase=s.phase,
            slot=s.slot,
            opponent_kind=s.opponent_kind,
            workers=sc["workers"],
            gold=sc["gold"],
            mythium=sc["mythium"],
            income=sc["income"],
            fighter_value=sc["fighter_value"],
            rec_value=rv,
            value_ratio=sc["fighter_value"] / max(1.0, rv),
            p_train_worker=float(probs_pre[k, int(ActionType.TRAIN_WORKER)]),
            p_build=float(probs_pre[k, int(ActionType.BUILD)]),
            p_upgrade=float(probs_pre[k, int(ActionType.UPGRADE)]),
            p_pass=float(probs_pre[k, int(ActionType.PASS)]),
            logit_worker_minus_build=float(attribs[k].total),
            chosen_atype=int(chosen_pre[k]),
            v_before=float(v_before_np[k]),
            pred_leak_before=float(leak_before_np[k]),
            v_after_worker=float(v_after_w[k]),
            v_after_build=float(v_after_b[k]),
            v_after_pass=float(v_after_p[k]),
            pred_leak_after_worker=float(leak_after_w[k]),
            pred_leak_after_build=float(leak_after_b[k]),
            mc_win_worker=_win_score_for_slot(int(winners[bw]), s.slot),
            mc_win_build=_win_score_for_slot(int(winners[bb]), s.slot),
            mc_win_pass=_win_score_for_slot(int(winners[bp]), s.slot),
            mc_win_econ=_win_score_for_slot(int(winners[be]), s.slot),
            next_leak_worker=max(0.0, float(next_wave_leak[bw])),
            next_leak_build=max(0.0, float(next_wave_leak[bb])),
            next_leak_pass=max(0.0, float(next_wave_leak[bp])),
            end_workers_worker=float(max_workers_seen[bw]),
            end_workers_build=float(max_workers_seen[bb]),
            end_workers_econ=float(max_workers_seen[be]),
            end_wave_worker=int(term_waves[bw]),
            end_wave_build=int(term_waves[bb]),
            end_wave_econ=int(term_waves[be]),
            attrib_worker_vs_build=attribs[k],
        )
        rec.verify()
        records.append(rec)
    return records


def summarize_counterfactuals(records: list[CounterfactualBranchRecord]) -> dict[str, Any]:
    """Pure aggregator for matched-state counterfactual branching across opponent regimes."""
    if not records:
        return {"n": 0}

    def _agg(recs: list[CounterfactualBranchRecord]) -> dict[str, Any]:
        if not recs:
            return {"n": 0}
        n = len(recs)
        arr = lambda fn: np.array([fn(r) for r in recs], dtype=np.float64)
        dv_w_b = arr(lambda r: r.v_after_worker - r.v_after_build)
        dv_w_p = arr(lambda r: r.v_after_worker - r.v_after_pass)
        dlk_pred = arr(lambda r: r.pred_leak_after_worker - r.pred_leak_after_build)
        dlk_true = arr(lambda r: r.next_leak_worker - r.next_leak_build)
        dwr_w_b = arr(lambda r: r.mc_win_worker - r.mc_win_build)
        dwr_e_b = arr(lambda r: r.mc_win_econ - r.mc_win_build)
        return {
            "n": n,
            "mean_wave": float(arr(lambda r: r.wave).mean()),
            "mean_workers": float(arr(lambda r: r.workers).mean()),
            "mean_value_ratio": float(arr(lambda r: r.value_ratio).mean()),
            "mean_p_train_worker": float(arr(lambda r: r.p_train_worker).mean()),
            "mean_p_build": float(arr(lambda r: r.p_build).mean()),
            "mean_p_upgrade": float(arr(lambda r: r.p_upgrade).mean()),
            "mean_p_pass": float(arr(lambda r: r.p_pass).mean()),
            "frac_chose_worker": float(arr(lambda r: 1.0 if r.chosen_atype == int(ActionType.TRAIN_WORKER) else 0.0).mean()),
            "mean_logit_w_minus_b": float(arr(lambda r: r.logit_worker_minus_build).mean()),
            "mean_v_before": float(arr(lambda r: r.v_before).mean()),
            "mean_dv_critic_w_minus_b": float(dv_w_b.mean()),
            "se_dv_critic_w_minus_b": float(dv_w_b.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
            "frac_critic_prefers_worker": float((dv_w_b > 0.0).mean()),
            "mean_dv_critic_w_minus_p": float(dv_w_p.mean()),
            "mean_pred_leak_before": float(arr(lambda r: r.pred_leak_before).mean()),
            "mean_dpred_leak_w_minus_b": float(dlk_pred.mean()),
            "mean_actual_leak_w": float(arr(lambda r: r.next_leak_worker).mean()),
            "mean_actual_leak_b": float(arr(lambda r: r.next_leak_build).mean()),
            "mean_dactual_leak_w_minus_b": float(dlk_true.mean()),
            "mc_wr_worker": float(arr(lambda r: r.mc_win_worker).mean()),
            "mc_wr_build": float(arr(lambda r: r.mc_win_build).mean()),
            "mc_wr_pass": float(arr(lambda r: r.mc_win_pass).mean()),
            "mc_wr_econ": float(arr(lambda r: r.mc_win_econ).mean()),
            "mean_dwr_w_minus_b": float(dwr_w_b.mean()),
            "se_dwr_w_minus_b": float(dwr_w_b.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
            "mean_dwr_econ_minus_b": float(dwr_e_b.mean()),
            "se_dwr_econ_minus_b": float(dwr_e_b.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
            "mean_end_workers_build": float(arr(lambda r: r.end_workers_build).mean()),
            "mean_end_workers_worker": float(arr(lambda r: r.end_workers_worker).mean()),
            "mean_end_workers_econ": float(arr(lambda r: r.end_workers_econ).mean()),
            "attrib_mean": {
                "bias": float(arr(lambda r: r.attrib_worker_vs_build.bias).mean()),
                "trunk": float(arr(lambda r: r.attrib_worker_vs_build.trunk).mean()),
                "spatial": float(arr(lambda r: r.attrib_worker_vs_build.spatial).mean()),
                "entity": float(arr(lambda r: r.attrib_worker_vs_build.entity).mean()),
                "wave_history": float(arr(lambda r: r.attrib_worker_vs_build.wave_history).mean()),
                "total": float(arr(lambda r: r.attrib_worker_vs_build.total).mean()),
            },
        }

    opps = sorted({r.opponent_kind for r in records})
    return {
        "overall": _agg(records),
        "by_opponent": {opp: _agg([r for r in records if r.opponent_kind == opp]) for opp in opps},
    }


@torch.no_grad()
def run_worker_obs_sweep(
    model: Ltd2ActorCritic,
    states: list[CollectedDecisionState],
    *,
    global_len: int = 56,
    worker_grid: tuple[int, ...] = (2, 4, 6, 7, 8, 9, 10, 11, 12, 14, 16),
    device: str = "auto",
) -> tuple[list[WorkerSweepPoint], dict[str, float]]:
    """Sweeps ONLY `obs[workers]` across matched real states + measures critic econ sensitivity."""
    if not states:
        return [], {}
    dev = select_device(device)
    model = model.to(dev).eval()

    obs_base = np.stack([s.obs for s in states], axis=0)
    extras_np = {k: np.stack([s.extras[k] for s in states], axis=0) for k in states[0].extras}
    extras_t = v2_extras_np_to_torch(extras_np, dev)
    at_mask_t = torch.from_numpy(
        np.stack([s.masks["action_types"] for s in states], axis=0)
    ).to(device=dev, dtype=torch.bool)

    points: list[WorkerSweepPoint] = []
    for target_w in worker_grid:
        obs_mod = obs_base.copy()
        obs_mod[:, global_len + SELF_WORKERS_IDX] = float(target_w) / 50.0
        obs_t = torch.from_numpy(obs_mod).to(device=dev, dtype=torch.float32)
        dec = decompose_forward(model, obs_t, extras=extras_t, verify=True)
        probs = _masked_at_probs(dec.at_logits, at_mask_t).cpu().numpy()
        attribs = attribute_action_type_diff(
            model, dec, int(ActionType.TRAIN_WORKER), int(ActionType.BUILD), verify=True
        )
        lk = (
            dec.aux_leak_probs[:, 0].cpu().numpy()
            if dec.aux_leak_probs is not None
            else np.zeros(len(states), dtype=np.float32)
        )
        pt = WorkerSweepPoint(
            target_workers=int(target_w),
            n_states=len(states),
            mean_p_train_worker=float(probs[:, int(ActionType.TRAIN_WORKER)].mean()),
            mean_p_build=float(probs[:, int(ActionType.BUILD)].mean()),
            mean_logit_w_minus_b=float(np.mean([a.total for a in attribs])),
            mean_critic_v=float(dec.value_scalar.cpu().numpy().mean()),
            mean_pred_own_leak=float(lk.mean()),
            mean_attrib_bias=float(np.mean([a.bias for a in attribs])),
            mean_attrib_trunk=float(np.mean([a.trunk for a in attribs])),
            mean_attrib_spatial=float(np.mean([a.spatial for a in attribs])),
            mean_attrib_entity=float(np.mean([a.entity for a in attribs])),
            mean_attrib_history=float(np.mean([a.wave_history for a in attribs])),
        )
        pt.verify()
        points.append(pt)

    # Pure partial sensitivities of Critic V(s) and aux_leak on the unperturbed states.
    obs_t0 = torch.from_numpy(obs_base).to(device=dev, dtype=torch.float32)
    dec0 = decompose_forward(model, obs_t0, extras=extras_t, verify=False)
    v0 = dec0.value_scalar.cpu().numpy()
    lk0 = (
        dec0.aux_leak_probs[:, 0].cpu().numpy()
        if dec0.aux_leak_probs is not None
        else np.zeros(len(states), dtype=np.float32)
    )

    sensitivities: dict[str, float] = {}
    for name, idx_off, delta_norm in (
        ("plus1_worker", SELF_WORKERS_IDX, 1.0 / 50.0),
        ("plus3_workers", SELF_WORKERS_IDX, 3.0 / 50.0),
        ("plus20_income", SELF_INCOME_IDX, 20.0 / 300.0),
        ("plus100_value", SELF_VALUE_IDX, 100.0 / 5000.0),
        ("plus50_gold_to_worker_trade", -1, 0.0),
    ):
        obs_p = obs_base.copy()
        if idx_off >= 0:
            obs_p[:, global_len + idx_off] += delta_norm
        else:
            # Exact budget-neutral swap: -50 gold, +1 worker
            obs_p[:, global_len + 0] = np.maximum(0.0, obs_p[:, global_len + 0] - 50.0 / 500.0)
            obs_p[:, global_len + SELF_WORKERS_IDX] += 1.0 / 50.0
        dec_p = decompose_forward(
            model, torch.from_numpy(obs_p).to(device=dev, dtype=torch.float32), extras=extras_t, verify=False
        )
        vp = dec_p.value_scalar.cpu().numpy()
        lkp = (
            dec_p.aux_leak_probs[:, 0].cpu().numpy()
            if dec_p.aux_leak_probs is not None
            else np.zeros(len(states), dtype=np.float32)
        )
        sensitivities[f"dv_{name}"] = float((vp - v0).mean())
        sensitivities[f"dlk_{name}"] = float((lkp - lk0).mean())

    return points, sensitivities


def render_exp0_markdown(summary: dict[str, Any]) -> str:
    """Renders a structured, self-contained Markdown report from Experiment 0 summary JSON."""
    lines: list[str] = [
        "# Experiment 0: Mechanistic & Counterfactual Diagnosis of the 9-Worker Ceiling",
        "",
        f"**Target Champion:** `{summary.get('champion_ckpt', '')}`  ",
        f"**Map:** `{summary.get('map_dir', '')}`  ",
        "",
        "## Part A — Longitudinal Worker-Ceiling Trajectory (`u=0 -> u=300`)",
        "",
        "| Checkpoint | Stage | Opp | WR | Avg W | W5 | W8 | W10 | W12 | W15 | Opp W10 | Opp W15 | Overbuild W10 | P(W \\| 5–6) | P(W \\| 7–8) | P(W \\| 9–10) | P(W \\| 11–13) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary.get("trajectory", []):
        mw = row.get("mean_workers_by_wave", {})
        ow = row.get("opp_mean_workers_by_wave", {})
        ob = row.get("overbuild_ratio_by_wave", {})
        pw = row.get("p_worker_by_bucket", {})

        def _f(d: dict[str, Any], k: str, pct: bool = False) -> str:
            if k not in d:
                return "—"
            val = float(d[k])
            return f"{100.0 * val:.1f}%" if pct else f"{val:.2f}"

        lines.append(
            f"| `{row['label']}` | {row['stage']} | {row['opponent']} | "
            f"{100.0 * row['win_rate']:.1f}% | {row['avg_wave']:.1f} | "
            f"{_f(mw, '5')} | {_f(mw, '8')} | {_f(mw, '10')} | {_f(mw, '12')} | {_f(mw, '15')} | "
            f"{_f(ow, '10')} | {_f(ow, '15')} | {_f(ob, '10')}x | "
            f"{_f(pw, 'w5_6', True)} | {_f(pw, 'w7_8', True)} | {_f(pw, 'w9_10', True)} | {_f(pw, 'w11_13', True)} |"
        )

    lines.extend(["", "## Part B — Fear Calibration (`aux_leak_head` vs Actual Simulator Leaks)", ""])
    cal = summary.get("leak_calibration", {})
    if cal.get("overall", {}).get("n", 0) > 0:
        lines.extend(
            [
                "| Slice | N | Pred Own Leak | Actual Own Leak | Bias (Pred − Actual) | MAE | Corr $r$ | Actual >5% Rate |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )

        def _cal_row(name: str, st: dict[str, Any]) -> None:
            if st.get("n", 0) == 0:
                return
            lines.append(
                f"| {name} | {st['n']} | {100.0 * st['mean_pred_own']:.2f}% | "
                f"{100.0 * st['mean_actual_own']:.2f}% | {100.0 * st['bias_own']:+.2f}% | "
                f"{100.0 * st['mae_own']:.2f}% | {st['corr_own']:+.3f} | "
                f"{100.0 * st['frac_actual_leak_gt5pct']:.1f}% |"
            )

        _cal_row("**Overall**", cal["overall"])
        for k, st in cal.get("by_opponent", {}).items():
            _cal_row(f"Opp: `{k}`", st)
        for k, st in cal.get("by_value_ratio", {}).items():
            _cal_row(f"Value/Rec `{k}`", st)
        for k, st in cal.get("by_workers", {}).items():
            _cal_row(f"Workers `{k}`", st)

    lines.extend(["", "## Part C — Matched-State Counterfactual Branching (`W1` vs `B1` vs `P1` vs `W_econ`)", ""])
    cf = summary.get("counterfactuals", {})
    if cf.get("overall", {}).get("n", 0) > 0:
        lines.extend(
            [
                "| Opponent | N | Avg W / Wkrs | P(Worker) | Critic $\\Delta V(W_1-B_1)$ | Critic Pref W | Pred $\\Delta\\hat{\\ell}$ | True $\\Delta\\ell$ | MC WR(`B1`) | MC WR(`W1`) | MC WR(`W_econ`) | $\\Delta$WR(`W_econ - B1`) | End Wkrs (`B1 -> W_econ`) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for opp, st in cf.get("by_opponent", {}).items():
            if st.get("n", 0) == 0:
                continue
            lines.append(
                f"| `{opp}` | {st['n']} | W{st['mean_wave']:.1f} / {st['mean_workers']:.1f} | "
                f"{100.0 * st['mean_p_train_worker']:.1f}% | "
                f"{st['mean_dv_critic_w_minus_b']:+.4f} ± {st['se_dv_critic_w_minus_b']:.4f} | "
                f"{100.0 * st['frac_critic_prefers_worker']:.1f}% | "
                f"{100.0 * st['mean_dpred_leak_w_minus_b']:+.2f}% | "
                f"{100.0 * st['mean_dactual_leak_w_minus_b']:+.2f}% | "
                f"{100.0 * st['mc_wr_build']:.1f}% | {100.0 * st['mc_wr_worker']:.1f}% | "
                f"{100.0 * st['mc_wr_econ']:.1f}% | "
                f"{100.0 * st['mean_dwr_econ_minus_b']:+.1f}% ± {100.0 * st['se_dwr_econ_minus_b']:.1f}% | "
                f"{st['mean_end_workers_build']:.1f} → {st['mean_end_workers_econ']:.1f} |"
            )

        lines.extend(["", "### Exact 4-Subsystem Additive Attribution of `logit(TrainWorker) - logit(Build)`", ""])
        lines.extend(
            [
                "| Opponent | Bias | MLP Trunk | Spatial CNN | Entity Transformer | Wave History | Total Logit Gap |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for opp, st in cf.get("by_opponent", {}).items():
            am = st.get("attrib_mean", {})
            if not am:
                continue
            lines.append(
                f"| `{opp}` | {am['bias']:+.3f} | {am['trunk']:+.3f} | {am['spatial']:+.3f} | "
                f"{am['entity']:+.3f} | {am['wave_history']:+.3f} | **{am['total']:+.3f}** |"
            )

    lines.extend(["", "## Part D — Synthetic `obs[workers]` Sweep & Critic Economic Sensitivity", ""])
    sweep = summary.get("worker_sweep", [])
    if sweep:
        lines.extend(
            [
                "| Synthetic `obs[workers]` | P(TrainWorker) | P(Build) | `logit(W - B)` | Trunk Contrib | Spatial + Entity + Hist | Critic $V(s)$ | Pred Own Leak |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for pt in sweep:
            non_trunk = pt["mean_attrib_spatial"] + pt["mean_attrib_entity"] + pt["mean_attrib_history"]
            lines.append(
                f"| {pt['target_workers']} | {100.0 * pt['mean_p_train_worker']:.2f}% | "
                f"{100.0 * pt['mean_p_build']:.2f}% | {pt['mean_logit_w_minus_b']:+.3f} | "
                f"{pt['mean_attrib_trunk']:+.3f} | {non_trunk:+.3f} | "
                f"{pt['mean_critic_v']:+.4f} | {100.0 * pt['mean_pred_own_leak']:.2f}% |"
            )

    sens = summary.get("critic_sensitivities", {})
    if sens:
        lines.extend(["", "### Pure Input-Perturbation Sensitivities on Matched Ceiling States", ""])
        for k, v in sorted(sens.items()):
            lines.append(f"- `{k}`: `{v:+.5f}`")

    return "\n".join(lines) + "\n"
