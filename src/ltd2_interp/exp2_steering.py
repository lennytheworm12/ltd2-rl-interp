"""Experiment 2: Causal activation steering without weight updates (`SteeringContext`).

Evaluates norm-scaled residual steering along Experiment 1's discovered strategic directions
(`greed_wave_caa`, `greed_horizon_caa`, `greed_wave_probe`, `-fear_leak_probe`) alongside:
  - Baseline (`alpha = 0.0`)
  - Negative steering controls (`alpha < 0`)
  - Multiple independent matched-norm orthogonal random controls (`sample_orthogonal_controls`)
  - Surgical Build-phase-only steering (`phase_only = 0`)

Evaluates end-to-end deterministic 2v2 simulator outcomes on fresh held-out seeds against:
  1. `selfplay_h2h`: Steered `u=300` team vs Unsteered `u=300` team (exact symmetric West/East)
  2. `diamond`: Steered `u=300` vs `DiamondBot (+10 inc)`
  3. `platinum`: Steered `u=300` vs `PlatinumBot (+0 inc)`
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ltd2_rl.action_codec import ActionType
from ltd2_rl.model import (
    V2_EXTRA_KEYS,
    LazyMaskProvider,
    Ltd2ActorCritic,
    _safe_masked_logits,
    v2_extras_np_to_torch,
)

from ltd2_interp.exp0_ceiling import (
    OPPONENT_BONUS_INCOME,
    PHASE_BUILD,
    _amp_context,
    _make_vec_env,
    _obs_global_len,
    select_device,
)
from ltd2_interp.hooks import SteeringContext
from ltd2_interp.ir import extract_self_scalars, load_wave_recommended_values


def wilson_ci(score_sum: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p = float(np.clip(score_sum / float(n), 0.0, 1.0))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return float(max(0.0, center - half)), float(min(1.0, center + half))


@dataclass(frozen=True)
class SteeringArmSpec:
    name: str
    direction_key: str
    alpha: float
    norm_scale: bool = True
    phase_only: int | None = None
    is_control: bool = False


@torch.no_grad()
def evaluate_steering_arm(
    model: Ltd2ActorCritic,
    *,
    arm: SteeringArmSpec,
    direction: torch.Tensor,
    map_dir: str | Path,
    opponent: str = "diamond",
    games: int = 32,
    base_seed: int = 80000,
    device: str = "auto",
    deterministic: bool = True,
    use_amp: bool = True,
    num_threads: int = 8,
    max_steps: int = 15_000,
) -> dict[str, Any]:
    """Evaluates one steering arm on fresh held-out symmetric 2v2 games."""
    if opponent not in ("selfplay_h2h", "platinum", "diamond", "expert"):
        raise ValueError(f"unsupported opponent '{opponent}'")
    dev = select_device(device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    model = model.to(dev).eval()
    rec_values = load_wave_recommended_values(map_dir)
    global_len = _obs_global_len(map_dir)
    amp_ctx = _amp_context(dev, use_amp)
    obs_dt = torch.bfloat16 if (use_amp and dev.type == "cuda") else torch.float32

    env_opp = "selfplay" if opponent == "selfplay_h2h" else opponent
    bonus = OPPONENT_BONUS_INCOME[env_opp]
    n_west = (games + 1) // 2
    n_east = games - n_west
    # Mirror-paired seeds: West half and East half play the EXACT same match seeds so side/seed
    # asymmetry cancels out (and unsteered `base (0.0)` in selfplay_h2h scores an exact 50.0%).
    west_seeds = [int(base_seed + i) for i in range(n_west)]
    east_seeds = [int(base_seed + i) for i in range(n_east)]
    sides: list[tuple[int, np.ndarray, list[int], bool]]
    if bonus == 0:
        pol_w = np.array([i < n_west for i in range(games)], dtype=bool)
        sides = [(games, pol_w, west_seeds + east_seeds, True)]
    else:
        sides = []
        if n_west > 0:
            sides.append((n_west, np.ones(n_west, dtype=bool), west_seeds, True))
        if n_east > 0:
            sides.append((n_east, np.zeros(n_east, dtype=bool), east_seeds, False))

    wins = losses = draws = 0
    all_term_waves: list[int] = []
    workers_by_wave: dict[int, list[float]] = {5: [], 8: [], 10: [], 12: [], 15: []}
    overbuild_w10: list[float] = []
    leaks_all: list[float] = []
    p_worker_mid: list[float] = []  # Build steps with 7 <= workers <= 10 & TRAIN_WORKER legal
    click_worker_mid: list[float] = []

    for n_games, policy_west_arr, env_seeds, env_pol_west in sides:
        vec = _make_vec_env(
            map_dir,
            num_envs=n_games,
            base_seed=env_seeds[0],
            opponent=env_opp,
            policy_is_west=env_pol_west,
            half_tile=model.cfg.half_tile,
            num_threads=num_threads,
        )
        state = vec.reset_all(seeds=env_seeds)
        done_flags = np.zeros(n_games, dtype=bool)
        winners = np.zeros(n_games, dtype=np.int8)
        term_waves = np.zeros(n_games, dtype=np.int32)
        last_seen_wave = np.zeros(n_games, dtype=np.int32)
        recorded_w: set[tuple[int, int, int]] = set()

        step = 0
        while not bool(done_flags.all()) and step < max_steps:
            obs_np = state["obs"]
            slots = state["current_slots"]
            waves = state["waves"]
            phases = state["phases"]
            at_masks_np = state["action_types"]

            active = ~done_flags
            slot_west = slots <= 4
            steered_turn = active & (slot_west == policy_west_arr)
            opp_turn = active & (slot_west != policy_west_arr)

            at_np = np.zeros(n_games, dtype=np.uint8)
            a0_np = np.zeros(n_games, dtype=np.int32)
            a1_np = np.zeros(n_games, dtype=np.int32)

            if steered_turn.any():
                pos_p = np.flatnonzero(steered_turn)
                obs_t = torch.from_numpy(np.ascontiguousarray(obs_np[pos_p])).to(
                    device=dev, dtype=obs_dt, non_blocking=True
                )
                extras_t = v2_extras_np_to_torch(
                    {k: state[k][pos_p] for k in V2_EXTRA_KEYS if k in state}, dev
                )
                masks_t = LazyMaskProvider(state, pos_p, dev)
                with SteeringContext(
                    model,
                    direction,
                    alpha=arm.alpha,
                    norm_scale=arm.norm_scale,
                    phase_only=arm.phase_only,
                ):
                    with torch.inference_mode(), amp_ctx:
                        h_p, cf_p = model.encode_with_spatial(obs_t, extras=extras_t)
                        at_t, a0_t, a1_t, _, _, _ = model.act(
                            obs_t,
                            masks_t,
                            deterministic=deterministic,
                            need_entropy=False,
                            extras=extras_t,
                            precomputed_encoded=(h_p, cf_p),
                        )
                        mid_local = [
                            li
                            for li, ei in enumerate(pos_p)
                            if int(phases[ei]) == PHASE_BUILD
                            and bool(at_masks_np[ei, int(ActionType.TRAIN_WORKER)])
                            and 6.5 <= (float(obs_np[ei, global_len + 3]) * 50.0) <= 10.5
                        ]
                        if mid_local:
                            loc_idx = torch.as_tensor(mid_local, device=dev, dtype=torch.long)
                            ml, _ = _safe_masked_logits(
                                model.action_type_head(h_p[loc_idx]).float(),
                                masks_t["action_types"][loc_idx],
                            )
                            probs_m = F.softmax(ml, dim=-1).cpu().numpy()
                            for j, li in enumerate(mid_local):
                                p_worker_mid.append(float(probs_m[j, int(ActionType.TRAIN_WORKER)]))
                                click_worker_mid.append(
                                    1.0 if int(at_t[li].item()) == int(ActionType.TRAIN_WORKER) else 0.0
                                )

                act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
                at_np[pos_p] = act_cpu[:, 0].astype(np.uint8)
                a0_np[pos_p] = act_cpu[:, 1].astype(np.int32)
                a1_np[pos_p] = act_cpu[:, 2].astype(np.int32)

                for ei in pos_p:
                    ei_i = int(ei)
                    w = int(waves[ei_i])
                    if (
                        int(phases[ei_i]) == PHASE_BUILD
                        and int(at_np[ei_i]) == int(ActionType.PASS)
                        and w in workers_by_wave
                    ):
                        key = (ei_i, w, int(slots[ei_i]))
                        if key not in recorded_w:
                            recorded_w.add(key)
                            sc = extract_self_scalars(obs_np[ei_i], global_len=global_len)
                            workers_by_wave[w].append(sc["workers"])
                            if w == 10:
                                rv = float(rec_values.get(10, 1075))
                                overbuild_w10.append(sc["fighter_value"] / max(1.0, rv))

            if opp_turn.any():
                pos_o = np.flatnonzero(opp_turn)
                if opponent == "selfplay_h2h":
                    # Unsteered `u=300` opponent!
                    obs_o = torch.from_numpy(np.ascontiguousarray(obs_np[pos_o])).to(
                        device=dev, dtype=obs_dt, non_blocking=True
                    )
                    ext_o = v2_extras_np_to_torch(
                        {k: state[k][pos_o] for k in V2_EXTRA_KEYS if k in state}, dev
                    )
                    mk_o = LazyMaskProvider(state, pos_o, dev)
                    with torch.inference_mode(), amp_ctx:
                        oat, oa0, oa1, _, _, _ = model.act(
                            obs_o, mk_o, deterministic=deterministic, need_entropy=False, extras=ext_o
                        )
                    oact = torch.stack([oat, oa0, oa1], dim=-1).cpu().numpy()
                    at_np[pos_o] = oact[:, 0].astype(np.uint8)
                    a0_np[pos_o] = oact[:, 1].astype(np.int32)
                    a1_np[pos_o] = oact[:, 2].astype(np.int32)
                else:
                    p_at, p_a0, p_a1 = vec.platinum_actions()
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
                        pol_slots = (1, 2) if bool(policy_west_arr[ei]) else (5, 6)
                        for sl in pol_slots:
                            lk = float(wl_arr[ei, sl])
                            if lk >= 0.0:
                                leaks_all.append(min(1.0, max(0.0, lk)))

            newly_done = state["dones"] & (~done_flags)
            if newly_done.any():
                winners = np.where(newly_done, state["winners"], winners)
                tw = state.get("terminal_waves", state["waves"])
                term_waves = np.where(newly_done, tw, term_waves)
                done_flags |= newly_done
            step += 1

        for ei in range(n_games):
            all_term_waves.append(int(term_waves[ei]))
            w_val = int(winners[ei])
            pw = bool(policy_west_arr[ei])
            if w_val == 0:
                draws += 1
            elif (w_val == 1 and pw) or (w_val == -1 and not pw):
                wins += 1
            else:
                losses += 1

    score_sum = wins + 0.5 * draws
    ci_lo, ci_hi = wilson_ci(score_sum, games)
    return {
        "arm": asdict(arm),
        "opponent": opponent,
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "score_rate": float(score_sum / max(1, games)),
        "wilson_95_ci": [ci_lo, ci_hi],
        "avg_wave": float(np.mean(all_term_waves)) if all_term_waves else 0.0,
        "mean_workers_by_wave": {
            str(w): float(np.mean(v)) for w, v in workers_by_wave.items() if v
        },
        "overbuild_w10": float(np.mean(overbuild_w10)) if overbuild_w10 else 0.0,
        "mean_leak": float(np.mean(leaks_all)) if leaks_all else 0.0,
        "p_worker_mid_7_10": float(np.mean(p_worker_mid)) if p_worker_mid else 0.0,
        "click_worker_mid_7_10": float(np.mean(click_worker_mid)) if click_worker_mid else 0.0,
    }


def render_exp2_markdown(summary: dict[str, Any]) -> str:
    """Renders Experiment 2 causal steering results across opponents as Markdown."""
    lines = [
        "# Experiment 2: Causal Activation Steering Without Retraining (`u=300`)",
        "",
        f"**Champion:** `{summary.get('champion_ckpt', '')}` · **Held-out Games/Arm:** `{summary.get('games_per_arm', 0)}` · **Norm-Scaled Residual Steering at `h_final`**",
        "",
    ]
    by_opp = summary.get("by_opponent", {})
    for opp, rows in by_opp.items():
        lines.extend(
            [
                f"## Opponent: `{opp}`",
                "",
                "| Arm (`0` weight updates) | $\\alpha$ | Phase | Score `[95% CI]` | W-L-D | W5 | W8 | W10 | W15 | OB W10 | `P(W \\| 7–10)` | Mean Leak | Avg W |",
                "| :--- | ---: | :--- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in rows:
            arm = r["arm"]
            mw = r["mean_workers_by_wave"]
            ci = r["wilson_95_ci"]
            ph = "Build" if arm["phase_only"] == 0 else "All"

            def _w(k: str) -> str:
                return f"{mw[k]:.2f}" if k in mw else "—"

            lines.append(
                f"| `{arm['name']}` | `{arm['alpha']:+.2f}` | {ph} | "
                f"**{100*r['score_rate']:.1f}%** `[{100*ci[0]:.1f}–{100*ci[1]:.1f}%]` | "
                f"{r['wins']}-{r['losses']}-{r['draws']} | "
                f"{_w('5')} | {_w('8')} | **{_w('10')}** | **{_w('15')}** | "
                f"{r['overbuild_w10']:.2f}x | {100*r['p_worker_mid_7_10']:.1f}% | "
                f"{100*r['mean_leak']:.1f}% | {r['avg_wave']:.1f} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"
