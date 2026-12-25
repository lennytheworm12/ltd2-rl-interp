#!/usr/bin/env python3
"""Thin CLI driver for Experiment 1 (Probing) + Experiment 2 (Causal Steering)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from ltd2_rl.model import load_checkpoint

from ltd2_interp.exp1_probing import (
    collect_probe_dataset,
    render_exp1_markdown,
    train_and_eval_probes,
)
from ltd2_interp.exp2_steering import (
    SteeringArmSpec,
    evaluate_steering_arm,
    render_exp2_markdown,
)
from ltd2_interp.hooks import sample_orthogonal_controls


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", required=True, help="Path to extracted legiontd2_2v2 map dir")
    p.add_argument("--ckpt", required=True, help="Target checkpoint (e.g. snap_upd_00300.pt)")
    p.add_argument("--out-root", default="results", help="Root results directory")
    p.add_argument("--probe-games", type=int, default=20, help="Games per opponent for Exp 1 probing")
    p.add_argument("--steer-games", type=int, default=32, help="Held-out games per arm for Exp 2 steering")
    p.add_argument("--skip-exp1", action="store_true", help="Reuse existing results/exp1_probing/directions_h_final.json")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()

    t_all = time.perf_counter()
    out_root = Path(args.out_root)
    out1 = out_root / "exp1_probing"
    out2 = out_root / "exp2_steering"
    out1.mkdir(parents=True, exist_ok=True)
    out2.mkdir(parents=True, exist_ok=True)

    model, _ = load_checkpoint(args.ckpt, device="cpu")
    model.eval()

    # --- Experiment 1: Probing ---
    if args.skip_exp1 and (out1 / "directions_h_final.json").exists() and (out1 / "summary.json").exists():
        print("=== Reusing Saved Experiment 1 Directions & Summary ===")
        exp1_summary = json.loads((out1 / "summary.json").read_text(encoding="utf-8"))
        raw_dirs = json.loads((out1 / "directions_h_final.json").read_text(encoding="utf-8"))
        h_final_dirs = {k: np.asarray(v, dtype=np.float32) for k, v in raw_dirs.items()}
    else:
        print("=== Experiment 1: Collecting 11-Site Activations & Ground-Truth Strategic Labels ===")
        t0 = time.perf_counter()
        dataset = collect_probe_dataset(
            model,
            map_dir=args.map,
            opponents=("selfplay", "platinum", "diamond", "expert"),
            games_per_opponent=args.probe_games,
            base_seed=55000,
            device=args.device,
            temperature=1.0,
            deterministic=False,
            num_threads=args.threads,
        )
        print(f"  Collected {dataset.n_samples} Build-phase decisions across {len(np.unique(dataset.game_ids))} games in {time.perf_counter()-t0:.1f}s")

        t1 = time.perf_counter()
        exp1_summary, h_final_dirs = train_and_eval_probes(dataset)
        exp1_summary["champion_ckpt"] = Path(args.ckpt).name
        exp1_summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
        print(f"  Trained probes & wave-matched CAA across {len(exp1_summary['sites'])} sites in {time.perf_counter()-t1:.1f}s")
        for c, cr in exp1_summary["concepts"].items():
            hf = cr["by_site"]["h_final"]
            print(
                f"    {c:<16} | N={cr['n_valid']:4d} | Surf ID={cr['surface_id_auc']} -> h_final Probe ID={hf['id_probe_auc']} CAA ID={hf['id_caa_auc']} | OOD Probe={hf['ood_probe_auc']}"
            )

        (out1 / "summary.json").write_text(json.dumps(exp1_summary, indent=2), encoding="utf-8")
        (out1 / "directions_h_final.json").write_text(
            json.dumps({k: v.tolist() for k, v in h_final_dirs.items()}), encoding="utf-8"
        )
        (out1 / "report.md").write_text(render_exp1_markdown(exp1_summary), encoding="utf-8")

    # --- Experiment 2: Causal Steering ---
    print("\n=== Experiment 2: Causal Activation Steering Without Weight Updates ===")
    # Select primary Greed CAA direction (prefer wave-matched `greed_wave_caa`, fallback to `greed_horizon_caa`).
    greed_key = "greed_wave_caa" if "greed_wave_caa" in h_final_dirs else "greed_horizon_caa"
    greed_probe_key = "greed_wave_probe" if "greed_wave_probe" in h_final_dirs else "greed_horizon_probe"
    fear_key = "fear_leak_probe" if "fear_leak_probe" in h_final_dirs else "fear_leak_caa"

    dirs_t: dict[str, torch.Tensor] = {
        k: torch.tensor(v, dtype=torch.float32) for k, v in h_final_dirs.items()
    }
    # Log mechanistic alignment between learned concept vectors and action_type_head weights.
    from ltd2_rl.action_codec import ActionType
    w_at = model.action_type_head.weight.detach().float().cpu()
    w_wb = w_at[int(ActionType.TRAIN_WORKER)] - w_at[int(ActionType.BUILD)]
    w_wb_unit = w_wb / w_wb.norm().clamp_min(1e-12)
    head_alignments: dict[str, float] = {}
    for k, vec in dirs_t.items():
        vu = vec / vec.norm().clamp_min(1e-12)
        head_alignments[k] = float(torch.dot(vu, w_wb_unit).item())
    exp1_summary["cos_with_W_worker_minus_build"] = head_alignments
    (out1 / "summary.json").write_text(json.dumps(exp1_summary, indent=2), encoding="utf-8")
    print(f"  cos({greed_key}, W_worker - W_build) = {head_alignments[greed_key]:+.3f}")
    print(f"  cos({greed_probe_key}, W_worker - W_build) = {head_alignments[greed_probe_key]:+.3f}")
    if fear_key in head_alignments:
        print(f"  cos({fear_key}, W_worker - W_build) = {head_alignments[fear_key]:+.3f}")

    orth_ctrls = sample_orthogonal_controls(dirs_t[greed_key], n=3, seed=2026)
    for i in range(3):
        dirs_t[f"orth_rand_{i}"] = orth_ctrls[i]
    dirs_t["zero"] = torch.zeros_like(dirs_t[greed_key])
    if fear_key in dirs_t:
        dirs_t["neg_fear"] = -dirs_t[fear_key]

    arms: list[SteeringArmSpec] = [
        SteeringArmSpec("base (0.0)", "zero", 0.0, norm_scale=True, phase_only=None, is_control=True),
        SteeringArmSpec("greed_caa -0.20 (neg)", greed_key, -0.20, norm_scale=True, phase_only=None, is_control=True),
        SteeringArmSpec("orth_rand_0 +0.25", "orth_rand_0", 0.25, norm_scale=True, phase_only=None, is_control=True),
        SteeringArmSpec("orth_rand_1 +0.25", "orth_rand_1", 0.25, norm_scale=True, phase_only=None, is_control=True),
        SteeringArmSpec("greed_caa +0.12", greed_key, 0.12, norm_scale=True, phase_only=None),
        SteeringArmSpec("greed_caa +0.25", greed_key, 0.25, norm_scale=True, phase_only=None),
        SteeringArmSpec("greed_caa_build +0.25", greed_key, 0.25, norm_scale=True, phase_only=0),
        SteeringArmSpec("greed_caa_build +0.40", greed_key, 0.40, norm_scale=True, phase_only=0),
        SteeringArmSpec("greed_probe_build +0.30", greed_probe_key, 0.30, norm_scale=True, phase_only=0),
    ]
    if "neg_fear" in dirs_t:
        arms.append(SteeringArmSpec("neg_fear_build +0.30", "neg_fear", 0.30, norm_scale=True, phase_only=0))

    by_opponent: dict[str, list[dict[str, Any]]] = {}
    for opp_idx, opp in enumerate(("selfplay_h2h", "diamond", "platinum")):
        print(f"\n--- Steering Sweep vs {opp} ({args.steer_games} mirror-paired held-out games/arm) ---")
        rows: list[dict[str, Any]] = []
        # Full 10-arm sweep on selfplay_h2h and diamond; sanity-check key arms on platinum.
        opp_arms = (
            arms
            if opp != "platinum"
            else [
                a
                for a in arms
                if a.name in ("base (0.0)", "orth_rand_0 +0.25", "greed_caa_build +0.25", "greed_caa_build +0.40")
            ]
        )
        for arm in opp_arms:
            ta = time.perf_counter()
            res = evaluate_steering_arm(
                model,
                arm=arm,
                direction=dirs_t[arm.direction_key],
                map_dir=args.map,
                opponent=opp,
                games=args.steer_games,
                base_seed=80000 + opp_idx * 5000,  # identical held-out seeds across all arms for paired comparison!
                device=args.device,
                num_threads=args.threads,
            )
            res["elapsed_s"] = round(time.perf_counter() - ta, 2)
            rows.append(res)
            w10 = res["mean_workers_by_wave"].get("10", float("nan"))
            w15 = res["mean_workers_by_wave"].get("15", float("nan"))
            print(
                f"  {arm.name:<24} | Score={100*res['score_rate']:5.1f}% "
                f"({res['wins']:2d}-{res['losses']:2d}-{res['draws']}) | "
                f"W10={w10:5.2f} W15={w15:5.2f} OB10={res['overbuild_w10']:.2f}x | "
                f"P(W|7-10)={100*res['p_worker_mid_7_10']:4.1f}% | {res['elapsed_s']:.1f}s"
            )
        by_opponent[opp] = rows

    exp2_summary = {
        "champion_ckpt": Path(args.ckpt).name,
        "games_per_arm": args.steer_games,
        "greed_direction_key": greed_key,
        "fear_direction_key": fear_key,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "by_opponent": by_opponent,
    }
    (out2 / "summary.json").write_text(json.dumps(exp2_summary, indent=2), encoding="utf-8")
    (out2 / "report.md").write_text(render_exp2_markdown(exp2_summary), encoding="utf-8")
    print(f"\nCompleted Exp 1 + Exp 2 in {exp2_summary['elapsed_s']:.1f}s.")


if __name__ == "__main__":
    main()
