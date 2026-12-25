#!/usr/bin/env python3
"""Thin CLI driver for Experiment 0: Diagnosing the 9-worker ceiling across H1–H5."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

from ltd2_rl.model import load_checkpoint

from ltd2_interp.exp0_ceiling import (
    CollectedDecisionState,
    _obs_global_len,
    collect_ceiling_decision_states,
    collect_leak_calibration,
    render_exp0_markdown,
    run_counterfactual_branching,
    run_trajectory_eval,
    run_worker_obs_sweep,
    summarize_counterfactuals,
    summarize_leak_calibration,
)
from ltd2_interp.ir import save_jsonl


def _default_trajectory_specs(runs_dir: Path) -> list[tuple[str, str, int, Path]]:
    candidates: list[tuple[str, str, int, Path]] = [
        ("bc_init", "BC-Init", 0, runs_dir / "v2plus_fast_init.pt"),
        ("bc_dagger", "BC-DAgger", 0, runs_dir / "v2plus_fast_plat_dagger_strong.pt"),
        ("p1_u060", "Phase1-KL", 60, runs_dir / "ppo_2v2_v2plus_fullep_kl/checkpoints/snap_upd_00060.pt"),
        ("p1_u180", "Phase1-KL", 180, runs_dir / "ppo_2v2_v2plus_fullep_kl/checkpoints/snap_upd_00180.pt"),
        ("p1_u250", "Phase1-KL", 250, runs_dir / "ppo_2v2_v2plus_fullep_kl/checkpoints/snap_upd_00250.pt"),
        ("p2_u020", "Phase2-Push", 20, runs_dir / "ppo_2v2_v2plus_diamond_push/checkpoints/snap_upd_00020.pt"),
        ("p2_u100", "Phase2-Push", 100, runs_dir / "ppo_2v2_v2plus_diamond_push/checkpoints/snap_upd_00100.pt"),
        ("p2_u200", "Phase2-Push", 200, runs_dir / "ppo_2v2_v2plus_diamond_push/checkpoints/snap_upd_00200.pt"),
        ("p2_u300", "Phase2-Push", 300, runs_dir / "ppo_2v2_v2plus_diamond_push/checkpoints/snap_upd_00300.pt"),
    ]
    return [(lbl, stg, upd, p) for (lbl, stg, upd, p) in candidates if p.exists()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", required=True, help="Path to extracted legiontd2_2v2 map dir")
    p.add_argument("--runs-dir", required=True, help="Path to ltd2-rl/runs directory")
    p.add_argument("--champion", default="", help="Override champion checkpoint (default: Phase 2 u=300)")
    p.add_argument("--out-dir", default="results/exp0_worker_ceiling")
    p.add_argument("--traj-games", type=int, default=16, help="2v2 games per checkpoint in Part A")
    p.add_argument("--cal-games", type=int, default=16, help="2v2 games per opponent in Part B")
    p.add_argument("--cf-games", type=int, default=32, help="Collector games per opponent in Part C")
    p.add_argument("--cf-states", type=int, default=48, help="Matched ceiling states per opponent in Part C")
    p.add_argument("--opponents", default="selfplay,platinum,diamond,expert")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=20000)
    args = p.parse_args()

    t_start = time.perf_counter()
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opponents = [x.strip().lower() for x in args.opponents.split(",") if x.strip()]

    champ_path = (
        Path(args.champion)
        if args.champion
        else runs_dir / "ppo_2v2_v2plus_diamond_push/checkpoints/snap_upd_00300.pt"
    )
    if not champ_path.exists():
        raise SystemExit(f"Champion checkpoint not found: {champ_path}")

    # --- Part A: Longitudinal trajectory ---
    print("=== Part A: Longitudinal Worker-Ceiling Trajectory ===")
    traj_records = []
    specs = _default_trajectory_specs(runs_dir)
    for idx, (label, stage, upd, ckpt) in enumerate(specs):
        t0 = time.perf_counter()
        model, _ = load_checkpoint(ckpt, device="cpu")
        pt = run_trajectory_eval(
            model,
            label=label,
            ckpt_path=ckpt.name,
            stage=stage,
            update=upd,
            map_dir=args.map,
            opponent="platinum",
            games=args.traj_games,
            base_seed=args.seed + idx * 100,
            device=args.device,
            num_threads=args.threads,
        )
        traj_records.append(pt)
        w10 = pt.mean_workers_by_wave.get("10", float("nan"))
        w15 = pt.mean_workers_by_wave.get("15", float("nan"))
        pw9 = pt.p_worker_by_bucket.get("w9_10", float("nan"))
        print(
            f"  {label:<10} ({stage:<11}) | WR={100*pt.win_rate:5.1f}% | "
            f"W10={w10:4.2f} W15={w15:4.2f} | P(W|9-10)={100*pw9:4.1f}% | {time.perf_counter()-t0:.1f}s"
        )
        if label == "p2_u300":
            # Also log u=300 self-play trajectory row.
            pt_sp = run_trajectory_eval(
                model,
                label="p2_u300_sp",
                ckpt_path=ckpt.name,
                stage=stage,
                update=upd,
                map_dir=args.map,
                opponent="selfplay",
                games=args.traj_games,
                base_seed=args.seed + 9000,
                device=args.device,
                num_threads=args.threads,
            )
            traj_records.append(pt_sp)

    save_jsonl(out_dir / "trajectory.jsonl", traj_records)

    # Load champion once for Parts B, C, D.
    champ_model, _ = load_checkpoint(champ_path, device="cpu")
    champ_model.eval()

    # --- Part B: Fear calibration ---
    print("\n=== Part B: Fear Calibration (aux_leak_head vs Actual Leaks) ===")
    cal_records = []
    for idx, opp in enumerate(opponents):
        t0 = time.perf_counter()
        recs = collect_leak_calibration(
            champ_model,
            map_dir=args.map,
            opponent=opp,
            games=args.cal_games,
            base_seed=args.seed + 20000 + idx * 1000,
            device=args.device,
            num_threads=args.threads,
        )
        cal_records.extend(recs)
        print(f"  opp={opp:<10} | collected {len(recs):4d} pre-combat wave samples | {time.perf_counter()-t0:.1f}s")
    save_jsonl(out_dir / "leak_calibration.jsonl", cal_records)
    cal_summary = summarize_leak_calibration(cal_records)

    # --- Part C: Counterfactual branching ---
    print("\n=== Part C: Exact Counterfactual Branching (W1 vs B1 vs P1 vs W_econ) ===")
    cf_records = []
    all_collected: list[CollectedDecisionState] = []
    for idx, opp in enumerate(opponents):
        t0 = time.perf_counter()
        states = collect_ceiling_decision_states(
            champ_model,
            map_dir=args.map,
            opponent=opp,
            games=args.cf_games,
            max_states=args.cf_states,
            base_seed=args.seed + 40000 + idx * 1000,
            device=args.device,
            num_threads=args.threads,
        )
        all_collected.extend(states)
        branch_recs = run_counterfactual_branching(
            champ_model,
            states,
            map_dir=args.map,
            device=args.device,
            num_threads=args.threads,
        )
        cf_records.extend(branch_recs)
        sub = summarize_counterfactuals(branch_recs).get("overall", {})
        if sub.get("n", 0) > 0:
            print(
                f"  opp={opp:<10} | N={sub['n']:2d} | dV(W1-B1)={sub['mean_dv_critic_w_minus_b']:+.4f} | "
                f"WR(B1)={100*sub['mc_wr_build']:4.1f}% WR(W1)={100*sub['mc_wr_worker']:4.1f}% "
                f"WR(Econ)={100*sub['mc_wr_econ']:4.1f}% | "
                f"wkrs {sub['mean_end_workers_build']:.1f}->{sub['mean_end_workers_econ']:.1f} | "
                f"{time.perf_counter()-t0:.1f}s"
            )
    save_jsonl(out_dir / "counterfactual_branches.jsonl", cf_records)
    cf_summary = summarize_counterfactuals(cf_records)

    # --- Part D: Synthetic obs[workers] sweep & critic sensitivity ---
    print("\n=== Part D: Synthetic obs[workers] Sweep & Critic Economic Sensitivity ===")
    global_len = _obs_global_len(args.map)
    sweep_points, sensitivities = run_worker_obs_sweep(
        champ_model,
        all_collected,
        global_len=global_len,
        device=args.device,
    )
    save_jsonl(out_dir / "worker_sweep.jsonl", sweep_points)

    summary: dict[str, Any] = {
        "champion_ckpt": champ_path.name,
        "map_dir": Path(args.map).name,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "trajectory": [r.to_dict() for r in traj_records],
        "leak_calibration": cal_summary,
        "counterfactuals": cf_summary,
        "worker_sweep": [p.to_dict() for p in sweep_points],
        "critic_sensitivities": sensitivities,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = render_exp0_markdown(summary)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print(f"\nDone in {summary['elapsed_s']:.1f}s. Report saved to {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
