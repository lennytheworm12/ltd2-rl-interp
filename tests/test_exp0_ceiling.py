"""Unit tests for Experiment 0 summaries, synthetic sweep, and Markdown report rendering."""

from __future__ import annotations

import numpy as np
import torch

from ltd2_rl.action_codec import ActionType

from ltd2_interp.exp0_ceiling import (
    CollectedDecisionState,
    render_exp0_markdown,
    run_worker_obs_sweep,
    summarize_counterfactuals,
    summarize_leak_calibration,
)
from ltd2_interp.ir import (
    CounterfactualBranchRecord,
    LeakCalibrationRecord,
    SubsystemLogitAttribution,
)
from tests.test_hooks_and_ir import _make_tiny_v2_model


def test_leak_calibration_and_counterfactual_summaries_and_render() -> None:
    cal_recs = [
        LeakCalibrationRecord(
            seed=1,
            wave=10,
            phase=0,
            slot=1,
            opponent_kind="platinum",
            workers=9.0,
            fighter_value=1400.0,
            rec_value=1075.0,
            value_ratio=1400.0 / 1075.0,
            pred_own_leak=0.25,
            pred_enemy_leak=0.10,
            actual_own_leak=0.0,
            actual_enemy_leak=0.20,
        ),
        LeakCalibrationRecord(
            seed=2,
            wave=10,
            phase=0,
            slot=2,
            opponent_kind="diamond",
            workers=11.0,
            fighter_value=1000.0,
            rec_value=1075.0,
            value_ratio=1000.0 / 1075.0,
            pred_own_leak=0.40,
            pred_enemy_leak=0.15,
            actual_own_leak=0.30,
            actual_enemy_leak=0.10,
        ),
    ]
    cal_sum = summarize_leak_calibration(cal_recs)
    assert cal_sum["overall"]["n"] == 2
    assert abs(cal_sum["overall"]["bias_own"] - 0.175) < 1e-6

    attr = SubsystemLogitAttribution(
        bias=-0.2,
        trunk=-1.5,
        spatial=-0.3,
        entity=-0.1,
        wave_history=0.1,
        total=-2.0,
        trunk_norm=5.0,
        spatial_norm=2.0,
        entity_norm=1.5,
        wave_history_norm=0.8,
        h_norm=6.0,
    )
    cf_recs = [
        CounterfactualBranchRecord(
            state_id=0,
            seed=10,
            wave=10,
            phase=0,
            slot=1,
            opponent_kind="platinum",
            workers=9.0,
            gold=160.0,
            mythium=80.0,
            income=75.0,
            fighter_value=1350.0,
            rec_value=1075.0,
            value_ratio=1.2558,
            p_train_worker=0.03,
            p_build=0.82,
            p_upgrade=0.10,
            p_pass=0.05,
            logit_worker_minus_build=-2.0,
            chosen_atype=int(ActionType.BUILD),
            v_before=0.20,
            pred_leak_before=0.12,
            v_after_worker=0.18,
            v_after_build=0.21,
            v_after_pass=0.15,
            pred_leak_after_worker=0.22,
            pred_leak_after_build=0.08,
            mc_win_worker=1.0,
            mc_win_build=0.0,
            mc_win_pass=0.0,
            mc_win_econ=1.0,
            next_leak_worker=0.05,
            next_leak_build=0.0,
            next_leak_pass=0.15,
            end_workers_worker=10.0,
            end_workers_build=9.0,
            end_workers_econ=13.0,
            end_wave_worker=15,
            end_wave_build=14,
            end_wave_econ=15,
            attrib_worker_vs_build=attr,
        )
    ]
    cf_sum = summarize_counterfactuals(cf_recs)
    assert cf_sum["overall"]["n"] == 1
    assert abs(cf_sum["overall"]["mean_dv_critic_w_minus_b"] - (-0.03)) < 1e-6
    assert abs(cf_sum["overall"]["mean_dwr_econ_minus_b"] - 1.0) < 1e-6

    md = render_exp0_markdown(
        {
            "champion_ckpt": "snap_upd_00300.pt",
            "map_dir": "legiontd2_2v2",
            "trajectory": [],
            "leak_calibration": cal_sum,
            "counterfactuals": cf_sum,
            "worker_sweep": [],
            "critic_sensitivities": {"dv_plus1_worker": 0.012},
        }
    )
    assert "Experiment 0" in md
    assert "platinum" in md
    assert "dv_plus1_worker" in md


def test_worker_obs_sweep_on_tiny_model() -> None:
    model, obs, extras = _make_tiny_v2_model(seed=21)
    bsz = obs.shape[0]
    at_mask = np.zeros((bsz, model.cfg.num_action_types), dtype=bool)
    at_mask[:, int(ActionType.PASS)] = True
    at_mask[:, int(ActionType.BUILD)] = True
    at_mask[:, int(ActionType.TRAIN_WORKER)] = True

    states = [
        CollectedDecisionState(
            state_id=i,
            seed=100 + i,
            wave=10,
            phase=0,
            slot=1,
            opponent_kind="platinum",
            policy_is_west=True,
            snapshot=None,
            obs=obs[i].numpy(),
            extras={k: v[i].numpy() for k, v in extras.items()},
            masks={"action_types": at_mask[i]},
        )
        for i in range(bsz)
    ]
    pts, sens = run_worker_obs_sweep(
        model, states, global_len=56, worker_grid=(4, 9, 14), device="cpu"
    )
    assert [p.target_workers for p in pts] == [4, 9, 14]
    # Non-trunk streams do not read obs[workers] so their contributions must be invariant across sweep.
    assert abs(pts[0].mean_attrib_spatial - pts[2].mean_attrib_spatial) < 1e-5
    assert abs(pts[0].mean_attrib_entity - pts[2].mean_attrib_entity) < 1e-5
    assert abs(pts[0].mean_attrib_history - pts[2].mean_attrib_history) < 1e-5
    assert "dv_plus1_worker" in sens
    assert "dv_plus50_gold_to_worker_trade" in sens
