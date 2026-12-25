"""Hermetic unit tests for Experiment 1 probing and Experiment 2 phase-gated steering."""

from __future__ import annotations

import numpy as np
import torch

from ltd2_interp.exp1_probing import (
    CONCEPT_NAMES,
    ProbeDataset,
    matched_caa_direction,
    render_exp1_markdown,
    train_and_eval_probes,
)
from ltd2_interp.exp2_steering import SteeringArmSpec, render_exp2_markdown, wilson_ci
from ltd2_interp.hooks import SteeringContext
from tests.test_hooks_and_ir import _make_tiny_v2_model


def test_steering_context_phase_only_gates_build_rows() -> None:
    model, obs, extras = _make_tiny_v2_model(seed=11)
    # Set rows 0, 2 to Build (obs[:, 1] = 1) and rows 1, 3 to Combat (obs[:, 2] = 1).
    obs[:, 1:5] = 0.0
    obs[0, 1] = 1.0
    obs[2, 1] = 1.0
    obs[1, 2] = 1.0
    obs[3, 2] = 1.0

    h_base, _ = model.encode_with_spatial(obs, extras=extras)
    d = torch.randn(model.cfg.hidden_dim)

    with SteeringContext(model, d, alpha=0.5, norm_scale=False, phase_only=0):
        h_steered, _ = model.encode_with_spatial(obs, extras=extras)
        diff = h_steered - h_base
        # Build rows (0, 2) must be shifted by 0.5 * d; Combat rows (1, 3) must be untouched!
        assert float((diff[0] - 0.5 * d).abs().max().item()) < 1e-5
        assert float((diff[2] - 0.5 * d).abs().max().item()) < 1e-5
        assert float(diff[1].abs().max().item()) == 0.0
        assert float(diff[3].abs().max().item()) == 0.0


def test_matched_caa_removes_wave_confounding() -> None:
    rng = np.random.RandomState(0)
    # Dimension 0 = pure wave trend; Dimension 1 = true concept signal.
    n = 200
    waves = np.where(np.arange(n) < 100, 3, 12)
    # Make y strongly correlated with wave (80% pos on wave 3, 20% pos on wave 12),
    # while within each wave true signal lives strictly on dim 1.
    y = np.zeros(n, dtype=np.int64)
    y[:80] = 1
    y[100:120] = 1
    x = rng.randn(n, 8) * 0.05
    x[:, 0] += waves * 5.0  # massive wave confounder on dim 0
    x[:, 1] += y * 2.0  # true signal on dim 1

    d_matched = matched_caa_direction(x, y, waves)
    # Wave-matched CAA must isolate dim 1 (~1.0) and cancel the dim 0 wave confounder (~0.0)!
    assert abs(float(d_matched[1])) > 0.99
    assert abs(float(d_matched[0])) < 0.05


def test_train_and_eval_probes_synthetic_disjoint_games() -> None:
    rng = np.random.RandomState(7)
    n_games = 20
    rows_per_game = 10
    n = n_games * rows_per_game
    h_dim = 16

    game_ids = np.repeat(np.arange(n_games, dtype=np.int32), rows_per_game)
    opps = []
    for g in game_ids:
        opps.append(("selfplay", "platinum", "diamond", "expert")[int(g) % 4])
    waves = np.tile(np.arange(2, 2 + rows_per_game, dtype=np.int32), n_games)

    true_dirs = {c: rng.randn(h_dim).astype(np.float32) for c in CONCEPT_NAMES}
    labels = {}
    valid = {}
    h_final = rng.randn(n, h_dim).astype(np.float32) * 0.3
    for c in CONCEPT_NAMES:
        y = rng.randint(0, 2, size=n).astype(np.int8)
        labels[c] = y
        valid[c] = np.ones(n, dtype=bool)
        h_final += (y[:, None] * 2.0 - 1.0) * true_dirs[c][None, :]

    ds = ProbeDataset(
        site_activations={"block_0": h_final * 0.5, "h_final": h_final},
        surface_features=rng.randn(n, 7).astype(np.float32),
        waves=waves,
        game_ids=game_ids,
        opponents=opps,
        labels=labels,
        valid_masks=valid,
    )
    summary, dirs = train_and_eval_probes(ds)
    assert summary["n_samples"] == n
    for c in CONCEPT_NAMES:
        hf = summary["concepts"][c]["by_site"]["h_final"]
        assert hf["id_probe_auc"] is not None and hf["id_probe_auc"] > 0.90
        assert hf["ood_probe_auc"] is not None and hf["ood_probe_auc"] > 0.90
        assert f"{c}_caa" in dirs
    md1 = render_exp1_markdown(summary)
    assert "Experiment 1" in md1

    lo, hi = wilson_ci(16.0, 32)
    assert 0.30 < lo < 0.50 < hi < 0.70
    arm = SteeringArmSpec("base (0.0)", "zero", 0.0)
    md2 = render_exp2_markdown(
        {
            "champion_ckpt": "snap_upd_00300.pt",
            "games_per_arm": 32,
            "by_opponent": {
                "diamond": [
                    {
                        "arm": {
                            "name": arm.name,
                            "direction_key": arm.direction_key,
                            "alpha": arm.alpha,
                            "norm_scale": True,
                            "phase_only": None,
                            "is_control": True,
                        },
                        "opponent": "diamond",
                        "games": 32,
                        "wins": 20,
                        "losses": 12,
                        "draws": 0,
                        "score_rate": 0.625,
                        "wilson_95_ci": [0.45, 0.77],
                        "avg_wave": 13.0,
                        "mean_workers_by_wave": {"5": 5.5, "8": 8.0, "10": 10.5, "15": 14.0},
                        "overbuild_w10": 1.35,
                        "mean_leak": 0.10,
                        "p_worker_mid_7_10": 0.08,
                        "click_worker_mid_7_10": 0.05,
                    }
                ]
            },
        }
    )
    assert "Experiment 2" in md2
    assert "diamond" in md2
