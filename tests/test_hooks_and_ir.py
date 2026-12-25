"""Hermetic unit tests for IR invariants, exact additive decomposition, and causal steering hooks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ltd2_rl.action_codec import ActionType
from ltd2_rl.model import Ltd2ActorCritic, PolicyConfig

from ltd2_interp.hooks import (
    SteeringContext,
    attribute_action_type_diff,
    decompose_forward,
    sample_orthogonal_controls,
)
from ltd2_interp.ir import (
    SELF_WORKERS_IDX,
    SubsystemLogitAttribution,
    WorkerSweepPoint,
    extract_self_scalars,
    load_jsonl,
    save_jsonl,
)


def _make_tiny_v2_model(seed: int = 0) -> tuple[Ltd2ActorCritic, torch.Tensor, dict[str, torch.Tensor]]:
    torch.manual_seed(seed)
    grid_rows, grid_cols = 14, 9
    grid_cells = grid_rows * grid_cols
    self_off = 100
    ally_off = self_off + grid_cells * 5 + 20
    e1_off = ally_off + grid_cells * 4 + 20
    e2_off = e1_off + grid_cells * 3 + 20
    obs_dim = e2_off + grid_cells * 3 + 20

    cfg = PolicyConfig(
        obs_dim=obs_dim,
        num_fighters=16,
        num_mercs=8,
        num_variants=4,
        num_spells=4,
        num_king_researches=3,
        num_abilities=4,
        grid_cells=grid_cells,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        hidden_dim=64,
        num_blocks=2,
        use_spatial=True,
        spatial_channels=16,
        self_grid_offset=self_off,
        ally_grid_offset=ally_off,
        enemy1_grid_offset=e1_off,
        enemy2_grid_offset=e2_off,
        arch_version="v2",
        unit_emb_dim=8,
        spatial_blocks=1,
        value_bins=11,
        aux_leak_head=True,
        use_buff_grid=True,
        use_live_combat=True,
        use_wave_history=True,
        use_spatial_tower_head=True,
        use_entity_transformer=True,
        entity_dim=32,
        entity_layers=1,
        entity_heads=4,
        max_entities=16,
    )
    model = Ltd2ActorCritic(cfg).eval()
    bsz = 4
    obs = torch.randn(bsz, obs_dim)
    uid = torch.randint(0, 17, (bsz, 4, grid_rows, grid_cols), dtype=torch.long)
    buff_bits = torch.randint(0, 256, (bsz, 4, grid_rows, grid_cols), dtype=torch.long)
    buff_stacks = torch.rand(bsz, 4, grid_rows, grid_cols) * 5.0
    live_combat = torch.rand(bsz, 4, 4)
    wave_history = torch.randn(bsz, cfg.wave_history_len, cfg.wave_history_dim)
    wave_history[:, :3, -1] = 1.0
    wave_history[:, 3:, -1] = 0.0
    extras = {
        "unit_id_grid": uid,
        "buff_bits": buff_bits,
        "buff_stacks": buff_stacks,
        "live_combat": live_combat,
        "wave_history": wave_history,
    }
    return model, obs, extras


def test_decompose_forward_and_attribution_exact() -> None:
    model, obs, extras = _make_tiny_v2_model(seed=7)
    dec = decompose_forward(model, obs, extras=extras, verify=True, tol=1e-5)
    assert len(dec.block_outputs) == model.cfg.num_blocks
    assert dec.aux_leak_probs is not None
    assert dec.aux_leak_probs.shape == (4, 2)
    assert bool(((dec.aux_leak_probs >= 0.0) & (dec.aux_leak_probs <= 1.0)).all())

    rebuilt = dec.h_trunk + dec.h_spatial + dec.h_entity + dec.h_wave_history
    assert float((rebuilt - dec.h_final).abs().max().item()) < 1e-6

    attribs = attribute_action_type_diff(
        model, dec, int(ActionType.TRAIN_WORKER), int(ActionType.BUILD), verify=True
    )
    assert len(attribs) == 4
    for i, a in enumerate(attribs):
        expected = float(
            dec.at_logits[i, int(ActionType.TRAIN_WORKER)] - dec.at_logits[i, int(ActionType.BUILD)]
        )
        assert abs(a.total - expected) < 1e-5


def test_steering_context_injects_and_cleans_up_on_error() -> None:
    model, obs, extras = _make_tiny_v2_model(seed=13)
    h_base, _ = model.encode_with_spatial(obs, extras=extras)
    direction = torch.randn(model.cfg.hidden_dim)

    with SteeringContext(model, direction, alpha=0.5, norm_scale=False):
        h_steered, _ = model.encode_with_spatial(obs, extras=extras)
        diff = h_steered - h_base
        expected = 0.5 * direction.unsqueeze(0).expand_as(diff)
        assert float((diff - expected).abs().max().item()) < 1e-5

    # Clean restoration after normal exit
    h_after, _ = model.encode_with_spatial(obs, extras=extras)
    assert float((h_after - h_base).abs().max().item()) == 0.0

    # Clean restoration even when exception raised inside block
    with pytest.raises(RuntimeError, match="boom"):
        with SteeringContext(model, direction, alpha=1.0, erase_projection=True):
            raise RuntimeError("boom")
    h_after_err, _ = model.encode_with_spatial(obs, extras=extras)
    assert float((h_after_err - h_base).abs().max().item()) == 0.0


def test_orthogonal_controls_exact_norm_and_orthogonality() -> None:
    d = torch.randn(640) * 3.7
    ctrls = sample_orthogonal_controls(d, n=8, seed=42)
    assert ctrls.shape == (8, 640)
    d_norm = float(d.norm().item())
    ctrl_norms = ctrls.norm(dim=-1)
    assert float((ctrl_norms - d_norm).abs().max().item()) < 1e-4
    cos = (ctrls @ d) / (ctrl_norms * d_norm)
    assert float(cos.abs().max().item()) < 1e-5


def test_ir_jsonl_roundtrip_and_verifier(tmp_path: Path) -> None:
    obs = np.zeros(70, dtype=np.float32)
    obs[0] = 10.0 / 21.0
    obs[1] = 1.0  # Build phase
    obs[56 + SELF_WORKERS_IDX] = 9.0 / 50.0
    sc = extract_self_scalars(obs, global_len=56)
    assert sc["wave"] == 10.0
    assert sc["phase_idx"] == 0.0
    assert abs(sc["workers"] - 9.0) < 1e-4

    pt = WorkerSweepPoint(
        target_workers=9,
        n_states=12,
        mean_p_train_worker=0.05,
        mean_p_build=0.70,
        mean_logit_w_minus_b=-2.5,
        mean_critic_v=0.12,
        mean_pred_own_leak=0.18,
        mean_attrib_bias=-0.1,
        mean_attrib_trunk=-1.9,
        mean_attrib_spatial=-0.3,
        mean_attrib_entity=-0.1,
        mean_attrib_history=-0.1,
    )
    out = tmp_path / "sweep.jsonl"
    save_jsonl(out, [pt])
    loaded = load_jsonl(out, WorkerSweepPoint)
    assert loaded == [pt]

    bad_attr = SubsystemLogitAttribution(
        bias=0.0,
        trunk=1.0,
        spatial=0.0,
        entity=0.0,
        wave_history=0.0,
        total=99.0,  # invariant violation
        trunk_norm=1.0,
        spatial_norm=1.0,
        entity_norm=1.0,
        wave_history_norm=1.0,
        h_norm=1.0,
    )
    with pytest.raises(ValueError, match="additive logit mismatch"):
        bad_attr.verify()
