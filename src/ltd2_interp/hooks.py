"""Non-mutating activation decomposition, linear attribution, and causal steering hooks.

Exploits `Ltd2ActorCritic`'s exact additive residual architecture:
    h = h_trunk + h_spatial + h_entity + h_wave_history
so both mechanistic attribution and causal activation interventions are exact,
verifiable, and leak-free on teardown.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from ltd2_rl.model import Ltd2ActorCritic, _SpatialBoardEncoderV2

from ltd2_interp.ir import SubsystemLogitAttribution


@dataclass(frozen=True)
class DecomposedForward:
    """Exact decomposition of one forward pass through `Ltd2ActorCritic`."""

    after_input_proj: torch.Tensor
    block_outputs: tuple[torch.Tensor, ...]
    h_trunk: torch.Tensor
    h_spatial: torch.Tensor
    h_entity: torch.Tensor
    h_wave_history: torch.Tensor
    h_final: torch.Tensor
    cell_feats: torch.Tensor | None
    at_logits: torch.Tensor
    value_raw: torch.Tensor
    value_scalar: torch.Tensor
    aux_leak_logits: torch.Tensor | None
    aux_leak_probs: torch.Tensor | None


@torch.no_grad()
def decompose_forward(
    model: Ltd2ActorCritic,
    obs: torch.Tensor,
    extras: dict[str, torch.Tensor] | None = None,
    unit_id_grid: torch.Tensor | None = None,
    verify: bool = True,
    tol: float = 1e-3,
) -> DecomposedForward:
    """Runs `model` without mutation and captures every intermediate stream & head output."""
    bsz = obs.shape[0]
    device = obs.device

    x = model.input_proj(obs)
    after_input_proj = x
    block_outs: list[torch.Tensor] = []
    for blk in model.blocks:
        x = blk(x)
        block_outs.append(x)
    h_trunk = F.silu(model.final_norm(x))

    uid = (
        extras.get("unit_id_grid")
        if (extras is not None and unit_id_grid is None)
        else unit_id_grid
    )
    buff_bits = extras.get("buff_bits") if extras is not None else None
    buff_stacks = extras.get("buff_stacks") if extras is not None else None
    live_combat = extras.get("live_combat") if extras is not None else None
    wave_history = extras.get("wave_history") if extras is not None else None

    zeros_h = torch.zeros_like(h_trunk)
    h_spatial = zeros_h
    h_entity = zeros_h
    h_wave_history = zeros_h
    cell_feats: torch.Tensor | None = None

    if model.spatial_encoder is not None:
        if isinstance(model.spatial_encoder, _SpatialBoardEncoderV2):
            need_ent = model.entity_encoder is not None
            out_sp = model.spatial_encoder(
                obs,
                unit_id_grid=uid,
                buff_bits=buff_bits,
                buff_stacks=buff_stacks,
                live_combat=live_combat,
                return_entity_inputs=need_ent,
            )
            if need_ent:
                h_spatial, cell_feats, cont, resolved_uid, uemb, buff_feats = out_sp
                assert model.entity_encoder is not None
                h_entity = model.entity_encoder(cont, resolved_uid, uemb, buff_feats)
            else:
                h_spatial, cell_feats = out_sp
        else:
            h_spatial, cell_feats = model.spatial_encoder(obs)

    if model.wave_history_encoder is not None:
        h_wave_history = model.wave_history_encoder(
            wave_history, bsz=bsz, device=device, dtype=h_trunk.dtype
        )

    h_final = h_trunk + h_spatial + h_entity + h_wave_history

    if verify:
        ref_h, _ = model.encode_with_spatial(obs, unit_id_grid=unit_id_grid, extras=extras)
        max_err = float((h_final.float() - ref_h.float()).abs().max().item())
        if max_err > tol:
            raise AssertionError(
                f"decompose_forward diverged from encode_with_spatial: max_err={max_err:.6e} > {tol}"
            )

    at_logits = model.action_type_head(h_final).float()
    value_raw = model.value_head(h_final).float()
    value_scalar = model.value_logits_to_scalar(value_raw)
    if model.aux_leak_head is not None:
        aux_leak_logits = model.aux_leak_head(h_final).float()
        aux_leak_probs = torch.sigmoid(aux_leak_logits)
    else:
        aux_leak_logits = None
        aux_leak_probs = None

    return DecomposedForward(
        after_input_proj=after_input_proj,
        block_outputs=tuple(block_outs),
        h_trunk=h_trunk,
        h_spatial=h_spatial,
        h_entity=h_entity,
        h_wave_history=h_wave_history,
        h_final=h_final,
        cell_feats=cell_feats,
        at_logits=at_logits,
        value_raw=value_raw,
        value_scalar=value_scalar,
        aux_leak_logits=aux_leak_logits,
        aux_leak_probs=aux_leak_probs,
    )


@torch.no_grad()
def attribute_action_type_diff(
    model: Ltd2ActorCritic,
    decomposed: DecomposedForward,
    pos_atype: int,
    neg_atype: int,
    verify: bool = True,
) -> list[SubsystemLogitAttribution]:
    """Exact linear attribution of `(at_logits[:, pos] - at_logits[:, neg])` across the 4 streams."""
    w = model.action_type_head.weight.float()  # (num_at, H)
    b = model.action_type_head.bias.float()  # (num_at,)
    w_diff = w[pos_atype] - w[neg_atype]  # (H,)
    b_diff = float((b[pos_atype] - b[neg_atype]).item())

    c_trunk = (decomposed.h_trunk.float() @ w_diff).cpu().tolist()
    c_spatial = (decomposed.h_spatial.float() @ w_diff).cpu().tolist()
    c_entity = (decomposed.h_entity.float() @ w_diff).cpu().tolist()
    c_hist = (decomposed.h_wave_history.float() @ w_diff).cpu().tolist()
    totals = (decomposed.at_logits[:, pos_atype] - decomposed.at_logits[:, neg_atype]).cpu().tolist()

    n_trunk = decomposed.h_trunk.float().norm(dim=-1).cpu().tolist()
    n_spatial = decomposed.h_spatial.float().norm(dim=-1).cpu().tolist()
    n_entity = decomposed.h_entity.float().norm(dim=-1).cpu().tolist()
    n_hist = decomposed.h_wave_history.float().norm(dim=-1).cpu().tolist()
    n_h = decomposed.h_final.float().norm(dim=-1).cpu().tolist()

    out: list[SubsystemLogitAttribution] = []
    for i in range(len(totals)):
        rec = SubsystemLogitAttribution(
            bias=b_diff,
            trunk=float(c_trunk[i]),
            spatial=float(c_spatial[i]),
            entity=float(c_entity[i]),
            wave_history=float(c_hist[i]),
            total=float(totals[i]),
            trunk_norm=float(n_trunk[i]),
            spatial_norm=float(n_spatial[i]),
            entity_norm=float(n_entity[i]),
            wave_history_norm=float(n_hist[i]),
            h_norm=float(n_h[i]),
        )
        if verify:
            rec.verify()
        out.append(rec)
    return out


def sample_orthogonal_controls(
    direction: torch.Tensor,
    n: int,
    seed: int = 0,
) -> torch.Tensor:
    """Samples `n` deterministic random vectors orthogonal to `direction` with matched L2 norm."""
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    d_vec = direction.detach().float().reshape(-1)
    dim = d_vec.shape[0]
    norm = float(d_vec.norm().item())
    if norm <= 1e-12:
        raise ValueError("direction must have non-zero norm")
    unit_d = d_vec / norm

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    raw = torch.randn((n, dim), generator=gen, dtype=torch.float32)
    raw = raw.to(device=d_vec.device)
    proj = (raw @ unit_d).unsqueeze(-1) * unit_d.unsqueeze(0)
    orth = raw - proj
    orth_norms = orth.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return (orth / orth_norms) * norm


HOOK_SITES: tuple[str, ...] = (
    "after_input_proj",
    "block_0",
    "block_1",
    "block_2",
    "block_3",
    "block_4",
    "h_trunk",
    "h_spatial",
    "h_entity",
    "h_wave_history",
    "h_final",
)


def extract_site_activations(decomposed: DecomposedForward) -> dict[str, torch.Tensor]:
    """Returns a flat `{site_name: (B, H) float32 tensor}` view of all residual hook sites."""
    out: dict[str, torch.Tensor] = {
        "after_input_proj": decomposed.after_input_proj.float(),
    }
    for i, blk in enumerate(decomposed.block_outputs):
        out[f"block_{i}"] = blk.float()
    out["h_trunk"] = decomposed.h_trunk.float()
    out["h_spatial"] = decomposed.h_spatial.float()
    out["h_entity"] = decomposed.h_entity.float()
    out["h_wave_history"] = decomposed.h_wave_history.float()
    out["h_final"] = decomposed.h_final.float()
    return out


class SteeringContext:
    """Context manager injecting an additive steering vector into `model`'s 640-d residual `h`.

    Wraps `model.encode_with_spatial` cleanly and unconditionally restores the original method
    on exit so zero hooks or wrapper state can leak across experiments.
    """

    def __init__(
        self,
        model: Ltd2ActorCritic,
        direction: torch.Tensor,
        alpha: float = 1.0,
        norm_scale: bool = False,
        erase_projection: bool = False,
        phase_only: int | None = None,
    ) -> None:
        self.model = model
        self.direction = direction.detach().float().reshape(-1)
        if self.direction.shape[0] != model.cfg.hidden_dim:
            raise ValueError(
                f"direction dim {self.direction.shape[0]} != hidden_dim {model.cfg.hidden_dim}"
            )
        self.alpha = float(alpha)
        self.norm_scale = bool(norm_scale)
        self.erase_projection = bool(erase_projection)
        self.phase_only = phase_only
        self._orig_encode: Any = None
        self._active = False

    def __enter__(self) -> "SteeringContext":
        if self._active:
            raise RuntimeError("SteeringContext is already active")
        self._orig_encode = self.model.encode_with_spatial
        orig = self._orig_encode
        d_raw = self.direction
        d_norm = float(d_raw.norm().item())
        d_unit = (d_raw / max(d_norm, 1e-12)) if d_norm > 0 else d_raw
        alpha = self.alpha
        norm_scale = self.norm_scale
        erase_projection = self.erase_projection
        phase_only = self.phase_only

        def _steered_encode(
            obs: torch.Tensor,
            unit_id_grid: torch.Tensor | None = None,
            extras: dict[str, torch.Tensor] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            h, cell_feats = orig(obs, unit_id_grid=unit_id_grid, extras=extras)
            h_f = h.float()
            vec = d_raw.to(device=h.device, dtype=torch.float32)
            unit = d_unit.to(device=h.device, dtype=torch.float32)
            if phase_only is not None:
                # obs[:, 1:5] is one-hot [Build=0, Combat=1, Intermission=2, Over=3].
                row_gate = (obs[:, 1 + int(phase_only)] > 0.5).to(dtype=torch.float32).unsqueeze(-1)
            else:
                row_gate = None

            delta = torch.zeros_like(h_f)
            if erase_projection and d_norm > 1e-12:
                proj = (h_f @ unit).unsqueeze(-1) * unit.unsqueeze(0)
                delta = delta - proj
            if alpha != 0.0:
                if norm_scale and d_norm > 1e-12:
                    scale = h_f.norm(dim=-1, keepdim=True)
                    delta = delta + alpha * scale * unit.unsqueeze(0)
                else:
                    delta = delta + alpha * vec.unsqueeze(0)
            if row_gate is not None:
                delta = delta * row_gate
            return (h_f + delta).to(dtype=h.dtype), cell_feats

        self.model.encode_with_spatial = _steered_encode  # type: ignore[method-assign]
        self._active = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._active and self._orig_encode is not None:
            self.model.encode_with_spatial = self._orig_encode  # type: ignore[method-assign]
            self._orig_encode = None
            self._active = False
