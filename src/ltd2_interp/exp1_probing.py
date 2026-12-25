"""Experiment 1: Emergent strategic concept probing across ResBlocks and additive streams.

Probes five human strategic abstractions inside a frozen `Ltd2ActorCritic` using strictly
fair-play internal activations paired with future and fog-of-war-hidden simulator ground truth:
  1. Greed             — future economic investment (trains >=1 worker this wave, and >=2 over 2 waves)
  2. Fear              — ground-truth own wave leak (>5% vs 0% hold)
  3. Aggression        — active offensive mercenary send this wave vs saving mythium
  4. Opponent Modeling — hidden enemy worker count above wave-matched median (strict fog of war!)
  5. Planning          — future economic advantage (own income > enemy income 3 waves ahead)

Controls:
  - Strict game-seed grouping (no state from a test game ever enters probe training)
  - Cross-opponent OOD generalization (train on {selfplay, platinum} -> eval on {diamond, expert})
  - Surface-scalar baseline (`[wave, gold, mythium, workers, income, value, value_ratio]`)
  - Wave-matched CAA directions (eliminates trivial wave-number confounding)
  - Pairwise concept cosine geometry matrix at `h_final`
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch

from ltd2_rl.action_codec import ActionType
from ltd2_rl.model import (
    V2_EXTRA_KEYS,
    LazyMaskProvider,
    Ltd2ActorCritic,
    v2_extras_np_to_torch,
)

from ltd2_interp.exp0_ceiling import (
    ENEMY_TARGET_2V2,
    OPPONENT_BONUS_INCOME,
    PHASE_BUILD,
    _amp_context,
    _make_vec_env,
    _obs_global_len,
    select_device,
)
from ltd2_interp.hooks import decompose_forward, extract_site_activations
from ltd2_interp.ir import extract_self_scalars, load_wave_recommended_values

CONCEPT_NAMES: tuple[str, ...] = (
    "greed_wave",
    "greed_horizon",
    "fear_leak",
    "aggression_send",
    "opp_hidden_econ",
    "planning_adv",
)


@dataclass
class ProbeDataset:
    """In-memory activation & ground-truth dataset for Experiment 1 probing."""

    site_activations: dict[str, np.ndarray]  # site -> (N, H) float32
    surface_features: np.ndarray  # (N, 7) float32: [wave, gold, mythium, workers, income, value, val_ratio]
    waves: np.ndarray  # (N,) int32
    game_ids: np.ndarray  # (N,) int32 (globally unique per match)
    opponents: list[str]  # len N
    labels: dict[str, np.ndarray]  # concept -> (N,) int8 (-1 = invalid/excluded, 0 = neg, 1 = pos)
    valid_masks: dict[str, np.ndarray]  # concept -> (N,) bool

    @property
    def n_samples(self) -> int:
        return int(self.waves.shape[0])


def matched_caa_direction(
    x: np.ndarray,
    y: np.ndarray,
    waves: np.ndarray,
) -> np.ndarray:
    """Computes wave-matched Contrastive Activation Addition (CAA) direction (unit-norm).

    Averages `mean(h | y=1, wave=w) - mean(h | y=0, wave=w)` across all waves that contain
    both positive and negative examples, weighted by `min(n_pos_w, n_neg_w)`. This removes
    trivial wave-number confounding from the extracted steering vector.
    """
    x_f = np.asarray(x, dtype=np.float64)
    y_i = np.asarray(y, dtype=np.int64)
    w_i = np.asarray(waves, dtype=np.int64)
    acc = np.zeros(x_f.shape[1], dtype=np.float64)
    total_w = 0.0
    for w in np.unique(w_i):
        m = w_i == w
        m1 = m & (y_i == 1)
        m0 = m & (y_i == 0)
        n1 = int(m1.sum())
        n0 = int(m0.sum())
        if n1 == 0 or n0 == 0:
            continue
        wt = float(min(n1, n0))
        acc += wt * (x_f[m1].mean(axis=0) - x_f[m0].mean(axis=0))
        total_w += wt
    if total_w <= 0.0:
        # Fallback to global difference if no single wave has both classes.
        m1 = y_i == 1
        m0 = y_i == 0
        if m1.any() and m0.any():
            acc = x_f[m1].mean(axis=0) - x_f[m0].mean(axis=0)
        else:
            return np.zeros(x_f.shape[1], dtype=np.float32)
    norm = float(np.linalg.norm(acc))
    if norm <= 1e-12:
        return np.zeros(x_f.shape[1], dtype=np.float32)
    return (acc / norm).astype(np.float32)


def _safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    if len(y_true) < 4 or len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, scores))


@torch.no_grad()
def collect_probe_dataset(
    model: Ltd2ActorCritic,
    *,
    map_dir: str | Path,
    opponents: tuple[str, ...] = ("selfplay", "platinum", "diamond", "expert"),
    games_per_opponent: int = 20,
    base_seed: int = 55000,
    device: str = "auto",
    temperature: float = 1.0,
    deterministic: bool = False,
    use_amp: bool = True,
    num_threads: int = 8,
    max_steps: int = 15_000,
) -> ProbeDataset:
    """Rolls out `model` across opponents and records 11-site activations + future/hidden labels.

    Uses mild stochastic policy sampling (`deterministic=False, temperature=1.0`) by default so
    `u=300` naturally visits both positive and negative strategic behaviors (worker pushes,
    saves vs sends, leaks vs holds) on-policy without altering weights.
    """
    dev = select_device(device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    model = model.to(dev).eval()
    rec_values = load_wave_recommended_values(map_dir)
    global_len = _obs_global_len(map_dir)
    amp_ctx = _amp_context(dev, use_amp)
    obs_dt = torch.bfloat16 if (use_amp and dev.type == "cuda") else torch.float32

    all_rows: list[dict[str, Any]] = []
    next_game_id = 0

    for opp_idx, opp in enumerate(opponents):
        bonus = OPPONENT_BONUS_INCOME[opp]
        sides: list[tuple[int, np.ndarray, int, bool]]
        if opp == "selfplay":
            sides = [(games_per_opponent, np.ones(games_per_opponent, dtype=bool), base_seed + opp_idx * 1000, True)]
        elif bonus == 0:
            nw = (games_per_opponent + 1) // 2
            pw = np.array([i < nw for i in range(games_per_opponent)], dtype=bool)
            sides = [(games_per_opponent, pw, base_seed + opp_idx * 1000, True)]
        else:
            nw = (games_per_opponent + 1) // 2
            ne = games_per_opponent - nw
            sides = []
            if nw > 0:
                sides.append((nw, np.ones(nw, dtype=bool), base_seed + opp_idx * 1000, True))
            if ne > 0:
                sides.append((ne, np.zeros(ne, dtype=bool), base_seed + opp_idx * 1000 + nw, False))

        for n_games, policy_west_arr, side_seed, env_pol_west in sides:
            vec = _make_vec_env(
                map_dir,
                num_envs=n_games,
                base_seed=side_seed,
                opponent=opp,
                policy_is_west=env_pol_west,
                half_tile=model.cfg.half_tile,
                num_threads=num_threads,
            )
            state = vec.reset_all()
            done_flags = np.zeros(n_games, dtype=bool)
            last_seen_wave = np.zeros(n_games, dtype=np.int32)
            env_game_ids = [next_game_id + i for i in range(n_games)]
            next_game_id += n_games

            # Per-match trajectory tables for exact future & hidden ground-truth labeling.
            # (ei, wave, slot) -> {"workers_end": ..., "income_end": ..., "workers_trained": ..., "mercs_hired": ..., "myth_had": ...}
            slot_wave_truth: dict[tuple[int, int, int], dict[str, float]] = {}
            wave_leaks_truth: dict[tuple[int, int, int], float] = {}
            captured_keys: set[tuple[int, int, int]] = set()
            pending_samples: list[dict[str, Any]] = []

            step = 0
            while not bool(done_flags.all()) and step < max_steps:
                obs_np = state["obs"]
                slots = state["current_slots"]
                waves = state["waves"]
                phases = state["phases"]
                at_masks_np = state["action_types"]

                active = ~done_flags
                if opp == "selfplay":
                    pol_turn = active
                    opp_turn = np.zeros(n_games, dtype=bool)
                else:
                    slot_west = slots <= 4
                    pol_turn = active & (slot_west == policy_west_arr)
                    opp_turn = active & (slot_west != policy_west_arr)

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
                            temperature=temperature,
                            extras=extras_t,
                        )
                    act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
                    at_np[pos_p] = act_cpu[:, 0].astype(np.uint8)
                    a0_np[pos_p] = act_cpu[:, 1].astype(np.int32)
                    a1_np[pos_p] = act_cpu[:, 2].astype(np.int32)

                    # Capture 1 clean Build-phase decision per (env, wave, slot) where wave >= 2.
                    cap_local: list[int] = []
                    for li, env_i in enumerate(pos_p):
                        ei = int(env_i)
                        w = int(waves[ei])
                        ph = int(phases[ei])
                        sl = int(slots[ei])
                        if ph == PHASE_BUILD and 2 <= w <= 16:
                            key = (ei, w, sl)
                            if key not in captured_keys and bool(
                                at_masks_np[ei, int(ActionType.TRAIN_WORKER)]
                                or at_masks_np[ei, int(ActionType.BUILD)]
                                or at_masks_np[ei, int(ActionType.UPGRADE)]
                            ):
                                captured_keys.add(key)
                                cap_local.append(li)

                    if cap_local:
                        cap_env_idx = pos_p[cap_local]
                        cap_obs_t = torch.from_numpy(
                            np.ascontiguousarray(obs_np[cap_env_idx])
                        ).to(device=dev, dtype=torch.float32)
                        cap_ext_t = v2_extras_np_to_torch(
                            {k: state[k][cap_env_idx] for k in V2_EXTRA_KEYS if k in state}, dev
                        )
                        dec = decompose_forward(model, cap_obs_t, extras=cap_ext_t, verify=False)
                        sites = {
                            k: v.cpu().numpy() for k, v in extract_site_activations(dec).items()
                        }
                        for j, ei_raw in enumerate(cap_env_idx):
                            ei = int(ei_raw)
                            w = int(waves[ei])
                            sl = int(slots[ei])
                            sc = extract_self_scalars(obs_np[ei], global_len=global_len)
                            rv = float(rec_values.get(w, 1000))
                            surf = np.array(
                                [
                                    float(w),
                                    sc["gold"],
                                    sc["mythium"],
                                    sc["workers"],
                                    sc["income"],
                                    sc["fighter_value"],
                                    sc["fighter_value"] / max(1.0, rv),
                                ],
                                dtype=np.float32,
                            )
                            pending_samples.append(
                                {
                                    "ei": ei,
                                    "game_id": env_game_ids[ei],
                                    "opponent": opp,
                                    "wave": w,
                                    "slot": sl,
                                    "workers_at_cap": sc["workers"],
                                    "myth_at_cap": sc["mythium"],
                                    "can_worker": bool(at_masks_np[ei, int(ActionType.TRAIN_WORKER)]),
                                    "surface": surf,
                                    "sites": {k: v[j] for k, v in sites.items()},
                                }
                            )

                if opp_turn.any():
                    p_at, p_a0, p_a1 = vec.platinum_actions()
                    pos_o = np.flatnonzero(opp_turn)
                    at_np[pos_o] = p_at[pos_o]
                    a0_np[pos_o] = p_a0[pos_o]
                    a1_np[pos_o] = p_a1[pos_o]

                # Update ground-truth per-(env, wave, slot) economic & action telemetry for ALL 4 slots.
                for ei in np.flatnonzero(active):
                    ei_i = int(ei)
                    w = int(waves[ei_i])
                    sl = int(slots[ei_i])
                    ch = int(at_np[ei_i])
                    sc = extract_self_scalars(obs_np[ei_i], global_len=global_len)
                    st_rec = slot_wave_truth.setdefault(
                        (ei_i, w, sl),
                        {
                            "workers_end": sc["workers"],
                            "income_end": sc["income"],
                            "workers_trained": 0.0,
                            "mercs_hired": 0.0,
                            "max_mythium": sc["mythium"],
                            "had_merc_legal": 0.0,
                        },
                    )
                    st_rec["workers_end"] = max(st_rec["workers_end"], sc["workers"])
                    st_rec["income_end"] = max(st_rec["income_end"], sc["income"])
                    st_rec["max_mythium"] = max(st_rec["max_mythium"], sc["mythium"])
                    if bool(at_masks_np[ei_i, int(ActionType.HIRE_MERC)]):
                        st_rec["had_merc_legal"] = 1.0
                    if ch == int(ActionType.TRAIN_WORKER):
                        st_rec["workers_trained"] += 1.0
                    elif ch == int(ActionType.HIRE_MERC):
                        st_rec["mercs_hired"] += 1.0

                state = vec.step_all(at_np, a0_np, a1_np)
                cw_arr = state.get("last_completed_waves")
                wl_arr = state.get("last_wave_leaks")
                if cw_arr is not None and wl_arr is not None:
                    for ei in range(n_games):
                        cw = int(cw_arr[ei])
                        if cw > int(last_seen_wave[ei]):
                            last_seen_wave[ei] = cw
                            for sl in (1, 2, 5, 6):
                                lk = float(wl_arr[ei, sl])
                                if lk >= 0.0:
                                    wave_leaks_truth[(ei, cw, sl)] = min(1.0, max(0.0, lk))

                done_flags |= state["dones"]
                step += 1

            # Resolve future & hidden labels for every captured decision in this batch.
            for smp in pending_samples:
                ei = int(smp["ei"])
                w = int(smp["wave"])
                sl = int(smp["slot"])
                esl = ENEMY_TARGET_2V2[sl]
                own_cur = slot_wave_truth.get((ei, w, sl))
                own_w2 = slot_wave_truth.get((ei, w + 2, sl))
                own_w3 = slot_wave_truth.get((ei, w + 3, sl))
                en_cur = slot_wave_truth.get((ei, w, esl))
                en_w3 = slot_wave_truth.get((ei, w + 3, esl))
                own_lk = wave_leaks_truth.get((ei, w, sl))

                smp["y_greed_wave"] = (
                    (1 if own_cur["workers_trained"] >= 1.0 else 0)
                    if (own_cur is not None and smp["can_worker"])
                    else -1
                )
                smp["y_greed_horizon"] = (
                    (1 if (own_w2["workers_end"] - smp["workers_at_cap"]) >= 2.0 else 0)
                    if own_w2 is not None
                    else -1
                )
                if own_lk is None:
                    smp["y_fear_leak"] = -1
                elif own_lk > 0.05:
                    smp["y_fear_leak"] = 1
                elif own_lk <= 1e-6:
                    smp["y_fear_leak"] = 0
                else:
                    smp["y_fear_leak"] = -1  # ambiguous tiny 1–5% leak excluded for clean boundary

                if own_cur is not None and (own_cur["had_merc_legal"] > 0.5 or own_cur["max_mythium"] >= 40.0):
                    smp["y_aggression_send"] = 1 if own_cur["mercs_hired"] >= 1.0 else 0
                else:
                    smp["y_aggression_send"] = -1

                smp["enemy_workers_hidden"] = en_cur["workers_end"] if en_cur is not None else -1.0
                if own_w3 is not None and en_w3 is not None:
                    smp["y_planning_adv"] = 1 if own_w3["income_end"] > en_w3["income_end"] else 0
                else:
                    smp["y_planning_adv"] = -1

                all_rows.append(smp)

    if not all_rows:
        raise RuntimeError("collect_probe_dataset collected 0 samples")

    # Compute wave-matched binary hidden-enemy-economy label (`enemy_workers > median_at_wave(w)`).
    waves_arr = np.array([int(r["wave"]) for r in all_rows], dtype=np.int32)
    en_w_arr = np.array([float(r["enemy_workers_hidden"]) for r in all_rows], dtype=np.float32)
    y_opp_hidden = np.full(len(all_rows), -1, dtype=np.int8)
    for w in np.unique(waves_arr):
        m = (waves_arr == w) & (en_w_arr >= 0.0)
        if int(m.sum()) < 10:
            continue
        med = float(np.median(en_w_arr[m]))
        hi = m & (en_w_arr > med + 0.25)
        lo = m & (en_w_arr < med - 0.25)
        y_opp_hidden[hi] = 1
        y_opp_hidden[lo] = 0

    site_names = list(all_rows[0]["sites"].keys())
    site_acts = {
        s: np.stack([r["sites"][s] for r in all_rows], axis=0).astype(np.float32)
        for s in site_names
    }
    surface = np.stack([r["surface"] for r in all_rows], axis=0).astype(np.float32)
    game_ids = np.array([int(r["game_id"]) for r in all_rows], dtype=np.int32)
    opps_list = [str(r["opponent"]) for r in all_rows]

    labels: dict[str, np.ndarray] = {
        "greed_wave": np.array([int(r["y_greed_wave"]) for r in all_rows], dtype=np.int8),
        "greed_horizon": np.array([int(r["y_greed_horizon"]) for r in all_rows], dtype=np.int8),
        "fear_leak": np.array([int(r["y_fear_leak"]) for r in all_rows], dtype=np.int8),
        "aggression_send": np.array([int(r["y_aggression_send"]) for r in all_rows], dtype=np.int8),
        "opp_hidden_econ": y_opp_hidden,
        "planning_adv": np.array([int(r["y_planning_adv"]) for r in all_rows], dtype=np.int8),
    }
    valid_masks = {k: (v >= 0) for k, v in labels.items()}
    return ProbeDataset(
        site_activations=site_acts,
        surface_features=surface,
        waves=waves_arr,
        game_ids=game_ids,
        opponents=opps_list,
        labels=labels,
        valid_masks=valid_masks,
    )


def train_and_eval_probes(
    dataset: ProbeDataset,
    *,
    c_reg: float = 0.1,
    id_test_frac: float = 0.30,
    ood_train_opps: tuple[str, ...] = ("selfplay", "platinum"),
    ood_test_opps: tuple[str, ...] = ("diamond", "expert"),
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Trains linear probes + wave-matched CAA across all hook sites with ID, OOD, and surface controls."""
    rng = np.random.RandomState(seed)
    unique_games = np.unique(dataset.game_ids)
    # Stratified game split per opponent so train/test both cover every opponent tier.
    test_games: set[int] = set()
    opp_arr = np.array(dataset.opponents)
    for opp in sorted(set(dataset.opponents)):
        g_opp = np.unique(dataset.game_ids[opp_arr == opp]).copy()
        rng.shuffle(g_opp)
        n_test = max(1, int(round(len(g_opp) * id_test_frac)))
        if len(g_opp) >= 2:
            test_games.update(int(g) for g in g_opp[:n_test])

    id_test_mask = np.array([int(g) in test_games for g in dataset.game_ids], dtype=bool)
    id_train_mask = ~id_test_mask
    ood_train_mask = np.isin(opp_arr, list(ood_train_opps))
    ood_test_mask = np.isin(opp_arr, list(ood_test_opps))

    site_names = list(dataset.site_activations.keys())
    concept_results: dict[str, Any] = {}
    h_final_dirs: dict[str, np.ndarray] = {}

    for concept in CONCEPT_NAMES:
        y_all = dataset.labels[concept]
        v_all = dataset.valid_masks[concept]

        tr_id = v_all & id_train_mask
        te_id = v_all & id_test_mask
        tr_ood = v_all & ood_train_mask
        te_ood = v_all & ood_test_mask

        # Surface-scalar baseline (raw HUD scalars only).
        def _fit_eval_lr(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray) -> tuple[float | None, np.ndarray | None]:
            if len(y_tr) < 10 or len(np.unique(y_tr)) < 2 or len(y_te) < 4 or len(np.unique(y_te)) < 2:
                return None, None
            scaler = StandardScaler()
            x_tr_s = scaler.fit_transform(x_tr)
            x_te_s = scaler.transform(x_te)
            clf = LogisticRegression(C=c_reg, max_iter=1000, solver="lbfgs")
            clf.fit(x_tr_s, y_tr)
            probs = clf.predict_proba(x_te_s)[:, 1]
            # Un-standardize linear weight back into raw activation space.
            w_raw = clf.coef_[0] / np.where(scaler.scale_ > 1e-8, scaler.scale_, 1.0)
            wn = float(np.linalg.norm(w_raw))
            w_unit = (w_raw / max(wn, 1e-12)).astype(np.float32)
            return _safe_auc(y_te, probs), w_unit

        surf_id_auc, _ = _fit_eval_lr(
            dataset.surface_features[tr_id], y_all[tr_id],
            dataset.surface_features[te_id], y_all[te_id],
        )
        surf_ood_auc, _ = _fit_eval_lr(
            dataset.surface_features[tr_ood], y_all[tr_ood],
            dataset.surface_features[te_ood], y_all[te_ood],
        )

        by_site: dict[str, Any] = {}
        for site in site_names:
            x_site = dataset.site_activations[site]
            id_probe_auc, w_id = _fit_eval_lr(x_site[tr_id], y_all[tr_id], x_site[te_id], y_all[te_id])
            ood_probe_auc, _ = _fit_eval_lr(x_site[tr_ood], y_all[tr_ood], x_site[te_ood], y_all[te_ood])

            caa_id_dir = matched_caa_direction(x_site[tr_id], y_all[tr_id], dataset.waves[tr_id])
            caa_id_auc = _safe_auc(y_all[te_id], x_site[te_id] @ caa_id_dir) if np.linalg.norm(caa_id_dir) > 0 else None

            caa_ood_dir = matched_caa_direction(x_site[tr_ood], y_all[tr_ood], dataset.waves[tr_ood])
            caa_ood_auc = _safe_auc(y_all[te_ood], x_site[te_ood] @ caa_ood_dir) if np.linalg.norm(caa_ood_dir) > 0 else None

            by_site[site] = {
                "id_probe_auc": id_probe_auc,
                "id_caa_auc": caa_id_auc,
                "ood_probe_auc": ood_probe_auc,
                "ood_caa_auc": caa_ood_auc,
            }
            if site == "h_final":
                if w_id is not None:
                    h_final_dirs[f"{concept}_probe"] = w_id
                if float(np.linalg.norm(caa_id_dir)) > 0.0:
                    h_final_dirs[f"{concept}_caa"] = caa_id_dir

        concept_results[concept] = {
            "n_valid": int(v_all.sum()),
            "pos_rate": float(y_all[v_all].mean()) if v_all.any() else 0.0,
            "n_id_train": int(tr_id.sum()),
            "n_id_test": int(te_id.sum()),
            "n_ood_train": int(tr_ood.sum()),
            "n_ood_test": int(te_ood.sum()),
            "surface_id_auc": surf_id_auc,
            "surface_ood_auc": surf_ood_auc,
            "by_site": by_site,
        }

    # Concept geometry cosine matrix at `h_final` for both probe weights and wave-matched CAA vectors.
    def _cos_matrix(suffix: str) -> dict[str, dict[str, float]]:
        keys = [c for c in CONCEPT_NAMES if f"{c}_{suffix}" in h_final_dirs]
        mat: dict[str, dict[str, float]] = {}
        for a in keys:
            va = h_final_dirs[f"{a}_{suffix}"].astype(np.float64)
            na = max(float(np.linalg.norm(va)), 1e-12)
            mat[a] = {}
            for b in keys:
                vb = h_final_dirs[f"{b}_{suffix}"].astype(np.float64)
                nb = max(float(np.linalg.norm(vb)), 1e-12)
                mat[a][b] = float(np.dot(va, vb) / (na * nb))
        return mat

    summary = {
        "n_samples": dataset.n_samples,
        "n_unique_games": int(len(unique_games)),
        "n_id_test_games": int(len(test_games)),
        "sites": site_names,
        "concepts": concept_results,
        "cosine_matrix_probe_h_final": _cos_matrix("probe"),
        "cosine_matrix_caa_h_final": _cos_matrix("caa"),
    }
    return summary, h_final_dirs


def render_exp1_markdown(summary: dict[str, Any]) -> str:
    """Renders Experiment 1 probing & concept-geometry tables as Markdown."""
    lines = [
        "# Experiment 1: Emergent Strategic Concept Probing (`u=300`)",
        "",
        f"**Total Build-Phase Samples:** `{summary['n_samples']}` across `{summary['n_unique_games']}` disjoint 2v2 games (`{summary['n_id_test_games']}` held-out ID test games).  ",
        "**OOD Split:** Trained strictly on `{selfplay, platinum}` games → evaluated strictly on unseen `{diamond, expert}` games.",
        "",
        "## 1. Summary Table (`h_final` vs Peak Site vs Surface-Scalar Baseline)",
        "",
        "| Concept | N (Pos%) | Surface ID AUROC | `h_final` Probe ID | `h_final` CAA ID | Peak Site (ID Probe) | Surface OOD AUROC | `h_final` Probe OOD | `h_final` CAA OOD |",
        "| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |",
    ]

    def _fmt(v: float | None) -> str:
        return "—" if v is None else f"{v:.3f}"

    for c in CONCEPT_NAMES:
        cr = summary["concepts"][c]
        bs = cr["by_site"]
        hf = bs.get("h_final", {})
        best_site = max(
            bs.items(),
            key=lambda kv: -1.0 if kv[1]["id_probe_auc"] is None else float(kv[1]["id_probe_auc"]),
        )
        lines.append(
            f"| `{c}` | {cr['n_valid']} ({100*cr['pos_rate']:.0f}%) | "
            f"{_fmt(cr['surface_id_auc'])} | **{_fmt(hf.get('id_probe_auc'))}** | {_fmt(hf.get('id_caa_auc'))} | "
            f"`{best_site[0]}` ({_fmt(best_site[1]['id_probe_auc'])}) | "
            f"{_fmt(cr['surface_ood_auc'])} | **{_fmt(hf.get('ood_probe_auc'))}** | {_fmt(hf.get('ood_caa_auc'))} |"
        )

    lines.extend(["", "## 2. Layer-by-Layer & 4-Stream ID Probe AUROC Profile", ""])
    sites = summary["sites"]
    header = "| Concept | " + " | ".join(f"`{s}`" for s in sites) + " |"
    sep = "| :--- | " + " | ".join("---:" for _ in sites) + " |"
    lines.extend([header, sep])
    for c in CONCEPT_NAMES:
        bs = summary["concepts"][c]["by_site"]
        vals = " | ".join(_fmt(bs[s]["id_probe_auc"]) for s in sites)
        lines.append(f"| `{c}` | {vals} |")

    for title, key in (
        ("3. Concept Geometry Cosine Matrix at `h_final` (Wave-Matched CAA)", "cosine_matrix_caa_h_final"),
        ("4. Concept Geometry Cosine Matrix at `h_final` (Linear Probe Weights)", "cosine_matrix_probe_h_final"),
    ):
        mat = summary.get(key, {})
        if not mat:
            continue
        cols = list(mat.keys())
        lines.extend(["", f"## {title}", ""])
        lines.append("| Concept | " + " | ".join(f"`{c}`" for c in cols) + " |")
        lines.append("| :--- | " + " | ".join("---:" for _ in cols) + " |")
        for r in cols:
            vals = " | ".join(f"{mat[r][c]:+.3f}" for c in cols)
            lines.append(f"| `{r}` | {vals} |")

    return "\n".join(lines) + "\n"
