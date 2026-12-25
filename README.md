# ltd2-rl-interp

**Mechanistic Interpretability, Emergent Strategic Representations, and Causal Counterfactual Interventions for Legion TD 2 Reinforcement Learning Agents**

> **Privacy & Repo Boundary:** This public research repository contains pure library code (`src/ltd2_interp/`), unit tests (`tests/`), thin reproducible CLI drivers (`scripts/`), and aggregate experimental findings (`results/`). No proprietary simulator internals, model weight checkpoints (`.pt`), or raw activation dumps are tracked.

---

## Core Scientific Question

If we train a neural network from win/loss outcomes alone to play Legion TD 2—without explicitly teaching it economic theory, fear/risk estimation, tempo, or opponent modeling—does it independently discover the same strategic abstractions that human players developed? And can we **prove** those representations are causal via deterministic simulator interventions, matched game states, and matched-norm orthogonal random-direction controls?

### Research Roadmap

| Experiment | Target Question | Method | Status |
| :--- | :--- | :--- | :--- |
| **Exp 0** | **Why does `v2+ u=300` stop pushing workers and lose to greedy humans?** | 5-hypothesis longitudinal trajectory (`u=0→300`), `aux_leak_head` fear calibration (`N=4,356`), exact `snapshot_env` counterfactual branching (`W1`/`B1`/`P1`/`W_econ` across 4 opponent tiers), exact 4-subsystem additive logit attribution, and synthetic `obs[workers/income/value]` sweeps | **Complete** (`results/exp0_worker_ceiling/`) |
| **Exp 1** | **Emergent Strategic Concept Probing (`Greed`, `Fear`, `Aggression`, `Opponent Modeling`, `Planning`)** | Linear probes & wave-matched CAA across all 5 ResBlocks + 4 additive streams (`1,910` Build decisions / `64` disjoint games), evaluated on held-out ID seeds, surface-scalar baselines, and cross-opponent OOD splits | **Complete** (`results/exp1_probing/`) |
| **Exp 2** | **Causal Playstyle Steering Without Retraining** | Norm-scaled `SteeringContext` (full-game & Build-only `phase_only=0`) + negative steering + matched-norm orthogonal random controls on `20` mirror-paired held-out 2v2 games/arm across `selfplay_h2h`, `DiamondBot`, and `PlatinumBot` | **Complete** (`results/exp2_steering/`) |
| **Exp 3** | **Independent Discovery Control** | Compare representations of soft-distilled `v2+` vs a **from-scratch pure RL control** (zero BC / GM demonstrations) | Planned |

---

## Architecture Under Study (`Ltd2ActorCritic v2+`, 9.83M params)

`Ltd2ActorCritic` constructs its `640-d` policy/value residual vector $h$ as an **exact linear sum of four additive subsystems**:

```mermaid
flowchart LR
    OBS["Flat Obs (3470-d)"] --> TRUNK["5x ResBlock MLP Trunk"]
    GRID["4-Lane 14x9 Grid + Unit/Buff Emb + Live Combat"] --> SPATIAL["Shared 2D ResNet + Cross-Lane Attention"]
    SPATIAL --> ENTITY["2-Layer Placed-Tower Entity Transformer (96 towers)"]
    HIST["12-Wave History (12x16)"] --> WH["Wave History Transformer"]

    TRUNK --> H(("h = h_trunk + h_spatial + h_entity + h_history"))
    SPATIAL --> H
    ENTITY --> H
    WH --> H

    H --> AT["action_type_head (14 logits)"]
    H --> VAL["value_head (51-bin HL-Gauss)"]
    H --> LEAK["aux_leak_head (own, enemy leak)"]
```

Because `action_type_head` is strictly linear ($z = W_{\text{at}} h + b_{\text{at}}$), any action-type logit gap—such as $\text{logit}(\text{TrainWorker}) - \text{logit}(\text{Build})$—decomposes **with zero approximation error** across the four subsystems (`decompose_forward` & `attribute_action_type_diff`, verified to `<1e-5` in `fp32`).

---

## Experiment 0 Results: Diagnosing the Worker Ceiling (`u=0 → u=300`)

Full report and JSONL IR: [`results/exp0_worker_ceiling/report.md`](results/exp0_worker_ceiling/report.md) · [`summary.json`](results/exp0_worker_ceiling/summary.json)

### Executive Verdict Across Five Competing Hypotheses

| Hypothesis | Verdict | Key Quantitative Evidence |
| :--- | :--- | :--- |
| **H4: Initial BC/DAgger imitation introduced a conservative bias** | **Falsified** | `bc_dagger` (`u=0`) had **no ceiling**: it reached **`13.00` workers by W10** (`P(W \| 9–10) = 46.2%`, `overbuild = 1.20x`). Even `p1_u180` scaled to **`21.15` workers by W15**. RL itself monotonically crushed `P(W \| 9–10)` from **`46.2% → 29.6% → 15.2% → 11.6%`** (`0.9%` in self-play) while raising W10 overbuild from `1.20x → 1.43x`. |
| **H3: Training opponents never punished defensive play (local equilibrium)** | **Strongly Confirmed** | `u=300` beats `PlatinumBot` **`81.2%`** while overbuilding `1.43x` (ending games at W12.7 before Platinum's `27.1`-worker W15 economy matures). In exact `snapshot_env` counterfactuals, forcing sustained greed (`W_econ`) yields **`+0.0%` WR vs `selfplay` and `PlatinumBot`**, but **`+8.9%` WR (`40.0% → 48.9%`) vs `DiamondBot (+10 inc)`**! |
| **H1 & H5: Critic undervalues delayed economic rewards** | **Strongly Confirmed** | Input perturbations on matched W7–14 ceiling states (`N=147`) show the critic *knows the sign* of econ (`+1 free worker: ΔV = +0.00151`, `+20 income: ΔV = +0.01340`), **yet values 50 unspent gold `8.2×` more than 1 worker** (budget-neutral `-50g / +1 worker` trade drops critic value by **`ΔV = -0.01091`**). |
| **H2: Overestimates immediate leak danger (Fear miscalibration)** | **Nuanced / Secondary** | Across `4,356` pre-combat wave states, `aux_leak_head` is well-calibrated overall (`10.51%` pred vs `9.51%` actual, $r = +0.513$, `0.00%` bias vs Platinum) and actually *underestimates* the 1-step leak cost of clicking worker (`+1.7%` pred vs `+3.7%` actual). However, when heavily overbuilt (`≥1.50x` rec value), it keeps a **4× residual fear floor** (`5.78%` pred vs `1.45%` actual). |
| **Mechanistic Bonus Finding: No explicit "worker-count threshold"** | **Discovered in Part D** | Sweeping **only** `obs[workers]` across a **7× range (`2 → 16`)** while holding board/wave/gold constant moves `logit(Worker - Build)` by only **`-0.29` logits** (`P(TrainWorker): 2.85% → 2.08%`). The ceiling is not a worker-count threshold—it is a **mid-game blanket suppression** of `TrainWorker` driven by `MLP Trunk (-3.2)`, `Spatial CNN (-0.9 to -2.3)`, and `Wave History (-0.7 to -1.5)`, partially opposed by `Entity Transformer (+0.5 to +0.8)`. |

---

### Highlight 1 — RL Actively Crushed Worker Scaling (Especially in Self-Play!)

| Checkpoint | Stage | Opp | WR | Avg W | W5 | W8 | W10 | W15 | Opp W10 / W15 | Overbuild W10 | `P(W \| 9–10)` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bc_dagger` | BC-DAgger | platinum | 12.5% | 8.1 | 5.94 | 10.65 | **13.00** | — | 16.0 / — | 1.20x | **46.2%** |
| `p1_u060` | Phase1-KL | platinum | 37.5% | 11.9 | 4.72 | 8.94 | 11.27 | 13.12 | 13.9 / 19.1 | 1.26x | 38.6% |
| `p1_u180` | Phase1-KL | platinum | 56.2% | 13.9 | 5.12 | 7.59 | 10.00 | **21.15** | 14.0 / 29.5 | 1.37x | 28.2% |
| `p1_u250` | Phase1-KL | platinum | 68.8% | 12.6 | 4.91 | 8.03 | 10.53 | 16.05 | 14.1 / 23.9 | 1.31x | 29.6% |
| `p2_u100` | Phase2-Push | platinum | 62.5% | 13.6 | 5.16 | 8.53 | 10.33 | 15.72 | 14.0 / 28.4 | 1.35x | 15.2% |
| `p2_u200` | Phase2-Push | platinum | 50.0% | 14.5 | 5.66 | 6.97 | **8.00** | **8.62** | 14.2 / 26.1 | **1.47x** | 13.1% |
| `p2_u300` | Phase2-Push | platinum | **81.2%** | 12.7 | 6.28 | 9.06 | 10.88 | 13.68 | 14.4 / 27.1 | 1.43x | **11.6%** |
| **`p2_u300_sp`** | Phase2-Push | **selfplay** | 75.0% | 16.9 | **5.53** | **5.58** | **5.59** | **5.71** | — | 1.43x | **0.9%** |

> In self-play, `u=300` flatlines at **`5.6` workers from Wave 5 through Wave 15** (`P(TrainWorker) = 0.9%`). Exact 4-subsystem attribution explains why: against itself, both `Spatial CNN` (`-0.88 → -2.25`) and `Wave History` (`-0.70 → -1.50`) **double** their negative suppression of `TrainWorker`.

### Highlight 2 — Exact Counterfactual Branching (`W1` vs `B1` vs `W_econ`, `147` Matched States / `588` Rollouts)

| Opponent | N | `P(W)` | Critic $\Delta V(W_1-B_1)$ | Pred $\Delta\hat{\ell}$ | True $\Delta\ell$ | MC WR(`B1`) | MC WR(`W_econ`) | $\Delta$WR(`W_econ - B1`) | End Wkrs (`B1 → W_econ`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `selfplay` | 11 | 0.3% | `+0.0017 ± 0.035` | `+0.53%` | `+3.82%` | 72.7% | 72.7% | **`+0.0%`** | `12.5 → 18.9` |
| `platinum` | 44 | 3.5% | `+0.0110 ± 0.015` | `+1.34%` | `+3.66%` | 72.7% | 72.7% | **`+0.0%`** | `17.8 → 21.2` |
| **`diamond (+10)`** | 45 | 2.1% | `-0.0370 ± 0.028` | `+1.67%` | `+2.76%` | 40.0% | **48.9%** | **`+8.9% ± 5.3%`** | `18.0 → 22.9` |
| `expert (+20)` | 47 | 1.9% | `+0.0233 ± 0.016` | `+2.36%` | `+7.23%` | 34.0% | 34.0% | **`+0.0%`** | `21.5 → 23.7` |

*(Against `ExpertBot`, pushing workers alone without fixing `u=300`'s Snail/Brute merc sends cannot convert the extra mythium into lethal wave pressure, confirming why greed must co-evolve with higher-tier sends via Exploiters + Wave-based credit assignment.)*

---

## Experiment 1 Results: Emergent Strategic Representations (`u=300`)

Full report: [`results/exp1_probing/report.md`](results/exp1_probing/report.md) · [`summary.json`](results/exp1_probing/summary.json)

Probed `1,910` Build-phase decisions across `64` disjoint 2v2 games (`20` held-out ID test games; OOD trained strictly on `{selfplay, platinum}` and evaluated on unseen `{diamond, expert}`):

| Concept | N (Pos%) | Surface HUD ID | `h_final` Probe ID | `h_final` CAA ID | Peak Stream (ID Probe) | Surface HUD OOD | `h_final` Probe OOD |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| `greed_wave` | 1756 (49%) | 0.768 | **0.803** | **0.838** | `h_wave_history` (**0.821**) | 0.578 | **0.685** (`+0.107`) |
| `greed_horizon` *(+2 wkrs / 2 waves)* | 1706 (48%) | 0.764 | **0.818** | 0.774 | `h_wave_history` (**0.825**) | 0.568 | **0.635** (`+0.067`) |
| `fear_leak` *(>5% actual leak)* | 1818 (25%) | 0.820 | 0.769 | 0.712 | `h_wave_history` (**0.781**) | 0.797 | 0.713 |
| `opp_hidden_econ` *(fog-of-war enemy wkrs)* | 1536 (49%) | 0.806 | **0.853** | 0.662 | `h_wave_history` (**0.872**) | 0.863 | **0.806** |
| `planning_adv` *(income lead +3 waves)* | 1558 (33%) | 0.620 | 0.588 | 0.592 | `h_wave_history` (**0.787**) | 0.790 | 0.713 |

### Key Experiment 1 Findings
1. **The 12-Wave History Transformer (`h_wave_history`) is `u=300`'s emergent strategic hub:** It is the single highest-AUROC module for **all five** strategic concepts—most strikingly `planning_adv` (future economic lead 3 waves ahead), which sits near chance in `h_trunk` (`0.539`), `h_spatial` (`0.542`), and `h_entity` (`0.541`) before jumping to **`0.787`** inside `h_wave_history` (`+0.167` above HUD scalars).
2. **Disentangled linear probes vs action-aligned CAA:** Linear probe weights separate `Greed`, `Fear`, `Opponent Modeling`, and `Planning` into **nearly orthogonal subspaces** (`|cos| < 0.10`, except `opp_hidden_econ` vs `planning_adv` at `-0.293`), while wave-matched `greed_wave_caa` aligns strongly with `action_type_head`'s `(W_worker - W_build)` readout (`cos = +0.475`, vs `+0.038` for `greed_wave_probe` and `-0.003` for `fear_leak_probe`).

---

## Experiment 2 Results: Causal Playstyle Steering Without Retraining (`u=300`)

Full report: [`results/exp2_steering/report.md`](results/exp2_steering/report.md) · [`summary.json`](results/exp2_steering/summary.json)

Evaluated norm-scaled residual steering at `h_final` (`0` weight updates) across **`20` mirror-paired held-out 2v2 games/arm** (same match seeds played on both West and East so `base (0.0)` scores an exact `50.0%` in `selfplay_h2h`).

### Aggregate Score & Worker Scaling (`greed_caa_build +0.25` Wins 3/3 Regimes!)

| Arm (`0` weight updates) | Phase | `selfplay_h2h` Score (W10 / W15) | `DiamondBot (+10)` Score (W10 / W15) | `PlatinumBot (+0)` Score (W10 / W15) | **60-Game Aggregate** |
| :--- | :--- | :--- | :--- | :--- | ---: |
| `base (0.0)` *(anchor)* | All | `50.0%` (`5.97` / `6.96`) | `62.5%` (`12.12` / `19.05`) | `50.0%` (`11.67` / `14.02`) | **54.2%** (`32.5/60`) |
| `greed_caa -0.20` *(negative ctrl)* | All | **`25.0%`** (`4.40` / `4.64`) | **`15.0%`** (`7.63` / `8.54`) | — | — |
| `orth_rand_0 +0.25` *(random ctrl)* | All | `35.0%` (`6.02` / `6.49`) | `55.0%` (`11.87` / `14.31`) | `60.0%` (`11.00` / `11.87`) | **50.0%** (`30.0/60`) |
| `orth_rand_1 +0.25` *(random ctrl)* | All | `45.0%` (`5.95` / `6.11`) | `45.0%` (`11.53` / `17.29`) | — | — |
| **`greed_caa_build +0.25`** | **Build** | **`55.0%`** (`7.05` / `8.53`) | **`72.5%`** (`13.05` / **`23.18`**) | **`70.0%`** (`12.54` / **`20.93`**) | **65.8% (`+11.7%`)** |
| `greed_caa_build +0.40` | Build | **`60.0%`** (`8.87` / **`13.73`**) | `55.0%` (`14.44` / —, OB `1.33x`) | `55.0%` (`14.40` / **`27.34`**, OB `1.28x`) | **56.7%** (`34.0/60`) |
| `neg_fear_build +0.30` | Build | `50.0%` (`6.02` / `6.58`) | `55.0%` (`11.75` / `14.43`) | — | — |

### Key Experiment 2 Takeaways
1. **Clean bidirectional causal control over economic greed with zero weight updates:** Steering `greed_wave_caa` negatively (`-0.20`) crushes W10 workers (`5.97 → 4.40` in self-play, `12.12 → 7.63` vs Diamond) and collapses win rate (`15.0%` vs Diamond); matched-norm orthogonal random controls (`+0.25`) produce **zero worker shift** (`6.02 / 5.95`) and lose win rate (`50.0%` aggregate); steering positively (`+0.25` to `+0.40`) **doubles Wave-15 workers** (`6.96 → 13.73` in self-play; `14.02 → 27.34` vs Platinum) and lifts `P(W | 7–10)` up to **8.6×** (`1.4% → 12.1%` in self-play; `5.1% → 37.3%` vs Platinum).
2. **Build-phase surgical gating (`phase_only=0`) beats all-phase steering and lifts win rate across all 3 opponents:** Leaving Combat phase unperturbed prevents distorting merc/pass decisions—`greed_caa_build +0.25` lifts `selfplay_h2h` (`50.0% → 55.0%`, `+0.40 → 60.0%`), `DiamondBot` (**`62.5% → 72.5%`**, `+10.0%`), and `PlatinumBot` (**`50.0% → 70.0%`**, `+20.0%`) for **`+11.7%`** aggregate gain (`65.8%` vs `54.2%`) with **zero retraining**.
3. **Suppressing `Fear` (`neg_fear_build +0.30`) does NOT move workers (`6.02` vs `5.97`, `11.75` vs `12.12`):** Directly confirms Experiment 0's conclusion—the ceiling is driven by the `Greed`/economic-readout axis, not `Fear` miscalibration.

---

## Quickstart & Reproducibility

```powershell
# Install editable alongside ltd2-rl and ltd2_env_rs
pip install -e . --no-build-isolation --no-deps

# Run hermetic unit tests (IR invariants, additive decomposition, SteeringContext, orthogonal controls, probing)
python -m pytest -q

# Re-run Experiment 0 (5-hypothesis diagnosis of the worker ceiling)
python -u scripts/run_exp0_ceiling.py `
  --map ..\ltd2-rl-sim\extracted\legiontd2_2v2 `
  --runs-dir ..\ltd2-rl\runs `
  --out-dir results/exp0_worker_ceiling `
  --traj-games 16 --cal-games 16 --cf-games 32 --cf-states 48 --device cuda

# Re-run Experiment 1 (11-site probing) + Experiment 2 (mirror-paired causal steering)
python -u scripts/run_exp1_and_exp2.py `
  --map ..\ltd2-rl-sim\extracted\legiontd2_2v2 `
  --ckpt ..\ltd2-rl\runs\ppo_2v2_v2plus_diamond_push\checkpoints\snap_upd_00300.pt `
  --out-root results --probe-games 16 --steer-games 20 --device cuda
```
