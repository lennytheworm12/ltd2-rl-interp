# Experiment 1: Emergent Strategic Concept Probing (`u=300`)

**Total Build-Phase Samples:** `1910` across `64` disjoint 2v2 games (`20` held-out ID test games).  
**OOD Split:** Trained strictly on `{selfplay, platinum}` games → evaluated strictly on unseen `{diamond, expert}` games.

## 1. Summary Table (`h_final` vs Peak Site vs Surface-Scalar Baseline)

| Concept | N (Pos%) | Surface ID AUROC | `h_final` Probe ID | `h_final` CAA ID | Peak Site (ID Probe) | Surface OOD AUROC | `h_final` Probe OOD | `h_final` CAA OOD |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `greed_wave` | 1756 (49%) | 0.768 | **0.803** | 0.838 | `h_wave_history` (0.821) | 0.578 | **0.685** | 0.693 |
| `greed_horizon` | 1706 (48%) | 0.764 | **0.818** | 0.774 | `h_wave_history` (0.825) | 0.568 | **0.635** | 0.551 |
| `fear_leak` | 1818 (25%) | 0.820 | **0.769** | 0.712 | `h_wave_history` (0.781) | 0.797 | **0.713** | 0.699 |
| `aggression_send` | 1910 (100%) | 0.700 | **0.822** | 0.935 | `h_entity` (0.958) | — | **—** | — |
| `opp_hidden_econ` | 1536 (49%) | 0.806 | **0.853** | 0.662 | `h_wave_history` (0.872) | 0.863 | **0.806** | 0.140 |
| `planning_adv` | 1558 (33%) | 0.620 | **0.588** | 0.592 | `h_wave_history` (0.787) | 0.790 | **0.713** | 0.550 |

## 2. Layer-by-Layer & 4-Stream ID Probe AUROC Profile

| Concept | `after_input_proj` | `block_0` | `block_1` | `block_2` | `block_3` | `block_4` | `h_trunk` | `h_spatial` | `h_entity` | `h_wave_history` | `h_final` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greed_wave` | 0.690 | 0.692 | 0.701 | 0.701 | 0.708 | 0.715 | 0.740 | 0.785 | 0.674 | 0.821 | 0.803 |
| `greed_horizon` | 0.743 | 0.740 | 0.750 | 0.754 | 0.758 | 0.759 | 0.779 | 0.776 | 0.680 | 0.825 | 0.818 |
| `fear_leak` | 0.652 | 0.656 | 0.651 | 0.659 | 0.672 | 0.671 | 0.661 | 0.697 | 0.694 | 0.781 | 0.769 |
| `aggression_send` | 0.495 | 0.479 | 0.563 | 0.561 | 0.554 | 0.591 | 0.647 | 0.810 | 0.958 | 0.676 | 0.822 |
| `opp_hidden_econ` | 0.827 | 0.832 | 0.831 | 0.836 | 0.838 | 0.839 | 0.822 | 0.785 | 0.629 | 0.872 | 0.853 |
| `planning_adv` | 0.541 | 0.532 | 0.530 | 0.555 | 0.573 | 0.576 | 0.539 | 0.542 | 0.541 | 0.787 | 0.588 |

## 3. Concept Geometry Cosine Matrix at `h_final` (Wave-Matched CAA)

| Concept | `greed_wave` | `greed_horizon` | `fear_leak` | `aggression_send` | `opp_hidden_econ` | `planning_adv` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `greed_wave` | +1.000 | +0.985 | +0.699 | +0.347 | +0.916 | -0.066 |
| `greed_horizon` | +0.985 | +1.000 | +0.739 | +0.346 | +0.907 | -0.087 |
| `fear_leak` | +0.699 | +0.739 | +1.000 | +0.327 | +0.677 | +0.019 |
| `aggression_send` | +0.347 | +0.346 | +0.327 | +1.000 | +0.392 | +0.154 |
| `opp_hidden_econ` | +0.916 | +0.907 | +0.677 | +0.392 | +1.000 | -0.268 |
| `planning_adv` | -0.066 | -0.087 | +0.019 | +0.154 | -0.268 | +1.000 |

## 4. Concept Geometry Cosine Matrix at `h_final` (Linear Probe Weights)

| Concept | `greed_wave` | `greed_horizon` | `fear_leak` | `aggression_send` | `opp_hidden_econ` | `planning_adv` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `greed_wave` | +1.000 | +0.356 | -0.039 | -0.010 | +0.091 | +0.027 |
| `greed_horizon` | +0.356 | +1.000 | -0.087 | +0.030 | +0.097 | -0.001 |
| `fear_leak` | -0.039 | -0.087 | +1.000 | +0.001 | +0.019 | +0.046 |
| `aggression_send` | -0.010 | +0.030 | +0.001 | +1.000 | -0.067 | -0.034 |
| `opp_hidden_econ` | +0.091 | +0.097 | +0.019 | -0.067 | +1.000 | -0.293 |
| `planning_adv` | +0.027 | -0.001 | +0.046 | -0.034 | -0.293 | +1.000 |
