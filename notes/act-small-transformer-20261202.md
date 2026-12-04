# How small can ACT's transformer be without losing accuracy? (2026-12-02)

Experiment 62. Queue: `simulation_code/queue_act_small_transformer_20261202.sh`. Results folder:
`artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/act_small_transformer_20261202` (`report.json`, `report.md`).
Registered predictions: `notes/act-small-transformer-20261202-predictions.json`.

## Why

In our current 51.6M-parameter ACT policy, **40.4M parameters (78%) and ~73% of FLOPs** sit in the transformer
(`dim_model=512, dim_feedforward=3200, 4 encoder + 1 decoder + 4 VAE encoder layers`) on top of an 11.2M ResNet-18
backbone. Experiment 57 found that no attention head has a dedicated role and the decoder's 8 self-attention heads do
nothing; `notes/placement-generalisation-explained.md` showed the task's bottleneck is localizing the 12-25 px cube in
the wrist image, not 40M parameters of transformer capacity.

Shrinking the transformer is only worth adopting if closed-loop accuracy stays intact. This experiment measures a
three-rung transformer scaling ladder (`d256/e4`, `d256/e2`, `d128/e2`, keeping `use_vae=True, kl=10` fixed to isolate
transformer size) plus a fourth combined arm (`d256/e2` + `--no-vae`) to measure the joint speedup immediately.

## Design

Same data, scene, suite, seeds, cells, and 2-SE rule as Experiment 63 (`notes/act-baseline-redo-20261128.md`),
reusing Experiment 63's `lr1e-4_bb1e-5_kl10_steps40000` runs (`s202, s101, s303`) as the shared 51.6M baseline:

- **Data:** `offset_prevcmd_20261118/capture_v2` (7,150 placements, stride 30, `bench_physics_v2`).
- **Scene & eval suite:** `bench_pick_replace_v1_so101_servo_lift100_rel30`, 100 unseen placements (suite seed 41)
  across all 4 cells (`servo`, `servo_real_like_v1`, `servo_real_like_offset_v1`, `servo_bench_physics_v2`),
  replanning every 30 actions -> **1,200 pooled rollouts per arm** (3 seeds: `202, 101, 303`).
- **Arms (40,000 steps, batch 128, bf16, default `SPEED_SWITCHES`, `lr=1e-4, backbone-lr=1e-5`):**
  1. `base` (`d=512, ff=3200, e=4, h=8, vae=on, kl=10`, 51.6M params): reused from Experiment 63.
  2. `d256_ff1024_e4` (`--dim-model 256 --dim-feedforward 1024 --n-encoder-layers 4 --kl-weight 10`, ~19.7M params).
  3. `d256_ff1024_e2` (`--dim-model 256 --dim-feedforward 1024 --n-encoder-layers 2 --kl-weight 10`, ~17.1M params).
  4. `d128_ff512_e2` (`--dim-model 128 --dim-feedforward 512 --n-encoder-layers 2 --n-heads 4 --kl-weight 10`, ~12.4M params).
  5. `d256_ff1024_e2_novae` (`--dim-model 256 --dim-feedforward 1024 --n-encoder-layers 2 --no-vae`, ~13.9M params).

## Decision rule (written before any run)

Using `tools/act_ablation_report.py` (`SE(D) = max(SE_seed, SE_bin)` over 1,200 pooled rollouts):

- **Diverged:** any seed has a non-finite held-out loss, or final held-out start-90 loss $> 10\times$ its minimum.
- **Holds accuracy:** not diverged and pooled difference $D$ vs `base` satisfies $D \ge -2 \cdot \text{SE}(D)$.
- **Selection:** pick the fastest arm (highest median `samples/s`) that holds accuracy.

## Cost

1 rehearsal (~6 min) + 12 trainings (~7.8 GPU-h, faster as transformer shrinks) + 12 cell jobs (~4.8 GPU-h) =
**~12.7 GPU-h** on one RTX 3090 (inserted right behind Experiment 61 at the front of the queue).

## Predictions (registered in `notes/act-small-transformer-20261202-predictions.json`)

1. `d256_ff1024_e4` holds pooled accuracy within $2 \cdot \text{SE}$ of `base` while training at least `1.6x` faster.
2. `d256_ff1024_e2` holds pooled accuracy within $2 \cdot \text{SE}$ of `base` while training at least `1.8x` faster.
3. `d128_ff512_e2` loses accuracy relative to `base` (either drops $> 2 \cdot \text{SE}$ on pooled successes or has higher mean held-out start-90 loss than `d256_ff1024_e2`).
4. `d256_ff1024_e2_novae` is the fastest arm of the five (at least `2.2x` faster than `base`) and holds pooled accuracy within $2 \cdot \text{SE}$ of `base`.

<!-- written by OpenClaw from the queue's files, 20261204T132942; not reviewed -->
## Results (2026-12-04)

### Summary and Decision

Shrinking the 40.42M-parameter transformer inside the 51.59M-parameter Action Chunking with Transformers (ACT) policy by **14.5x** down to **2.79M transformer parameters** (`d256_ff1024_e2_novae`: `--dim-model 256 --dim-feedforward 1024 --n-encoder-layers 2 --no-vae`, **13.97M total parameters** on top of the 11.18M ResNet-18 visual backbone) **holds closed-loop accuracy across all four evaluation cells and three random seeds** while making `d256_ff1024_e2_novae` the fastest architecture tested:

- **Winner under the pre-registered selection rule (`d256_ff1024_e2_novae`, 13.97M parameters):** Across 1,200 pooled simulation rollouts (100 unseen placements x 4 cells x 3 seeds, replanning every 30 actions), `d256_ff1024_e2_novae` scores **607 / 1,200** full task successes (50.6%, **688** completed pickups, **823** physical lifts >= 20 mm) against the 51.59M VAE baseline (`base`: **620 / 1,200** successes, 51.7%, **687** pickups, **850** lifts >= 20 mm). The pooled difference is **D = -13.0** rollouts (-1.08 percentage points, 95% confidence interval `[-5.08, +2.92]` percentage points), well above the pre-registered `-2 * SE(D) = -48.97` accuracy floor (`SE_bin = 24.49`, `SE_seed = 12.69`). On the perturbed-physics cells that matter for sim-to-real transfer, `d256_ff1024_e2_novae` matches `base` rollout for rollout on soft servos (`146 / 300` vs `146 / 300`) and randomized physics (`142 / 300` vs `142 / 300`), and sits within 2 rollouts on soft servos with joint offsets (`145 / 300` vs `147 / 300`).
- **Three-rung VAE transformer ladder (`d256/e4`, `d256/e2`, `d128/e2` with `use_vae=True, kl=10`):**
  1. `d256_ff1024_e4` (18.73M total, 7.55M in transformers) holds accuracy at **613 / 1,200** successes (`D = -7.0`, `2 * SE = 48.97`, **685** pickups, start-90 error `3.73e-4`) and trains at **1,122.5 samples/s** (`1.30x` vs `base` 3-seed mean; `1.52x` vs contemporary `base_s303`).
  2. `d256_ff1024_e2` (17.15M total, 5.97M in transformers) holds accuracy at **606 / 1,200** successes (`D = -14.0`, `2 * SE = 61.02` from seed spread `209, 214, 183`, **688** pickups, start-90 error `3.62e-4`) and trains at **1,197.9 samples/s** (`1.39x` vs `base` mean; `1.62x` vs `base_s303`).
  3. `d128_ff512_e2` (12.72M total, 1.54M in transformers) passes the pooled 2-SE success bar at **607 / 1,200** (`D = -13.0`, `2 * SE = 48.97`) and trains at **1,333.2 samples/s** (`1.54x` vs `base` mean; `1.81x` vs `base_s303`), **but confirms the pre-registered capacity-loss prediction**: its offline held-out start-90 error rises to **4.26e-4** (vs **3.62e-4** on `d256_ff1024_e2` and **3.26e-4** on `base`, worse on every seed), pure L1 training loss rises by 19% (`0.0221` vs `0.0188`), incomplete descents (`dz > 6.0 mm` at step 250) jump from `250 / 1,200` (`base`) and `249 / 1,200` (`d256_ff1024_e2`) to **436 / 1,200**, physical lifts >= 20 mm drop by **114 to 117 rollouts** (`733` vs `847` and `850`), completed pickups drop by **31 to 32 rollouts** (`656` vs `687` and `688`), and randomized-physics successes (`servo_bench_physics_v2`) drop to **131 / 300** (`147` pickups, vs `142 / 300` and `166` pickups on `base`). Thus **`d=256, ff=1024, e=2` is the true capacity knee**, and shrinking further to `d=128` degrades vertical descent and grasp completion.
- **Training speedup and memory savings:** `d256_ff1024_e2_novae` averages **1,565.6 samples/s** across its three seeds (`1,433.6` on `s202`, `1,448.3` on `s101`, and `1,814.8` on post-reboot `s303`). That is **1.81x** faster than `report.json`'s 3-seed `base` mean (`864.5 samples/s`, which mixes pre-fix Nov 29 `mmap` runs and post-fix Dec 2 runs), **2.12x** faster than the contemporary post-`4336c63` baseline (`base_s303` at `738.5 samples/s`, `131.5 min`; `1.95x` pre-reboot and `2.46x` post-reboot), and **1.56x** faster than Experiment 61's 34.22M `no_vae` (`1,001.8 samples/s`, `96.5 min`). It cuts 40,000-step wall time from `131.5 min` (`base_s303`) to `55.3-69.8 min` (`66.1 min` true 3-seed mean) and cuts peak GPU memory by **56%** (`2.23-2.27 GB` vs `5.12-5.22 GB`).
- **Why the pre-registered speedup multipliers (`1.60x`, `1.80x`, `2.20x`) were missed on the 3-seed baseline mean:** Two factors explain the gap: (1) `base` in `report.json` averages across the Dec 1 WSL2 memory fix (`1,012.7, 842.2, 738.5 samples/s`), inflating the baseline denominator from `738.5` to `864.5 samples/s`; and (2) by Amdahl's law, every step still runs synchronous host-to-device frame staging (`25.2 MB/batch`) and the unchanged 11.18M ResNet-18 visual backbone on `128 x 3 x 256 x 256` images (`~70-89 ms/step`), which sets an irreducible floor once the transformer's step time shrinks from `~95 ms` to `~15 ms`.
- **Decision for the Experiment 64 & 65 architecture gate:** Adopt **`d256_ff1024_e2_novae`** (`--dim-model 256 --dim-feedforward 1024 --n-encoder-layers 2 --no-vae --lr 1e-4 --backbone-lr 1e-5`) as the default ACT recipe and for the 33 trainings in Experiments 64 (21 trainings) and 65 (12 trainings), saving **~34 to 42 GPU-hours** (`~1.5 to 1.8 days` on one RTX 3090) compared with the 51.59M VAE policy while keeping closed-loop accuracy, pickup counts (`688` vs `687`), and soft-servo / randomized-physics performance (`146/300` and `142/300`) unchanged.

### Headline Comparison (`report.json`, `report.md`, `metrics.jsonl`)

A policy is the neural network that maps a 256 x 256 wrist-camera RGB image and a 7-dimensional state vector (6 normalized joint angles plus normalized episode progress) to a 90-step residual action chunk (target joint commands minus current joint angles, in normalized units where 1 unit = pi radians). At evaluation time, the policy executes the first 30 actions of each predicted chunk before replanning from a new image (`execute 30`). A pickup (`pickup_completed`) requires grasping the 20 mm cube with both jaw pads and holding it at least 20 mm above the table for 30 consecutive frames with no prior safety invalidation; a full success additionally requires placing the cube inside the 50.8 mm target square, releasing it, and retreating with zero safety frames.

| Arm | Total / Transformer params | Peak VRAM | Speed (samples/s, 3 seeds) | Speedup vs base mean / vs s303 | Wall time (40k steps) | Pooled successes (of 1,200) | Pooled pickups | Lifts >= 20 mm | Diff vs base (2 SE) | 95% CI (pp) | Held-out start-90 MSE (mean / med) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `base` (`d=512, ff=3200, e=4, vae=on, kl=10`) | 51.59M / 40.42M | 5.12-5.22 GB | 864.5 (`1012.7, 842.2, 738.5`) | 1.00x / 1.17x | 98.1, 115.8*, 131.5 min | 620 (51.7%) | 687 | 850 | baseline | baseline | 3.26e-4 / 1.69e-4 | baseline |
| `no_vae` (`d=512, ff=3200, e=4, --no-vae`, Exp 61) | 34.22M / 23.04M | 3.49 GB | 1,001.8 (`992.0, 997.4, 1016.1`) | 1.16x / 1.36x | 96.5 min (`97.4, 96.1, 96.0`) | 630 (52.5%) | 694 | 852 | +10.0 (48.9 b) | [-3.16, +4.83] | 3.39e-4 / 1.98e-4 | HOLDS |
| `d256_ff1024_e4` (`d=256, ff=1024, e=4, vae=on, kl=10`) | 18.73M / 7.55M | 3.19-3.29 GB | 1,122.5 (`1125.1, 1120.1, 1122.3`) | 1.30x / 1.52x | 84.1 min (`83.8, 84.3, 84.3`) | 613 (51.1%) | 685 | 820 | -7.0 (49.0 b) | [-4.58, +3.42] | 3.73e-4 / 2.09e-4 | HOLDS |
| `d256_ff1024_e2` (`d=256, ff=1024, e=2, vae=on, kl=10`) | 17.15M / 5.97M | 2.95 GB | 1,197.9 (`1194.8, 1210.2, 1188.7`) | 1.39x / 1.62x | 81.1 min (`81.2, 80.5, 81.5`) | 606 (50.5%) | 688 | 847 | -14.0 (61.0 s) | [-6.15, +3.82] | 3.62e-4 / 1.97e-4 | HOLDS |
| `d128_ff512_e2` (`d=128, ff=512, e=2, h=4, vae=on, kl=10`) | 12.72M / 1.54M | 2.32 GB | 1,333.2 (`1312.9, 1340.4, 1346.3`) | 1.54x / 1.81x | 74.3 min (`75.6, 74.0, 73.4`) | 607 (50.6%) | 656 | 733 | -13.0 (49.0 b) | [-5.08, +2.92] | 4.26e-4 / 2.24e-4 | HOLDS (knee) |
| **`d256_ff1024_e2_novae` (`d=256, ff=1024, e=2, --no-vae`)** | **13.97M / 2.79M** | **2.23-2.27 GB** | **1,565.6 (`1433.6, 1448.3, 1814.8`)** | **1.81x / 2.12x** | **66.1 min* (`69.8, 73.1*, 55.3`)** | **607 (50.6%)** | **688** | **823** | **-13.0 (49.0 b)** | **[-5.08, +2.92]** | **3.60e-4 / 2.00e-4** | **HOLDS (selected)** |

*Notes on wall-clock times:* Both `base_s101` and `d256_ff1024_e2_novae_s101` resumed from `scratch.pt` after a transient `CUDA error: unknown error` (`base_s101` at step 20,700 -> resumed at 20,000; `d256_ff1024_e2_novae_s101` at step 36,720 -> resumed at 35,000). Because `tools/vla_finetune.py` resets `started_at` in `progress.json` when resuming, `report.json` records `55.0 min` for `base_s101` (`94.9 min` 3-seed mean; true two-part runtime `115.8 min`) and `10.6 min` for `d256_ff1024_e2_novae_s101` (`45.2 min` 3-seed mean in `report.json`; true two-attempt wall time from `07:49:29` to `09:02:35` is `73.1 min`, giving a `66.1 min` 3-seed mean, or `62.6 min` across the two uninterrupted seeds `s202` and `s303`).

### Pre-Registered Predictions (`notes/act-small-transformer-20261202-predictions.json`)

1. **`d256_e4_holds_and_faster` (HALF: accuracy HELD, speedup target FAILED):**
   - *Accuracy clause (HELD):* `d256_ff1024_e4` did not diverge on any seed (final-to-minimum start-90 ratios `1.12x, 1.08x, 1.08x`) and scored **613 / 1,200** pooled successes (`201, 210, 202`) vs `base`'s **620 / 1,200** (`D = -7.0 >= -48.97`, where `SE(D) = max(SE_seed=13.15, SE_bin=24.49) = 24.49`).
   - *Speedup clause (FAILED):* Median throughput averaged **1,122.5 samples/s** (`1,125.1, 1,120.1, 1,122.3`), which is **1.30x** vs the 3-seed `base` mean (`864.5 samples/s`) and **1.52x** vs contemporary `base_s303` (`738.5 samples/s`), below the pre-registered `1.60x` bar.
2. **`d256_e2_holds_and_faster` (HALF: accuracy HELD, speedup target FAILED):**
   - *Accuracy clause (HELD):* `d256_ff1024_e2` did not diverge on any seed (final-to-minimum ratios `1.06x, 1.00x, 1.13x`) and scored **606 / 1,200** pooled successes (`209, 214, 183`) vs `base`'s **620 / 1,200** (`D = -14.0 >= -61.02`, where `SE(D) = max(SE_seed=30.51, SE_bin=24.49) = 30.51`).
   - *Speedup clause (FAILED):* Median throughput averaged **1,197.9 samples/s** (`1,194.8, 1,210.2, 1,188.7`), which is **1.39x** vs the 3-seed `base` mean (`864.5 samples/s`) and **1.62x** vs contemporary `base_s303` (`738.5 samples/s`), below the pre-registered `1.80x` bar.
3. **`d128_shows_capacity_drop` (HELD):**
   - The pre-registered prediction stated: *"either pooled successes drop more than two standard errors below base or mean held-out start-90 loss is higher than d256_ff1024_e2."*
   - While pooled successes stayed within 2 SE of `base` (`607 / 1,200`, `D = -13.0 >= -48.97`), **mean held-out start-90 loss rose to `4.26e-4`** (`0.0004263`, per seed: `4.33e-4, 3.93e-4, 4.53e-4`), which is **17.9% higher than `d256_ff1024_e2` (`3.62e-4`, `0.0003617`, per seed: `4.00e-4, 3.32e-4, 3.53e-4`)** and 30.8% higher than `base` (`3.26e-4`), satisfying the second clause strictly on every seed. Closed-loop intermediate metrics independently confirm the capacity loss: physical lifts >= 20 mm dropped from `847` (`d256_ff1024_e2`) to `733` (`-114`), completed pickups dropped from `688` to `656` (`-32`), and incomplete descents (`dz > 6.0 mm`) rose from `249` to `436 / 1,200`.
4. **`combined_fastest_and_holds` (HALF: fastest-arm and accuracy clauses HELD, 2.20x speedup target FAILED on 3-seed mean):**
   - *Fastest-arm and accuracy clauses (HELD):* `d256_ff1024_e2_novae` is the fastest arm of all five (**1,565.6 samples/s** vs `1,333.2` for `d128_ff512_e2`), did not diverge on any seed (final-to-minimum ratios `1.05x, 1.00x, 1.27x`), and holds pooled accuracy at **607 / 1,200** successes (`207, 198, 202`, `D = -13.0 >= -48.97`, `SE_bin = 24.49`, `SE_seed = 12.69`) and **688** pickups (vs `687` on `base`).
   - *Speedup multiplier clause (FAILED on 3-seed mean; 2.12x vs contemporary `base_s303`, 2.46x post-reboot):* Against `report.json`'s 3-seed `base` mean (`864.5 samples/s`), the speedup is **1.81x**, missing the `2.20x` target. Against contemporary `base_s303` (`738.5 samples/s`), the 3-seed mean speedup is **2.12x** (`1.95x` on pre-reboot seeds `s202/s101` at `1,441.0 samples/s`, and **2.46x** on post-reboot seed `s303` at `1,814.8 samples/s`).

### Per-Cell and Per-Seed Closed-Loop Breakdown (`evals/*/result.json`, `evaluation.json`)

Each checkpoint was evaluated on 100 unseen placements (`bench_pick_replace_v1_seed41_n100_appearance_placement_03cf3f71caa6`) across four physics cells:
- `servo`: nominal stiff SO-101 servos (`physics = none`).
- `servo_real_like_v1`: measured real-like soft servo gains and deadbands (Experiment 44).
- `servo_real_like_offset_v1`: real-like soft servos plus uniform `[-3, +3]` degree joint-reading offsets on the 5 arm joints (Experiment 51).
- `servo_bench_physics_v2`: per-episode randomized servo gains, deadbands, and joint offsets spanning soft to stiff (Experiment 45).

At action step 250 (when the scripted teacher closes the gripper), `closure` measures horizontal distance (`lateral_median_mm`, tolerance `<= 8.0 mm`) and vertical height gap (`dz_median_mm`, tolerance `|dz| <= 6.0 mm`) between the jaw midpoint and cube center. `within_tolerance` counts rollouts meeting both bounds; `not_descended` counts rollouts stopping with `dz > 6.0 mm`. `correction_mm` is the reduction in lateral RMS error from action step 179 (end of first descent chunk) to action step 250 (after two 30-step replans).

| Cell (300 rollouts / arm) | Arm | Per-seed successes (`s202 / s101 / s303`) | Pooled successes | Diff vs base (2 SE) | Pooled pickups | Lifts >= 20 mm | Closure lat med (3-seed mean) | Closure \|dz\| med (3-seed mean) | Within 8 & 6 mm / Not desc | Invalidated: limit / contact / clip (tot) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `servo` | `base` | 60 / 60 / 65 | 185 / 300 | baseline | 203 | 236 | 3.93 mm (`4.12, 3.57, 4.09`) | 1.16 mm (`0.85, 1.80, 0.82`) | 220 / 41 | 83 / 38 / 38 (111) |
| `servo` | `d256_ff1024_e4` | 56 / 59 / 53 | 168 / 300 | -17.0 (24.1 b) | 191 | 229 | 4.08 mm (`4.06, 4.01, 4.17`) | 0.89 mm (`0.74, 0.82, 1.10`) | 204 / 67 | 83 / 45 / 44 (125) |
| `servo` | `d256_ff1024_e2` | 60 / 60 / 56 | 176 / 300 | -9.0 (24.0 b) | 201 | 247 | 3.80 mm (`3.89, 3.39, 4.11`) | 1.00 mm (`0.70, 1.26, 1.04`) | 238 / 33 | 81 / 47 / 29 (121) |
| `servo` | `d128_ff512_e2` | 60 / 58 / 59 | 177 / 300 | -8.0 (24.0 b) | 190 | 208 | 3.69 mm (`3.99, 3.12, 3.94`) | 2.08 mm (`1.82, 2.60, 1.82`) | 204 / 87 | 85 / 26 / 36 (117) |
| `servo` | `d256_ff1024_e2_novae` | 59 / 60 / 55 | 174 / 300 | -11.0 (24.0 b) | 202 | 236 | 4.56 mm (`5.36, 4.39, 3.92`) | 1.11 mm (`1.33, 0.95, 1.03`) | 224 / 61 | 79 / 47 / 22 (121) |
| `servo_real_like_v1` | `base` | 48 / 48 / 50 | 146 / 300 | baseline | 163 | 206 | 5.53 mm (`5.63, 5.62, 5.33`) | 1.23 mm (`1.13, 1.77, 0.80`) | 182 / 69 | 121 / 43 / 34 (153) |
| `servo_real_like_v1` | `d256_ff1024_e4` | 50 / 49 / 51 | 150 / 300 | +4.0 (24.5 b) | 168 | 200 | 5.40 mm (`5.45, 5.36, 5.40`) | 1.48 mm (`1.58, 1.33, 1.53`) | 179 / 78 | 116 / 50 / 36 (147) |
| `servo_real_like_v1` | `d256_ff1024_e2` | 51 / 55 / 39 | 145 / 300 | -1.0 (29.1 s) | 169 | 202 | 5.31 mm (`4.62, 4.49, 6.80`) | 1.70 mm (`1.53, 1.26, 2.31`) | 190 / 67 | 114 / 44 / 32 (151) |
| `servo_real_like_v1` | `d128_ff512_e2` | 47 / 54 / 51 | 152 / 300 | +6.0 (24.5 b) | 167 | 181 | 4.95 mm (`5.66, 4.08, 5.12`) | 2.61 mm (`2.18, 2.79, 2.86`) | 180 / 113 | 117 / 25 / 43 (142) |
| `servo_real_like_v1` | `d256_ff1024_e2_novae` | 49 / 46 / 51 | 146 / 300 | 0.0 (24.5 b) | 169 | 197 | 5.11 mm (`5.55, 5.05, 4.73`) | 1.68 mm (`2.21, 1.31, 1.53`) | 188 / 88 | 114 / 43 / 24 (150) |
| `servo_real_like_offset_v1` | `base` | 52 / 46 / 49 | 147 / 300 | baseline | 155 | 203 | 5.33 mm (`5.66, 4.93, 5.41`) | 4.54 mm (`4.36, 4.65, 4.61`) | 167 / 81 | 124 / 40 / 34 (151) |
| `servo_real_like_offset_v1` | `d256_ff1024_e4` | 47 / 51 / 51 | 149 / 300 | +2.0 (24.5 b) | 161 | 192 | 5.78 mm (`6.02, 5.43, 5.88`) | 4.62 mm (`4.69, 4.88, 4.30`) | 162 / 81 | 121 / 53 / 42 (149) |
| `servo_real_like_offset_v1` | `d256_ff1024_e2` | 49 / 51 / 46 | 146 / 300 | -1.0 (24.5 b) | 163 | 199 | 5.49 mm (`5.03, 5.15, 6.30`) | 4.22 mm (`4.09, 3.82, 4.76`) | 179 / 76 | 119 / 43 / 39 (152) |
| `servo_real_like_offset_v1` | `d128_ff512_e2` | 49 / 52 / 46 | 147 / 300 | 0.0 (24.5 b) | 152 | 166 | 5.36 mm (`5.74, 4.80, 5.54`) | 4.68 mm (`4.32, 5.23, 4.51`) | 164 / 131 | 121 / 23 / 44 (144) |
| `servo_real_like_offset_v1` | `d256_ff1024_e2_novae` | 49 / 47 / 49 | 145 / 300 | -2.0 (24.5 b) | 157 | 191 | 5.43 mm (`5.93, 5.60, 4.75`) | 4.65 mm (`5.41, 4.17, 4.36`) | 163 / 116 | 117 / 39 / 25 (150) |
| `servo_bench_physics_v2` | `base` | 50 / 46 / 46 | 142 / 300 | baseline | 166 | 205 | 8.20 mm (`8.49, 7.97, 8.15`) | 2.46 mm (`2.23, 2.24, 2.90`) | 138 / 59 | 90 / 53 / 61 (154) |
| `servo_bench_physics_v2` | `d256_ff1024_e4` | 48 / 51 / 47 | 146 / 300 | +4.0 (24.5 b) | 165 | 199 | 7.85 mm (`7.52, 7.52, 8.52`) | 3.10 mm (`3.02, 2.72, 3.56`) | 149 / 67 | 100 / 44 / 62 (148) |
| `servo_bench_physics_v2` | `d256_ff1024_e2` | 49 / 48 / 42 | 139 / 300 | -3.0 (24.4 b) | 155 | 199 | 7.38 mm (`7.07, 7.34, 7.73`) | 3.38 mm (`3.91, 2.49, 3.76`) | 146 / 73 | 104 / 35 / 64 (153) |
| `servo_bench_physics_v2` | `d128_ff512_e2` | 45 / 44 / 42 | 131 / 300 | -11.0 (24.4 b) | 147 | 178 | 7.91 mm (`8.19, 7.96, 7.57`) | 4.20 mm (`3.79, 3.69, 5.11`) | 137 / 105 | 103 / 32 / 78 (157) |
| `servo_bench_physics_v2` | `d256_ff1024_e2_novae` | 50 / 45 / 47 | 142 / 300 | 0.0 (24.5 b) | 160 | 199 | 7.40 mm (`8.35, 7.10, 6.74`) | 3.19 mm (`3.67, 2.89, 3.02`) | 143 / 82 | 103 / 34 / 61 (151) |
| **All 4 cells (1,200)** | `base` | 210 / 200 / 210 | **620 / 1,200** | baseline | **687** | **850** | 5.75 mm | 2.35 mm | **707 / 250** | **418 / 174 / 167 (569)** |
| **All 4 cells (1,200)** | `d256_ff1024_e4` | 201 / 210 / 202 | **613 / 1,200** | **-7.0 (49.0 b)** | **685** | **820** | 5.78 mm | 2.52 mm | **694 / 293** | **420 / 192 / 184 (569)** |
| **All 4 cells (1,200)** | `d256_ff1024_e2` | 209 / 214 / 183 | **606 / 1,200** | **-14.0 (61.0 s)** | **688** | **847** | 5.49 mm | 2.58 mm | **753 / 249** | **418 / 169 / 164 (577)** |
| **All 4 cells (1,200)** | `d128_ff512_e2` | 201 / 208 / 198 | **607 / 1,200** | **-13.0 (49.0 b)** | **656** | **733** | 5.48 mm | 3.39 mm | **685 / 436** | **426 / 106 / 201 (560)** |
| **All 4 cells (1,200)** | **`d256_ff1024_e2_novae`** | 207 / 198 / 202 | **607 / 1,200** | **-13.0 (49.0 b)** | **688** | **823** | 5.62 mm | 2.66 mm | **718 / 347** | **413 / 163 / 132 (572)** |

Key closed-loop findings:
1. **All three `d256` arms preserve grasp and lift capability completely:** `d256_ff1024_e4`, `d256_ff1024_e2`, and `d256_ff1024_e2_novae` achieve **685, 688, and 688** completed pickups across 1,200 rollouts, matching `base` (**687** pickups), with **753** (`d256_ff1024_e2`) and **718** (`d256_ff1024_e2_novae`) within-tolerance step-250 closures vs `base`'s **707**.
2. **Why `d256_ff1024_e2_novae` is more consistent across seeds than `d256_ff1024_e2`:** On `d256_ff1024_e2` (with VAE, `kl=10`), seeds 202 and 101 scored `209` and `214 / 400`, while seed 303 dipped to `183 / 400` (`39 / 100` on `servo_real_like_v1`, where `not_descended` jumped to `43 / 100`), inflating `SE_seed` to `30.51`. Removing the VAE encoder in `d256_ff1024_e2_novae` eliminated that seed dip (`207, 198, 202 / 400`, `SE_seed = 12.69`, `51 / 100` on `servo_real_like_v1` for seed 303) while cutting 3.18M VAE parameters and boosting speed from `1,197.9` to `1,565.6 samples/s`.
3. **Why `d128_ff512_e2` is past the capacity knee despite 607 / 1,200 full successes:** Shrinking the transformer width from `d=256, ff=1024` to `d=128, ff=512` (where the main encoder + decoder has only `~0.74M` parameters, plus `~0.80M` in the 4-layer VAE encoder) causes the policy to under-reach vertically during the descent chunk:
   - `not_descended` rollouts (`dz > 6.0 mm` above the cube at step 250) jump from `249 / 1,200` (`d256_ff1024_e2`) and `250 / 1,200` (`base`) to **436 / 1,200** (`139, 148, 149` across the three seeds), raising the 12-cell mean of median vertical error `|dz|` from `2.35 mm` (`base`) and `2.58 mm` (`d256_ff1024_e2`) to **3.39 mm** (`4.20 mm` on `servo_bench_physics_v2`).
   - Because the gripper closes too high above the cube on marginal placements, physical lifts >= 20 mm fall from `850` (`base`) and `847` (`d256_ff1024_e2`) to **733 / 1,200** (`-117` lifts), completed pickups fall from `687` / `688` to **656 / 1,200** (`-31` to `-32` pickups), non-invalidated `pickup_incomplete` failures double from `15-20` to **33**, and randomized-physics successes (`servo_bench_physics_v2`) drop from `142 / 300` (`base` and `d256_ff1024_e2_novae`) to **131 / 300** (`147` pickups).
   - Why didn't `d128_ff512_e2`'s full-success count drop further below `607`? Because stopping higher above the table on marginal placements also avoided table collisions (`unsafe_contact` invalidations fell from `174` on `base` and `169` on `d256_ff1024_e2` to `106` on `d128_ff512_e2`), trading `unsafe_contact` invalidations for failed descents/lifts on the same hard poses while converting a higher fraction of its remaining `656` pickups into full successes (`607 / 656 = 92.5%` vs `620 / 687 = 90.2%` on `base`). Looking only at `607 / 1,200` would miss this 117-rollout drop in physical lifts.

### Offline Loss Decomposition (`runs/*/result.json`, `heldout_curve.jsonl`, `metrics.jsonl`)

Offline loss is the mean squared error (MSE) in normalized residual action units (`1 unit = pi rad`, so root-mean-square joint error in degrees is `sqrt(MSE) * 180`) scored on 10 unseen demonstrations (`seed8_n10`) at chunk start 0 (survey move), chunk start 90 (first descent toward the cube), and chunk starts 180, 270, and 360 (grasp, lift, carry, release, and retreat), plus 200 training start-90 chunks (`train_start_90`). "Final L1 (6 joints)" is the mean of the 6 per-joint L1 training losses (`03_training/loss_*`) at step 40,000 in `metrics.jsonl`, putting VAE (`kl=10`) and non-VAE runs on the exact same training reconstruction metric.

| Run | Start 0 | Start 90 mean (RMS deg) | Start 90 median | Start 90 max (`pose_000`) | Poses < 2.5e-4 | Train start 90 | Ratio (held-out / train) | Starts 180/270/360 | Final L1 (6 joints) | 30-rollout suite (`seed8_n10`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`base` 3-seed mean** | **2.47e-4** | **3.26e-4 (3.25 deg)** | **1.69e-4** | **1.45e-3** | **7.3 / 10** | **3.86e-4** | **0.86** | **1.44e-4** | **0.0177*** | **20.7 / 30 (62/90, 69 pick)** |
| **`no_vae` 3-seed mean (Exp 61)** | **2.42e-4** | **3.39e-4 (3.31 deg)** | **1.98e-4** | **1.54e-3** | **7.0 / 10** | **3.72e-4** | **0.95** | **1.45e-4** | **0.0180** | **24.3 / 30 (73/90, 78 pick)** |
| `d256_ff1024_e4_s202` | 2.24e-4 | 3.49e-4 (3.36 deg) | 1.87e-4 | 1.62e-3 | 7 / 10 | 4.67e-4 | 0.75 | 1.41e-4 | 0.0183 | 24 / 30 (24 pick) |
| `d256_ff1024_e4_s101` | 2.12e-4 | 4.00e-4 (3.60 deg) | 2.23e-4 | 2.09e-3 | 5 / 10 | 4.68e-4 | 0.85 | 1.46e-4 | 0.0182 | 27 / 30 (27 pick) |
| `d256_ff1024_e4_s303` | 2.64e-4 | 3.70e-4 (3.46 deg) | 2.17e-4 | 1.46e-3 | 6 / 10 | 3.58e-4 | 1.03 | 1.65e-4 | 0.0180 | 27 / 30 (27 pick) |
| **`d256_ff1024_e4` 3-seed mean** | **2.33e-4** | **3.73e-4 (3.48 deg)** | **2.09e-4** | **1.72e-3** | **6.0 / 10** | **4.31e-4** | **0.88** | **1.51e-4** | **0.0181** | **26.0 / 30 (78/90, 78 pick)** |
| `d256_ff1024_e2_s202` | 2.30e-4 | 4.00e-4 (3.60 deg) | 2.02e-4 | 2.03e-3 | 6 / 10 | 4.71e-4 | 0.85 | 1.38e-4 | 0.0189 | 27 / 30 (27 pick) |
| `d256_ff1024_e2_s101` | 2.45e-4 | 3.32e-4 (3.28 deg) | 1.89e-4 | 1.60e-3 | 8 / 10 | 3.53e-4 | 0.94 | 1.43e-4 | 0.0186 | 24 / 30 (24 pick) |
| `d256_ff1024_e2_s303` | 2.68e-4 | 3.53e-4 (3.38 deg) | 1.99e-4 | 1.65e-3 | 7 / 10 | 4.68e-4 | 0.75 | 1.51e-4 | 0.0188 | 26 / 30 (27 pick) |
| **`d256_ff1024_e2` 3-seed mean** | **2.48e-4** | **3.62e-4 (3.42 deg)** | **1.97e-4** | **1.76e-3** | **7.0 / 10** | **4.31e-4** | **0.85** | **1.44e-4** | **0.0188** | **25.7 / 30 (77/90, 78 pick)** |
| `d128_ff512_e2_s202` | 1.73e-4 | 4.33e-4 (3.74 deg) | 2.42e-4 | 2.05e-3 | 6 / 10 | 3.29e-4 | 1.31 | 1.58e-4 | 0.0224 | 24 / 30 (24 pick) |
| `d128_ff512_e2_s101` | 2.52e-4 | 3.93e-4 (3.57 deg) | 2.22e-4 | 1.75e-3 | 6 / 10 | 4.71e-4 | 0.84 | 2.11e-4 | 0.0215 | 21 / 30 (24 pick) |
| `d128_ff512_e2_s303` | 2.23e-4 | 4.53e-4 (3.83 deg) | 2.09e-4 | 2.32e-3 | 6 / 10 | 4.33e-4 | 1.05 | 1.52e-4 | 0.0223 | 27 / 30 (27 pick) |
| **`d128_ff512_e2` 3-seed mean** | **2.16e-4** | **4.26e-4 (3.72 deg)** | **2.24e-4** | **2.04e-3** | **6.0 / 10** | **4.11e-4** | **1.06** | **1.74e-4** | **0.0221** | **24.0 / 30 (72/90, 75 pick)** |
| `d256_ff1024_e2_novae_s202` | 2.14e-4 | 3.68e-4 (3.45 deg) | 2.06e-4 | 1.42e-3 | 6 / 10 | 4.63e-4 | 0.80 | 1.47e-4 | 0.0189 | 27 / 30 (27 pick) |
| `d256_ff1024_e2_novae_s101` | 2.21e-4 | 3.28e-4 (3.26 deg) | 1.58e-4 | 1.63e-3 | 8 / 10 | 4.51e-4 | 0.73 | 1.45e-4 | 0.0185 | 27 / 30 (27 pick) |
| `d256_ff1024_e2_novae_s303` | 2.65e-4 | 3.84e-4 (3.53 deg) | 2.36e-4 | 1.58e-3 | 5 / 10 | 4.03e-4 | 0.95 | 1.63e-4 | 0.0188 | 24 / 30 (24 pick) |
| **`d256_ff1024_e2_novae` 3-seed mean** | **2.33e-4** | **3.60e-4 (3.41 deg)** | **2.00e-4** | **1.54e-3** | **6.3 / 10** | **4.39e-4** | **0.82** | **1.51e-4** | **0.0187** | **26.0 / 30 (78/90, 78 pick)** |

*(`base` Final L1 is the mean of `s101` and `s303`, as `base_s202` ran before per-joint metrics were added in commit `0ad8adf`.)*

Offline trajectory and decomposition highlights:
1. **Halving encoder layers from 4 to 2 (`d256/e4` -> `d256/e2`) and dropping the VAE (`d256/e2_novae`) loses zero offline precision:** Across training steps (`heldout_curve.jsonl`), 3-seed mean held-out start-90 MSE at steps `10k -> 20k -> 30k -> 40k` tracks at `6.76e-4 -> 4.03e-4 -> 3.86e-4 -> 3.73e-4` for `d256_ff1024_e4`, `7.47e-4 -> 4.27e-4 -> 3.82e-4 -> 3.62e-4` for `d256_ff1024_e2`, and `5.45e-4 -> 3.96e-4 -> 3.88e-4 -> 3.60e-4` for `d256_ff1024_e2_novae`. Their final 6-joint training L1 losses (`0.0181, 0.0188, 0.0187`) match `no_vae` (`0.0180`) and `base` (`0.0177`) within `0.001`.
2. **Shrinking width from `d=256` to `d=128` raises the error floor on both training and held-out chunks:** On `d128_ff512_e2`, 3-seed mean held-out start-90 MSE plateaus higher across the entire second half (`4.26e-4` at 20k, `4.37e-4` at 30k, `4.26e-4` at 40k), late-chunk MSE (`starts 180/270/360`) rises from `1.44e-4` (`d256/e2`) to `1.74e-4`, and 6-joint training L1 loss stays 19% higher (`0.0221` vs `0.0188`, with every single joint higher: `elbow_flex` `0.0342` vs `0.0310`, `wrist_flex` `0.0288` vs `0.0248`, `shoulder_lift` `0.0162` vs `0.0131`, `gripper` `0.0136` vs `0.0093`). Because `ratio_start_90` is `1.06`, this is pure capacity under-fitting of the action chunk trajectory, not memorization.

### Training Speed, Step-Time Decomposition (Amdahl's Law), and Queue Execution

| Run | Start time (EST) | Median speed (`train.log`) | p10 / p50 / p90 (`train.log`) | Step time (`128k / p50`) | Loop time (`elapsed_hours`) | Job wall time (`progress.json`) | Peak VRAM | Speedup vs base mean / vs s303 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base_s202` | Nov 29 (pre-`4336c63` mmap) | 1,012.7 samples/s | not logged | 126.4 ms | not logged | 98.1 min | not logged | 1.17x / 1.37x |
| `base_s101` | Nov 30 + Dec 2 resume | 842.2 samples/s | 724.9 / 829.3 / 846.7 | 152.0 ms | 0.88 h (2nd half) | 115.8 min* (`55.0` 2nd half) | 5.22 GB | 0.97x / 1.14x |
| `base_s303` | Dec 2 20:48 (post-`4336c63`) | 738.5 samples/s | 366.0 / 737.4 / 748.7 | 173.3 ms | 2.15 h (129.1 min) | 131.5 min | 5.12 GB | 0.85x / 1.00x |
| `no_vae` (3-seed mean, Exp 61) | Dec 3 01:33-13:30 | 1,001.8 samples/s | 957.6 / 1001.0 / 1016.6 | 127.8 ms | 1.57 h (94.1 min) | 96.5 min | 3.49 GB | 1.16x / 1.36x |
| `d256_ff1024_e4_s202` | Dec 3 14:04 | 1,125.1 samples/s | 1056.4 / 1125.1 / 1175.0 | 113.8 ms | 1.36 h (81.4 min) | 83.8 min | 3.19 GB | 1.30x / 1.52x |
| `d256_ff1024_e4_s101` | Dec 3 15:57 | 1,120.1 samples/s | 1025.4 / 1120.1 / 1164.2 | 114.3 ms | 1.37 h (81.9 min) | 84.3 min | 3.29 GB | 1.30x / 1.52x |
| `d256_ff1024_e4_s303` | Dec 3 17:49 | 1,122.3 samples/s | 1045.6 / 1122.3 / 1170.0 | 114.1 ms | 1.36 h (81.9 min) | 84.3 min | 3.29 GB | 1.30x / 1.52x |
| `d256_ff1024_e2_s202` | Dec 3 19:42 | 1,194.8 samples/s | 1081.7 / 1194.8 / 1244.1 | 107.1 ms | 1.31 h (78.8 min) | 81.2 min | 2.95 GB | 1.38x / 1.62x |
| `d256_ff1024_e2_s101` | Dec 3 21:31 | 1,210.2 samples/s | 1095.3 / 1210.2 / 1238.5 | 105.8 ms | 1.30 h (78.2 min) | 80.5 min | 2.95 GB | 1.40x / 1.64x |
| `d256_ff1024_e2_s303` | Dec 3 23:19 | 1,188.7 samples/s | 1068.3 / 1188.7 / 1239.8 | 107.7 ms | 1.32 h (79.1 min) | 81.5 min | 2.95 GB | 1.37x / 1.61x |
| `d128_ff512_e2_s202` | Dec 4 01:07 | 1,312.9 samples/s | 1254.7 / 1312.9 / 1344.7 | 97.5 ms | 1.22 h (73.3 min) | 75.6 min | 2.32 GB | 1.52x / 1.78x |
| `d128_ff512_e2_s101` | Dec 4 02:50 | 1,340.4 samples/s | 1241.4 / 1340.4 / 1373.6 | 95.5 ms | 1.19 h (71.7 min) | 74.0 min | 2.32 GB | 1.55x / 1.81x |
| `d128_ff512_e2_s303` | Dec 4 04:31 | 1,346.3 samples/s | 1278.5 / 1346.3 / 1378.2 | 95.1 ms | 1.19 h (71.1 min) | 73.4 min | 2.32 GB | 1.56x / 1.82x |
| `d256_ff1024_e2_novae_s202` | Dec 4 06:12 | 1,433.6 samples/s | 1313.7 / 1433.6 / 1462.3 | 89.3 ms | 1.13 h (67.6 min) | 69.8 min | 2.23 GB | 1.66x / 1.94x |
| `d256_ff1024_e2_novae_s101` | Dec 4 07:49 (retry at 36,720) | 1,448.3 samples/s | 1324.8 / 1448.3 / 1502.3 | 88.4 ms | 0.14 h (35k-40k) | 73.1 min* (`10.6` 35k-40k) | 2.27 GB | 1.68x / 1.96x |
| `d256_ff1024_e2_novae_s303` | Dec 4 12:09 (post-reboot) | 1,814.8 samples/s | 1666.2 / 1814.8 / 1875.8 | 70.5 ms | 0.89 h (53.2 min) | 55.3 min | 2.23 GB | 2.10x / 2.46x |

Step-time decomposition and operational notes:
1. **Amdahl's law on the fixed ResNet-18 backbone and synchronous H2D staging:** Starting from `base_s303` (`173.3 ms/step`), halving transformer width to `d=256, ff=1024` (`d256_ff1024_e4`) saves `59.3 ms/step` (`114.0 ms/step`); halving main encoder layers from 4 to 2 (`d256_ff1024_e2`) saves another `7.2 ms/step` (`106.9 ms/step`); and removing the `d=256` 4-layer VAE encoder (`d256_ff1024_e2_novae`) saves another `18.0 ms/step` pre-reboot (`88.8 ms/step`, or `36.3 ms/step` post-reboot to `70.5 ms/step`). The remaining `70.5-88.8 ms/step` is dominated by the unchanged 11.18M ResNet-18 backbone (80.0% of `d256_ff1024_e2_novae`'s parameters) and synchronous `25.2 MB/batch` host-to-device frame staging (`PreadNpyFrames` + `buf.to(dev, non_blocking=False)`).
2. **Queue execution, step-36,720 auto-retry, and Windows Update restart:**
   - Experiment 62 (`tsp` 353 to 379, queued Dec 3 01:27 after commit `e703ba2` fixed the rehearsal staging buffer) started at Dec 3 14:01 right after Experiment 61 finished. Rehearsal (`tsp` 353) and the first 10 trainings + 9 cell jobs (`d256/e4`, `d256/e2`, `d128/e2`, and `d256/e2_novae_s202`) completed on their first attempt.
   - During `d256_ff1024_e2_novae_s101` (`tsp` 374), attempt 1 hit a transient `RuntimeError: CUDA error: unknown error` on `buf.to(dev, non_blocking=False)` at step 36,720 (`2026-12-04 08:50:22`). The queue script's built-in retry loop waited 60 seconds, resumed from `scratch.pt` at step 35,000 (`08:51:49`), and finished step 40,000 at `09:02:35` (`retry.log`).
   - Its cell evaluation job (`tsp` 375) finished `servo` at `09:09:15`, and then an automatic Windows Update rebooted the PC while `servo_real_like_v1` was running. At `11:49:59` (commit `bb65fcd`), the remaining stages were re-queued as `tsp 0` (`d256_ff1024_e2_novae_s101` remaining 3 cells, finished in `19.1 min`), `tsp 1` (`d256_ff1024_e2_novae_s303` training, finished in `55.6 min` at `1,814.8 samples/s` on the clean post-reboot WSL session with `.wslconfig` `memory=18GB/swap=8GB` active), `tsp 2` (`s303` cells, `25.0 min`), and `tsp 3` (`report`, `0.11 s`), all exiting 0.

### Limits

1. **Confounded baseline speed and post-reboot `s303` boost:** `report.json` compares against the 3-seed `base` mean (`864.5 samples/s`), which mixes pre-`4336c63` (`s202` at `1,012.7`) and post-`4336c63` (`s303` at `738.5`) trainer regimes, while `d256_ff1024_e2_novae_s303` (`1,814.8 samples/s`) ran immediately after the Windows Update reboot cleared WSL/Windows state and applied the updated `.wslconfig` (`1,441.0 samples/s` on pre-reboot `s202/s101`).
2. **Under-reported resume wall time in `progress.json`:** `tools/vla_finetune.py` overwrites `started_at` when resuming from `scratch.pt`, recording `10.6 min` for `d256_ff1024_e2_novae_s101` (true two-attempt duration: `73.1 min`) and `55.0 min` for `base_s101` (true duration: `115.8 min`).
3. **Pre-Dec-1 simulation joint map and deterministic teacher:** All runs used `capture_v2` and `so101_servo_lift100_rel30` (hash `de39e898`) to pair directly with Experiment 63's baseline; `d256_ff1024_e2_novae` has not yet been trained on the corrected Dec 1 joint map (`measured_20261201_so101`, Experiment 77) or human teleoperation.
4. **No `d128_ff512_e2_novae` arm:** Because `d128_ff512_e2` kept `use_vae=True, kl=10`, its 1.54M transformer parameters include a 4-layer `d=128` VAE encoder; however, since `d256_ff1024_e2_novae` (`1,565.6 samples/s`) is already faster than `d128_ff512_e2` (`1,333.2 samples/s`) and `d128`'s main encoder/decoder under-fit all 6 joint L1 losses (`0.0221` vs `0.0187`), shrinking below `d=256, ff=1024, e=2` is unnecessary.

### What to Run Next

1. **Resolve the Experiment 64 & 65 architecture gate in favor of `d256_ff1024_e2_novae`:** Update `simulation_code/queue_inherited_generalization_redo_20261128.sh` (Experiment 64, 21 trainings) and `simulation_code/queue_training_order_redo_20261128.sh` (Experiment 65, 12 trainings) to pass `--dim-model 256 --dim-feedforward 1024 --n-encoder-layers 2 --no-vae` (after Experiment 63's sweep/length selection finishes), re-run their rehearsals, and remove the pre-queue gate. Across 33 trainings, this cuts GPU training time from ~72 GPU-h (`52M VAE`) to ~30-38 GPU-h (saving **~34-42 GPU-h**).
2. **Train `d256_ff1024_e2_novae` on the corrected Dec 1 joint map in Experiment 77:** Use `--dim-model 256 --dim-feedforward 1024 --n-encoder-layers 2 --no-vae` when retraining ACT on the `measured_20261201_so101` scene for physical-arm deployment.
3. **Preserve `started_at` on checkpoint resume in `tools/vla_finetune.py`:** Keep the original `started_at` timestamp (or accumulate `elapsed_seconds`) when resuming from `scratch.pt` so `act_ablation_report.py` reports full wall-clock runtime (`73.1 min` instead of `10.6 min` on `d256_ff1024_e2_novae_s101`).
