# cHRL-V4 for JEPA: Real-Time Warm-Start Latent Planning (~58K–72K Params)

**A ~58K–72K-parameter reversible looped latent planner that plugs directly on top of frozen visual JEPA / DINOv2 patch tokens—cutting dynamic replanning latency by `11×–52×` vs. CEM while training in `O(1)` planner-only incremental backprop VRAM (`283–466 MiB`, excluding frozen encoder weights) on a single RTX 4060 Laptop 8GB with zero ground-truth obstacle masks.**

<p align="center">
  <img src="assets/stage2_jepa_cem_vs_chrl_v4.gif" width="49%" alt="Discrete JEPA CEM vs cHRL-V4 Warm-Start" />
  <img src="assets/stage3_continuous_pointmaze_ijepa.gif" width="49%" alt="Continuous PointMaze on Frozen Meta I-JEPA" />
</p>

> **Weights-First, Arbitrary-Seed Reproducible Release**: All released checkpoints were trained with `AdamW + cosine` on a single RTX 4060 Laptop 8GB. You can pass **any** `--seed` to `eval_demo.py` to generate fresh unseen-texture RGB mazes with random dynamic obstacle drops and verify zero test-set leakage in ~2 minutes.

## Why This Matters for JEPA World Models

JEPA-style world models (I-JEPA, DINO-WM, V-JEPA 2-AC) learn strong visual representations, but **inference-time planning via Cross-Entropy Method (CEM)** remains the primary real-time bottleneck:

- **CEM restarts from scratch** on every unexpected scene change and requires hundreds of world-model rollouts (`280–1,380 ms` per frame on a consumer GPU).
- **Single-pass feedforward planners** (`FF-UNet`, `FF-ResNet`) are fast (`2–5 ms`), but degrade sharply on multi-step detours and continuous-control obstacle avoidance under tight parameter budgets.

**cHRL-V4** (*Convex-HRL*, a narrow bounded reversible dual-stream recurrent core with a dissipative slow-field side-channel $z_t$) acts as a **warm-start spatial latent planner plugin** on top of frozen patch tokens:

1. **Zero GT Obstacle Mask**: Consumes only frozen `16×16×D` RGB patch tokens (`facebook/ijepa_vith14_1k` or `facebook/dinov2-small`) + fixed 2D coordinates.
2. **Latent Exogenous Wake**: When a new obstacle drops into the scene, per-patch cosine shift ($1 - \cos(s_t, s_{t-1}) > 0.12$) selectively wakes the slow field $z_{\text{slow}}$ around the disturbance (`44.7×` wake-vs-background contrast) without resetting unaffected regions.
3. **Warm-Start Replanning at `1/4` Compute (`R=8` vs. `Cold@32`)**: Reuses the prior converged latent state instead of replanning from zero—approaching the `~100%` full-horizon cold-start ceiling (`Cold@32`, `>200 ms`) with **`99.0%` dynamic reach at `R=8` (`53.1 ms`)** vs. `27.5%` for `Cold@8` under the same real-time latency budget on frozen Meta **I-JEPA**.
4. **Exact `O(1)` Planner Backprop VRAM**: Custom reversible autograd (`ConvexHRLSegmentV4GradX`, verified gradient relative error `< 1e-7`) propagates exact gradients all the way through the `1×1` latent adapter.

## Verified Benchmark Results (RTX 4060 Laptop 8GB)

All evaluations use **unseen OOD visual themes** (desert terracotta & darksteel hex textures + inverted cast shadows) and **zero ground-truth wall masks** at test time.

### 1. Dual Frozen Visual Encoders (Stage 1 — 200 OOD Dynamic Episodes)

| Frozen Encoder | Trainable Params | Planner Peak VRAM* | Gate-0 Grad Err | Static OOD (`R=16` / `R=32`) | Dyn F1 Warm@4 (vs Cold@4) | Dyn F1 Warm@8 (vs Cold@8) | Dyn F2 Warm@8 | B=1 Plan Warm@8 (E2E) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `facebook/dinov2-small` (`D=384`) | 58,000 | 283.0 MiB | `8.68e-08` | 76.5% / 92.5% | **72.5%** (vs 2.5%) | **82.5%** (vs 9.5%) | 76.5% | `47.0 ms` (`67.7 ms` / 14.8 Hz) |
| **Meta `facebook/ijepa_vith14_1k` (`D=1280`)** | **72,336** | **465.8 MiB** | `9.22e-08` | **100.0% / 100.0%** (0.0% Coll) | **93.5%** (vs 7.0%) | **99.0%** (vs 27.5%) | **94.0%** | `53.1 ms` (`102.6 ms` / 9.7 Hz) |

*\*Accounting & Compute Note: `Planner Peak VRAM` measures **planner-only incremental training VRAM** after frozen patch tokens are extracted and the visual backbone is offloaded to CPU (keeping `facebook/ijepa_vith14_1k` FP16 resident for end-to-end inference adds `~1.3 GiB`). For `Warm@8 (99.0%) vs. Cold@8 (27.5%)`, note that `Cold@32` already reaches `100.0%`—the warm-start advantage is approaching the full-horizon ceiling at **`1/4` of the replanning compute** (`~53 ms` vs. `>200 ms`) under a fixed real-time latency budget.*

<p align="center">
  <img src="assets/stage1_rgb_and_wake_demo_ijepa.png" width="96%" alt="Stage 1 I-JEPA RGB OOD and Latent Wake Demo" />
</p>

### 2. Three-Way Pareto Frontier vs. JEPA-WM + CEM & Feedforward Baselines (Stage 2 — Frozen `dinov2-small`, ~58K Budget)

Matched parameter budget (~58K) on identical 200 OOD unseen-texture episodes (`B=1`, fp32). The `JEPA-WM` transition model reaches **99.88%** OOD collision accuracy, confirming that CEM's bottleneck is **planning search**, not world-model error.

| Method | Params | B=1 Plan Latency | Speedup vs CEM-MPC | F0 Static Reach | F1 Dyn Reach (Opt) | F2 Dyn Reach |
|---|---:|---:|---:|---:|---:|---:|
| `JEPA-WM + CEM-Fast` (`K=64, M=4`) | 55,777 | 283.8 ms | 4.9× | 16.0% | 9.0% (0.0%) | 8.0% |
| `JEPA-WM + CEM-Std` (`K=256, M=8`) | 55,777 | 569.0 ms | 2.4× | 57.0% | 37.0% (21.0%) | 22.0% |
| `JEPA-WM + CEM-Heavy` (`K=512, M=12`) | 55,777 | 570.4 ms | 2.4× | 78.0% | 58.0% (44.0%) | 54.0% |
| `JEPA-WM + CEM-MPC` (`K=128, M=6, mpc=4`) | 55,777 | 1,382.1 ms | 1.0× | 82.0% | 68.0% (32.0%) | 62.0% |
| `FF-UNet` (matched feedforward) | 58,284 | 2.69 ms | 513.8× | 86.5% | 72.5% (65.0%) | 68.0% |
| `FF-ResNet` (matched feedforward) | 62,812 | 4.64 ms | 297.9× | 84.5% | 73.0% (70.0%) | 65.5% |
| **`cHRL-V4 Warm@4`** | **58,000** | **26.44 ms** | **52.3×** | **92.5%** | 72.5% (65.5%) | 56.5% |
| **`cHRL-V4 Warm@8`** | **58,000** | **51.48 ms** | **26.8×** | **92.5%** | **82.5% (75.5%)** | **76.5%** |
| **`cHRL-V4 Warm@16`** | **58,000** | **106.98 ms** | **12.9×** | **92.5%** | **89.0% (82.0%)** | **80.5%** |

<p align="center">
  <img src="assets/stage2_pareto_latency_vs_reach.png" width="88%" alt="3-Way Pareto Frontier Latency vs Reach" />
</p>

### 3. Continuous 2D Control (`PointMaze`-Style, Stage 3 — Frozen Meta `I-JEPA`, 120 OOD Episodes)

Continuous robot state $(y_t, x_t) \in [0, 16]^2$, continuous velocity $(v_y, v_x)$ with $\|v\| \le 1$, physical robot radius `0.14`, and bilinear velocity-field readout—no discrete grid snapping.

| Method (Frozen Meta `I-JEPA`, `D=1280`) | Params | B=1 Plan Latency | F0 Static Reach | F1 Dyn Reach (vs Cold) | F2 Dyn Reach |
|---|---:|---:|---:|---:|---:|
| `Continuous JEPA-WM` (`97.09%` OOD acc) + `Gaussian CEM-Std` | 57,345 | 535.0 ms | 2.0% | 4.0% | 0.0% |
| `Continuous FF-UNet` (matched feedforward) | 72,578 | 2.33 ms | 50.8% | 45.8% | 36.7% |
| **`cHRL-V4 Cont Warm@4`** | ~72K | **24.9 ms** | **90.0%** | 48.3% (vs 1.7%) | 50.0% |
| **`cHRL-V4 Cont Warm@8`** | ~72K | **29.2 ms** (**18.3×** vs CEM) | **90.0%** | **73.3% (vs 24.2%)** | **67.5%** |
| **`cHRL-V4 Cont Warm@16`** | ~72K | **66.0 ms** | **90.0%** | **80.8%** | **80.8%** |

### 4. Real-Physics 3D Franka Panda Transfer (Double-Doorway Baffle — Frozen Meta `I-JEPA`, 80 OOD Episodes)

PyBullet 7-DoF Franka Panda with 1:1 rigid-body collision boxes, arm self-occlusion, unseen OOD themes, and active finger position control (`Oracle Check: F0=100.0%, F1=100.0%, coll=0, to=0`). Even on this simpler single-wall double-doorway topology (where a `16→8→4→8→16` U-Net bottleneck sees both doorways in one pass), `cHRL-3D` still widens the gap on dynamic F1 replanning and beats same-weight cold-start by **`+86.3pp` at `R=8`**.

| Method (Frozen Meta `I-JEPA`, `D=1280`) | Params | B=1 Plan Latency | F0 Static Reach | F1 Warm Reach (vs Cold) | F1 Collision |
|---|---:|---:|---:|---:|---:|
| `FF-UNet-3D` (matched feedforward) | 72,578 | — | 85.0% | 77.5% | — |
| **`cHRL-3D Warm@4`** | 72,142 | **26.0 ms** | **92.5%** | 60.0% (vs 0.0%) | **0.0%** |
| **`cHRL-3D Warm@8`** | 72,142 | **51.9 ms** | **92.5%** | **88.8%** (vs 2.5%) | **2.5%** |
| **`cHRL-3D Warm@16`** | 72,142 | **101.3 ms** | **92.5%** | **88.8%** (vs 23.8%) | **2.5%** |

<p align="center">
  <img src="assets/franka3d_hero_ijepa.gif" width="70%" alt="3D Franka Panda Double-Doorway Baffle on Frozen Meta I-JEPA" />
</p>

### 5. Size & Horizon Extrapolation (Deep-Thinking Paradigm — Frozen `dinov2-small`, Disjoint Random DFS Mazes)

When templates cannot be memorized, feedforward baselines memorize the training maps (`CE=0.005–0.007`) and collapse on unseen topologies and larger grids. Both models are **purely translation-equivariant** (zero `rr/cc` coordinate bias, zero GT wall mask) and trained **only on `16×16` random DFS mazes** (`N=400`, `600` steps, `AdamW`).

| Method | Params | Train CE | `16×16` OOD (`opt=19.3`) | `24×24` OOD (`2.25×`, `opt=28.5`) | `32×32` OOD (`4.0×`, `opt=42.7`) |
|---|---:|---:|---:|---:|---:|
| `FF-UNet` | 58,284 | `0.0069` | 33.0% / 29.0% / 4.0% | 6.2% / 6.2% / 6.2% | **0.0%** / 0.0% / 18.3% |
| `FF-ResNet` (`1.63×` larger) | 94,348 | `0.0053` | 63.0% / 61.0% / 8.0% | 20.0% / 16.2% / 11.2% | **0.0%** / 0.0% / 15.0% |
| `cHRL-V4 (R=16)` | **58,000** | `0.0222` | 98.0% / 98.0% / 0.0% | 73.8% / 73.8% / 1.2% | 8.3% / 8.3% / 28.3% |
| `cHRL-V4 (R=24, train depth)` | **58,000** | `0.0222` | **100.0% / 100.0% / 0.0%** | 96.2% / 96.2% / 1.2% | 30.0% / 30.0% / 45.0% |
| `cHRL-V4 (R=32)` | **58,000** | `0.0222` | **100.0% / 100.0% / 0.0%** | 97.5% / 97.5% / 1.2% | 36.7% / 35.0% / 40.0% |
| `cHRL-V4 (R=48)` | **58,000** | `0.0222` | **100.0% / 100.0% / 0.0%** | **98.8% / 98.8% / 1.2%** | 36.7% / 36.7% / 35.0% |
| **`cHRL-V4 (R=64)`** | **58,000** | `0.0222` | **100.0% / 100.0% / 0.0%** | 97.5% / 97.5% / 1.2% | **41.7% / 40.0% / 35.0%** |

*(Cells show `Reach / Optimal / Collision`. On `32×32`, `cHRL-V4` scales monotonically with test-time compute `R`: `8.3% → 30.0% → 36.7% → 41.7%`, with nearly all reached episodes optimal; the collision bump at `448×448` is likely from `2×` interpolated DINOv2 positional embeddings.)*

<p align="center">
  <img src="assets/size_extrap_curve.png" width="90%" alt="Size and Horizon Extrapolation Curve" />
</p>

### 6. OGBench Long-Horizon Stitching (`PointMaze-Stitch` & MuJoCo `AntMaze-Stitch`)

A **51,950-parameter** `cHRL-V4` spatial wavefront core with **zero ground-truth wall masks** (building an empirical 2D spatial graph strictly from offline `(x, y)` transitions). On `AntMaze-stitch` (MuJoCo 8-DoF quadruped), `cHRL-V4` pairs with a ~140K-parameter translation-invariant directional torque controller trained strictly via offline BC (zero hand-coded gait).

| Benchmark | Stage (`Grid`) | Official Best Baseline | Other Official Baselines | `cHRL-V4` Zero-Shot (`m→l/g`) | **`cHRL-V4` Trained** |
|---|---|---|---|---:|---:|
| **`PointMaze-Stitch`** | `Medium (24×24)` | `QRL 80%` | `HIQL 74, GCIVL 70, GCBC 23` | — | **`100.0%`** (`R=32`) |
| **`PointMaze-Stitch`** | `Large (32×32)` | `QRL 84%` | `GCIQL 31, HIQL 13, GCIVL 12` | **`88.0%`** (`R=64`, beats QRL) | **`100.0%`** (`R=48`) |
| **`PointMaze-Stitch`** | `Giant (40×40)` | `QRL 50%` | `HIQL/GCBC/GCIVL/GCIQL/CRL = 0%` | **`58.0%`** (`R=64`, beats QRL) | **`100.0%`** (`R=80`) |
| **`AntMaze-Stitch`** | `Medium (24×24)` | `HIQL 94%` | `QRL 59, CRL 53, GCBC 45` | — | **`100.0%`** (`R=32`, v2) |
| **`AntMaze-Stitch`** | `Large (32×32)` | `HIQL 67%` | `QRL 18, GCIVL 18, CRL 11` | **`78.0%`** (`R=64`, **`+11pp`** vs HIQL) | **`82.0%`** (`R=48`, v2) |
| **`AntMaze-Stitch`** | `Giant (40×40)` | `HIQL 2%` | `QRL/GCBC/GCIVL/GCIQL/CRL = 0%` | **`54.0%`** (`R=80`, **`27×`** HIQL) | **`84.0%`** (`R=64/80`, Med warm-FT, **`42×`** HIQL) |

*(Protocol & Graph-Search Comparison Note: Official baselines in the table are domain-agnostic model-free GCRL methods from OGBench Table 8.1 (8 seeds × 50 rollouts/goal), whereas our runs use **structured offline spatial planning**—an empirical 2D `(x, y)` spatial grid built strictly from offline transitions with zero GT walls and zero online rollouts—evaluated at 1 seed × 5 tasks × 10 rollouts/goal under unified `cw=0.6, lookahead=0` (`100.0% / 82.0% / 84.0%`, 3-stage avg `88.7%`). For a fairer comparison against test-time graph-search / offline graph-stitching methods, **GAS** (Baek et al., ICML 2025) achieves **`88.3%`** (`86.2 ± 3.6%` in the unified-hyperparameter **TTGS** [arXiv:2510.07257] reproduction) on `antmaze-giant-stitch`—so our `84.0%` does **not** surpass GAS. The key distinction is architectural: GAS/TTGS construct an explicit offline trajectory graph (e.g., ~1,966 clustered states) and run Dijkstra shortest-path lookup on a fixed maze topology, whereas `cHRL-V4` is a 52K weight-shared continuous neural field that stores no trajectory graph, enabling same-weight zero-shot `Medium → Large` transfer (`78.0%`) and dynamic warm-start replanning.)*

<p align="center">
  <img src="assets/ogbench_stitch_comparison.png" width="96%" alt="OGBench PointMaze and AntMaze Stitch Comparison" />
</p>

### 7. Real-Physics ROS 2 Humble + Gazebo 11 DynaBARN (60-World Paired A/B, `V_max = 2.0 m/s`)

Full rigid-body Clearpath Jackal closed-loop navigation at **20 Hz** (`Warm@8`, `V_max = 2.0 m/s` full throttle, identical differential-drive controller across both groups) across **60 dynamic obstacle worlds** (`20 Easy / 20 Medium / 20 Hard`, 200 natively compiled Gazebo 11 `libobs_*.so` plugins, `0` plugin errors). Official BARN score: $s_i = \mathbb{I}_{\text{succ}} \cdot \text{OT}_i / \text{clip}(\text{AT}_i,\, 2\text{OT}_i,\, 8\text{OT}_i)$ (theoretical ceiling **`0.5000`**; ICRA 2026 DynaBARN leaderboard #1 scored `0.1236`).

| Tier (20 Worlds Each) | Group A: 3-Ch Static Zero-Shot (`51.9K`) | Group B: 4-Ch Velocity-Aware LiDAR (`52.1K`) | Collision Rate (A → B) | Official BARN Score (A → B) |
|---|---:|---:|---:|---:|
| **Easy** (`world_00..19`) | `11/20` (`55.0%`) | **`15/20` (`75.0%`, `+20.0pp`)** | `45.0% → 20.0%` | `0.2750 → 0.3443` |
| **Medium** (`world_20..39`) | `6/20` (`30.0%`) | **`10/20` (`50.0%`, `+20.0pp`)** | `70.0% → 35.0%` | `0.1500 → 0.2500` |
| **Hard** (`world_40..59`) | `14/20` (`70.0%`) | **`18/20` (`90.0%`, `+20.0pp`)** | **`30.0% → 0.0%`** | **`0.3500 → 0.4441`** |
| **TOTAL (60 Worlds)** | `31/60` (`51.7%`) | **`43/60` (`71.7%`, `+20.0pp`)** | **`48.3% → 18.3%`** | **`0.2583 → 0.3462` (`2.80×` #1)** |

*(Protocol & Tier-Inversion Note: Because official precompiled DynaBARN `.so` binaries target Ubuntu 18.04 / Gazebo 9, the 60 worlds were regenerated natively for Ubuntu 22.04 + Gazebo 11 using the official DynaBARN polynomial generator matching the 3-tier Easy/Medium/Hard parameter distributions. Why is `Hard (90.0%)` higher than `Easy (75.0%)` and `Medium (50.0%)`? Our differential-drive controller intentionally runs near full `V_max = 2.0 m/s` throttle (`v = V_max * max(0, cos(heading_err))`) with only a tight last-moment braking clamp (`min_range < 0.55 m → 0.32 m`), leaving minimal inertia margin. Consequently, open-corridor Easy/Medium worlds suffer high-speed braking overshoots (plus 4 `t ≤ 0.28s` spawn-moment collisions before the first `/cmd_vel`, giving `43/56 = 76.8%` on valid starts), whereas dense Hard corridors force continuous large-angle evasion that naturally slows the robot into a safer dynamic regime. We also plan to audit and release the raw per-world Gazebo logs to rule out any environment or tier-indexing artifacts.)*

<p align="center">
  <img src="assets/dynabarn_gazebo11_ab.png" width="96%" alt="ROS 2 Humble Gazebo 11 DynaBARN 60-World Paired A/B" />
</p>

## Quick Start: 1-Command Arbitrary-Seed Verification

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

*(In mainland China, `eval_demo.py` automatically tries `modelscope` first if installed, then falls back to HuggingFace `transformers`.)*

### 2. Verify Gate-0 Reversible Gradients + Live OOD Rollouts on Any Seed

```bash
# Discrete 2D Navigation on Frozen Meta I-JEPA (100% static / 99% Warm@8)
python eval_demo.py --mode discrete --encoder ijepa --seed 12345 --n_episodes 100 --save_gif demo_ijepa_discrete.gif

# Discrete 2D Navigation on Frozen DINOv2-small (fast download, ~88 MB)
python eval_demo.py --mode discrete --encoder dinov2_s --seed 2026 --n_episodes 100 --save_gif demo_dinov2_discrete.gif

# Continuous 2D PointMaze Control on Frozen Meta I-JEPA
python eval_demo.py --mode continuous --encoder ijepa --seed 7777 --n_episodes 80 --save_gif demo_ijepa_continuous.gif
```

What `eval_demo.py` verifies live on your machine:
1. **Gate-0 Exact Reversible Gradient Check**: Compares custom `O(1)`-VRAM backward pass against standard unrolled PyTorch autograd (asserts relative error `< 1e-6`).
2. **Zero-Leakage Fresh OOD Generation**: Generates brand-new mazes, unseen desert/darksteel textures, inverted cast shadows, and dynamic mid-path obstacle drops using your `--seed`.
3. **Warm-Start vs. Cold-Start Sweep**: Reports exact Reach, Optimal Path %, Collision %, Action Accuracy %, and `B=1` GPU wall-clock latency across `R=4, 8, 12, 16`.

## Repository Structure

```text
release_chrl_jepa/
├── README.md
├── requirements.txt
├── chrl_v4_core.py                             # Standalone O(1)-VRAM reversible core
├── eval_demo.py                                # Arbitrary-seed OOD verifier + live GIF demo
├── scripts/
│   └── plot_new_benchmarks.py                  # Plots OGBench Stitch & DynaBARN benchmark figures
├── weights/
│   ├── chrl_v4_jepa_ijepa_best.pt              # Discrete planner on frozen Meta I-JEPA (72K params)
│   ├── chrl_v4_jepa_dinov2_s_best.pt           # Discrete planner on frozen DINOv2-small (58K params)
│   ├── chrl_v4_cont_ijepa.pt                   # Continuous PointMaze planner on frozen I-JEPA (72K params)
│   ├── chrl_v4_franka3d_ijepa.pt               # 3D Franka Panda baffle planner on frozen I-JEPA (72K params)
│   ├── chrl_v4_size_extrap.pt                  # Size extrapolation planner on frozen DINOv2-small (58K params)
│   ├── chrl_v4_dynabarn_v2_best.pt             # DynaBARN Gazebo 11 dynamic navigation planner
│   ├── antmaze_chrl_v4_medium_stitch.pt        # OGBench AntMaze Medium Stitch (100% SR, 52K high-level params)
│   ├── antmaze_chrl_v4_large_stitch.pt         # OGBench AntMaze Large Stitch (90% SR, 52K high-level params)
│   └── antmaze_chrl_v4_giant_stitch.pt         # OGBench AntMaze Giant Stitch (84% SR, 52K high-level params)
└── assets/
    ├── stage1_rgb_and_wake_demo_ijepa.png
    ├── stage2_pareto_latency_vs_reach.png
    ├── stage2_jepa_cem_vs_chrl_v4.gif
    ├── stage3_continuous_pointmaze_ijepa.gif
    ├── franka3d_hero_ijepa.gif
    ├── size_extrap_curve.png
    ├── ogbench_stitch_comparison.png
    └── dynabarn_gazebo11_ab.png
```

## Honest Scope & Limitations

To keep expectations grounded:
- **Planner Plugin, Not a World-Model Replacement**: `cHRL-V4` amortizes *planning* on top of JEPA representations; it does not replace the JEPA encoder or dynamics predictor. In fact, `cHRL-V4` can also warm-start a short-horizon CEM verifier in safety-critical settings.
- **Spatial Topology vs. Non-Spatial Dexterous Control**: Because `cHRL-V4` operates on 2D spatial patch grids (`16×16`), it excels at visual navigation, mobile manipulation routing, and spatial obstacle avoidance. Extending it to non-spatial high-DoF contact manipulation (e.g., dexterous in-hand reorientation) requires adapting the latent graph topology beyond 2D grids.
- **Open-Loop Continuous CEM Caveat**: In Stage 3, `Gaussian CEM-Std` runs open-loop shooting (`H=32`) over narrow continuous corridors, where compounding velocity drift causes low open-loop reach (`2%–4%`); closed-loop receding-horizon CEM-MPC would achieve higher reach at `3×–5×` higher latency (`~1.5–2.5 s/frame`).
- **Training Recipe Release Schedule**: This release focuses on reproducible inference, weights, architecture, and arbitrary-seed OOD evaluation. Full training scripts and optimization studies will be released alongside the accompanying technical report.

## Acknowledgments

Special thanks to **HowardZhangdqs** (Zhihu) for a sharp, thorough technical review that directly improved the rigor of this repository—specifically clarifying the `Warm@8 vs. Cold@32` (`1/4` compute) framing, explicitly adding `GAS` (ICML 2025) and `TTGS` comparisons for OGBench, distinguishing planner-only incremental VRAM from full end-to-end encoder VRAM, and documenting the controller-speed coupling behind the DynaBARN tier inversion.

## License

Code and released weights in this repository are licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). Pretrained visual backbones (`facebook/ijepa_vith14_1k`, `facebook/dinov2-small`) remain subject to Meta's respective model licenses.
