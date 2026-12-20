# LPWM Horizon Degradation Curve: When Does LPWM Start Hallucinating?

An empirical evaluation of long-horizon autoregressive rollout stability in **Latent Particle World Models (LPWM)** (Daniel et al., ICLR 2026), pushing prediction to **3.5× the model's training dynamics window** (`horizon = 70` vs. `timestep_horizon = 20`) on 50 test clips from **Sketchy (`128×128`)**.

Instead of only checking fixed-horizon scalar averages, this study tracks **frame-by-frame image quality** (`LPIPS`, `PSNR`, `SSIM`) alongside **internal latent particle diagnostics** (`on_l1`, `smu`, `kp_vel`) and **annotated failure filmstrips** to pinpoint when and how rollouts drift or hallucinate.

---

## Experimental Setup

| Parameter | Value |
|---|---|
| Upstream Model | Pretrained LPWM (Sketchy `128×128`, `n_kp_prior = 64` latent slots, `n_kp_enc = 30` decoded) |
| Dataset | Sketchy test split (`taldatech/sketchy_128`), `n = 50` test clips (`ep_len = 70`) |
| Conditioning Frames (`cond_steps`) | `6` ground-truth frames (`t = 0..5`) |
| Evaluated Rollout (`horizon`) | `70` total frames → **64 predicted frames** (`t = 6..69`), **3.5×** training `timestep_horizon = 20` |
| PINT Sliding Window (`block_size`) | `20` frames (at `t ≥ 20`, PINT drops the earliest frames via `[:, -block_size:]`) |
| Metrics Logged | Frame-by-frame `LPIPS` (VGG), `PSNR`, `SSIM`, plus full-sequence `on_l1`, `smu`, `kp_vel` |
| Hardware | Single NVIDIA GTX 1080 Ti (11 GB VRAM), batch size `2` |

### Two Evaluation Conditions
1. **Conditioned (`--ctx`):** Extracts ground-truth latent actions (`z_context`) from the real video, then rolls out particle states autoregressively from the first 6 frames. Isolates **pure dynamics + decoder compounding error** along the true trajectory.
2. **Open-Loop (`--sample`):** Never sees future ground-truth frames; samples its own latent actions autoregressively from the learned prior at every step. Measures **autonomous open-loop imagination** (mixing plausible alternative arm paths with actual hallucination).

### Latent Diagnostic Definitions
- **`on_l1`** *(active particle count)*: `z_obj_on.squeeze(-1).sum(dim=-1)` across all 64 latent slots. Dropping toward `0` indicates vanishing objects; spiking indicates extra/ghost particles or a large object (like the gripper) entering the frame.
- **`smu`** *(mean particle scale)*: `sigmoid(z_scale).mean(dim=(-1, -2))`, the average bounding-box fraction of image height/width. Rising indicates expanding/blurry glimpses or closer foreground occupancy.
- **`kp_vel`** *(mean keypoint displacement)*: `‖z_pos[t+1] − z_pos[t]‖₂` averaged across all 64 particles in `[-1, 1]` image coordinates. Captures motion speed, freezing, or sudden frame-to-frame jumps.

---

## Summary Results (50 Sketchy Test Clips)

### Overall Averages (`t = 6..69`)
| Condition | LPIPS (↓) | PSNR dB (↑) | SSIM (↑) | Mean `on_l1` (`t=6..69`) | Mean `smu` (`t=6..69`) |
|---|---|---|---|---|---|
| **Conditioned (`--ctx`)** | `0.0669 ± 0.0314` | `28.87 ± 3.38` | `0.9211 ± 0.0485` | `14.03` (cond: `13.03`) | `0.2025` (cond: `0.1967`) |
| **Open-Loop (`--sample`)** | `0.1861 ± 0.0953` | `21.00 ± 4.19` | `0.8010 ± 0.1154` | `13.86` (cond: `13.03`) | `0.2025` (cond: `0.1967`) |

### Selected Timestep Snapshots
| Timestep `t` | `--ctx` LPIPS | `--ctx` PSNR | `--ctx` SSIM | `--sample` LPIPS | `--sample` PSNR | `--sample` SSIM |
|---:|---:|---:|---:|---:|---:|---:|
| `6` *(1st pred)* | `0.0391` | `33.33` | `0.9651` | `0.0534` | `29.03` | `0.9320` |
| `10` | `0.0480` | `30.63` | `0.9469` | `0.1022` | `23.59` | `0.8715` |
| `15` | `0.0547` | `29.53` | `0.9353` | `0.1399` | `21.39` | `0.8298` |
| **`20` *(window)*** | **`0.0584`** | **`29.31`** | **`0.9282`** | **`0.1576`** | **`21.42`** | **`0.8133`** |
| `30` | `0.0628` | `29.08` | `0.9241` | `0.1886` | `20.76` | `0.7876` |
| `40` | `0.0717` | `28.17` | `0.9116` | `0.2091` | `20.30` | `0.7801` |
| `50` | `0.0772` | `28.13` | `0.9074` | `0.2202` | `20.08` | `0.7765` |
| `60` | `0.0791` | `27.97` | `0.9085` | `0.2182` | `20.33` | `0.7873` |
| `69` *(3.5×)* | `0.0828` | `27.97` | `0.9053` | `0.2156` | `20.41` | `0.7947` |

---

## Visual Analysis & Key Findings

### 1. Frame-by-Frame Overview: Gradual `--ctx` Drift vs. `--sample` Plateau
![LPWM Horizon Degradation Overview](figures/01_horizon_overview_ctx_vs_sample.png)

- **No cliff at the `t = 20` sliding-window boundary in the `--ctx` mean:** Across `t = 19 → 20 → 21`, LPIPS stays nearly flat (`0.0574 → 0.0584 → 0.0580`) and PSNR remains above `29.3 dB`, finishing at `28.0 dB` / `0.905 SSIM` at `t = 69`.
- **Fast early divergence then plateau in `--sample`:** LPIPS rises rapidly from `t = 6` to `t = 20` (`0.053 → 0.158`), peaks around `t = 50` (`0.220`), and plateaus near `~0.216` (`PSNR ≈ 20.2 dB`) because the static tabletop caps pixel-wise error once the sampled arm takes a different path.
- **Sharp encoder → dynamics handoff spike in `kp_vel`:** At `t = 5 → 6`, mean keypoint displacement spikes to **`0.041`** (~2.7× the `~0.015` rollout average) in both conditions before immediately settling.
- **Mean `on_l1` peaks right after the window boundary (`t = 23–24`):** Rises from `13.0` (conditioning) to `15.2` (`--ctx`) / `14.6` (`--sample`), then recedes back toward `~13.6` / `13.0`.

---

### 2. Why Averages Hide Tail Failures & Latent Drift Correlations
![Tail Distributions and Latent Drift Correlations](figures/02_tail_distribution_and_drift.png)

- **Signed means cancel out per-clip drift:** Although mean `on_l1` stays near `13.6`, unsigned per-clip drift `|on_l1(t) − on_l1(5)|` averages **`4.3`** (`--ctx`) and **`3.4`** (`--sample`) particles by `t = 69`, with the 90th percentile swinging by `7–10` particles.
- **Scale drift strongly tracks open-loop failure severity:** Mean `smu` increases by only `+4.1%` overall, yet clip-level `|Δsmu|` correlates strongly with mean LPIPS in `--sample` (**Pearson `r = 0.59`**, vs. `r = 0.17` in `--ctx`).
- **Prevalence over time:** By `t = 69`, `28%` of `--ctx` clips exceed `LPIPS > 0.10` (`2% > 0.20`), while `58%` of `--sample` clips exceed `0.20` and `22%` exceed `0.30`.

---

### 3. Integral Image Metric Distributions & Outlier Detection Across Sample Cases
![Integral Image Metric Distributions Across Sample Cases](figures/07_integral_metrics_outlier_distributions.png)

Integrating each metric across the predicted horizon via the trapezoidal rule ($\int_{t=6}^{69} M(t)\,dt$, 63 frame intervals) collapses each clip's rollout trajectory into a single cumulative quality score so outliers can be flagged with the Tukey `1.5 × IQR` rule:

| Metric Integral ($\int_6^{69} M(t)\,dt$) | Condition | Mean ± Std | Median (IQR) | Tukey Fences `[lo, hi]` | Bad-End Outliers (Clip IDs) | Good-End Outliers (Clip IDs) | Cross-Cond. `r` |
|---|---|---:|---:|---:|---|---|---:|
| **LPIPS** (`LPIPS·frames`, ↓) | `--ctx` | `4.22 ± 1.51` | `4.13` (`1.29`) | `[1.54, 6.68]` | **`#7`** (`8.92`), **`#21`** (`7.94`), **`#12`** (`7.92`) | `#19` (`1.40`) | `0.61` |
| **LPIPS** (`LPIPS·frames`, ↓) | `--sample` | `11.77 ± 4.46` | `12.44` (`5.44`) | `[0.48, 22.25]` | **`#27`** (`22.30`) *(near-fence: `#5` `21.41`)* | *none* | `0.61` |
| **PSNR** (`dB·frames`, ↑) | `--ctx` | `1817.3 ± 171.1` | `1794.8` (`152.6`) | `[1495.7, 2106.1]` | **`#7`** (`1417.8`) | `#19` (`2398.9`), `#40` (`2256.3`) | `0.76` |
| **PSNR** (`dB·frames`, ↑) | `--sample` | `1319.4 ± 208.3` | `1256.9` (`156.5`) | `[965.3, 1591.2]` | *none* *(lowest: `#5` `1120.2`, `#13` `1125.6`, `#27` `1136.5`)* | `#19`, `#40`, `#34`, `#36`, `#38` | `0.76` |
| **SSIM** (`SSIM·frames`, ↑) | `--ctx` | `58.02 ± 2.26` | `58.23` (`2.80`) | `[52.39, 63.57]` | **`#7`** (`51.02`) | *none* | `0.75` |
| **SSIM** (`SSIM·frames`, ↑) | `--sample` | `50.40 ± 5.96` | `51.12` (`6.53`) | `[37.54, 63.65]` | **`#27`** (`33.23`), **`#49`** (`36.58`) | *none* | `0.75` |

- **Joint failure outliers:** **Clip 7** is the sole Tukey failure outlier across all three integral metrics in `--ctx` (alongside Clips `21` and `12` on LPIPS). In `--sample`, **Clip 27** is an outlier on both LPIPS and SSIM, **Clip 49** is a low-SSIM outlier, and **Clip 5** sits right at the worst-case boundary.
- **Easy / near-static outliers:** **Clips 19 and 40** (plus `34`, `36`, `38` on `--sample` PSNR) stand out sharply on the high-quality end in **both** conditions.
- **Intrinsic episode difficulty:** Strong positive cross-condition correlations (`r = 0.61` LPIPS, `r = 0.76` PSNR, `r = 0.75` SSIM) and tight within-condition LPIPS–PSNR coupling (`r = −0.89` for `--ctx`, `r = −0.81` for `--sample`) show that clip difficulty is largely an intrinsic property of the episode rather than pure sampling noise.

---

### 4. Individual Failure Traces (Clip 0 Reference vs. Top 4 Worst Clips)
![Worst Clips Synchronized Traces](figures/03_worst_clips_synchronized_traces.png)

| Condition | Saved Clip | Mean LPIPS | Peak LPIPS (`t*`) | Largest 1-Step LPIPS Jump | `on_l1` (cond → peak / min) | `smu` (cond → max) |
|---|---|---:|---:|---:|---|---|
| `--ctx` | Clip `0` *(ref)* | `0.0666` | `0.0864` (`t=21`) | `+0.0128` (`t=7`) | `21.0` → `23.5` / `8.1` | `0.222` → `0.234` |
| `--ctx` | **Clip `7` *(#1)*** | **`0.1406`** | **`0.2551` (`t=48`)** | `+0.0321` (`t=47`) | **`6.2` → `19.8` (`t=48`)** | `0.191` → `0.223` |
| `--ctx` | Clip `21` *(#2)* | `0.1260` | `0.1516` (`t=69`) | `+0.0159` (`t=29`) | `15.3` → `19.8` / `10.2` | `0.192` → `0.198` |
| `--ctx` | Clip `12` *(#3)* | `0.1252` | `0.1524` (`t=60`) | **`+0.0381` (`t=20`)** | `17.6` → `20.1` / `9.2` | `0.217` → `0.234` |
| `--ctx` | Clip `30` *(#4)* | `0.0964` | `0.1304` (`t=59`) | `+0.0303` (`t=12`) | `15.2` → `20.3` / `9.1` | `0.215` → `0.226` |
| `--sample` | Clip `0` *(ref)* | `0.1772` | `0.2887` (`t=12`) | `+0.0807` (`t=8`) | `21.0` → `22.1` / `7.5` | `0.222` → `0.224` |
| `--sample` | **Clip `27` *(#1)*** | **`0.3519`** | **`0.5441` (`t=59`)** | **`+0.0569` (`t=21`)** | **`14.2` → `31.0` (`t=59`)** | **`0.186` → `0.329` (+77%)** |
| `--sample` | Clip `5` *(#2)* | `0.3374` | `0.4797` (`t=53`) | **`+0.0411` (`t=21`)** | `13.8` → `26.5` (`t=53`) | `0.199` → `0.254` |
| `--sample` | Clip `49` *(#3)* | `0.3112` | `0.4767` (`t=50`) | `+0.0610` (`t=35`) | `13.7` → `25.2` (`t=69`) | `0.198` → `0.299` |
| `--sample` | Clip `37` *(#4)* | `0.3048` | `0.4372` (`t=53`) | `+0.0662` (`t=52`) | `13.0` → `19.6` (`t=49`) | `0.196` → `0.246` |

Notably, in **both of the top 2 open-loop failures (Clip 27 and Clip 5)** as well as `--ctx` Clip 12, the largest single-step LPIPS jump occurs **right at the `t = 20–21` sliding-window boundary**.

---

### 5. Annotated Failure Filmstrips (Exact Visual Failure Onset)

#### Conditioned (`--ctx`) Worst Clip — Clip 7 (`peak LPIPS = 0.255 @ t = 48`)
![Annotated Failure Filmstrip — Conditioned Clip 7](figures/04_failure_filmstrip_ctx_clip7.png)

- At `t = 5`, only three blocks sit on the table (`on_l1 = 6.4`). As the robot gripper enters from the top (`t = 15–48`), `on_l1` climbs to `19.8`.
- **Where hallucination hits:** By `t = 35–48`, the gripper alignment lags GT (`LPIPS = 0.255`), and by **`t = 59`** LPWM **hallucinates the yellow-green wedge into a dark-green block** on the table instead of lifting it cleanly in the gripper.

#### Open-Loop (`--sample`) Worst Clip — Clip 27 (`peak LPIPS = 0.544 @ t = 59`)
![Annotated Failure Filmstrip — Open-loop Clip 27](figures/05_failure_filmstrip_sample_clip27.png)

- Starting right after `t = 20–21` (`+0.057` LPIPS jump), the sampled gripper descends and rotates differently from GT, filling most of the frame.
- `smu` expands continuously from `0.186` to `0.329` (`+77%`) and `on_l1` surges to `31.0` at `t = 59` (`LPIPS = 0.544`), while the static blue block in the lower-right corner remains grounded.

#### Typical Rollout Comparison — Clip 0 (`--ctx` vs. `--sample`)
![Typical Clip 0 Comparison](figures/06_typical_clip0_ctx_vs_sample.png)

- **Why `--ctx` and `--sample` must be read differently:** In Clip 0, GT stacks the green block onto the red block (`t = 30–69`). `--ctx` reproduces the stack accurately (`mean LPIPS = 0.067`). `--sample` remains visually sharp and physically coherent, but places the green block **beside** the red block (`mean LPIPS = 0.177`), proving that open-loop LPIPS mixes valid alternative futures with genuine hallucination.

---

### Important Methodological Caveat
Inspecting the actual frames alongside the latent curves revealed a key confounder: rising `on_l1` and `smu` in Clip 7 and Clip 27 are **not purely phantom-particle spawning or blur**—they are also driven by the **large robot gripper entering the frame and descending closer to the camera**, which legitimately requires more and larger foreground particles. Future follow-up experiments should compare predicted `on_l1`/`smu` directly against `on_l1`/`smu` encoded from the corresponding ground-truth frames (or evaluate `LPWM-Action` where robot motions are fixed).

---

## Repository Structure

```text
LPWM_Horizon_Testing/
├── LICENSE                                   # MIT License & upstream LPWM attribution
├── README.md                                 # Full report, tables, and embedded figures
├── scripts/
│   ├── eval_horizon_degradation.py           # Per-timestep LPIPS/PSNR/SSIM + on_l1/smu/kp_vel logger
│   └── plot_horizon_degradation.py           # Matplotlib figure generator (Figs. 1–7)
├── results/
│   ├── horizon_metrics_h70_c6_ctx.json       # Conditioned (--ctx) summary + per-step mean/std
│   ├── horizon_metrics_h70_c6_sample.json    # Open-loop (--sample) summary + per-step mean/std
│   ├── horizon_curves_h70_c6_ctx.npz         # Full [50, 64] / [50, 70] per-clip arrays (--ctx)
│   └── horizon_curves_h70_c6_sample.npz      # Full [50, 64] / [50, 70] per-clip arrays (--sample)
└── figures/
    ├── 01_horizon_overview_ctx_vs_sample.png
    ├── 02_tail_distribution_and_drift.png
    ├── 03_worst_clips_synchronized_traces.png
    ├── 04_failure_filmstrip_ctx_clip7.png
    ├── 05_failure_filmstrip_sample_clip27.png
    ├── 06_typical_clip0_ctx_vs_sample.png
    └── 07_integral_metrics_outlier_distributions.png
```

*(Note: The two 34 MB `sample_clips_*.pt` video archives used to render Figures 3–6 are excluded from git via `.gitignore`; re-running `scripts/eval_horizon_degradation.py` regenerates them.)*

---

## Reproducing the Experiment

### 1. Prerequisites
- Upstream [LPWM repository](https://github.com/taldatech/lpwm) (e.g., cloned as a sibling directory `../lpwm`) with PyTorch, `piqa`, `matplotlib`, `numpy`, `tqdm`.
- Pretrained Sketchy LPWM checkpoint + `hparams.json` (with `"root"` updated to your local `sketchy_128` dataset folder).

### 2. Run Horizon Evaluation
```bash
# Condition 1: GT latent-action conditioned (--ctx)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/eval_horizon_degradation.py \
  --lpwm_dir ../lpwm \
  -d sketchy \
  -p ../lpwm/checkpoints/sketchy \
  --checkpoint ../lpwm/checkpoints/sketchy/sketchy_gddlp_bkl0.08_bdyn0.2_bbal0.01_bobj0.08sqrestatic_percepweight0.1_lr8e-5_adameps1e-6_bigcnn_posembedt+p+adaln+ondyn_noposembed_best_lpips.pth \
  -c 6 --horizon 70 -b 2 --max_clips 50 --ctx --prefix ""

# Condition 2: Open-loop stochastic (--sample)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/eval_horizon_degradation.py \
  --lpwm_dir ../lpwm \
  -d sketchy \
  -p ../lpwm/checkpoints/sketchy \
  --checkpoint ../lpwm/checkpoints/sketchy/sketchy_gddlp_bkl0.08_bdyn0.2_bbal0.01_bobj0.08sqrestatic_percepweight0.1_lr8e-5_adameps1e-6_bigcnn_posembedt+p+adaln+ondyn_noposembed_best_lpips.pth \
  -c 6 --horizon 70 -b 2 --max_clips 50 --sample --prefix ""
```

### 3. Regenerate Plots
```bash
# From saved .npz arrays in this repo (generates Figs. 1, 2, and 7):
python scripts/plot_horizon_degradation.py --eval_dir ./results --out_dir ./figures

# From a full eval directory containing sample_clips_*.pt (generates all Figs. 1–7):
python scripts/plot_horizon_degradation.py --eval_dir ../lpwm/checkpoints/sketchy/eval --out_dir ./figures
```

---

## Acknowledgments & Citation

This evaluation builds on the official [LPWM repository](https://github.com/taldatech/lpwm) (`scripts/eval_horizon_degradation.py` is adapted from `eval/eval_gen_metrics.py`) and uses the pretrained Sketchy checkpoint and pre-processed Sketchy dataset released by the authors:

```bibtex
@inproceedings{
  daniel2026latent,
  title={Latent Particle World Models: Self-supervised Object-centric Stochastic Dynamics Modeling},
  author={Tal Daniel and Carl Qi and Dan Haramati and Amir Zadeh and Chuan Li and Aviv Tamar and Deepak Pathak and David Held},
  booktitle={The Fourteenth International Conference on Learning Representations (ICLR)},
  year={2026},
  url={https://openreview.net/forum?id=lTaPtGiUUc}
}
```

*AI assistance was used for modifying the evaluation logging loop, generating Matplotlib plotting code, and formatting the report; all experiments, checkpoints, and visual/numerical verifications were run locally on the Sketchy test set.*

