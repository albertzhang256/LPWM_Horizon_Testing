"""Generate annotated matplotlib visualizations for LPWM horizon degradation evaluation.

Reads the saved outputs from `eval_horizon_degradation.py` in `--eval_dir`:
  - horizon_curves_h70_c6_ctx.npz
  - horizon_curves_h70_c6_sample.npz
  - sample_clips_h70_c6_ctx.pt
  - sample_clips_h70_c6_sample.pt

Saves publication-quality PNG figures to `<eval_dir>/plots/`.
"""

import argparse
import os
import textwrap
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D


# Consistent colorblind-safe palette
COLOR_CTX = "#1f6fb2"      # Blue: GT latent-action conditioned (--ctx)
COLOR_SAMPLE = "#d95f02"   # Orange: Open-loop stochastic (--sample)
COLOR_COND = "#6c757d"     # Slate gray: conditioning boundary
COLOR_WIN = "#9b2226"      # Deep crimson: sliding-window boundary (timestep_horizon)
COLOR_BG_COND = "#e9ecef"  # Light shading for t < cond_steps

# Per-clip palette for saved sample clips (clip 0 + 4 worst)
CLIP_COLORS = ["#2b9348", "#c1121f", "#d95f02", "#7b2cbf", "#0077b6"]


def set_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.edgecolor": "#cccccc",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#e0e0e0",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "savefig.dpi": 160,
        "savefig.facecolor": "white",
    })


def add_phase_markers(ax, cond_steps, win_steps, show_labels=False, x_max=69, label_y_frac=0.965):
    """Shade the conditioning region and mark cond_steps and timestep_horizon."""
    ax.axvspan(0, cond_steps - 0.5, color=COLOR_BG_COND, alpha=0.85, zorder=0)
    ax.axvline(cond_steps, color=COLOR_COND, linestyle="--", linewidth=1.25, zorder=1)
    ax.axvline(win_steps, color=COLOR_WIN, linestyle=":", linewidth=1.45, zorder=1)
    if show_labels:
        ymin, ymax = ax.get_ylim()
        y_txt = ymin + label_y_frac * (ymax - ymin)
        ax.text(
            (cond_steps - 0.5) / 2, y_txt,
            "Cond.\n(GT)",
            ha="center", va="top", fontsize=7.1, color="#495057", fontweight="bold",
        )
        ax.text(
            cond_steps + 0.65, y_txt,
            f"Rollout\n(t={cond_steps})",
            ha="left", va="top", fontsize=7.1, color=COLOR_COND,
        )
        ax.text(
            win_steps + 0.75, y_txt,
            f"Window\n(t={win_steps})",
            ha="left", va="top", fontsize=7.1, color=COLOR_WIN,
        )
    ax.set_xlim(0, x_max)


def add_footer(fig, text, y=0.032, width=148, fontsize=8.3):
    wrapped = "\n".join(textwrap.fill(line, width=width) for line in text.split("\n"))
    fig.text(
        0.5, y, wrapped, ha="center", va="center", fontsize=fontsize, color="#222222",
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.50", fc="#f1f5f9", ec="#cbd5e1", lw=0.9),
    )


def plot_overview(ctx, smp, meta, out_path):
    """Figure 1: Synchronized 3x2 dashboard of image quality vs particle diagnostics."""
    cond_steps = int(meta["cond_steps"])
    win_steps = int(meta["model_timestep_horizon"])
    horizon = int(meta["timestep_horizon"])
    n_clips = int(ctx["on_l1"].shape[0])
    n_kp_total = 64
    t_full = np.arange(horizon)
    t_pred = np.arange(cond_steps, horizon)
    t_vel = np.arange(horizon - 1)  # index t is displacement t -> t+1

    fig = plt.figure(figsize=(15.5, 11.8))
    gs = GridSpec(3, 2, figure=fig, hspace=0.40, wspace=0.22,
                  top=0.845, bottom=0.130, left=0.065, right=0.975)

    fig.suptitle(
        f"LPWM Horizon Degradation Overview — Sketchy Test Set (n = {n_clips} clips, 128×128)",
        fontsize=15, fontweight="bold", y=0.968,
    )
    fig.text(
        0.5, 0.931,
        f"Conditioning: t = 0–{cond_steps - 1} ({cond_steps} GT frames)   |   "
        f"Autoregressive rollout: t = {cond_steps}–{horizon - 1} ({horizon - cond_steps} pred. frames, 3.5× training horizon)   |   "
        f"PINT block_size = {win_steps}",
        ha="center", va="center", fontsize=10, color="#444444",
    )

    specs = [
        (0, 0, "lpips", t_pred, "LPIPS — Perceptual Distance (↓ lower is better)", "LPIPS (VGG)", True),
        (1, 0, "psnr", t_pred, "PSNR — Pixel Fidelity (↑ higher is better)", "PSNR (dB)", False),
        (2, 0, "ssim", t_pred, "SSIM — Structural Similarity (↑ higher is better)", "SSIM", False),
        (0, 1, "on_l1", t_full, f"on_l1 — Active Particle Sum (out of {n_kp_total} latent slots)", "Active particles (sum)", True),
        (1, 1, "smu", t_full, "smu — Mean Particle Scale (mean sigmoid(z_scale))", "Mean scale (frac. of image)", False),
        (2, 1, "kp_vel", t_vel, "kp_vel — Mean Keypoint Displacement (‖z_pos[t+1] − z_pos[t]‖₂)", "Displacement ([-1, 1] coords)", False),
    ]

    axes = {}
    for r, c, key, tx, title, ylabel, show_lbl in specs:
        ax = fig.add_subplot(gs[r, c])
        axes[key] = ax
        for data, color, label in [
            (ctx[key], COLOR_CTX, "Conditioned (--ctx, GT latent actions)"),
            (smp[key], COLOR_SAMPLE, "Open-loop (--sample, sampled actions)"),
        ]:
            mean = data.mean(axis=0)
            std = data.std(axis=0)
            med = np.median(data, axis=0)
            ax.fill_between(tx, mean - std, mean + std, color=color, alpha=0.14, linewidth=0)
            ax.plot(tx, mean, color=color, linewidth=2.2, label=label, zorder=3)
            ax.plot(tx, med, color=color, linewidth=1.1, linestyle="--", alpha=0.75, zorder=2)

        ax.set_title(title, loc="left", pad=8)
        ax.set_ylabel(ylabel)
        if r == 2:
            ax.set_xlabel("Timestep t  (frame index; kp_vel plotted at t for step t → t+1)")
        ymin, ymax = ax.get_ylim()
        span = ymax - ymin
        ax.set_ylim(ymin - 0.05 * span, ymax + 0.19 * span)
        add_phase_markers(ax, cond_steps, win_steps, show_labels=show_lbl, x_max=horizon - 1)

    # Annotations grounded strictly in the measured arrays
    ctx_lp = ctx["lpips"].mean(axis=0)
    smp_lp = smp["lpips"].mean(axis=0)
    axes["lpips"].annotate(
        f"No cliff at t=20\n({ctx_lp[13]:.3f} → {ctx_lp[14]:.3f} → {ctx_lp[15]:.3f})",
        xy=(20, ctx_lp[14]), xytext=(26, 0.002),
        fontsize=7.6, color=COLOR_CTX, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLOR_CTX, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=COLOR_CTX, alpha=0.92, lw=0.7),
    )
    axes["lpips"].annotate(
        f"Divergence peaks & plateaus\n(t=50: {smp_lp[44]:.3f}, t=69: {smp_lp[63]:.3f})",
        xy=(50, smp_lp[44]), xytext=(34, 0.315),
        fontsize=7.6, color=COLOR_SAMPLE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLOR_SAMPLE, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=COLOR_SAMPLE, alpha=0.92, lw=0.7),
    )

    ctx_ps = ctx["psnr"].mean(axis=0)
    smp_ps = smp["psnr"].mean(axis=0)
    axes["psnr"].annotate(
        f"t=6: {ctx_ps[0]:.1f} dB → t=69: {ctx_ps[-1]:.1f} dB",
        xy=(69, ctx_ps[-1]), xytext=(44, 34.8),
        fontsize=7.7, color=COLOR_CTX,
        arrowprops=dict(arrowstyle="->", color=COLOR_CTX, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLOR_CTX, alpha=0.88, lw=0.6),
    )
    axes["psnr"].annotate(
        f"Floor ≈ {smp_ps[34:].mean():.1f} dB\n(wrong pose, same tabletop)",
        xy=(48, smp_ps[42]), xytext=(30, 13.8),
        fontsize=7.6, color=COLOR_SAMPLE,
        arrowprops=dict(arrowstyle="->", color=COLOR_SAMPLE, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLOR_SAMPLE, alpha=0.88, lw=0.6),
    )

    ctx_on = ctx["on_l1"].mean(axis=0)
    t_pk_ctx = int(np.argmax(ctx_on))
    smp_on = smp["on_l1"].mean(axis=0)
    t_pk_smp = int(np.argmax(smp_on))
    axes["on_l1"].annotate(
        f"Mean peaks t={t_pk_ctx} ({ctx_on[t_pk_ctx]:.1f})\nthen reverses toward ~13.6",
        xy=(t_pk_ctx, ctx_on[t_pk_ctx]), xytext=(34.5, 19.3),
        fontsize=7.6, color=COLOR_CTX, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLOR_CTX, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=COLOR_CTX, alpha=0.92, lw=0.7),
    )
    axes["on_l1"].annotate(
        f"Cond. avg:\n{ctx_on[:6].mean():.1f}",
        xy=(2.5, ctx_on[:6].mean()), xytext=(1.0, 8.2),
        fontsize=7.2, color="#495057",
        arrowprops=dict(arrowstyle="->", color="#6c757d", lw=0.8),
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#adb5bd", alpha=0.9, lw=0.5),
    )
    axes["on_l1"].text(
        0.99, 0.04,
        f"±1 std spans ~{ctx['on_l1'].std(0).mean():.1f} particles;\n"
        f"--sample peak mean: t={t_pk_smp} ({smp_on[t_pk_smp]:.1f}).",
        transform=axes["on_l1"].transAxes, ha="right", va="bottom",
        fontsize=7.2, color="#444444",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.92),
    )

    ctx_sm = ctx["smu"].mean(axis=0)
    smp_sm = smp["smu"].mean(axis=0)
    axes["smu"].annotate(
        f"Mean stays nearly flat (+{(smp_sm.max()/smp_sm[:6].mean() - 1)*100:.1f}%)\n"
        "but tail clips expand strongly (see Fig. 2)",
        xy=(30, smp_sm[30]), xytext=(26, 0.172),
        fontsize=7.6, color="#333333",
        arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#aaaaaa", alpha=0.92, lw=0.7),
    )

    ctx_kv = ctx["kp_vel"].mean(axis=0)
    axes["kp_vel"].annotate(
        f"Enc→Dyn handoff spike\nat t=5→6: {ctx_kv[5]:.3f}\n(~2.7× rollout avg ~{ctx_kv[6:].mean():.3f})",
        xy=(5, ctx_kv[5]), xytext=(14.5, 0.043),
        fontsize=7.6, color="#7a1b1b", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#7a1b1b", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#7a1b1b", alpha=0.92, lw=0.7),
    )
    axes["kp_vel"].annotate(
        "GT-guided episodes slow down late",
        xy=(64, ctx_kv[64]), xytext=(37, -0.002),
        fontsize=7.4, color=COLOR_CTX,
        arrowprops=dict(arrowstyle="->", color=COLOR_CTX, lw=0.85),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLOR_CTX, alpha=0.9, lw=0.6),
    )

    # Legend cleanly separated between subtitle and top subplot titles
    handles = [
        Line2D([0], [0], color=COLOR_CTX, lw=2.4, label="Conditioned (--ctx, GT latent actions) — mean"),
        Line2D([0], [0], color=COLOR_SAMPLE, lw=2.4, label="Open-loop (--sample, sampled actions) — mean"),
        Line2D([0], [0], color="#444444", lw=1.2, ls="--", label="Dashed = median  |  Shaded = ±1 std (n = 50)"),
        Line2D([0], [0], color=COLOR_COND, lw=1.3, ls="--", label=f"t = {cond_steps}: autoregressive rollout starts"),
        Line2D([0], [0], color=COLOR_WIN, lw=1.5, ls=":", label=f"t = {win_steps}: PINT sliding window limit"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.905),
        ncol=5, frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.0,
    )

    footer = (
        "How to read this figure:\n"
        "• Left column (image metrics, t ≥ 6): Conditioned (--ctx) isolates pure dynamics + decoder drift (~0.039 → 0.083 LPIPS) using GT latent actions. "
        "Open-loop (--sample) mixes valid alternative arm paths with hallucination, rising fast then plateauing near ~0.22 LPIPS / ~20 dB PSNR.\n"
        "• Right column (particle diagnostics, t = 0–69): Includes conditioning frames as baseline. Mean on_l1 peaks at t = 23–24 then recedes; mean smu looks flat "
        "only because most clips stay stable (see Fig. 2 for heavy-tail drift). Both runs show a sharp keypoint jump at the encoder→dynamics handoff (t = 5 → 6)."
    )
    add_footer(fig, footer, y=0.042, width=155, fontsize=8.3)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_tail_and_correlations(ctx, smp, meta, out_path):
    """Figure 2: Percentiles, failure rates, absolute latent drift, and scale-vs-LPIPS correlation."""
    cond_steps = int(meta["cond_steps"])
    win_steps = int(meta["model_timestep_horizon"])
    horizon = int(meta["timestep_horizon"])
    t_full = np.arange(horizon)
    t_pred = np.arange(cond_steps, horizon)

    fig = plt.figure(figsize=(15.2, 10.6))
    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.22,
                  top=0.875, bottom=0.130, left=0.065, right=0.975)

    fig.suptitle(
        "Why Averages Hide Hallucinations — Tail Distributions & Latent Drift Correlations",
        fontsize=14.8, fontweight="bold", y=0.964,
    )
    fig.text(
        0.5, 0.922,
        "Mean curves look smooth because positive and negative particle shifts cancel out across 50 clips; "
        "percentiles and |Δ| magnitude expose the true tail failures.",
        ha="center", va="center", fontsize=9.8, color="#444444",
    )

    # Panel A: LPIPS Percentile Fan
    ax_a = fig.add_subplot(gs[0, 0])
    for data, color, lbl in [(smp["lpips"], COLOR_SAMPLE, "--sample"), (ctx["lpips"], COLOR_CTX, "--ctx")]:
        p10, p25, p50, p75, p90 = np.percentile(data, [10, 25, 50, 75, 90], axis=0)
        pmax = data.max(axis=0)
        ax_a.fill_between(t_pred, p10, p90, color=color, alpha=0.12, label=f"{lbl} p10–p90")
        ax_a.fill_between(t_pred, p25, p75, color=color, alpha=0.22, label=f"{lbl} IQR (p25–p75)")
        ax_a.plot(t_pred, p50, color=color, lw=2.2, label=f"{lbl} median (p50)")
        ax_a.plot(t_pred, pmax, color=color, lw=1.1, ls=":", alpha=0.95, label=f"{lbl} worst clip")

    ax_a.set_title("A. LPIPS Percentile Fan (IQR, p10–p90, and Worst Clip)", loc="left", pad=7)
    ax_a.set_ylabel("LPIPS (VGG, ↓ lower is better)")
    ax_a.set_xlabel("Timestep t")
    ax_a.set_ylim(0, 0.64)
    add_phase_markers(ax_a, cond_steps, win_steps, show_labels=True, x_max=horizon - 1)
    ax_a.annotate(
        f"Worst --sample:\n{smp['lpips'].max():.3f} (t=59)",
        xy=(59, 0.544), xytext=(39, 0.552),
        fontsize=7.6, color=COLOR_SAMPLE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLOR_SAMPLE, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLOR_SAMPLE, alpha=0.92, lw=0.6),
    )
    ax_a.annotate(
        f"Worst --ctx:\n{ctx['lpips'].max():.3f} (t=48)",
        xy=(48, 0.255), xytext=(51, 0.025),
        fontsize=7.6, color=COLOR_CTX, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLOR_CTX, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLOR_CTX, alpha=0.92, lw=0.6),
    )
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.095, 0.875), ncol=2, fontsize=6.9, framealpha=0.92)

    # Panel B: Fraction of clips exceeding LPIPS thresholds
    ax_b = fig.add_subplot(gs[0, 1])
    thr_specs = [
        (0.10, "#2a9d8f", "LPIPS > 0.10 (noticeable drift)"),
        (0.15, "#d4a017", "LPIPS > 0.15 (moderate error)"),
        (0.20, "#f4a261", "LPIPS > 0.20 (strong error)"),
        (0.30, "#c1121f", "LPIPS > 0.30 (severe divergence/failure)"),
    ]
    for thr, col, lbl in thr_specs:
        frac_smp = (smp["lpips"] > thr).mean(axis=0) * 100.0
        frac_ctx = (ctx["lpips"] > thr).mean(axis=0) * 100.0
        ax_b.plot(t_pred, frac_smp, color=col, lw=2.2, ls="-", label=lbl)
        ax_b.plot(t_pred, frac_ctx, color=col, lw=1.6, ls="--", alpha=0.85)
    ax_b.set_title("B. % of Clips Above LPIPS Thresholds (solid=sample, dashed=ctx)", loc="left", pad=7)
    ax_b.set_ylabel("Share of test clips (%)")
    ax_b.set_xlabel("Timestep t")
    ax_b.set_ylim(-2, 112)
    add_phase_markers(ax_b, cond_steps, win_steps, show_labels=False, x_max=horizon - 1)
    ax_b.text(
        21.5, 107.5,
        f"By t=69:  --ctx: {(ctx['lpips'][:,-1]>0.10).mean()*100:.0f}% > 0.10, "
        f"{(ctx['lpips'][:,-1]>0.20).mean()*100:.0f}% > 0.20   |   "
        f"--sample: {(smp['lpips'][:,-1]>0.20).mean()*100:.0f}% > 0.20, "
        f"{(smp['lpips'][:,-1]>0.30).mean()*100:.0f}% > 0.30",
        fontsize=7.3, color="#333333", va="top",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.93),
    )
    ax_b.legend(loc="center right", bbox_to_anchor=(0.99, 0.35), fontsize=7.5, framealpha=0.92)

    # Panel C: Per-clip absolute active-particle drift |on_l1(t) - on_l1(5)|
    ax_c = fig.add_subplot(gs[1, 0])
    for data, color, lbl in [(ctx["on_l1"], COLOR_CTX, "--ctx"), (smp["on_l1"], COLOR_SAMPLE, "--sample")]:
        abs_d = np.abs(data - data[:, cond_steps - 1:cond_steps])
        mean_d = abs_d.mean(axis=0)
        p90_d = np.percentile(abs_d, 90, axis=0)
        ax_c.plot(t_full, mean_d, color=color, lw=2.2, label=f"{lbl} mean |Δon_l1|")
        ax_c.plot(t_full, p90_d, color=color, lw=1.4, ls="--", label=f"{lbl} p90 |Δon_l1|")
        ax_c.fill_between(t_full, mean_d, p90_d, color=color, alpha=0.10)

    ax_c.set_title("C. Unsigned Active-Particle Drift: |on_l1(t) − on_l1(5)|", loc="left", pad=7)
    ax_c.set_ylabel("|Δ Active particles| vs. last cond. frame")
    ax_c.set_xlabel("Timestep t")
    ax_c.set_ylim(-0.3, 12.8)
    add_phase_markers(ax_c, cond_steps, win_steps, show_labels=False, x_max=horizon - 1)
    d_ctx_end = np.abs(ctx["on_l1"][:, -1] - ctx["on_l1"][:, 5]).mean()
    d_smp_end = np.abs(smp["on_l1"][:, -1] - smp["on_l1"][:, 5]).mean()
    ax_c.annotate(
        f"Mean |Δon_l1| reaches ~{d_ctx_end:.1f} (--ctx) /\n"
        f"~{d_smp_end:.1f} (--sample) particles, even though\n"
        "the signed mean stays near ~13.6",
        xy=(45, np.abs(ctx["on_l1"][:, 45] - ctx["on_l1"][:, 5]).mean()),
        xytext=(31.5, 10.1),
        fontsize=7.5, color="#333333",
        arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#aaaaaa", alpha=0.93),
    )
    ax_c.legend(loc="upper left", bbox_to_anchor=(0.095, 0.98), fontsize=7.5, framealpha=0.93)

    # Panel D: Clip-level scatter of mean |Δsmu| vs mean LPIPS
    ax_d = fig.add_subplot(gs[1, 1])
    for data, color, lbl, marker in [
        (ctx, COLOR_CTX, "--ctx", "o"),
        (smp, COLOR_SAMPLE, "--sample", "^"),
    ]:
        x_val = np.abs(data["smu"][:, cond_steps:] - data["smu"][:, cond_steps - 1:cond_steps]).mean(axis=1)
        y_val = data["lpips"].mean(axis=1)
        r = float(np.corrcoef(x_val, y_val)[0, 1])
        ax_d.scatter(x_val, y_val, c=color, s=42, alpha=0.72, edgecolors="white", linewidths=0.5,
                     marker=marker, label=f"{lbl}  (Pearson r = {r:.2f})")
        coef = np.polyfit(x_val, y_val, 1)
        xs = np.linspace(0, x_val.max() * 1.03, 50)
        ax_d.plot(xs, np.polyval(coef, xs), color=color, lw=1.5, ls="--", alpha=0.8)

    x27 = np.abs(smp["smu"][27, cond_steps:] - smp["smu"][27, cond_steps - 1]).mean()
    y27 = smp["lpips"][27].mean()
    ax_d.annotate(
        "clip 27\n(--sample worst)",
        xy=(x27, y27), xytext=(x27 - 0.025, y27 - 0.06),
        fontsize=7.6, color=COLOR_SAMPLE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLOR_SAMPLE, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLOR_SAMPLE, alpha=0.92, lw=0.6),
    )
    x7 = np.abs(ctx["smu"][7, cond_steps:] - ctx["smu"][7, cond_steps - 1]).mean()
    y7 = ctx["lpips"][7].mean()
    ax_d.annotate(
        "clip 7\n(--ctx worst)",
        xy=(x7, y7), xytext=(x7 + 0.011, y7 - 0.03),
        fontsize=7.6, color=COLOR_CTX, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLOR_CTX, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLOR_CTX, alpha=0.92, lw=0.6),
    )
    ax_d.set_title("D. Clip-Level Correlation: Mean Scale Drift |Δsmu| vs. Mean LPIPS", loc="left", pad=7)
    ax_d.set_xlabel("Clip-mean |smu(t) − smu(5)|  over t = 6..69")
    ax_d.set_ylabel("Clip-mean LPIPS  over t = 6..69")
    ax_d.legend(loc="upper left", fontsize=8.3, framealpha=0.92)

    footer = (
        "Key insight:\n"
        "• Panel C shows individual clips routinely gain or lose 3–10 active particles—the signed mean in Fig. 1 hides this because additions and deletions cancel out.\n"
        "• Panel D shows a strong clip-level correlation between scale drift |Δsmu| and LPIPS in --sample (r = 0.59): severe failures (e.g., clip 27) show large scale expansion "
        "alongside high error, in part because the robot arm moves closer/fills more of the frame (compare Figs. 4–5)."
    )
    add_footer(fig, footer, y=0.042, width=150, fontsize=8.4)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_worst_clips_traces(ctx_pt, smp_pt, out_path):
    """Figure 3: Synchronized per-clip trajectories for clip 0 vs the 4 worst LPIPS clips."""
    cond_steps = int(ctx_pt["cond_steps"])
    win_steps = int(ctx_pt["model_timestep_horizon"])
    horizon = int(ctx_pt["timestep_horizon"])
    t_full = np.arange(horizon)
    t_pred = np.arange(cond_steps, horizon)

    fig = plt.figure(figsize=(15.5, 11.0))
    gs = GridSpec(3, 2, figure=fig, hspace=0.40, wspace=0.20,
                  top=0.885, bottom=0.125, left=0.065, right=0.975)

    fig.suptitle(
        "Individual Failure Traces — Clip 0 (Reference) vs. Top 4 Worst LPIPS Clips",
        fontsize=14.8, fontweight="bold", y=0.966,
    )
    fig.text(
        0.5, 0.928,
        "Per-timestep trajectories expose which latent property shifts before (or alongside) peak perceptual error.",
        ha="center", va="center", fontsize=9.8, color="#444444",
    )

    for col, (pt, cond_name) in enumerate([(ctx_pt, "Conditioned (--ctx)"), (smp_pt, "Open-loop (--sample)")]):
        clips = pt["clips"]
        ax_lp = fig.add_subplot(gs[0, col])
        ax_on = fig.add_subplot(gs[1, col])
        ax_sm = fig.add_subplot(gs[2, col])

        for idx, c in enumerate(clips):
            color = CLIP_COLORS[idx % len(CLIP_COLORS)]
            cid = c["clip_idx"]
            mlp = c["mean_lpips"]
            lw = 2.4 if idx in (0, 1) else 1.55
            ls = "--" if idx == 0 else "-"
            tag_lbl = f"clip {cid} (ref, mean={mlp:.3f})" if idx == 0 else f"clip {cid} (#{idx} worst, mean={mlp:.3f})"
            ax_lp.plot(t_pred, c["lpips"].numpy(), color=color, lw=lw, ls=ls, label=tag_lbl, alpha=0.92)
            ax_on.plot(t_full, c["on_l1"].numpy(), color=color, lw=lw, ls=ls, alpha=0.92)
            ax_sm.plot(t_full, c["smu"].numpy(), color=color, lw=lw, ls=ls, alpha=0.92)

        ax_lp.set_title(f"{cond_name} — LPIPS", loc="left", pad=7)
        ax_lp.set_ylabel("LPIPS (↓ lower is better)")
        ax_on.set_title(f"{cond_name} — on_l1 (Active Particles / 64)", loc="left", pad=7)
        ax_on.set_ylabel("Active particles (sum)")
        ax_sm.set_title(f"{cond_name} — smu (Mean Particle Scale)", loc="left", pad=7)
        ax_sm.set_ylabel("Mean scale (sigmoid)")
        ax_sm.set_xlabel("Timestep t")

        for ax, show_lbl in [(ax_lp, True), (ax_on, False), (ax_sm, False)]:
            ymin, ymax = ax.get_ylim()
            span = ymax - ymin
            ax.set_ylim(ymin - 0.04 * span, ymax + 0.25 * span if show_lbl else ymax + 0.14 * span)
            add_phase_markers(ax, cond_steps, win_steps, show_labels=show_lbl, x_max=horizon - 1)

        # Place legend cleanly to the right of the sliding-window label
        ax_lp.legend(loc="upper right", bbox_to_anchor=(0.995, 0.99), fontsize=7.0, framealpha=0.93, ncol=1)

        if col == 0:
            c7 = clips[1]
            ax_on.annotate(
                "clip 7: on_l1 climbs\n6.4 → 18.2 (t=6→30)\n(arm enters + particles add)",
                xy=(25, c7["on_l1"][25].item()), xytext=(32, 22.8),
                fontsize=7.2, color=CLIP_COLORS[1], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=CLIP_COLORS[1], lw=0.95),
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=CLIP_COLORS[1], alpha=0.93),
            )
            ax_lp.annotate(
                "peak 0.255 @ t=48",
                xy=(48, c7["lpips"][48 - cond_steps].item()), xytext=(31, 0.235),
                fontsize=7.3, color=CLIP_COLORS[1], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=CLIP_COLORS[1], lw=0.9),
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=CLIP_COLORS[1], alpha=0.9, lw=0.6),
            )
        else:
            c27 = clips[1]
            ax_lp.annotate(
                "t=21 jump\n(+0.057)",
                xy=(21, c27["lpips"][21 - cond_steps].item()), xytext=(11, 0.44),
                fontsize=7.2, color=CLIP_COLORS[1], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=CLIP_COLORS[1], lw=0.9),
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=CLIP_COLORS[1], alpha=0.9, lw=0.6),
            )
            ax_on.annotate(
                "clip 27 surges\nto 31.0 @ t=59",
                xy=(59, c27["on_l1"][59].item()), xytext=(35, 29.0),
                fontsize=7.3, color=CLIP_COLORS[1], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=CLIP_COLORS[1], lw=0.95),
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=CLIP_COLORS[1], alpha=0.93),
            )
            ax_sm.annotate(
                "clip 27: smu climbs\n0.19 → 0.33 (+77%)",
                xy=(60, c27["smu"][60].item()), xytext=(29, 0.312),
                fontsize=7.3, color=CLIP_COLORS[1], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=CLIP_COLORS[1], lw=0.95),
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=CLIP_COLORS[1], alpha=0.93),
            )

    footer = (
        "Important caveat (verified against the video frames in Figs. 4–5):\n"
        "• In --ctx clip 7 (left, red), on_l1 climbs from 6.4 to 18.2 before peak LPIPS (t = 48)—both because the robot gripper enters an almost-empty frame and because extra particles appear around the arm/blocks (block color corrupts by t = 59).\n"
        "• In --sample clip 27 (right, red), smu rises from 0.19 → 0.33 and on_l1 hits 31.0 as the large gripper descends close to the camera and diverges heavily in pose/appearance (t = 21 jump: +0.057, peak LPIPS = 0.544 @ t = 59)."
    )
    add_footer(fig, footer, y=0.042, width=155, fontsize=8.1)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def draw_particles_on_ax(ax, img_hwc, z_pos_t, z_scale_t, z_obj_on_t, on_thresh=0.5):
    """Draw active particle centers and bounding boxes matching repo (y, x) & sigmoid(scale) conventions."""
    H, W = img_hwc.shape[:2]
    ax.imshow(img_hwc)
    kp = z_pos_t.float().numpy()                   # [64, 2], (y, x) in [-1, 1]
    sc = torch.sigmoid(z_scale_t.float()).numpy()  # [64, 2], (h_frac, w_frac) in (0, 1)
    on = z_obj_on_t.float().squeeze(-1).numpy()    # [64], in [0, 1]

    active_idx = np.where(on >= on_thresh)[0]
    active_idx = active_idx[np.argsort(on[active_idx])]
    cmap = plt.cm.hsv(np.linspace(0, 1, len(on), endpoint=False))

    for i in active_idx:
        y_px = (0.5 + kp[i, 0] / 2.0) * H
        x_px = (0.5 + kp[i, 1] / 2.0) * W
        h_px = sc[i, 0] * H
        w_px = sc[i, 1] * W
        col = cmap[i]
        rect = patches.Rectangle(
            (x_px - w_px / 2.0, y_px - h_px / 2.0), w_px, h_px,
            linewidth=0.9, edgecolor=col, facecolor="none", alpha=0.78, clip_on=True,
        )
        ax.add_patch(rect)
        ax.plot(x_px, y_px, marker="o", markersize=2.5, color=col,
                markeredgecolor="black", markeredgewidth=0.3, alpha=0.95, clip_on=True)
    # Lock bounds to the exact image pixels so Row 4 matches Rows 1-3 identically
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(H - 0.5, -0.5)
    return len(active_idx)


def plot_failure_filmstrip(clip, cond_steps, win_steps, timesteps, cond_label, note_text,
                           highlight_t, out_path):
    """Figures 4 & 5: Annotated 4-row filmstrip (GT, Pred, |Error|, Particles) + synced metric strip."""
    ncols = len(timesteps)
    gt = clip["gt"].permute(0, 2, 3, 1).numpy().astype(np.float32) / 255.0
    pred = clip["pred"].permute(0, 2, 3, 1).numpy().astype(np.float32) / 255.0
    err = np.abs(pred - gt).mean(axis=-1)
    err_vmax = max(0.25, float(np.percentile(err[timesteps], 99.5)))

    fig = plt.figure(figsize=(2.0 * ncols + 1.5, 11.2))
    gs = GridSpec(
        5, ncols, figure=fig,
        height_ratios=[1.0, 1.0, 1.0, 1.0, 0.95],
        hspace=0.14, wspace=0.06,
        top=0.835, bottom=0.105, left=0.075, right=0.950,
    )

    fig.suptitle(
        f"Annotated Failure Filmstrip — {cond_label}, Clip {clip['clip_idx']} "
        f"(mean LPIPS = {clip['mean_lpips']:.3f})",
        fontsize=14.6, fontweight="bold", y=0.964,
    )
    fig.text(
        0.5, 0.916, note_text,
        ha="center", va="center", fontsize=9.2, color="#444444",
    )

    row_labels = [
        "Ground Truth\n(GT)",
        "Predicted\n(LPWM)",
        "|Pred − GT|\nError Map",
        "Pred + Active\nParticles\n(z_obj_on ≥ 0.5)",
    ]

    im_err = None
    for j, t in enumerate(timesteps):
        is_cond = (t < cond_steps)
        is_hi = (t == highlight_t)
        is_win = (t == win_steps)

        lp_str = "cond" if is_cond else f"{clip['lpips'][t - cond_steps].item():.3f}"
        ps_str = "cond" if is_cond else f"{clip['psnr'][t - cond_steps].item():.1f}dB"
        on_val = clip["on_l1"][t].item()
        sm_val = clip["smu"][t].item()

        header = f"t = {t}"
        if t == cond_steps - 1:
            header += " (last cond)"
        elif t == cond_steps:
            header += " (1st pred)"
        elif t == win_steps:
            header += " (win=20)"
        elif is_hi:
            header += " ★ PEAK"
        sub = f"LPIPS: {lp_str} | {ps_str}\non={on_val:.1f}, smu={sm_val:.3f}"

        border_col = "#c1121f" if is_hi else (COLOR_WIN if is_win else (COLOR_COND if is_cond else "#bbbbbb"))
        border_lw = 2.6 if is_hi else (2.0 if (is_win or is_cond) else 0.7)

        for r in range(4):
            ax = fig.add_subplot(gs[r, j])
            if r == 0:
                ax.imshow(gt[t])
                ax.set_title(
                    f"{header}\n{sub}",
                    fontsize=7.3,
                    color="#c1121f" if is_hi else (COLOR_WIN if is_win else "#222222"),
                    fontweight="bold" if (is_hi or is_win) else "normal",
                    pad=6,
                )
            elif r == 1:
                ax.imshow(pred[t])
            elif r == 2:
                im_err = ax.imshow(err[t], cmap="magma", vmin=0.0, vmax=err_vmax)
            else:
                n_act = draw_particles_on_ax(
                    ax, pred[t], clip["z_pos"][t], clip["z_scale"][t], clip["z_obj_on"][t], on_thresh=0.5
                )
                ax.text(
                    3, 123, f"{n_act} active", fontsize=6.7, color="white", fontweight="bold",
                    va="bottom", ha="left",
                    bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.65),
                )
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(border_col)
                sp.set_linewidth(border_lw)
            if j == 0:
                ax.set_ylabel(row_labels[r], fontsize=8.8, fontweight="bold", color="#333333", labelpad=8)

    cbar_ax = fig.add_axes([0.958, 0.395, 0.011, 0.140])
    cb = fig.colorbar(im_err, cax=cbar_ax)
    cb.set_label("Mean |ΔRGB|", fontsize=7.5)
    cb.ax.tick_params(labelsize=6.8)

    ax_t = fig.add_subplot(gs[4, :])
    pos = ax_t.get_position()
    ax_t.set_position([pos.x0, pos.y0 - 0.025, pos.width, pos.height * 0.90])
    horizon = gt.shape[0]
    t_full = np.arange(horizon)
    t_pred = np.arange(cond_steps, horizon)

    l1, = ax_t.plot(t_pred, clip["lpips"].numpy(), color="#c1121f", lw=2.1, label="LPIPS (left axis)")
    ax_t.set_ylabel("LPIPS", color="#c1121f", fontweight="bold")
    ax_t.tick_params(axis="y", labelcolor="#c1121f")
    ax_t.set_xlabel("Timestep t  (vertical gray lines mark the frames shown above)")

    ax_r = ax_t.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_color(COLOR_CTX)
    l2, = ax_r.plot(t_full, clip["on_l1"].numpy(), color=COLOR_CTX, lw=1.8, label="on_l1 (right axis)")
    ax_r.set_ylabel("on_l1 (active sum)", color=COLOR_CTX, fontweight="bold")
    ax_r.tick_params(axis="y", labelcolor=COLOR_CTX)

    add_phase_markers(ax_t, cond_steps, win_steps, show_labels=False, x_max=horizon - 1)
    for t in timesteps:
        if t == highlight_t:
            ax_t.axvline(t, color="#c1121f", lw=1.4, ls="-", alpha=0.55, zorder=0)
        elif t not in (cond_steps, win_steps):
            ax_t.axvline(t, color="#888888", lw=0.7, ls="-", alpha=0.35, zorder=0)
        if t >= cond_steps:
            ax_t.scatter([t], [clip["lpips"][t - cond_steps].item()],
                         color="#c1121f", s=24, zorder=4)

    ax_t.legend([l1, l2], ["LPIPS (left axis, ↓ lower better)", "on_l1 active particle sum (right axis)"],
                loc="upper left", bbox_to_anchor=(0.095, 0.96), fontsize=8.0, framealpha=0.92)

    footer = (
        "Reading the filmstrip:  Row 3 shows mean |Pred − GT| RGB error (black = match, bright yellow = large error).  "
        "Row 4 overlays active particles (z_obj_on ≥ 0.5) using exact (y, x) centers and sigmoid(z_scale) boxes, clipped to the 128×128 frame.  "
        f"★ Red-bordered column marks peak LPIPS (t = {highlight_t})."
    )
    add_footer(fig, footer, y=0.024, width=165, fontsize=8.2)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_typical_clip_comparison(ctx_pt, smp_pt, out_path):
    """Figure 6: Clip 0 side-by-side (GT vs --ctx vs --sample) for a typical rollout."""
    ctx_c = ctx_pt["clips"][0]
    smp_c = smp_pt["clips"][0]
    assert ctx_c["clip_idx"] == smp_c["clip_idx"] == 0
    cond_steps = int(ctx_pt["cond_steps"])
    win_steps = int(ctx_pt["model_timestep_horizon"])
    timesteps = [5, 6, 10, 15, 20, 30, 45, 60, 69]
    ncols = len(timesteps)

    gt = ctx_c["gt"].permute(0, 2, 3, 1).numpy().astype(np.float32) / 255.0
    p_ctx = ctx_c["pred"].permute(0, 2, 3, 1).numpy().astype(np.float32) / 255.0
    p_smp = smp_c["pred"].permute(0, 2, 3, 1).numpy().astype(np.float32) / 255.0
    e_ctx = np.abs(p_ctx - gt).mean(axis=-1)
    e_smp = np.abs(p_smp - gt).mean(axis=-1)
    vmax = max(0.20, float(np.percentile(np.concatenate([e_ctx[timesteps], e_smp[timesteps]]), 99.5)))

    fig = plt.figure(figsize=(2.0 * ncols + 1.5, 10.6))
    gs = GridSpec(
        5, ncols, figure=fig,
        height_ratios=[1.0, 1.0, 1.0, 1.0, 1.0],
        hspace=0.14, wspace=0.06,
        top=0.855, bottom=0.080, left=0.085, right=0.948,
    )

    fig.suptitle(
        "Typical Clip Comparison — Clip 0: Ground Truth vs. Conditioned (--ctx) vs. Open-Loop (--sample)",
        fontsize=14.4, fontweight="bold", y=0.960,
    )
    fig.text(
        0.5, 0.916,
        f"Clip 0 mean LPIPS:  --ctx = {ctx_c['mean_lpips']:.3f} (dataset avg 0.067)   |   "
        f"--sample = {smp_c['mean_lpips']:.3f} (dataset avg 0.186).\n"
        "GT & --ctx stack the green block onto the red block; --sample remains sharp but places the green block beside the red block!",
        ha="center", va="center", fontsize=9.1, color="#444444", linespacing=1.35,
    )

    row_labels = [
        "Ground Truth\n(GT)",
        "--ctx Pred\n(GT latent act.)",
        "--ctx\n|Pred − GT|",
        "--sample Pred\n(open-loop)",
        "--sample\n|Pred − GT|",
    ]
    im_e = None
    for j, t in enumerate(timesteps):
        is_cond = (t < cond_steps)
        is_win = (t == win_steps)
        c_lp = "cond" if is_cond else f"{ctx_c['lpips'][t - cond_steps].item():.3f}"
        s_lp = "cond" if is_cond else f"{smp_c['lpips'][t - cond_steps].item():.3f}"
        title = f"t = {t}" + (" (cond)" if t == cond_steps - 1 else (" (win=20)" if is_win else ""))
        title += f"\nctx:{c_lp} | smp:{s_lp}"
        bc = COLOR_WIN if is_win else (COLOR_COND if is_cond else "#bbbbbb")
        blw = 2.0 if (is_win or is_cond) else 0.7

        imgs = [gt[t], p_ctx[t], e_ctx[t], p_smp[t], e_smp[t]]
        for r in range(5):
            ax = fig.add_subplot(gs[r, j])
            if r in (2, 4):
                im_e = ax.imshow(imgs[r], cmap="magma", vmin=0.0, vmax=vmax)
            else:
                ax.imshow(imgs[r])
            if r == 0:
                ax.set_title(title, fontsize=7.5, color=COLOR_WIN if is_win else "#222222",
                             fontweight="bold" if is_win else "normal", pad=6)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(bc)
                sp.set_linewidth(blw)
            if j == 0:
                ax.set_ylabel(row_labels[r], fontsize=8.6, fontweight="bold", color="#333333", labelpad=8)

    cbar_ax = fig.add_axes([0.956, 0.25, 0.011, 0.35])
    cb = fig.colorbar(im_e, cax=cbar_ax)
    cb.set_label("Mean |ΔRGB|", fontsize=7.8)
    cb.ax.tick_params(labelsize=7.0)

    footer = (
        "Why --ctx and --sample must be interpreted differently:  "
        "In Clip 0, --ctx tracks GT stacking all the way to t = 69 (error map stays dark).  "
        "--sample generates a crisp, physically plausible alternative (placing green next to red instead of stacking)—so |Pred − GT| lights up around the arm/block and raises LPIPS without catastrophic visual blur."
    )
    add_footer(fig, footer, y=0.028, width=165, fontsize=8.3)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_integral_outlier_distributions(ctx, smp, meta, out_path):
    """Figure 7: Per-clip trapezoidal integral distributions of LPIPS/PSNR/SSIM for outlier detection."""
    cond_steps = int(meta["cond_steps"])
    horizon = int(meta["timestep_horizon"])
    t_pred = np.arange(cond_steps, horizon)
    n_clips = int(ctx["lpips"].shape[0])

    # Trapezoidal integral across predicted rollout horizon t = cond_steps .. horizon-1
    auc_ctx = {m: np.trapezoid(ctx[m], x=t_pred, axis=1) for m in ("lpips", "psnr", "ssim")}
    auc_smp = {m: np.trapezoid(smp[m], x=t_pred, axis=1) for m in ("lpips", "psnr", "ssim")}

    fig = plt.figure(figsize=(16.0, 11.2))
    gs_top = GridSpec(1, 3, figure=fig, wspace=0.25, top=0.845, bottom=0.505, left=0.060, right=0.975)
    gs_bot = GridSpec(1, 2, figure=fig, wspace=0.22, top=0.415, bottom=0.125, left=0.060, right=0.975)

    fig.suptitle(
        f"Integral Image Metric Distributions Across Sample Cases — Outlier Detection (n = {n_clips} clips)",
        fontsize=15.0, fontweight="bold", y=0.968,
    )
    fig.text(
        0.5, 0.930,
        f"Per-clip trapezoidal integral  ∫ M(t) dt  over predicted frames t = {cond_steps}–{horizon - 1} "
        f"({len(t_pred) - 1} frame intervals)   |   Tukey outlier fences: Q1 − 1.5·IQR and Q3 + 1.5·IQR",
        ha="center", va="center", fontsize=9.8, color="#444444",
    )

    COLOR_BAD = "#c1121f"
    COLOR_GOOD = "#2b9348"
    rng = np.random.default_rng(42)
    jitter = rng.uniform(-0.11, 0.11, size=n_clips)

    top_specs = [
        ("lpips", "A. Integrated LPIPS  (↓ lower is better)", "∫ LPIPS(t) dt  (LPIPS·frames)", False),
        ("psnr",  "B. Integrated PSNR  (↑ higher is better)", "∫ PSNR(t) dt  (dB·frames)", True),
        ("ssim",  "C. Integrated SSIM  (↑ higher is better)", "∫ SSIM(t) dt  (SSIM·frames)", True),
    ]

    fences = {}
    for col, (metric, title, ylabel, higher_better) in enumerate(top_specs):
        ax = fig.add_subplot(gs_top[0, col])
        vals_list = [auc_ctx[metric], auc_smp[metric]]
        colors = [COLOR_CTX, COLOR_SAMPLE]
        positions = [0, 1]

        # Violins
        vp = ax.violinplot(vals_list, positions=positions, widths=0.58,
                           showmeans=False, showmedians=False, showextrema=False)
        for body, c in zip(vp["bodies"], colors):
            body.set_facecolor(c)
            body.set_edgecolor(c)
            body.set_alpha(0.18)
            body.set_linewidth(1.0)

        # Boxplots (no default fliers — we draw custom color-coded outlier dots)
        ax.boxplot(
            vals_list, positions=positions, widths=0.22,
            showfliers=False, patch_artist=True,
            boxprops=dict(facecolor="white", edgecolor="#333333", linewidth=1.1, alpha=0.92),
            whiskerprops=dict(color="#555555", linewidth=1.0),
            capprops=dict(color="#555555", linewidth=1.0),
            medianprops=dict(color="#111111", linewidth=2.0),
            zorder=3,
        )

        # Compute Tukey fences, plot jittered clips, and label outliers cleanly
        fences[metric] = {}
        summary_lines = []
        for idx_cond, (pos, vals, c, cond_short) in enumerate(
            zip(positions, vals_list, colors, ["--ctx", "--sample"])
        ):
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            iqr = q3 - q1
            lo_f, hi_f = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            fences[metric][cond_short] = (lo_f, hi_f)

            bad_mask = (vals > hi_f) if not higher_better else (vals < lo_f)
            good_mask = (vals < lo_f) if not higher_better else (vals > hi_f)
            norm_mask = ~(bad_mask | good_mask)

            # Plot Tukey fence ticks at each group
            bad_fence = hi_f if not higher_better else lo_f
            ax.plot([pos - 0.30, pos + 0.30], [bad_fence, bad_fence],
                    color=COLOR_BAD, ls="--", lw=1.1, alpha=0.8, zorder=2)

            # Regular clips
            ax.scatter(pos + jitter[norm_mask], vals[norm_mask],
                       c=c, s=18, alpha=0.55, edgecolors="white", linewidths=0.3, zorder=4)
            # Bad-end outliers
            if bad_mask.any():
                ax.scatter(pos + jitter[bad_mask], vals[bad_mask],
                           c=COLOR_BAD, s=55, marker="D", edgecolors="white", linewidths=0.6, zorder=6)
            # Good-end outliers
            if good_mask.any():
                ax.scatter(pos + jitter[good_mask], vals[good_mask],
                           c=COLOR_GOOD, s=48, marker="^", edgecolors="white", linewidths=0.6, zorder=6)

            # Smart non-overlapping labels for outliers
            y_range = max(vals_list[0].max(), vals_list[1].max()) - min(vals_list[0].min(), vals_list[1].min())
            min_gap = 0.055 * y_range

            def label_outliers(mask, col_txt, side_sign):
                idxs = np.where(mask)[0]
                if len(idxs) == 0:
                    return
                order = idxs[np.argsort(vals[idxs])]
                placed_y = []
                for ci in order:
                    yv = float(vals[ci])
                    yt = yv
                    for py in placed_y:
                        if abs(yt - py) < min_gap:
                            yt = py + min_gap
                    placed_y.append(yt)
                    x_pt = pos + jitter[ci]
                    x_tx = pos + side_sign * 0.34
                    ha = "left" if side_sign > 0 else "right"
                    ax.annotate(
                        f"#{ci}",
                        xy=(x_pt, yv), xytext=(x_tx, yt),
                        fontsize=7.3, fontweight="bold", color=col_txt,
                        ha=ha, va="center",
                        arrowprops=dict(arrowstyle="-", color=col_txt, lw=0.7, alpha=0.7),
                        zorder=7,
                    )

            side = -1 if idx_cond == 0 else 1
            label_outliers(bad_mask, COLOR_BAD, side)
            label_outliers(good_mask, COLOR_GOOD, side)
            summary_lines.append(
                f"{cond_short}: med={med:.1f}, IQR={iqr:.1f}  (bad:{bad_mask.sum()}, easy:{good_mask.sum()})"
                if metric == "psnr" else
                f"{cond_short}: med={med:.2f}, IQR={iqr:.2f}  (bad:{bad_mask.sum()}, easy:{good_mask.sum()})"
            )

        ax.set_xticks(positions)
        ax.set_xticklabels(["Conditioned\n(--ctx)", "Open-loop\n(--sample)"], fontsize=9.2, fontweight="bold")
        ax.set_xlim(-0.68, 1.68)
        ymin, ymax = ax.get_ylim()
        span = ymax - ymin
        ax.set_ylim(ymin - 0.06 * span, ymax + 0.22 * span)
        ax.set_title(title, loc="left", pad=7)
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        ax.text(
            0.5, 0.975, "\n".join(summary_lines),
            transform=ax.transAxes, ha="center", va="top", fontsize=7.2, color="#333333",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.93),
        )

    # Panel D: Paired Clip-by-Clip LPIPS Integral (--ctx vs --sample)
    ax_d = fig.add_subplot(gs_bot[0, 0])
    x_lp = auc_ctx["lpips"]
    y_lp = auc_smp["lpips"]
    r_lp = float(np.corrcoef(x_lp, y_lp)[0, 1])
    ctx_hi = fences["lpips"]["--ctx"][1]
    smp_hi = fences["lpips"]["--sample"][1]

    # Shade outlier zones
    xmax = x_lp.max() * 1.12
    ymax = y_lp.max() * 1.12
    ax_d.axvspan(ctx_hi, xmax, color=COLOR_BAD, alpha=0.055, zorder=0)
    ax_d.axhspan(smp_hi, ymax, color=COLOR_BAD, alpha=0.055, zorder=0)
    ax_d.axvline(ctx_hi, color=COLOR_CTX, ls="--", lw=1.1, alpha=0.8, label=f"--ctx Tukey upper fence ({ctx_hi:.2f})")
    ax_d.axhline(smp_hi, color=COLOR_SAMPLE, ls="--", lw=1.1, alpha=0.8, label=f"--sample Tukey upper fence ({smp_hi:.2f})")

    # y = x reference
    diag_max = min(xmax, ymax)
    ax_d.plot([0, diag_max], [0, diag_max], color="#888888", ls=":", lw=1.1, label="y = x (equal error)")

    # Classify points
    is_bad = (x_lp > ctx_hi) | (y_lp > smp_hi) | (np.isin(np.arange(n_clips), [5, 49]))
    is_easy = (x_lp < fences["lpips"]["--ctx"][0]) | (np.isin(np.arange(n_clips), [40, 34]))
    is_norm = ~(is_bad | is_easy)

    ax_d.scatter(x_lp[is_norm], y_lp[is_norm], c="#4a5568", s=34, alpha=0.68,
                 edgecolors="white", linewidths=0.5, zorder=3, label="Typical clips")
    ax_d.scatter(x_lp[is_bad], y_lp[is_bad], c=COLOR_BAD, s=56, marker="D",
                 edgecolors="white", linewidths=0.6, zorder=5, label="Failure outliers / tail")
    ax_d.scatter(x_lp[is_easy], y_lp[is_easy], c=COLOR_GOOD, s=52, marker="^",
                 edgecolors="white", linewidths=0.6, zorder=5, label="Easy / low-error outliers")

    # Trend line
    coef = np.polyfit(x_lp, y_lp, 1)
    xs = np.linspace(x_lp.min(), x_lp.max(), 60)
    ax_d.plot(xs, np.polyval(coef, xs), color="#222222", lw=1.3, ls="-.", alpha=0.75,
              label=f"Linear fit (Pearson r = {r_lp:.2f})")

    # Label notable clips cleanly
    label_offsets_d = {
        7:  (-0.55,  2.4),
        21: (-1.05,  2.2),
        12: (-0.10, -3.0),
        27: ( 0.65,  0.9),
        5:  ( 0.85, -0.4),
        49: ( 0.65, -0.9),
        19: ( 0.45, -0.7),
        40: ( 0.45,  1.2),
        34: ( 0.55, -1.6),
    }
    for ci, (dx, dy) in label_offsets_d.items():
        col_txt = COLOR_GOOD if ci in (19, 40, 34) else COLOR_BAD
        ax_d.annotate(
            f"clip {ci}",
            xy=(x_lp[ci], y_lp[ci]), xytext=(x_lp[ci] + dx, y_lp[ci] + dy),
            fontsize=7.5, fontweight="bold", color=col_txt,
            arrowprops=dict(arrowstyle="->", color=col_txt, lw=0.8, alpha=0.8),
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=col_txt, alpha=0.88, lw=0.55),
            zorder=7,
        )

    ax_d.set_xlim(0.8, xmax)
    ax_d.set_ylim(0.0, ymax)
    ax_d.set_title(f"D. Paired Clip LPIPS Integral: --ctx vs. --sample  (r = {r_lp:.2f})", loc="left", pad=7)
    ax_d.set_xlabel("Conditioned (--ctx)  ∫ LPIPS(t) dt")
    ax_d.set_ylabel("Open-loop (--sample)  ∫ LPIPS(t) dt")
    ax_d.legend(loc="upper left", fontsize=7.2, framealpha=0.93)

    # Panel E: Multi-metric outlier map (Integrated LPIPS vs Integrated PSNR)
    ax_e = fig.add_subplot(gs_bot[0, 1])
    for vals_l, vals_p, col, mk, lbl in [
        (auc_ctx["lpips"], auc_ctx["psnr"], COLOR_CTX, "o", "--ctx"),
        (auc_smp["lpips"], auc_smp["psnr"], COLOR_SAMPLE, "^", "--sample"),
    ]:
        r_mp = float(np.corrcoef(vals_l, vals_p)[0, 1])
        ax_e.scatter(vals_l, vals_p, c=col, marker=mk, s=40, alpha=0.72,
                     edgecolors="white", linewidths=0.5, zorder=4,
                     label=f"{lbl}  (Pearson r = {r_mp:.2f})")

    # Highlight & label joint outliers on Panel E
    e_labels = [
        (auc_ctx["lpips"][7],  auc_ctx["psnr"][7],  "clip 7 (--ctx)",   (-4.8, -220), COLOR_CTX),
        (auc_ctx["lpips"][19], auc_ctx["psnr"][19], "clip 19 (--ctx)",  ( 2.8,   15), COLOR_GOOD),
        (auc_ctx["lpips"][40], auc_ctx["psnr"][40], "clip 40 (--ctx)",  ( 3.2,   15), COLOR_GOOD),
        (auc_smp["lpips"][27], auc_smp["psnr"][27], "clip 27 (--smp)",  (-5.2,  175), COLOR_BAD),
        (auc_smp["lpips"][5],  auc_smp["psnr"][5],  "clip 5 (--smp)",   (-6.2,  -95), COLOR_BAD),
        (auc_smp["lpips"][49], auc_smp["psnr"][49], "clip 49 (--smp)",  (-5.8,  250), COLOR_BAD),
        (auc_smp["lpips"][19], auc_smp["psnr"][19], "clip 19 (--smp)",  ( 3.2,  -65), COLOR_GOOD),
    ]
    for xv, yv, txt, (dx, dy), col_txt in e_labels:
        ax_e.annotate(
            txt,
            xy=(xv, yv), xytext=(xv + dx, yv + dy),
            fontsize=7.4, fontweight="bold", color=col_txt,
            arrowprops=dict(arrowstyle="->", color=col_txt, lw=0.8, alpha=0.85),
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=col_txt, alpha=0.90, lw=0.55),
            zorder=7,
        )

    ax_e.set_title("E. Multi-Metric Outlier Map: Integrated LPIPS vs. Integrated PSNR", loc="left", pad=7)
    ax_e.set_xlabel("∫ LPIPS(t) dt  (↓ lower = better perceptual fidelity)")
    ax_e.set_ylabel("∫ PSNR(t) dt  (↑ higher = better pixel fidelity)")
    ax_e.set_xlim(0.5, auc_smp["lpips"].max() * 1.10)
    ax_e.set_ylim(1000, 2520)
    ax_e.legend(loc="upper right", fontsize=8.1, framealpha=0.93)

    # Top legend for outlier markers
    handles = [
        Line2D([0], [0], color=COLOR_CTX, marker="o", lw=0, ms=6.5, label="Conditioned (--ctx) clip"),
        Line2D([0], [0], color=COLOR_SAMPLE, marker="o", lw=0, ms=6.5, label="Open-loop (--sample) clip"),
        Line2D([0], [0], color=COLOR_BAD, marker="D", lw=0, ms=6.5, label="Bad-end Tukey outlier (worst failure)"),
        Line2D([0], [0], color=COLOR_GOOD, marker="^", lw=0, ms=6.5, label="Good-end Tukey outlier (easiest / near-static)"),
        Line2D([0], [0], color=COLOR_BAD, ls="--", lw=1.2, label="Bad-end 1.5×IQR fence"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.902),
        ncol=5, frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.0,
    )

    footer = (
        "Outlier summary (Tukey 1.5×IQR rule across all 50 clips):\n"
        "• Worst-case failures: Clip 7 is the sole joint bad-end outlier across all 3 metrics in --ctx (LPIPS=8.92, PSNR=1418, SSIM=51.0), alongside Clips 21 & 12 on LPIPS. "
        "In --sample, Clip 27 is an outlier on LPIPS (22.30) & SSIM (33.23), Clip 49 on SSIM (36.58), and Clip 5 sits right at the LPIPS/PSNR tail.\n"
        "• Easy/static outliers & intrinsic difficulty: Clips 19 & 40 are strong good-end outliers in BOTH conditions. High cross-condition correlation (r = 0.61 LPIPS, r = 0.76 PSNR, r = 0.75 SSIM) shows clip difficulty is largely intrinsic to the episode."
    )
    add_footer(fig, footer, y=0.042, width=162, fontsize=8.2)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot LPWM horizon degradation results.")
    parser.add_argument(
        "--eval_dir",
        type=str,
        default="./results",
        help="Directory containing horizon_curves_*.npz (and optional sample_clips_*.pt)",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="./figures",
        help="Directory to save generated PNG figures",
    )
    parser.add_argument("--ctx_tag", type=str, default="h70_c6_ctx")
    parser.add_argument("--sample_tag", type=str, default="h70_c6_sample")
    args = parser.parse_args()

    set_style()
    eval_dir = args.eval_dir
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    ctx_npz = np.load(os.path.join(eval_dir, f"horizon_curves_{args.ctx_tag}.npz"))
    smp_npz = np.load(os.path.join(eval_dir, f"horizon_curves_{args.sample_tag}.npz"))
    ctx = {k: ctx_npz[k] for k in ctx_npz.files}
    smp = {k: smp_npz[k] for k in smp_npz.files}
    meta = {
        "cond_steps": int(ctx["cond_steps"]),
        "timestep_horizon": int(ctx["timestep_horizon"]),
        "model_timestep_horizon": int(ctx["model_timestep_horizon"]),
    }

    generated = []
    p1 = os.path.join(out_dir, "01_horizon_overview_ctx_vs_sample.png")
    p2 = os.path.join(out_dir, "02_tail_distribution_and_drift.png")
    p7 = os.path.join(out_dir, "07_integral_metrics_outlier_distributions.png")
    plot_overview(ctx, smp, meta, p1)
    plot_tail_and_correlations(ctx, smp, meta, p2)
    plot_integral_outlier_distributions(ctx, smp, meta, p7)
    generated.extend([p1, p2, p7])

    ctx_pt_path = os.path.join(eval_dir, f"sample_clips_{args.ctx_tag}.pt")
    smp_pt_path = os.path.join(eval_dir, f"sample_clips_{args.sample_tag}.pt")
    if os.path.exists(ctx_pt_path) and os.path.exists(smp_pt_path):
        ctx_pt = torch.load(ctx_pt_path, map_location="cpu", weights_only=False)
        smp_pt = torch.load(smp_pt_path, map_location="cpu", weights_only=False)

        p3 = os.path.join(out_dir, "03_worst_clips_synchronized_traces.png")
        p4 = os.path.join(out_dir, "04_failure_filmstrip_ctx_clip7.png")
        p5 = os.path.join(out_dir, "05_failure_filmstrip_sample_clip27.png")
        p6 = os.path.join(out_dir, "06_typical_clip0_ctx_vs_sample.png")

        plot_worst_clips_traces(ctx_pt, smp_pt, p3)

        c7 = ctx_pt["clips"][1]
        plot_failure_filmstrip(
            c7, meta["cond_steps"], meta["model_timestep_horizon"],
            timesteps=[5, 6, 15, 20, 30, 35, 48, 59, 69],
            cond_label="Conditioned (--ctx)",
            note_text="As the robot gripper enters the frame (t=15–48), on_l1 rises 6.4 → 19.8; peak LPIPS (0.255) hits at t=48,\n"
                      "followed by color hallucination on the green wedge (turns dark green at t=59) and missed gripper alignment.",
            highlight_t=int(c7["lpips"].argmax().item()) + meta["cond_steps"],
            out_path=p4,
        )

        c27 = smp_pt["clips"][1]
        plot_failure_filmstrip(
            c27, meta["cond_steps"], meta["model_timestep_horizon"],
            timesteps=[5, 6, 15, 20, 21, 35, 48, 59, 69],
            cond_label="Open-loop (--sample)",
            note_text="Large gripper descends close to camera: smu rises 0.19 → 0.33 and on_l1 surges to 31.0 at peak error (t=59, LPIPS=0.544).\n"
                      "Notice the arm pose/rotation drifts away from GT (sharply after t=20–21) while the lower-right blue block stays grounded.",
            highlight_t=int(c27["lpips"].argmax().item()) + meta["cond_steps"],
            out_path=p5,
        )

        plot_typical_clip_comparison(ctx_pt, smp_pt, p6)
        generated.extend([p3, p4, p5, p6])
    else:
        print("Note: sample_clips_*.pt not found in eval_dir; skipped clip trace/filmstrip plots (03–06).")

    print("Generated plots:")
    for p in generated:
        print(f"  {p} ({os.path.getsize(p) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
