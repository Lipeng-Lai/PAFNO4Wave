#!/usr/bin/env python3
"""Plot Figure 4: Comparison of MSE and Smooth L1 Loss (delta = 1)."""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.linewidth": 1.2,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 1.1,
        "ytick.major.width": 1.1,
        "xtick.major.size": 4.5,
        "ytick.major.size": 4.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    r = np.linspace(-5.0, 5.0, 1001)
    delta = 1.0
    mse = r ** 2
    smooth_l1 = np.where(np.abs(r) < delta, 0.5 * (r ** 2) / delta, np.abs(r) - 0.5 * delta)

    fig, ax = plt.subplots(figsize=(7.2, 5.0))

    # Subtle grid
    ax.grid(True, linestyle="-", linewidth=0.6, color="#d9d9d9", zorder=0)

    # Shaded quadratic region |r| <= delta
    ax.axvspan(-delta, delta, color="#e6effc", alpha=0.75, zorder=1)
    ax.axvline(-delta, color="#666666", linestyle="--", linewidth=1.3, zorder=2)
    ax.axvline(delta, color="#666666", linestyle="--", linewidth=1.3, zorder=2)

    # Loss curves
    red = "#ea3b2b"
    blue = "#25509d"
    ax.plot(r, mse, color=red, linewidth=3.0, label="MSE Loss", zorder=4)
    ax.plot(
        r,
        smooth_l1,
        color=blue,
        linewidth=3.0,
        label=r"Smooth $\mathbf{L_1}$ Loss ($\mathbf{\delta = 1}$)",
        zorder=5,
    )

    # Annotations
    ax.text(
        0.0,
        2.5,
        "Quadratic region\n" + r"$\mathbf{|r| \leq \delta}$",
        color=blue,
        fontsize=11.5,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=6,
    )
    ax.annotate(
        "Linear growth",
        xy=(3.7, 3.25),
        xytext=(3.0, 10.2),
        color=blue,
        fontsize=11.5,
        fontweight="bold",
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=blue, lw=1.4, mutation_scale=13),
        zorder=6,
    )

    # Axes styling
    ax.set_xlim(-5.0, 5.0)
    ax.set_ylim(0.0, 26.0)
    ax.set_xticks(np.arange(-5, 6, 1))
    ax.set_yticks(np.arange(0, 26, 5))
    ax.tick_params(axis="both", labelsize=13)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")

    ax.set_xlabel(r"Prediction error $\mathbf{r = \hat{u} - u}$", fontsize=14, fontweight="bold", labelpad=6)
    ax.set_ylabel("Loss value", fontsize=14, fontweight="bold", labelpad=6)
    ax.set_title(
        r"Comparison of MSE and Smooth $\mathbf{L_1}$ Loss ($\mathbf{\delta = 1}$)",
        fontsize=15,
        fontweight="bold",
        pad=10,
    )

    leg = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        frameon=True,
        fancybox=False,
        edgecolor="#222222",
        facecolor="white",
        framealpha=1.0,
        fontsize=12,
        handlelength=2.2,
    )
    leg.get_frame().set_linewidth(1.0)
    for text in leg.get_texts():
        text.set_fontweight("bold")

    fig.tight_layout()

    out_local = Path("/home/llp/data/forward/PAFNO4Wave/paper_plot/01_loss/mse_huber.pdf")
    out_paper = Path("/mnt/d/论文/PAFNO_JSE/Fig/mse_huber.pdf")
    out_preview = Path("/home/llp/.gemini/antigravity-cli/brain/2362f061-9903-4897-883c-d58198d01157/scratch/mse_huber_new.png")

    fig.savefig(out_local, bbox_inches="tight", dpi=300)
    fig.savefig(out_paper, bbox_inches="tight", dpi=300)
    fig.savefig(out_preview, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Saved: {out_local}")
    print(f"Saved: {out_paper}")


if __name__ == "__main__":
    main()
