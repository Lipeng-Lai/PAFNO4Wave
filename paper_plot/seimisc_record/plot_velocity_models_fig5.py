from __future__ import annotations

from pathlib import Path
import shutil

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("/home/llp/data/forward/PAFNO4Wave")
OUT_DIR = Path(__file__).resolve().parent
PAPER_FIG = Path("/mnt/d/论文/PAFNO_JSE/Fig/velocity_models_with_sources.pdf")

SOURCES_X = (21, 31, 41, 51)
SOURCE_Z = 2


def load_models() -> list[tuple[str, np.ndarray, bool]]:
    """Return list of (title, velocity_km_s_in_zx, show_sources)."""
    cv_a = np.load(
        ROOT / "dataset/openfwi_dataset/openfwi_dataset/CurveVel_A/CurveVel_A_00/vel.npy"
    )
    ff_b = np.load(
        ROOT / "dataset/openfwi_dataset/openfwi_dataset/FlatFault_B/FlatFault_B_00/vel.npy"
    )
    st_a = np.load(
        ROOT / "dataset/openfwi_dataset/openfwi_dataset/Style_A/Style_A_00/vel.npy"
    )
    ff_a = np.asarray(
        np.load(ROOT / "dataset/test/FlatFault-A.npy", mmap_mode="r")[292, 0].T,
        dtype=np.float32,
    ).copy()
    marm = np.load(ROOT / "dataset/test/Marmousi_vel_70x70.npy")
    otway = np.load(ROOT / "dataset/test/Otway_vel_70x70.npy")

    return [
        ("CurveVel-A", cv_a.T / 1000.0, True),
        ("FlatFault-B", ff_b.T / 1000.0, True),
        ("Style-A", st_a.T / 1000.0, True),
        ("FlatFault-A", ff_a.T / 1000.0, False),
        ("Marmousi", marm.T / 1000.0, False),
        ("Otway", otway.T / 1000.0, False),
    ]


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 10.5,
            "axes.titleweight": "bold",
            "axes.linewidth": 0.9,
        }
    )

    models = load_models()
    labels = ("(a)", "(b)", "(c)", "(d)", "(e)", "(f)")

    fig = plt.figure(figsize=(14.4, 3.05))
    # 6 panels + gap between Train and Test + colorbar
    # Manual axes positioning for crisp symmetry and exact dashed-box margins
    left_margin = 0.036
    panel_w = 0.130
    inner_gap = 0.022
    group_gap = 0.034
    cbar_gap = 0.016
    cbar_w = 0.013
    bottom = 0.13
    height = 0.65

    axes = []
    x = left_margin
    for i in range(6):
        ax = fig.add_axes([x, bottom, panel_w, height])
        axes.append(ax)
        if i == 2:
            x += panel_w + group_gap
        elif i < 5:
            x += panel_w + inner_gap
        else:
            x += panel_w + cbar_gap

    cbar_ax = fig.add_axes([x, bottom, cbar_w, height])

    im = None
    for idx, (ax, (title, vel_zx, show_src), lbl) in enumerate(zip(axes, models, labels)):
        im = ax.imshow(
            vel_zx,
            cmap="jet",
            vmin=1.0,
            vmax=5.0,
            origin="upper",
            extent=(0, 70, 70, 0),
            aspect="equal",
            interpolation="nearest",
        )
        if show_src:
            ax.scatter(
                SOURCES_X,
                [SOURCE_Z] * len(SOURCES_X),
                marker="*",
                s=115,
                facecolor="red",
                edgecolor="white",
                linewidths=0.9,
                zorder=5,
            )
        ax.set_xticks((0, 20, 40, 60))
        ax.set_yticks((0, 20, 40, 60))
        ax.tick_params(labelsize=9.5, length=3.5, width=0.8)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax.text(
            0.0,
            1.045,
            lbl,
            transform=ax.transAxes,
            fontsize=11.5,
            fontweight="bold",
            ha="left",
            va="bottom",
        )

    cbar = fig.colorbar(im, cax=cbar_ax, ticks=(1, 2, 3, 4, 5))
    cbar.set_label("Velocity (km/s)", fontsize=11.0, fontweight="bold", labelpad=6)
    cbar.ax.tick_params(labelsize=9.5, length=3.5, width=0.8)

    # Draw dashed bounding boxes for Train (panels 0..2) and Test (panels 3..5)
    fig.canvas.draw()
    for group_title, first_idx, last_idx in (("Train", 0, 2), ("Test", 3, 5)):
        b0 = axes[first_idx].get_position()
        b1 = axes[last_idx].get_position()
        pad_l = 0.024
        pad_r = 0.008
        pad_b = 0.092
        pad_t = 0.145
        rect_x = b0.x0 - pad_l
        rect_y = b0.y0 - pad_b
        rect_w = (b1.x1 + pad_r) - rect_x
        rect_h = (b0.y1 + pad_t) - rect_y

        rect = patches.FancyBboxPatch(
            (rect_x, rect_y),
            rect_w,
            rect_h,
            boxstyle="square,pad=0.0",
            transform=fig.transFigure,
            fill=False,
            edgecolor="#444444",
            linewidth=1.5,
            linestyle=(0, (6, 4)),
            clip_on=False,
        )
        fig.add_artist(rect)
        fig.text(
            rect_x + rect_w / 2.0,
            rect_y + rect_h,
            f" {group_title} ",
            transform=fig.transFigure,
            ha="center",
            va="center",
            fontsize=12.5,
            fontweight="bold",
            color="#111111",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5),
            zorder=10,
        )

    pdf_out = OUT_DIR / "velocity_models_with_sources.pdf"
    png_out = OUT_DIR / "velocity_models_with_sources.png"
    fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    shutil.copy2(pdf_out, PAPER_FIG)
    print(f"Saved: {pdf_out}, {png_out}")
    print(f"Copied to: {PAPER_FIG}")


if __name__ == "__main__":
    main()
