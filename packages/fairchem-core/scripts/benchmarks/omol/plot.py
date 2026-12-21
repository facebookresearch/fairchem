"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

Draw omol_force_mae_vs_speed.png from the numbers below: the mean milliseconds per ASE NVE
step from speed.py and the force MAE from force_mae.py.

    python packages/fairchem-core/scripts/benchmarks/omol/plot.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

HERE = Path(__file__).resolve().parent
LOGO = HERE.parents[4] / "docs" / "assets" / "uma-diagram-light-mode.png"

# label, ms per step, force MAE (meV/Å). The UMA-S speed is UMA Nitro
# (inference_settings="md"); the rest are read back from the previous figure, whose raw
# outputs were not committed, to within 0.4% of its points.
MODELS = {
    "pet_omol_s": ("PET-OMol-S", 27.74, 15.63),
    "pet_omol_m": ("PET-OMol-M", 82.92, 7.55),
    "pet_omol_l": ("PET-OMol-L", 127.50, 6.82),
    "orbmol_v2": ("OrbMol-v2", 35.53, 8.81),
    "mace_mh_1": ("MACE-MH-1", 44.33, 25.71),
    "uma_s": ("UMA-S 1.2.1", 6.76, 7.57),
    "uma_m": ("UMA-M 1.1", 172.12, 5.78),
    "mace_omol_0": ("MACE-OMOL-0", 68.00, 10.42),
    "mace_polar_1_s": ("MACE-POLAR-1-S", 78.42, 29.22),
    "mace_polar_1_m": ("MACE-POLAR-1-M", 111.66, 11.56),
    "mace_polar_1_l": ("MACE-POLAR-1-L", 170.21, 9.22),
    "sevennet_omni": ("SevenNet-Omni", 60.33, 18.81),
    "sevennet_omni_i8": ("SevenNet-Omni-I8", 97.24, 17.02),
    "sevennet_omni_i12": ("SevenNet-Omni-I12", 105.86, 14.90),
    "dpa4_nano": ("DPA4-Nano", 7.12, 33.20),
    "dpa4_mini": ("DPA4-Mini", 9.71, 21.35),
    "dpa4_neo": ("DPA4-Neo", 17.14, 14.05),
    "dpa4_air": ("DPA4-Air", 32.66, 7.92),
    "dpa4_plus": ("DPA4-Plus", 66.87, 6.09),
}
UMA_S_TURBO_MS = 25.69  # the hollow UMA-S marker: turbo in fairchem-core 2.22.0
OFFSETS = {
    "mace_mh_1": (7, -7, "left", "top"),
    "mace_polar_1_s": (-7, 6, "right", "bottom"),
    "mace_polar_1_l": (7, 5, "left", "bottom"),
    "pet_omol_m": (0, 7, "center", "bottom"),
    "pet_omol_l": (-7, 5, "right", "bottom"),
    "uma_s": (8, 9, "right", "bottom"),
    "uma_m": (7, 7, "left", "bottom"),
    "sevennet_omni": (6, 6, "left", "bottom"),
    "sevennet_omni_i8": (6, 7, "left", "bottom"),
    "sevennet_omni_i12": (6, -6, "left", "top"),
    "dpa4_nano": (6, -6, "left", "top"),
    "dpa4_air": (-7, -7, "right", "top"),
    "dpa4_plus": (6, -7, "left", "top"),
}
MARKERS = {
    "pet": "^",
    "orbmol": "v",
    "uma": "s",
    "dpa4": "D",
    "sevennet": "X",
    "mace": "o",
}
UMA_COLOR = "#3666B1"
OTHER_COLOR = "#808080"


def ns_per_day(ms_per_step: float) -> float:
    """Simulated ns per day at a 1 fs timestep."""
    return 86.4 / ms_per_step


def plot(figure: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 7))
    for key, (label, ms_per_step, force_mae) in MODELS.items():
        x = ns_per_day(ms_per_step)
        uma = key.startswith("uma_")
        color = UMA_COLOR if uma else OTHER_COLOR
        if key == "uma_s":  # hollow marker and arrow from the turbo timing
            turbo_x = ns_per_day(UMA_S_TURBO_MS)
            ax.plot(
                turbo_x,
                force_mae,
                marker="s",
                linestyle="none",
                markersize=12,
                markerfacecolor="none",
                markeredgecolor=color,
                markeredgewidth=2,
                zorder=3,
            )
            ax.annotate(
                "",
                xy=(x * 0.96, force_mae),
                xytext=(turbo_x * 1.04, force_mae),
                arrowprops={"arrowstyle": "->", "color": color, "lw": 2},
            )
            ax.text(
                (x * turbo_x) ** 0.5,
                force_mae * 0.985,
                "nitro",
                color=color,
                fontsize=12,
                ha="center",
                va="top",
            )
        ax.plot(
            x,
            force_mae,
            marker=MARKERS[key.split("_")[0]],
            linestyle="none",
            markersize=14 if uma else 8,
            color=color,
            zorder=4 if uma else 3,
        )
        dx, dy, ha, va = OFFSETS.get(key, (5, 5, "left", "bottom"))
        ax.annotate(
            label,
            (x, force_mae),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=13 if uma else 11,
            ha=ha,
            va=va,
            color=color,
        )

    ax.set(
        xscale="log",
        yscale="log",
        xlim=(0.42, 14),
        ylim=(5.4, 36),
        xlabel="Speed on 1000 atoms (ns/day, ASE)",
        ylabel="Force MAE (meV/Å)",
    )
    ax.xaxis.label.set_size(17)
    ax.yaxis.label.set_size(17)
    ax.tick_params(axis="both", which="major", labelsize=15)
    ax.grid(True, which="both", alpha=0.3)
    ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4, 8, 12]))
    ax.yaxis.set_major_locator(FixedLocator([6, 8, 10, 20, 30]))
    decimal = FuncFormatter(lambda value, _: f"{value:.3f}".rstrip("0").rstrip("."))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(decimal)
        axis.set_minor_formatter(NullFormatter())
    ax.text(
        0.97,
        0.03,
        "↘ better",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=17,
        color=UMA_COLOR,
    )
    logo = ax.inset_axes((0.5896, 0.6173, 0.2351, 0.3688))
    logo.imshow(plt.imread(LOGO))
    logo.axis("off")
    fig.tight_layout()
    fig.savefig(figure, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot(HERE / "omol_force_mae_vs_speed.png")
