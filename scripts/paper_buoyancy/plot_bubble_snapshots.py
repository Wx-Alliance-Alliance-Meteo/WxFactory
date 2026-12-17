#!/usr/bin/env python3
"""Draw Fig. 8 (results/bubble_snapshots.pdf) from the output of bubble_run.py."""

import matplotlib
import numpy
from bubble_run import SNAPSHOT_TIMES
from common import PLOT_STYLE, RESULTS

matplotlib.use("pdf")
import matplotlib.pyplot as plt

# Bands of 0.025 K; smaller values stay white, which hides the weak oscillations of the surrounding air.
LEVELS = numpy.linspace(0.025, 0.7, 28)


def main():
    plt.rcParams.update(PLOT_STYLE)
    data = numpy.load(RESULTS / "bubble_snapshots.npz")
    x, z = data["x"] / 1000, data["z"] / 1000
    figure = plt.figure(figsize=(5.2, 3.9), layout="constrained")
    left, right = figure.subfigures(1, 2, width_ratios=[1.75, 1])
    field_axes = left.subplots(2, 2, sharex=True, sharey=True)
    difference_axes = right.subplots(2, 1, sharex=True, sharey=True)

    for row, time in enumerate(SNAPSHOT_TIMES):
        fields = {form: data[f"{form}_{time}"] for form in ("flux", "conservative")}
        for axes, (form, field) in zip(field_axes[row], fields.items(), strict=True):
            # Undershoots are also white, and marked by the dashed contours.
            shading = axes.contourf(x, z, field, levels=LEVELS, cmap="Oranges", extend="max")
            axes.contour(x, z, field, levels=[-0.1, -0.05], colors="0.3", linewidths=0.5, linestyles="--")
            axes.set_title(f"{form}, {time} s")
        axes = difference_axes[row]
        difference = axes.contourf(
            x,
            z,
            fields["flux"] - fields["conservative"],
            levels=numpy.linspace(-0.275, 0.275, 12),
            cmap="RdBu_r",
            extend="both",
        )
        axes.set_title(f"difference, {time} s")
        field_axes[row, 0].set_ylabel("$z$ (km)")
    for axes in (*field_axes.flat, *difference_axes):
        axes.set(xlim=(0, 1), ylim=(0, 1.5), aspect="equal")
    for axes in (*field_axes[1], difference_axes[1]):
        axes.set_xlabel("$x$ (km)")

    colorbar = left.colorbar(shading, ax=field_axes, ticks=numpy.arange(1, 8) / 10, shrink=0.7)
    colorbar.set_label(r"$\theta'$ (K)")
    colorbar = right.colorbar(difference, ax=difference_axes, ticks=[-0.25, 0, 0.25], shrink=0.7)
    colorbar.set_label("flux \N{MINUS SIGN} conservative (K)")

    path = RESULTS / "bubble_snapshots.pdf"
    figure.savefig(path)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
