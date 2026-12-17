#!/usr/bin/env python3
"""Draw Fig. 6 (results/skamarock_klemp.pdf) from the output of skamarock_klemp.py."""

import matplotlib
import numpy
from common import PLOT_STYLE, RESULTS
from skamarock_klemp import LENGTH, mid_level_profile

matplotlib.use("pdf")
import matplotlib.pyplot as plt


def main():
    plt.rcParams.update(PLOT_STYLE)
    figure = plt.figure(figsize=(5.2, 4.2), layout="constrained")
    top, middle, bottom = figure.subfigures(3, 1, height_ratios=[1.15, 1, 1])

    data = numpy.load(RESULTS / "skamarock_klemp_250m.npz")
    axes = top.subplots()
    # Contour interval of 0.0005 K, with one band centred on zero.
    levels = numpy.arange(-0.00325, 0.0035, 0.0005)
    contours = axes.contourf(
        data["x"] / 1000, data["z"] / 1000, data["theta"], levels=levels, cmap="RdBu_r", extend="both"
    )
    axes.set(xlabel="$x$ (km)", ylabel="$z$ (km)", xlim=(0, LENGTH / 1000))
    axes.set_title("(a)", loc="left")
    colorbar = top.colorbar(contours, ax=axes, ticks=numpy.arange(-3, 4) / 1000)
    colorbar.set_label(r"$\theta'$ (K)")

    axes = middle.subplots()
    for name, label, style in (("250m", "250 m", "-"), ("500m", "500 m", "--")):
        data = numpy.load(RESULTS / f"skamarock_klemp_{name}.npz")
        axes.plot(data["x"] / 1000, mid_level_profile(name, data["x"]), style, label=label)
    axes.set_ylabel(r"$\theta'$ at $z=5$ km (K)")
    axes.set_title("(b)", loc="left")

    x = numpy.arange(0, LENGTH, 100)
    difference = mid_level_profile("500m", x) - mid_level_profile("250m", x)
    axes_difference = bottom.subplots()
    axes_difference.plot(x / 1000, 1e6 * difference, color="C1", label="500 m \N{MINUS SIGN} 250 m")
    axes_difference.set_ylabel(r"difference ($10^{-6}$ K)")
    axes_difference.set_title("(c)", loc="left")

    for line_axes in (axes, axes_difference):
        line_axes.set(xlabel="$x$ (km)", xlim=(0, LENGTH / 1000))
        line_axes.grid(color="0.9", linewidth=0.5)
        line_axes.legend(loc="upper left", frameon=False)

    path = RESULTS / "skamarock_klemp.pdf"
    figure.savefig(path)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
