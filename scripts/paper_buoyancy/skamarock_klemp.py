#!/usr/bin/env python3
"""Nonlinear inertia-gravity waves of Skamarock and Klemp (1994) (Fig. 6 and Sect. 6.2).

Runs the conservative product-rule form with solution points 250 m and 500 m apart, and once more with half the
time step on the coarser grid. Writes results/skamarock_klemp_*.npz, which plot_skamarock_klemp.py reads, and
prints the values quoted in the text.
"""

import argparse

import numpy
from common import (
    RESULTS,
    evaluate,
    paper_simulation,
    quiet_step,
    scalar_integrals,
    vertical_plane,
)

from wx_factory.common.definitions import gravity

LENGTH, DEPTH = 300000.0, 10000.0
SQUARED_FREQUENCY, SURFACE_THETA = 1e-4, 300.0
END_TIME = 3000
# Name: (number of horizontal elements, time step).
RUNS = {"250m": (300, 10), "500m": (150, 10), "500m_half_step": (150, 5)}


def run(name: str) -> None:
    num_elements, time_step = RUNS[name]
    simulation = paper_simulation(
        "conservative",
        {
            "Grid": {"x1": LENGTH, "z1": DEPTH},
            "Test_case": {"case_number": 7, "gravity_wave_amplitude": 0.01},
            "Time_integration": {"dt": time_step, "t_end": END_TIME, "tolerance": 1e-12},
            "Spatial_discretization": {
                "num_solpts": 5,
                "num_elements_horizontal": num_elements,
                "num_elements_vertical": num_elements // 30,
            },
        },
    )
    initial = scalar_integrals(simulation)
    for _ in range(simulation.num_steps):
        quiet_step(simulation)
    changes = abs(scalar_integrals(simulation) / initial - 1)

    z = vertical_plane(simulation.geometry.X3)
    theta = vertical_plane(simulation.Q[4] / simulation.Q[0])
    perturbation = theta - SURFACE_THETA * numpy.exp(SQUARED_FREQUENCY * z / gravity)
    numpy.savez(
        RESULTS / f"skamarock_klemp_{name}.npz",
        x=vertical_plane(simulation.geometry.X1)[0],
        z=z[:, 0],
        theta=perturbation,
        num_solpts=simulation.num_solpts,
    )
    print(f"{name}: theta' from {perturbation.min():.4e} to {perturbation.max():.4e} K")
    print(f"  relative change of the integrals of rho and rho*theta: {changes[0]:.1e}, {changes[1]:.1e}")


def mid_level_profile(name: str, x: numpy.ndarray) -> numpy.ndarray:
    """Evaluate theta' of one run at z = 5 km, with the polynomials of the elements."""
    data = numpy.load(RESULTS / f"skamarock_klemp_{name}.npz")
    return evaluate(data["theta"], int(data["num_solpts"]), (LENGTH, DEPTH), x, numpy.array([DEPTH / 2]))[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()

    RESULTS.mkdir(exist_ok=True)
    for name in RUNS:
        run(name)
    x = numpy.arange(0, LENGTH, 100)
    profiles = {name: mid_level_profile(name, x) for name in RUNS}
    for name, reference, text in (
        ("500m", "250m", "doubling the distance between solution points"),
        ("500m_half_step", "500m", "halving the time step"),
    ):
        print(f"{text} changes theta' at z = 5 km by at most {abs(profiles[name] - profiles[reference]).max():.1e} K")


if __name__ == "__main__":
    main()
