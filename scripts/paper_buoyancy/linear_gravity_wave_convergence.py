#!/usr/bin/env python3
"""Convergence of the linearized scheme for inertia-gravity waves (Fig. 5 and Table 1).

Writes results/convergence_linear.dat, which the figure in the manuscript reads, and prints the orders of
Table 1. The error is measured against the analytic solution of Baldauf and Brdar (2013).
"""

import argparse
import contextlib
import io

import numpy
import torch
from common import RESULTS, paper_simulation, vertical_plane, write_table
from scipy.linalg import expm

from wx_factory.common.definitions import Rd, gravity, heat_capacity_ratio, kappa
from wx_factory.solvers.exponential_solver import ExponentialSolverRequest, resolve_exponential_solver

LENGTH, DEPTH = 300000.0, 10000.0
TEMPERATURE, WIND = 250.0, 20.0
AMPLITUDE = 0.01
BUBBLE_WIDTH = 20000.0
BUBBLE_CENTRE = LENGTH / 3
TIME = 40.0
SCALE_HEIGHT = Rd * TEMPERATURE / gravity
KRYLOV_TOLERANCE = 1e-13
DEGREES = (2, 3, 4, 5)
VERTICAL_ELEMENTS = (1, 2, 3, 4, 6, 8, 12, 16)


def analytic_solution(x: numpy.ndarray, z: numpy.ndarray, time: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return w and theta' at the tensor points (z, x) for the linearized equations in the channel.

    In an isothermal atmosphere, with the surface density rho_s and the scale height H_s, the variables
        u', w = exp(z/(2 H_s)) (u, w)    and    rho', p' = rho_s exp(-z/(2 H_s)) (r, p)
    satisfy equations with constant coefficients. The initial perturbation excites the single vertical
    wavenumber m = pi/H, so each horizontal wavenumber k gives seven ordinary differential equations for the
    coefficients of sin(mz) and cos(mz); w has only a sine because it vanishes at the walls.
    """
    sound_speed2 = heat_capacity_ratio * Rd * TEMPERATURE
    m, half = numpy.pi / DEPTH, 1 / (2 * SCALE_HEIGHT)
    sine, cosine = numpy.sin(m * z), numpy.cos(m * z)
    position = x - WIND * time
    w, density, pressure = (numpy.zeros((z.size, x.size)) for _ in range(3))

    # The Gaussian spectrum falls below round-off well before this wavenumber.
    for index in range(int(12 / BUBBLE_WIDTH * LENGTH / (2 * numpy.pi)) + 1):
        k = 2 * numpy.pi * index / LENGTH
        u_s, u_c, w_s, r_s, r_c, p_s, p_c = range(7)
        system = numpy.zeros((7, 7), dtype=complex)
        system[u_s, p_s] = system[u_c, p_c] = -1j * k
        system[w_s, [p_c, p_s, r_s]] = m, half, -gravity
        system[r_s, [u_s, w_s]] = -1j * k, half
        system[r_c, [u_c, w_s]] = -1j * k, -m
        system[p_s, [u_s, w_s]] = -1j * k * sound_speed2, gravity - sound_speed2 * half
        system[p_c, [u_c, w_s]] = -1j * k * sound_speed2, -sound_speed2 * m

        spectrum = numpy.sqrt(numpy.pi) * BUBBLE_WIDTH / LENGTH * numpy.exp(-((k * BUBBLE_WIDTH / 2) ** 2))
        initial = numpy.zeros(7, dtype=complex)
        initial[r_s] = -AMPLITUDE / TEMPERATURE * spectrum
        final = expm(time * system) @ initial
        # Negative wavenumbers contribute the complex conjugate.
        wave = (1 if index == 0 else 2) * numpy.exp(1j * k * (position - BUBBLE_CENTRE))
        w += numpy.outer(sine, (final[w_s] * wave).real)
        density += numpy.outer(sine, (final[r_s] * wave).real) + numpy.outer(cosine, (final[r_c] * wave).real)
        pressure += numpy.outer(sine, (final[p_s] * wave).real) + numpy.outer(cosine, (final[p_c] * wave).real)

    growth = numpy.exp(z * half)[:, None]
    theta = TEMPERATURE * numpy.exp(kappa * z / SCALE_HEIGHT)[:, None]
    return growth * w, theta * growth * (pressure / sound_speed2 - density)


def relative_errors(degree: int, num_elements_vertical: int) -> tuple[float, float]:
    """Return the relative L2 errors of w and theta' after TIME."""
    # Discard the kernels compiled for the previous grid, whose number is limited.
    torch.compiler.reset()
    num_solpts = degree + 1
    simulation = paper_simulation(
        "conservative",
        {
            "Grid": {"x1": LENGTH, "z1": DEPTH},
            "Test_case": {"case_number": 71, "gravity_wave_amplitude": 0},
            "Time_integration": {"dt": 1, "t_end": 1},
            "Spatial_discretization": {
                "num_solpts": num_solpts,
                "num_elements_horizontal": 15 * num_elements_vertical,
                "num_elements_vertical": num_elements_vertical,
            },
        },
    )
    background = simulation.Q
    x, z = simulation.geometry.X1, simulation.geometry.X3
    bubble = torch.exp(-(((x - BUBBLE_CENTRE) / BUBBLE_WIDTH) ** 2)) * torch.sin(torch.pi * z / DEPTH)
    temperature = AMPLITUDE * torch.exp(z / (2 * SCALE_HEIGHT)) * bubble
    # At unchanged pressure, rho*theta does not change either.
    perturbation = torch.zeros_like(background)
    perturbation[0] = -background[0] * temperature / TEMPERATURE

    linearization = simulation.rhs.full.linearize(background)
    vectors = torch.zeros((2, perturbation.numel()), dtype=perturbation.dtype)
    vectors[0] = perturbation.flatten()
    solver = resolve_exponential_solver(simulation.config.exponential_solver)
    with contextlib.redirect_stdout(io.StringIO()):
        result = solver(
            ExponentialSolverRequest(
                [TIME], linearization, vectors, KRYLOV_TOLERANCE, krylov_mmax=64, context=simulation.context
            )
        )
    final = result.value.reshape(background.shape)

    theta = background[4] / background[0]
    numerical = (
        vertical_plane(final[3] / simulation.initial_state.metric.scales[2]),
        vertical_plane((final[4] - theta * final[0]) / background[0]),
    )
    exact = analytic_solution(vertical_plane(x)[0], vertical_plane(z)[:, 0], TIME)
    weights = simulation.geometry.glweights.cpu().numpy()
    area = numpy.outer(
        numpy.tile(weights, num_elements_vertical), numpy.tile(weights, simulation.geometry.num_elements_x1)
    )
    return tuple(
        numpy.sqrt((area * (value - reference) ** 2).sum() / (area * reference**2).sum())
        for value, reference in zip(numerical, exact)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()

    spacing = LENGTH / 1000 / (15 * numpy.array(VERTICAL_ELEMENTS))
    errors = numpy.array([[relative_errors(degree, number) for number in VERTICAL_ELEMENTS] for degree in DEGREES])
    table = {"dx": spacing}
    for variable, name in enumerate(("w", "th")):
        for degree, values in zip(DEGREES, errors[:, :, variable]):
            table[f"{name}{degree}"] = values
    write_table(RESULTS / "convergence_linear.dat", table, ["%g"] + ["%.6e"] * 8)

    print("Orders of convergence over the seven finest grids")
    print(" P     w  theta'")
    for degree, values in zip(DEGREES, errors):
        slopes = numpy.polyfit(numpy.log(spacing[1:]), numpy.log(values[1:]), 1)[0]
        print(f"{degree:2d}  {slopes[0]:.2f}  {slopes[1]:.2f}")


if __name__ == "__main__":
    main()
