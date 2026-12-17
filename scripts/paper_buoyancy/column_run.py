#!/usr/bin/env python3
"""Nonlinear integration of an atmosphere at rest (Fig. 4 and Sect. 6.1).

Writes results/column_run.dat, which the figure in the manuscript reads, and prints the diagnostics of the
text. With --channel, integrates instead the channel with a background wind, for 3 h.
"""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy
import torch
from column_inversion import DEPTH, Column
from common import RESULTS, legendre_amplitudes, paper_simulation, quiet_step, vertical_velocity, write_table

FORMS = ("flux", "conservative")
TEMPERATURE = 250.0
TIME_STEP = 10
STEPS_PER_RECORD = 18


def resting_options(device: str, length: float, num_elements: int, hours: float) -> dict[str, dict]:
    return {
        "Device": {"pytorch_device": device},
        "Grid": {"x1": length, "z1": DEPTH},
        "Test_case": {"case_number": 7, "gravity_wave_amplitude": 0},
        "Time_integration": {"dt": TIME_STEP, "t_end": 3600 * hours, "tolerance": 1e-12},
        "Spatial_discretization": {
            "num_solpts": 4,
            "num_elements_horizontal": num_elements,
            "num_elements_vertical": 10,
        },
    }


def integrate(simulation) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return the times (h) and the maximum vertical speed (m/s) at each record."""
    hours, speed = [0.0], [vertical_velocity(simulation).abs().max().item()]
    for step in range(1, simulation.num_steps + 1):
        quiet_step(simulation)
        if step % STEPS_PER_RECORD == 0:
            hours.append(step * TIME_STEP / 3600)
            speed.append(vertical_velocity(simulation).abs().max().item())
    return numpy.array(hours), numpy.array(speed)


def fitted_growth_rate(hours: numpy.ndarray, speed: numpy.ndarray, start: float) -> float:
    selected = hours >= start
    return numpy.polyfit(3600 * hours[selected], numpy.log(speed[selected]), 1)[0]


def run_column(form: str) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Integrate the isothermal column from exactly zero velocity; also return the final w (element, node)."""
    torch.set_num_threads(1)
    simulation = paper_simulation(form, resting_options("cpu", 1000, 1, hours=12))
    column = Column(form)
    simulation.Q = column.to_model(column.isothermal(TEMPERATURE)).clone()
    hours, speed = integrate(simulation)
    return hours, speed, column.from_model(vertical_velocity(simulation)[None])[0].numpy()


def print_sloshing_diagnostics(velocity: numpy.ndarray) -> None:
    """Compare the final vertical velocity (element, node) with the sloshing mode."""
    amplitudes, share = legendre_amplitudes(velocity)
    degree = velocity.shape[1] - 1
    print(f"  share of the integral of w^2 in L_{degree}: {100 * share:.2f} %")
    highest = abs(amplitudes[:, -1])
    print(f"  |amplitude| of L_{degree} across the elements, min/max: {highest.min() / highest.max():.3f}")
    top, bottom = amplitudes.sum(axis=1), amplitudes @ (-1.0) ** numpy.arange(degree + 1)
    average = abs(top[:-1] + bottom[1:]).max() / 2
    print(f"  largest average face velocity / largest |w|: {100 * average / abs(velocity).max():.1f} %")


def report_column() -> None:
    with ProcessPoolExecutor(len(FORMS), mp_context=multiprocessing.get_context("spawn")) as pool:
        runs = dict(zip(FORMS, pool.map(run_column, FORMS)))
    hours = runs["flux"][0]
    table = {"hours": hours, **{form: runs[form][1] for form in FORMS}}
    write_table(RESULTS / "column_run.dat", table, ["%.4f", "%.6e", "%.6e"])

    column = Column("flux")
    print("Flux form")
    print(f"  growth rate fitted from 6 to 12 h: {fitted_growth_rate(hours, table['flux'], 6):.4e} s^-1")
    print(f"  growth rate of the spectrum: {column.growth_rate(column.isothermal(TEMPERATURE)):.4e} s^-1")
    print_sloshing_diagnostics(runs["flux"][2])


def report_channel() -> None:
    """Channel of Skamarock and Klemp (1994) without its initial perturbation."""
    for form in FORMS:
        simulation = paper_simulation(form, resting_options("cuda", 300000, 75, hours=3))
        hours, speed = integrate(simulation)
        write_table(RESULTS / f"channel_run_{form}.dat", {"hours": hours, "w": speed}, ["%.4f", "%.6e"])
        print(f"{form}: max |w| {speed[1]:.2e} m/s after {60 * hours[1]:.0f} min, {speed[-1]:.2e} m/s after 3 h")
        print(f"  rate fitted over the last hour: {fitted_growth_rate(hours, speed, 2):.4e} s^-1")
    column = Column("flux")
    print(f"growth rate of the spectrum: {column.growth_rate(column.uniform_stratification(1e-4)):.4e} s^-1")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--channel", action="store_true", help="run the channel with a background wind instead")
    if parser.parse_args().channel:
        report_channel()
    else:
        report_column()


if __name__ == "__main__":
    main()
