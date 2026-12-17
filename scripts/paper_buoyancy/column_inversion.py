#!/usr/bin/env python3
"""Growth rates of a resting hydrostatic column (Fig. 3 and Appendix C).

Writes results/column_inversion.dat, which the figure in the manuscript reads. With --steady, also
linearizes the conservative product-rule form about a discretely steady column.
"""

import argparse

import numpy
import torch
from common import RESULTS, dense_jacobian, legendre_amplitudes, paper_simulation, write_table

from wx_factory.common.definitions import Rd, cpd, cvd, gravity, p0

DEPTH = 10000.0
SURFACE_THETA = 300.0
SQUARED_FREQUENCIES = (-1e-4, -3e-5, -1e-5, -3e-6, -1e-6, 0.0, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4)


class Column:
    """Horizontally uniform column, whose state has the shape (variable, element, node)."""

    def __init__(self, form: str, degree: int = 3, num_elements: int = 10):
        self.num_solpts = degree + 1
        self.simulation = paper_simulation(
            form,
            {
                "Device": {"pytorch_device": "cpu"},
                "Grid": {"x1": 1000, "z1": DEPTH},
                "Test_case": {"case_number": 7, "gravity_wave_amplitude": 0},
                "Time_integration": {"dt": 1, "t_end": 1},
                "Spatial_discretization": {
                    "jacobian": "autodiff",
                    "num_solpts": self.num_solpts,
                    "num_elements_horizontal": 1,
                    "num_elements_vertical": num_elements,
                },
            },
        )
        self.height = self.from_model(self.simulation.geometry.X3[None])[0]

    def from_model(self, state: torch.Tensor) -> torch.Tensor:
        """Take the first vertical line of nodes; the nodes of an element are ordered (z, y, x)."""
        return state[:, :, 0, 0, :: self.num_solpts**2]

    def to_model(self, column: torch.Tensor) -> torch.Tensor:
        return column.repeat_interleave(self.num_solpts**2, dim=-1)[:, :, None, None, :]

    def tendency(self, column: torch.Tensor) -> torch.Tensor:
        return self.from_model(self.simulation.rhs.full.implicit(self.to_model(column)))

    def jacobian(self, column: torch.Tensor) -> torch.Tensor:
        return dense_jacobian(self.tendency, column)

    def growth_rate(self, column: torch.Tensor) -> float:
        return numpy.linalg.eigvals(self.jacobian(column).numpy()).real.max()

    def resting_state(self, theta: torch.Tensor, exner: torch.Tensor) -> torch.Tensor:
        column = torch.zeros((5, *theta.shape), dtype=torch.float64)
        column[0] = p0 / (Rd * theta) * exner ** (cvd / Rd)
        column[4] = column[0] * theta
        return column

    def uniform_stratification(self, squared_frequency: float) -> torch.Tensor:
        """Hydrostatic column with a uniform squared Brunt-Vaisala frequency and p = p0 at the ground."""
        if squared_frequency == 0:
            integral = self.height
        else:
            integral = -torch.expm1(-squared_frequency * self.height / gravity) * gravity / squared_frequency
        theta = SURFACE_THETA * torch.exp(squared_frequency * self.height / gravity)
        return self.resting_state(theta, 1 - gravity / (cpd * SURFACE_THETA) * integral)

    def isothermal(self, temperature: float) -> torch.Tensor:
        exner = torch.exp(-gravity * self.height / (cpd * temperature))
        return self.resting_state(temperature / exner, exner)


def inversion_table() -> dict[str, numpy.ndarray]:
    table = {"N2": numpy.array(SQUARED_FREQUENCIES)}
    for form in ("flux", "conservative"):
        column = Column(form)
        table[form] = numpy.array(
            [column.growth_rate(column.uniform_stratification(value)) for value in SQUARED_FREQUENCIES]
        )
    return table


def report_growing_modes() -> None:
    """Print the properties of the growing modes of the flux form quoted in Sect. 4.2."""
    column = Column("flux")
    degree = column.num_solpts - 1
    for squared_frequency in (value for value in SQUARED_FREQUENCIES if value > 0):
        state = column.uniform_stratification(squared_frequency)
        eigenvalues, eigenvectors = numpy.linalg.eig(column.jacobian(state).numpy())
        growing = numpy.flatnonzero(eigenvalues.real > 1e-12)
        shares = [legendre_amplitudes(eigenvectors[:, mode].reshape(state.shape)[3])[1] for mode in growing]
        rate = eigenvalues.real.max()
        print(
            f"N2 = {squared_frequency:g} s^-2: {len(growing)} growing modes, share of L_{degree} >= "
            f"{100 * min(shares):.2f} %, sqrt(P) N / rate = {numpy.sqrt(degree * squared_frequency) / rate:.0f}, "
            f"rate / N2 = {rate / squared_frequency:.3f} s"
        )


def steady_state(column: Column, state: torch.Tensor, max_iterations: int = 200) -> torch.Tensor:
    """Pseudo-transient continuation: implicit Euler steps that lengthen as the tendency decreases."""
    # The variables differ by many orders of magnitude, so the tendency is measured relative to each one.
    sound_speed = 300.0
    scale = torch.ones_like(state)
    scale[[0, 4]] = state[[0, 4]]
    scale[1:4] = torch.tensor(column.simulation.initial_state.metric.scales)[:, None, None] * sound_speed

    def norm(tendency):
        return (tendency / scale).abs().max().item()

    tendency = column.tendency(state)
    residual, best, best_state = norm(tendency), numpy.inf, state
    time_step, stalled = 1.0, 0
    for _ in range(max_iterations):
        stalled = 0 if residual < 0.5 * best else stalled + 1
        if residual < best:
            best, best_state = residual, state
        if stalled == 10:
            break
        matrix = torch.eye(state.numel(), dtype=state.dtype) / time_step - column.jacobian(state)
        state = state + torch.linalg.solve(matrix, tendency.flatten()).reshape(state.shape)
        tendency = column.tendency(state)
        previous, residual = residual, norm(tendency)
        time_step = min(time_step * max(previous / residual, 2.0), 1e6)
    print(f"  largest relative tendency of the steady column: {best:.1e} s^-1")
    return best_state


def report_steady_columns(squared_frequency: float = 1e-4) -> None:
    for degree in range(1, 5):
        print(f"P = {degree}, N2 = {squared_frequency:g} s^-2, conservative product-rule form")
        column = Column("conservative", degree)
        hydrostatic = column.uniform_stratification(squared_frequency)
        print(f"  growth rate about the hydrostatic profile: {column.growth_rate(hydrostatic):.2e} s^-1")
        steady = steady_state(column, hydrostatic)
        print(f"  growth rate about the steady column: {column.growth_rate(steady):.2e} s^-1")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steady", action="store_true", help="also run the check of Appendix C")
    arguments = parser.parse_args()

    write_table(RESULTS / "column_inversion.dat", inversion_table())
    report_growing_modes()
    if arguments.steady:
        report_steady_columns()


if __name__ == "__main__":
    main()
