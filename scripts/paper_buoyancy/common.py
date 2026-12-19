"""Settings and tools shared by the scripts of the buoyancy-reversal paper."""

import contextlib
import io
import sys
from pathlib import Path

import numpy
import torch

DIRECTORY = Path(__file__).resolve().parent
REFERENCE = DIRECTORY / "reference"
RESULTS = DIRECTORY / "results"
sys.path.insert(0, str(DIRECTORY.parents[1]))

from wx_factory.common import Configuration, load_default_schema
from wx_factory.common.matmul import apply_op
from wx_factory.rhs.rhs_euler import RhsEuler
from wx_factory.simulation import Simulation

# Vertical rho*theta forms of the paper, with the option that selects each one in WxFactory.
# The direct form starts from the conservative one; DirectProductRuleRhs then removes its face correction.
FORMS = {"flux": "flux", "conservative": "product_rule", "direct": "product_rule"}

# Every option that defines the numerical method is written out, so that a change of the model
# defaults cannot change the results.
PAPER_OPTIONS = {
    "Device": {"pytorch_device": "cuda", "precision": "double"},
    "Grid": {
        "grid_type": "cartesian3d",
        "lateral_boundary": "periodic",
        "vertical_boundary": "wall",
        "x0": 0,
        "y0": 0,
        "y1": 1000,
        "z0": 0,
    },
    "Test_case": {"equations": "euler"},
    "Time_integration": {"time_integrator": "epi2", "exponential_solver": "pmex"},
    "Spatial_discretization": {
        "riemann_mach_cutoff": 1,
        "reference_state": "none",
        "face_reconstruction": "reference",
        "prognostic_state": "full",
        "jacobian": "analytic",
    },
    "Output_options": {"output_freq": 0, "stat_freq": 0, "save_state_freq": 0, "output_dir": RESULTS},
}


PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "lines.linewidth": 1,
}


class DirectProductRuleRhs(RhsEuler):
    """Direct product-rule form, which does not conserve rho*theta (Sect. 5.1 of the paper)."""

    def _vertical_carried_tendency(self, state, vertical_velocity, mass_tendency, theta_trace, mass_flux_trace):
        theta = state[4:5] / state[0]
        theta_gradient = apply_op(theta, self.derivatives[2]) + apply_op(theta_trace, self.corrections[2])
        return theta * mass_tendency - state[0] * vertical_velocity * theta_gradient

    def linearize(self, state):
        raise NotImplementedError("the direct product-rule form requires jacobian = autodiff")

    linearize_partitions = linearize


def paper_configuration(form: str, options: dict[str, dict]) -> Configuration:
    """Combine the options of one experiment with those common to the whole paper."""
    sections = {name: dict(PAPER_OPTIONS.get(name, {})) for name in PAPER_OPTIONS | options}
    sections["Spatial_discretization"]["vertical_transport_form"] = FORMS[form]
    for name, values in options.items():
        sections[name].update(values)
    text = "\n".join(
        f"[{name}]\n" + "\n".join(f"{option} = {value}" for option, value in values.items())
        for name, values in sections.items()
    )
    return Configuration(text, load_default_schema())


def paper_simulation(form: str, options: dict[str, dict]) -> Simulation:
    """Build a simulation that uses one of the three vertical rho*theta forms."""
    config = paper_configuration(form, options)
    if form == "direct" and config.jacobian != "autodiff":
        raise ValueError("the direct product-rule form requires jacobian = autodiff")
    simulation = Simulation(config, quiet=True)
    if form == "direct":
        simulation.rhs.full.__class__ = DirectProductRuleRhs
    return simulation


def quiet_step(simulation: Simulation) -> None:
    """Advance one time step without the messages of the model."""
    with contextlib.redirect_stdout(io.StringIO()):
        simulation.step()


def vertical_velocity(simulation: Simulation) -> torch.Tensor:
    """Convert the covariant vertical velocity to m/s."""
    return simulation.Q[3] / simulation.initial_state.metric.scales[2]


def vertical_plane(field: torch.Tensor) -> numpy.ndarray:
    """Return a y-invariant field at its solution points, as an array indexed by (z, x)."""
    num_z, _, num_x, size = field.shape
    num_solpts = round(size ** (1 / 3))
    # The nodes of an element are ordered (z, y, x).
    plane = field[:, 0].reshape(num_z, num_x, num_solpts, num_solpts, num_solpts)[:, :, :, 0]
    return plane.permute(0, 2, 1, 3).reshape(num_z * num_solpts, num_x * num_solpts).cpu().numpy()


def evaluate(
    field: numpy.ndarray, num_solpts: int, size: tuple[float, float], x: numpy.ndarray, z: numpy.ndarray
) -> numpy.ndarray:
    """Evaluate the polynomials of a field (z, x) on a domain of the given size (length, depth)."""
    nodes, _ = numpy.polynomial.legendre.leggauss(num_solpts)
    to_coefficients = numpy.linalg.inv(numpy.polynomial.legendre.legvander(nodes, num_solpts - 1))

    def interpolation(points, extent, num_points):
        num_elements = num_points // num_solpts
        position = points / extent * num_elements
        element = numpy.minimum(position.astype(int), num_elements - 1)
        basis = numpy.polynomial.legendre.legvander(2 * (position - element) - 1, num_solpts - 1) @ to_coefficients
        matrix = numpy.zeros((points.size, num_points))
        columns = element[:, None] * num_solpts + numpy.arange(num_solpts)
        numpy.put_along_axis(matrix, columns, basis, axis=1)
        return matrix

    return interpolation(z, size[1], field.shape[0]) @ field @ interpolation(x, size[0], field.shape[1]).T


def scalar_integrals(simulation: Simulation) -> numpy.ndarray:
    """Integrate rho and rho*theta over the domain with the quadrature of the scheme."""
    weights = simulation.geometry.glweights
    volume_weights = torch.einsum("k,j,i->kji", weights, weights, weights).flatten()
    density = simulation.Q[[0, 4]] * simulation.initial_state.metric.volume.volume_jacobian * volume_weights
    return density.sum(dim=(1, 2, 3, 4)).cpu().numpy()


def legendre_amplitudes(velocity: numpy.ndarray) -> tuple[numpy.ndarray, float]:
    """Expand w(element, node) in Legendre modes; also return the share of the highest one in the integral of w^2."""
    degree = velocity.shape[1] - 1
    nodes, weights = numpy.polynomial.legendre.leggauss(degree + 1)
    norms = 2 / (2 * numpy.arange(degree + 1) + 1)
    amplitudes = (velocity * weights) @ numpy.polynomial.legendre.legvander(nodes, degree) / norms
    energy = (abs(amplitudes) ** 2 * norms).sum(axis=0)
    return amplitudes, energy[-1] / energy.sum()


def dense_jacobian(function, state: torch.Tensor) -> torch.Tensor:
    """Compute the Jacobian matrix by forward-mode automatic differentiation, one unit vector per column."""

    def column(direction):
        _, derivative = torch.func.jvp(function, (state,), (direction.reshape(state.shape),))
        return derivative.flatten()

    directions = torch.eye(state.numel(), dtype=state.dtype, device=state.device)
    return torch.func.vmap(column, out_dims=1)(directions)


def write_table(path: Path, columns: dict[str, numpy.ndarray], formats: str | list[str] = "%.6e") -> None:
    """Write the columns of a data file read by the figures of the paper."""
    path.parent.mkdir(parents=True, exist_ok=True)
    numpy.savetxt(path, numpy.column_stack(list(columns.values())), fmt=formats, header=" ".join(columns), comments="")
    print(f"Wrote {path}")
