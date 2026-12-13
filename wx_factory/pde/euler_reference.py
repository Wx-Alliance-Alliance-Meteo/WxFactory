"""Hydrostatic reference state for the Euler pressure gradient.

The reference depends only on the effective potential, so dp/dPhi_e = -rho makes it a
state of rest in any chart: deep or shallow atmosphere, rotating or not.
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor

from ..common.definitions import Rd, gravity, heat_capacity_ratio, p0


class ReferenceState(NamedTuple):
    """Reference rho, rho*theta and pressure at one collection of points."""

    density: Tensor
    rho_theta: Tensor
    pressure: Tensor


class LapseRateReference:
    """Resting hydrostatic state with temperature T0 - lapse_rate * Phi_e / g.

    A zero lapse rate gives an isothermal reference, and g / cpd a constant potential temperature.
    """

    def __init__(self, temperature: float, lapse_rate: float):
        if not temperature > 0 or not lapse_rate >= 0:
            raise ValueError("The reference temperature must be positive and its lapse rate non-negative")
        self.temperature = temperature
        self.lapse_rate = lapse_rate

    def check_potential(self, maximum_potential: float) -> None:
        """Reject a reference temperature that reaches zero inside the domain."""
        if self.temperature - self.lapse_rate * maximum_potential / gravity <= 0:
            raise ValueError(
                f"The reference temperature {self.temperature} K with lapse rate {self.lapse_rate} K/m "
                f"vanishes below the model top (Phi_e = {maximum_potential:.0f} m^2/s^2)"
            )

    def __call__(self, geopotential: Tensor, dtype: torch.dtype | None = None) -> ReferenceState:
        """Evaluate the reference in float64 and return it in dtype, by default that of the geopotential."""
        potential = geopotential.to(torch.float64)
        temperature_change = -self.lapse_rate * potential / (gravity * self.temperature)
        if self.lapse_rate == 0:
            log_pressure_ratio = -potential / (Rd * self.temperature)
        else:
            log_pressure_ratio = gravity / (Rd * self.lapse_rate) * torch.log1p(temperature_change)
        log_density = math.log(p0 / (Rd * self.temperature)) + log_pressure_ratio - torch.log1p(temperature_change)
        log_rho_theta = math.log(p0 / Rd) + log_pressure_ratio / heat_capacity_ratio
        pressure = p0 * torch.exp(log_pressure_ratio)
        values = (torch.exp(log_density), torch.exp(log_rho_theta), pressure)
        return ReferenceState(*(value.to(dtype or geopotential.dtype) for value in values))


def configured_reference(config) -> LapseRateReference | None:
    """Return the hydrostatic reference selected by the configuration, if any."""
    if config.reference_state != "lapse_rate":
        return None
    return LapseRateReference(config.reference_temperature, config.reference_lapse_rate)


def stores_deviations(config) -> bool:
    """Whether the prognostic rho and rho*theta are deviations from the hydrostatic reference."""
    return config.reference_state == "lapse_rate" and config.prognostic_state == "deviation"


def shift_scalars(state: Tensor, density: Tensor, rho_theta: Tensor, sign: int) -> Tensor:
    """Return a copy of state with sign * (density, rho_theta) added to rho and rho*theta.

    The sum is formed in the precision of the reference, then rounded to that of state,
    so that a float64 reference subtracted from a float64 state loses nothing before storage.
    """
    work_dtype = torch.promote_types(state.dtype, density.dtype)
    result = state.to(work_dtype, copy=True)
    result[0] += sign * density.to(work_dtype)
    result[4] += sign * rho_theta.to(work_dtype)
    return result.to(state.dtype)
