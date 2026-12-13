"""Element-local hydrostatic profiles for the Euler face reconstruction.

In each element, the temperature is fitted as a linear function of the effective
potential, T = T_e + s_e (Phi_e - Phi_c), and the pressure follows dp/dPhi_e = -rho.
Extrapolating log(q / q_e) instead of log(q) leaves a roundoff face pressure jump for a
resting lapse-rate atmosphere whose fit passes the guard, whatever the global reference,
and reduces the jump for other smooth hydrostatic states. Only the face reconstruction
uses the fit; the volume pressure gradient and buoyancy are unchanged.
"""

import math
from functools import cache
from typing import NamedTuple

import torch
from torch import Tensor

from ..common.definitions import Rd, heat_capacity_ratio, p0

# A conservative guard: a fitted temperature must stay within this factor of the element
# mean at every volume and face point, far beyond any physical lapse rate across one
# element; otherwise the element falls back to an isothermal profile.
_TEMPERATURE_RATIO_LIMIT = 0.5


class LocalFitGeometry(NamedTuple):
    """Static offsets Phi_e - Phi_c from the element centre, at volume and interior face points.

    Built in float64; the fit and the profiles are computed in the precision of these tensors.
    """

    volume: Tensor
    faces: tuple[Tensor, ...]
    variance: Tensor


class LocalHydrostaticFit(NamedTuple):
    """Per-element parameters, with a trailing axis of length one for broadcasting."""

    temperature: Tensor
    slope: Tensor
    log_pressure: Tensor
    isothermal_elements: Tensor


def local_fit_geometry(potential: Tensor, face_potentials: tuple[Tensor, ...]) -> LocalFitGeometry:
    """Return the potential offsets of each element, whose last axis holds its nodes."""
    potential = potential.to(torch.float64)
    center = potential.mean(dim=-1, keepdim=True)
    volume = potential - center
    faces = tuple(face.to(torch.float64) - center for face in face_potentials)
    return LocalFitGeometry(volume, faces, volume.square().sum(dim=-1, keepdim=True))


def _log_profile(offset: Tensor, temperature: Tensor, slope: Tensor) -> tuple[Tensor, Tensor]:
    """Return log(p / p_c) and T / T_e of the fitted profile at potential offsets."""
    x = slope * offset / temperature
    # log1p(x) / x is accurate for any nonzero x and tends to 1 in the isothermal limit.
    nonzero = x != 0
    ratio = torch.where(nonzero, torch.log1p(x) / torch.where(nonzero, x, 1.0), 1.0)
    return -offset / (Rd * temperature) * ratio, 1 + x


def fit_local_hydrostatic(geometry: LocalFitGeometry, rho: Tensor, rho_theta: Tensor) -> LocalHydrostaticFit:
    """Fit T(Phi_e) by least squares over the nodes of each element, in the precision of the geometry.

    The pressure level is the mean log-pressure residual of the fitted shape.
    """
    rho, rho_theta = rho.to(geometry.volume.dtype), rho_theta.to(geometry.volume.dtype)
    log_pressure = math.log(p0) + heat_capacity_ratio * torch.log(rho_theta * (Rd / p0))
    temperature = torch.exp(log_pressure - torch.log(rho)) / Rd
    mean_temperature = temperature.mean(dim=-1, keepdim=True)
    slope = ((temperature - mean_temperature) * geometry.volume).sum(dim=-1, keepdim=True) / geometry.variance

    valid = torch.ones_like(slope, dtype=torch.bool)
    for offsets in (geometry.volume, *geometry.faces):
        lowest = (1 + slope * offsets / mean_temperature).amin(dim=-1, keepdim=True)
        valid &= lowest >= _TEMPERATURE_RATIO_LIMIT
    slope = torch.where(valid, slope, torch.zeros_like(slope))

    log_pressure_shape, _ = _log_profile(geometry.volume, mean_temperature, slope)
    level = (log_pressure - log_pressure_shape).mean(dim=-1, keepdim=True)
    # A tensor count avoids a device synchronization at every refit.
    return LocalHydrostaticFit(mean_temperature, slope, level, (~valid).sum())


def local_profile_fields(
    offset: Tensor, temperature: Tensor, slope: Tensor, log_pressure: Tensor, reference: Tensor | None, dtype
) -> tuple[Tensor, Tensor]:
    """Return the fitted (rho, rho*theta) and reference - fitted at potential offsets, rounded to dtype.

    Both are evaluated in the precision of offset; without a reference the second is minus the fitted profile.
    """
    log_pressure_shape, temperature_ratio = _log_profile(offset, temperature, slope)
    # The element's pressure level is a separate factor: rounding the sum of a large level and the
    # small shape would leave point-to-point noise in float32.
    density = torch.exp(log_pressure) * torch.exp(log_pressure_shape) / (Rd * temperature * temperature_ratio)
    rho_theta = (p0 / Rd) * torch.exp((log_pressure - math.log(p0)) / heat_capacity_ratio)
    rho_theta = rho_theta * torch.exp(log_pressure_shape / heat_capacity_ratio)
    local = torch.stack((density, rho_theta))
    shift = -local if reference is None else reference - local
    return local.to(dtype), shift.to(dtype)


def invalid_profile_count(fit: LocalHydrostaticFit, profiles: tuple[Tensor, ...]) -> Tensor:
    """Count the fitted temperatures and (rho, rho*theta) profile values that are not finite and positive.

    With finite positive rho and rho*theta at the nodes, the isothermal fallback cannot fail,
    so a nonzero count points to an invalid state rather than to the fit.
    """
    invalid = (~(torch.isfinite(fit.temperature) & (fit.temperature > 0))).sum()
    for profile in profiles:
        invalid = invalid + (~(torch.isfinite(profile) & (profile > 0))).sum()
    return invalid


def check_local_profiles(invalid: Tensor):
    """Raise if invalid_profile_count found any value; reading the count waits for the device."""
    if int(invalid) > 0:
        raise ValueError(
            f"Local hydrostatic face reconstruction: {int(invalid)} fitted temperatures or profile values are not "
            "finite and positive; the density or rho*theta is invalid"
        )


@cache
def compiled_local_profile_fields():
    """Fuse the profile evaluation on GPU, one specialization per location, dtype and storage."""
    compiled = torch.compile(
        local_profile_fields,
        fullgraph=True,
        dynamic=False,
        options={"compile_threads": 1, "emulate_precision_casts": True, "eager_numerics.division_rounding": True},
    )
    return torch._dynamo.config.patch(recompile_limit=32)(compiled)
