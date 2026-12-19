"""DFR tracer transport with analytic DCMIP winds and an internal time coordinate."""

import math
from copy import copy

import torch

from ..common.definitions import Rd, gravity, p0
from ..common.matmul import apply_op
from ..init.dcmip import dcmip_prescribed_rho_theta
from ..pde.euler_interfaces import interface_slices, interface_trace


class RhsPrescribedTransport:
    """Evolve tracer densities and t/period, with meteorology prescribed analytically.

    The last component is a local clock, allowing exponential stages to differentiate
    the time-dependent wind. The adapter restores rho, v_i and rho*theta for output.
    """

    def __init__(self, geometry, operators, metric, config, num_tracers):
        self.geom = geometry
        self.ops = operators
        self.metric = metric
        self.config = config
        self.shape = (num_tracers + 1,) + geometry.grid_shape_3d_new
        self.period = 86400.0 if config.case_number == 12 else 12 * 86400.0
        self.time = 0.0
        self.mid_faces = (
            (..., slice(1, -1), slice(None)),
            (..., slice(1, -1), slice(None), slice(None)),
            (..., slice(1, -1), slice(None), slice(None), slice(None)),
        )
        self.vertical_product_rule = config.vertical_transport_form == "product_rule"
        self.density, _ = dcmip_prescribed_rho_theta(geometry)
        # Extrapolate the density like the tracer densities, so that a uniform mixing ratio stays uniform.
        self.vertical_face_density = self._vertical_faces(apply_op(self.density, self.ops.extrap_z))

    @property
    def derivatives(self):
        return self.ops.derivative_x, self.ops.derivative_y, self.ops.derivative_z

    @property
    def corrections(self):
        return self.ops.correction_WE, self.ops.correction_SN, self.ops.correction_DU

    def wind(self, fields, clock):
        """Return contravariant wind at analytic volume or face positions; clock=t/period."""
        clock = torch.as_tensor(clock, dtype=fields.height.dtype, device=fields.height.device)
        radial = fields.radial
        longitude = torch.atan2(radial[1], radial[0])
        latitude = torch.asin(torch.clamp(radial[2], -1, 1))
        east = torch.stack((-torch.sin(longitude), torch.cos(longitude), torch.zeros_like(longitude)))
        north = torch.linalg.cross(radial, east, dim=0)
        height = fields.height
        pressure = p0 * torch.exp(-gravity * height / (Rd * 300.0))
        if self.config.case_number == 11:
            eastward_wind, northward_wind, vertical_wind = self._deformational_wind(
                longitude, latitude, pressure, clock
            )
        elif self.config.case_number == 12:
            eastward_wind, northward_wind, vertical_wind = self._hadley_wind(latitude, height, pressure, clock)
        else:
            eastward_wind, northward_wind, vertical_wind = self._solid_body_wind(longitude, latitude)
        physical = east * eastward_wind + north * northward_wind + radial * vertical_wind
        return fields.raise_velocity(fields.covariant_from_physical(physical))

    def _deformational_wind(self, longitude, latitude, pressure, clock):
        radius = self.geom.earth_radius
        phase = longitude - 2 * math.pi * clock
        top_pressure = p0 * math.exp(-gravity * self.geom.ztop / (Rd * 300.0))
        pressure_width = 0.2 * top_pressure
        lower = torch.exp((pressure - p0) / pressure_width)
        upper = torch.exp((top_pressure - pressure) / pressure_width)
        vertical_shape = 1 + math.exp((top_pressure - p0) / pressure_width) - lower - upper
        pressure_velocity_amplitude = 23000 * math.pi / self.period
        deformation_speed = 10 * radius / self.period
        eastward_wind = (
            deformation_speed * torch.sin(phase) ** 2 * torch.sin(2 * latitude) * torch.cos(math.pi * clock)
            + 2 * math.pi * radius / self.period * torch.cos(latitude)
            + pressure_velocity_amplitude
            * radius
            / pressure_width
            * torch.cos(phase)
            * torch.cos(latitude) ** 2
            * torch.cos(2 * math.pi * clock)
            * (upper - lower)
        )
        northward_wind = deformation_speed * torch.sin(2 * phase) * torch.cos(latitude) * torch.cos(math.pi * clock)
        vertical_wind = (
            -Rd
            * 300
            / (gravity * pressure)
            * pressure_velocity_amplitude
            * torch.sin(phase)
            * torch.cos(latitude)
            * torch.cos(2 * math.pi * clock)
            * vertical_shape
        )
        return eastward_wind, northward_wind, vertical_wind

    def _hadley_wind(self, latitude, height, pressure, clock):
        radius = self.geom.earth_radius
        density_ratio = p0 / pressure
        eastward_wind = 40 * torch.cos(latitude)
        northward_wind = (
            -density_ratio
            * radius
            * 0.15
            * math.pi
            / (5 * self.geom.ztop)
            * torch.cos(latitude)
            * torch.sin(5 * latitude)
            * torch.cos(math.pi * height / self.geom.ztop)
            * torch.cos(math.pi * clock)
        )
        vertical_wind = (
            density_ratio
            * 0.15
            / 5
            * (-2 * torch.sin(5 * latitude) * torch.sin(latitude) + 5 * torch.cos(latitude) * torch.cos(5 * latitude))
            * torch.sin(math.pi * height / self.geom.ztop)
            * torch.cos(math.pi * clock)
        )
        return eastward_wind, northward_wind, vertical_wind

    def _solid_body_wind(self, longitude, latitude):
        radius = self.geom.earth_radius
        angle = math.pi / 6
        speed = 2 * math.pi * radius / self.period
        eastward_wind = speed * (
            torch.cos(latitude) * math.cos(angle) + torch.sin(latitude) * torch.cos(longitude) * math.sin(angle)
        )
        northward_wind = -speed * torch.sin(longitude) * math.sin(angle)
        vertical_wind = torch.zeros_like(eastward_wind)
        return eastward_wind, northward_wind, vertical_wind

    def restore(self, state, time):
        prescribed = state.clone()
        rho, rho_theta = dcmip_prescribed_rho_theta(self.geom)
        prescribed[0], prescribed[4] = rho, rho_theta
        prescribed[1:4] = self.metric.volume.lower_velocity(self.wind(self.metric.volume, time / self.period))
        return prescribed

    def _traces(self, state):
        traces = [apply_op(state, operator) for operator in (self.ops.extrap_x, self.ops.extrap_y, self.ops.extrap_z)]
        width = self.geom.itf_size
        request = self.geom.process_topology.start_exchange_scalars(
            traces[1][..., 0, :, :width],
            traces[1][..., -1, :, width:],
            traces[0][..., 0, :width],
            traces[0][..., -1, width:],
            boundary_shape=self.geom.boundary_sn_new.shape,
            flip_dim=(-3, -1),
        )
        faces = []
        for fields, trace, interior in zip(self.metric.faces[:2], traces[:2], self.mid_faces[:2]):
            face = state.new_zeros((state.shape[0],) + fields.height.shape)
            face[interior] = trace
            faces.append(face)
        faces.append(self._vertical_faces(traces[2]))
        south, north, west, east = request.wait()
        faces[0][..., 0, width:], faces[0][..., -1, :width] = west, east
        faces[1][..., 0, :, width:], faces[1][..., -1, :, :width] = south, north
        return faces

    def _vertical_faces(self, trace):
        """Place the vertical element traces on the faces, mirrored across the model bottom and top."""
        width = self.geom.itf_size
        face = trace.new_zeros(trace.shape[:-4] + self.metric.faces[2].height.shape)
        face[self.mid_faces[2]] = trace
        face[..., 0, :, :, width:] = face[..., 1, :, :, :width]
        face[..., -1, :, :, :width] = face[..., -2, :, :, width:]
        return face

    def _velocities(self, state, faces, derivative=False):
        values = []
        for fields, clock in zip((self.metric.volume, *self.metric.faces), (state[-1], *(face[-1] for face in faces))):
            if derivative:
                # Differentiate only the analytic wind formula; MPI transport remains explicit.
                with torch.inference_mode(False):
                    value, tangent = torch.func.jvp(
                        lambda time, fields=fields: self.wind(fields, time),
                        (clock.clone(),),
                        (torch.ones_like(clock).clone(),),
                    )
                values.append((value, tangent))
            else:
                values.append(self.wind(fields, clock))
        return values

    def _transport(self, tracers, faces, velocities, upwind_velocities):
        """Return the tracer-density tendency, bilinear in (tracers, faces) and velocities.

        upwind_velocities selects the upwind side, so that a linearization keeps the base-state side.
        """
        jacobian = self.metric.volume.volume_jacobian
        result = torch.zeros_like(tracers)
        for direction, (fields, face) in enumerate(zip(self.metric.faces, faces)):
            left, right = interface_slices(direction, self.geom.num_solpts)
            volume_flux = fields.volume_jacobian[left] * velocities[direction + 1][direction][left]
            if direction == 2:
                # No mass crosses the model bottom and top.
                volume_flux[0], volume_flux[-1] = 0, 0
            upwind = upwind_velocities[direction + 1][direction][left] >= 0
            upwind_tracers = torch.where(upwind, face[left][:-1], face[right][:-1])
            if direction == 2 and self.vertical_product_rule:
                upwind_density = torch.where(
                    upwind, self.vertical_face_density[left], self.vertical_face_density[right]
                )
                result += self._vertical_transport(
                    tracers, velocities[0][2], upwind_tracers / upwind_density, volume_flux * upwind_density
                )
                continue
            flux = jacobian * velocities[0][direction] * tracers
            flux_trace = interface_trace(volume_flux * upwind_tracers, direction)
            divergence = apply_op(flux, self.derivatives[direction]) + apply_op(flux_trace, self.corrections[direction])
            result -= divergence / jacobian
        return result

    def _vertical_transport(self, tracers, velocity, common_mixing_ratio, common_mass_flux):
        """Apply the conservative product rule to rho*q, with the prescribed density rho.

        The mass-flux divergence multiplies the nodal q, q is advected within each element, and a
        penalty weighted by the common mass flux makes both sides of a face exchange the same rho*q.
        """
        derivative, correction = self.derivatives[2], self.corrections[2]
        mixing_ratio = tracers / self.density
        element_trace = apply_op(mixing_ratio, self.ops.extrap_z)
        mass_flux = self.metric.volume.volume_jacobian * velocity * self.density
        mass_flux_trace = interface_trace(common_mass_flux, 2)
        mass_divergence = apply_op(mass_flux, derivative) + apply_op(mass_flux_trace, correction)
        gradient = apply_op(mixing_ratio, derivative) + apply_op(element_trace, correction)
        penalty = apply_op(mass_flux_trace * (interface_trace(common_mixing_ratio, 2) - element_trace), correction)
        return -(mixing_ratio * mass_divergence + mass_flux * gradient + penalty) / self.metric.volume.volume_jacobian

    def __call__(self, state):
        if state.numel() != math.prod(self.shape):
            full = state.reshape((-1,) + self.shape[1:])
            augmented = torch.cat((full[5:], torch.full_like(full[:1], self.time / self.period)))
            result = torch.zeros_like(full)
            result[5:] = self(augmented)[:-1]
            return result.reshape_as(state)
        augmented = state.reshape(self.shape)
        faces = self._traces(augmented)
        velocities = self._velocities(augmented, faces)
        result = torch.zeros_like(augmented)
        result[:-1] = self._transport(augmented[:-1], faces, velocities, velocities)
        result[-1] = 1 / self.period
        return result.reshape_as(state)

    def linearize(self, state):
        augmented = state.reshape(self.shape)
        faces = self._traces(augmented)
        pairs = self._velocities(augmented, faces, derivative=True)
        velocities, derivatives = zip(*pairs)

        def action(vector):
            delta = vector.reshape(self.shape)
            delta_faces = self._traces(delta)
            result = torch.zeros_like(delta)
            result[:-1] = self._transport(delta[:-1], delta_faces, velocities, velocities)
            # The wind depends on the local clock in the volume and on the faces.
            clocks = (delta[-1], *(face[-1] for face in delta_faces))
            delta_velocities = [derivative * clock for derivative, clock in zip(derivatives, clocks)]
            result[:-1] += self._transport(augmented[:-1], faces, delta_velocities, velocities)
            return result.reshape_as(vector)

        return action

    def double_precision_rhs(self):
        if not hasattr(self, "_double_rhs"):
            rhs = copy(self)
            rhs.metric = copy(self.metric)
            rhs.metric.volume = copy(self.metric.volume)
            rhs.metric.faces = tuple(copy(fields) for fields in self.metric.faces)
            for fields in (rhs.metric.volume, *rhs.metric.faces):
                for name in ("G_cov", "G_contra", "volume_jacobian", "physical_basis", "radial", "height"):
                    setattr(fields, name, getattr(fields, name).to(torch.float64))
            rhs.density = self.density.to(torch.float64)
            rhs.vertical_face_density = self.vertical_face_density.to(torch.float64)
            rhs.ops = copy(self.ops)
            for name in (
                "extrap_x",
                "extrap_y",
                "extrap_z",
                "derivative_x",
                "derivative_y",
                "derivative_z",
                "correction_WE",
                "correction_SN",
                "correction_DU",
            ):
                setattr(rhs.ops, name, getattr(self.ops, name).to(torch.float64))
            self._double_rhs = rhs
        self._double_rhs.time = self.time
        return self._double_rhs

    def jacobian_rhs(self, state):
        return self.double_precision_rhs()(state.to(torch.float64))
