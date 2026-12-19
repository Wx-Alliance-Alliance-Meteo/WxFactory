"""Column blocks and complementary Jacobian action for the Euler partitions."""

import torch

from ..common.definitions import heat_capacity_ratio
from ..pde.euler_interfaces import EulerInterfaceGeometry, pressure
from ..pde.euler_reference import ReferenceState
from .block_solve import (
    block_thomas_solve,
    blocks_matvec,
    cyclic_block_solve,
    factor_column_blocks,
    factor_in_float32,
)
from .column_layout import (
    column_dims,
    columns_to_state,
    coupling_variable_rows,
    scalar_interface_to_columns,
    scalar_to_columns,
    state_interface_to_columns,
    state_to_columns,
    stiff_variable_rows,
)
from .euler import AcousticLinearization


class EulerVerticalLinearization:
    """Assemble the density, vertical momentum, thermodynamic, and tracer rows.

    Column states have axes (column, element, variable, node). Before flattening,
    each block has axes (column, element, equation, output node, variable, input node).
    Tracers follow the thermodynamic row; horizontal momentum remains explicit.
    """

    def __init__(self, rhs, state, *, columns=None):
        self.rhs = rhs
        self.shape = state.shape
        stored_state = state.reshape((-1,) + rhs.metric.volume.height.shape)
        # The blocks linearize about full rho and rho*theta, whichever the RHS stores.
        state = rhs.full_state(stored_state)
        self.state = state
        dimensions = column_dims(rhs, state)
        self.dimensions = dimensions
        self.column_slice = slice(None) if columns is None else columns
        self.rows = stiff_variable_rows(dimensions.num_solpts, state.device, dimensions.num_var)
        self.equation_variables = [0, *range(3, dimensions.num_var)]
        self.num_equations = len(self.equation_variables)
        self.carried_equations = slice(self.equation_variables.index(4), None)
        self.state_columns = state_to_columns(rhs, state).reshape(
            dimensions.num_columns, dimensions.num_elem_z, dimensions.num_var, dimensions.num_solpts
        )[self.column_slice]
        if columns is not None:
            self.state_columns = self.state_columns.clone()
        self.derivative = rhs.ops.diff_solpt.to(state.dtype)
        self.correction = rhs.ops.correction.to(state.dtype)
        self.extrapolation = torch.stack((rhs.ops.extrap_down, rhs.ops.extrap_up)).to(state.dtype)

        def volume_columns(value):
            result = scalar_to_columns(value, dimensions)[self.column_slice]
            return result if columns is None else result.clone()

        def face_columns(value):
            result = scalar_interface_to_columns(value, dimensions)[self.column_slice]
            return result if columns is None else result.clone()

        fields = rhs.metric.volume
        self.jacobian = volume_columns(fields.volume_jacobian)
        self.inverse_spatial = torch.stack(
            [torch.stack([volume_columns(fields.G_contra[i + 1, j + 1]) for j in range(3)]) for i in range(3)]
        )
        self.contravariant_velocity = torch.einsum(
            "ijces,cejs->ceis", self.inverse_spatial, self.state_columns[:, :, 1:4]
        )

        state_trace = rhs.full_trace(rhs._extrapolate_direction(stored_state, 2), 2)
        rhs._match_pressure_work(fields.raise_velocity(state[1:4]), (state_trace,), (2,))
        self.state_trace = state_interface_to_columns(state_trace, dimensions)[self.column_slice].clone()
        faces = state_interface_to_columns(rhs._vertical_faces(state_trace), dimensions)[self.column_slice].clone()
        left = faces[:, :-1, 1].permute(2, 0, 1)
        right = faces[:, 1:, 0].permute(2, 0, 1)
        face_fields = rhs.metric.faces[2]
        inverse_faces = torch.stack(
            [torch.stack([face_columns(face_fields.G_contra[i + 1, j + 1]) for j in range(3)]) for i in range(3)]
        )
        inverse_spatial = inverse_faces[:, :, :, :-1, 1]
        reference = rhs.reference_fields()
        if reference is None:
            geopotential = face_columns(face_fields.geopotential)[:, :-1, 1]
        else:
            geopotential = None
            reference = ReferenceState(*(face_columns(value)[:, :-1, 1] for value in reference.faces[2]))
        face_jacobian = face_columns(face_fields.volume_jacobian)
        jacobian = face_jacobian[:, :-1, 1]
        normal_scale = torch.sqrt(inverse_spatial[2, 2])
        normal_row = inverse_spatial[2] / normal_scale
        self.velocity_coupling = self._pressure_work_coupling(face_jacobian[:, 1:-1], inverse_faces[2, :, :, 1:-1])
        wall = None
        if not rhs.periodic_vertical:
            wall = torch.zeros_like(normal_scale, dtype=torch.bool)
            wall[:, 0], wall[:, -1] = True, True
        geometry = EulerInterfaceGeometry(
            left=None,
            right=None,
            inverse_spatial=inverse_spatial,
            geopotential=geopotential,
            jacobian=jacobian,
            normal_scale=normal_scale,
            normal_row=normal_row,
            wall=wall,
            reference=reference,
        )
        interface = AcousticLinearization(
            left,
            right,
            geometry,
            2,
            mach_cutoff=rhs.config.riemann_mach_cutoff,
            scalar_indices=rhs.scalar_indices,
            scalar_index=rhs.scalar_index,
        )
        pressure_gradient = self._vertical_derivative(
            volume_columns(rhs.differentiated_pressure(stored_state)), interface.common_pressure
        )
        # Base vertical accelerations proportional to 1/rho, including rho_ref/rho Phi_e,3 from the buoyancy.
        self.density_acceleration = -pressure_gradient / self.state_columns[:, :, 0]
        if rhs.reference is not None:
            density_ratio = rhs.reference_fields().volume.density / state[0]
            self.density_acceleration += volume_columns(density_ratio * fields.geopotential_gradient[2])
        self.vertical_covariant_gradient = torch.stack(
            [
                self._vertical_derivative(self.state_columns[:, :, j + 1], interface.common_covariant_velocity[j])
                for j in range(2)
            ],
            dim=2,
        )
        self.vertical_frame_gradient = torch.stack(
            [volume_columns(fields.vertical_frame_gradient[a]) for a in range(2)], dim=2
        )
        rho = self.state_columns[:, :, 0]
        # theta and the tracer mixing ratios, with axes (column, element, scalar, node).
        self.carried = self.state_columns[:, :, 4:] / rho[:, :, None]
        # Using the element's own endpoint traces recovers the interpolant derivative.
        self.interpolant_derivative = self.derivative + sum(
            self.correction[:, face, None] * self.extrapolation[face] for face in range(2)
        )
        self.carried_gradient = torch.einsum("os,cevs->cevo", self.interpolant_derivative, self.carried)
        mass_flux = self.jacobian * self.contravariant_velocity[:, :, 2] * rho
        face_mass_flux = jacobian * interface.normal_velocity * interface.upwind_scalars[0]
        self.mass_tendency = -self._vertical_derivative(mass_flux, face_mass_flux) / self.jacobian
        self.face_mass_flux = (face_mass_flux[:, :-1], face_mass_flux[:, 1:])
        upwind_carried = interface.upwind_carried.permute(1, 2, 0)
        self.carried_jump = tuple(
            upwind - torch.einsum("s,cevs->cev", self.extrapolation[face], self.carried)
            for face, upwind in enumerate((upwind_carried[:, :-1], upwind_carried[:, 1:]))
        )
        left_matrix, right_matrix = self._interface_jacobians(interface, left, jacobian)

        bottom_matrix = top_matrix = None
        if not rhs.periodic_vertical:
            # The reflected ghost's v_3 depends on all three interior covariant velocities.
            bottom = self._wall_reflection_matrix(inverse_faces[:, :, :, 0, 1])
            top = self._wall_reflection_matrix(inverse_faces[:, :, :, -1, 0])
            bottom_matrix = left_matrix[:, 0] @ bottom + right_matrix[:, 0]
            top_matrix = left_matrix[:, -1] + right_matrix[:, -1] @ top
        self.blocks = self._assemble_blocks(left_matrix, right_matrix, bottom_matrix, top_matrix)

    def _vertical_derivative(self, value, common):
        return (
            torch.einsum("os,ces->ceo", self.derivative, value)
            + self.correction[:, 0] * common[:, :-1, None]
            + self.correction[:, 1] * common[:, 1:, None]
        )

    def _pressure_work_coupling(self, face_jacobian, face_inverse_row):
        """Linearize the pressure-work correction to the extrapolated face v_3.

        Return derivatives with respect to nodal v_j, with axes (column, element, j, node),
        for the negative and positive faces. The corrected face u^3 equals R(J u^3) / J_f.
        """
        coupling = []
        weighted_row = self.jacobian[:, :, None] * self.inverse_spatial[2].movedim(0, 2)
        for face in range(2):
            face_row = face_inverse_row[..., face].movedim(0, 2)[..., None]
            work_row = weighted_row / face_jacobian[:, :, face, None, None]
            coupling.append(self.extrapolation[face] * (work_row - face_row) / face_row[:, :, 2:3])
        return coupling

    def _wall_reflection_matrix(self, inverse_spatial):
        result = (
            torch.eye(self.dimensions.num_var, dtype=self.state.dtype, device=self.state.device)
            .expand(self.state_columns.shape[0], self.dimensions.num_var, self.dimensions.num_var)
            .clone()
        )
        result[:, 3, 1:4] -= (2 * inverse_spatial[2] / inverse_spatial[2, 2]).T
        return result

    def _interface_jacobians(self, interface, left, jacobian):
        """Interface rows: metric-weighted scalar fluxes, p*, K*, v_1*, v_2*, theta*, and tracer ratios."""
        matrices = []
        zero_perturbation = torch.zeros_like(left)
        for side in range(2):
            columns = []
            for variable in range(self.dimensions.num_var):
                delta = torch.zeros_like(left)
                delta[variable] = 1
                deltas = (delta, zero_perturbation) if side == 0 else (zero_perturbation, delta)
                _, delta_pressure, delta_kinetic_energy, delta_covariant_velocity, flux = interface(*deltas)
                values = torch.cat(
                    (
                        jacobian * flux,
                        delta_pressure[None],
                        delta_kinetic_energy[None],
                        delta_covariant_velocity[:2],
                        interface.delta_upwind_carried(*deltas),
                    ),
                    dim=0,
                )
                columns.append(values.permute(1, 2, 0))
            matrices.append(torch.stack(columns, dim=-1))
        return matrices

    def _assemble_blocks(self, left, right, bottom, top):
        lower, diagonal, upper = self._volume_blocks()
        extrapolation = self._extrapolation_jacobians()
        lifts = self._face_lifting_matrices()
        dimensions, state_columns = self.dimensions, self.state_columns

        def accumulate(block, lift, interface, face, elements):
            """Accumulate the interface contribution from the selected source elements and face."""
            extrapolated, coupling = extrapolation[face][:, elements], self.velocity_coupling[face][:, elements]
            lifted = torch.einsum("ceioq,ceqj->ceioj", lift, interface)
            if self.dimensions.num_var > 5:
                block += torch.einsum("ceioj,cejks->ceioks", lifted, extrapolated)
            else:
                block.addcmul_(lifted[..., None], extrapolated[:, :, None, None])
            # Pressure-work matching couples face v_3 to all three nodal velocity components.
            block[:, :, :, :, 1:4].addcmul_(lifted[..., 3, None, None], coupling[:, :, None, None])

        below, above = slice(None, -1), slice(1, None)
        accumulate(lower[:, 1:], lifts[0][:, 1:], left[:, 1:-1], 1, below)
        accumulate(diagonal[:, 1:], lifts[0][:, 1:], right[:, 1:-1], 0, above)
        accumulate(diagonal[:, :-1], lifts[1][:, :-1], left[:, 1:-1], 1, below)
        accumulate(upper[:, :-1], lifts[1][:, :-1], right[:, 1:-1], 0, above)
        first, last = slice(None, 1), slice(-1, None)
        if self.rhs.periodic_vertical:
            accumulate(lower[:, :1], lifts[0][:, :1], left[:, :1], 1, last)
            accumulate(diagonal[:, :1], lifts[0][:, :1], right[:, :1], 0, first)
            accumulate(diagonal[:, -1:], lifts[1][:, -1:], left[:, -1:], 1, last)
            accumulate(upper[:, -1:], lifts[1][:, -1:], right[:, -1:], 0, first)
        else:
            accumulate(diagonal[:, :1], lifts[0][:, :1], bottom[:, None], 0, first)
            accumulate(diagonal[:, -1:], lifts[1][:, -1:], top[:, None], 1, last)
        # Include the mass-tendency contribution from every column block.
        for block in (lower, diagonal, upper):
            block[:, :, self.carried_equations] += self.carried[..., None, None] * block[:, :, :1]
        shape = (
            state_columns.shape[0],
            dimensions.num_elem_z,
            self.num_equations * dimensions.num_solpts,
            dimensions.num_var * dimensions.num_solpts,
        )
        return tuple(block.reshape(shape) for block in (lower, diagonal, upper))

    def _volume_blocks(self):
        dimensions, state_columns = self.dimensions, self.state_columns
        shape = (
            state_columns.shape[0],
            dimensions.num_elem_z,
            self.num_equations,
            dimensions.num_solpts,
            dimensions.num_var,
            dimensions.num_solpts,
        )
        lower, diagonal, upper = (state_columns.new_zeros(shape) for _ in range(3))
        derivative = self.derivative
        identity = torch.eye(dimensions.num_solpts, dtype=state_columns.dtype, device=state_columns.device)
        rho = state_columns[:, :, 0]

        mass_flux = state_columns.new_zeros(
            (state_columns.shape[0], dimensions.num_elem_z, dimensions.num_var, dimensions.num_solpts)
        )
        mass_flux[:, :, 0] = self.contravariant_velocity[:, :, 2]
        for j in range(3):
            mass_flux[:, :, j + 1] += rho * self.inverse_spatial[2, j]
        diagonal[:, :, 0] -= (
            torch.einsum("os,cejs->ceojs", derivative, self.jacobian[:, :, None] * mass_flux)
            / self.jacobian[:, :, :, None, None]
        )

        pressure_derivative = heat_capacity_ratio * pressure(state_columns[:, :, 4]) / state_columns[:, :, 4]
        diagonal[:, :, 1, :, 4] -= torch.einsum("os,ces->ceos", derivative, pressure_derivative) / rho[:, :, :, None]
        diagonal[:, :, 1, :, 0] -= identity * (self.density_acceleration / rho)[:, :, :, None]
        for j in range(3):
            diagonal[:, :, 1, :, j + 1] -= torch.einsum(
                "os,ces->ceos", derivative, self.contravariant_velocity[:, :, j]
            )
            if j < 2:
                diagonal[:, :, 1, :, j + 1] += self.contravariant_velocity[:, :, j, :, None] * derivative
            local_velocity_derivative = sum(
                self.inverse_spatial[a, j]
                * (self.vertical_covariant_gradient[:, :, a] + self.vertical_frame_gradient[:, :, a])
                for a in range(2)
            )
            diagonal[:, :, 1, :, j + 1] += identity * local_velocity_derivative[:, :, :, None]

        self._add_carried_advection(diagonal[:, :, self.carried_equations])
        return lower, diagonal, upper

    def _add_carried_advection(self, rows):
        """Add local product variations and the local advection of delta q, q being theta or a tracer.

        Advection includes the interpolant derivative and the penalty's own-trace contribution.
        The q * delta(rho_t) term is assembled separately from the mass row.
        """
        identity = torch.eye(self.dimensions.num_solpts, dtype=rows.dtype, device=rows.device)
        rho, carried = self.state_columns[:, :, 0], self.carried
        velocity = self.contravariant_velocity[:, :, 2]
        own_trace_penalty = (
            sum(
                self.correction[:, face, None] * self.extrapolation[face] * self.face_mass_flux[face][:, :, None, None]
                for face in range(2)
            )
            / self.jacobian[:, :, :, None]
        )
        advection = ((rho * velocity)[:, :, :, None] * self.interpolant_derivative - own_trace_penalty) / rho[
            :, :, None, :
        ]
        own_response = identity * (self.mass_tendency / rho)[:, :, :, None] - advection
        for scalar in range(carried.shape[2]):
            rows[:, :, scalar, :, 4 + scalar] += own_response
        density_response = self.mass_tendency[:, :, None] * carried / rho[:, :, None]
        density_response += self.carried_gradient * velocity[:, :, None]
        rows[:, :, :, :, 0] -= identity * density_response[..., None]
        rows[:, :, :, :, 0] += advection[:, :, None] * carried[:, :, :, None, :]
        for j in range(3):
            velocity_response = self.carried_gradient * (rho * self.inverse_spatial[2, j])[:, :, None]
            rows[:, :, :, :, j + 1] -= identity * velocity_response[..., None]

    def _extrapolation_jacobians(self):
        state_columns = self.state_columns
        extrapolation = []
        for face in range(2):
            diagonal = self.extrapolation[face].expand_as(state_columns).clone()
            for variable in self.rhs.log_scalar_indices:
                diagonal[:, :, variable] *= self.state_trace[:, :, face, variable, None] / state_columns[:, :, variable]
            if self.dimensions.num_var == 5:
                extrapolation.append(diagonal)
                continue
            count = self.dimensions.num_var
            matrix = diagonal[:, :, :, None] * torch.eye(count, device=diagonal.device, dtype=diagonal.dtype)[..., None]
            rho = state_columns[:, :, 0]
            face_rho = self.state_trace[:, :, face, 0]
            for variable in range(6, count):
                mixing_ratio = state_columns[:, :, variable] / rho
                face_mixing_ratio = self.state_trace[:, :, face, variable] / face_rho
                tracer_derivative = face_rho[:, :, None] * self.extrapolation[face] / rho
                matrix[:, :, variable, variable] = tracer_derivative
                matrix[:, :, variable, 0] = face_mixing_ratio[:, :, None] * diagonal[:, :, 0]
                matrix[:, :, variable, 0] -= mixing_ratio * tracer_derivative
            extrapolation.append(matrix)
        return extrapolation

    def _face_lifting_matrices(self):
        dimensions, state_columns = self.dimensions, self.state_columns
        rho = state_columns[:, :, 0]
        num_scalars = len(self.rhs.scalar_indices)
        num_carried = num_scalars - 1
        lifts = []
        for face in range(2):
            lift = state_columns.new_zeros(
                (
                    state_columns.shape[0],
                    dimensions.num_elem_z,
                    self.num_equations,
                    dimensions.num_solpts,
                    num_scalars + 4 + num_carried,
                )
            )
            correction = self.correction[:, face]
            # The rows of theta and the tracers receive their mass-flux contribution from the mass row.
            lift[:, :, 0, :, 0] = -correction / self.jacobian
            lift[:, :, 1, :, num_scalars] = -correction / rho
            lift[:, :, 1, :, num_scalars + 1] = -correction
            lift[:, :, 1, :, num_scalars + 2] = correction * self.contravariant_velocity[:, :, 0]
            lift[:, :, 1, :, num_scalars + 3] = correction * self.contravariant_velocity[:, :, 1]
            # Vary both the mass flux and the common value in F_rho * (q_star - q_h).
            for scalar in range(num_carried):
                output = self.carried_equations.start + scalar
                lift[:, :, output, :, 0] = -correction * self.carried_jump[face][:, :, scalar, None] / self.jacobian
                lift[:, :, output, :, num_scalars + 4 + scalar] = (
                    -correction * self.face_mass_flux[face][:, :, None] / self.jacobian
                )
            lifts.append(lift)
        return lifts

    def __call__(self, vector):
        state = vector.reshape_as(self.state).to(self.state.dtype)
        columns = state_to_columns(self.rhs, state)
        result = torch.zeros_like(columns)
        result[self.column_slice, :, self.rows] = blocks_matvec(
            *self.blocks, columns[self.column_slice], periodic=self.rhs.periodic_vertical
        )
        return columns_to_state(self.rhs, result, state).flatten()

    def solve(self, vector, dt):
        """Solve (I-dt J1/2) delta=vector, including coupling from horizontal velocity."""
        columns = state_to_columns(self.rhs, vector.reshape_as(self.state)).clone()
        columns[self.column_slice] = self.solve_columns(columns[self.column_slice], dt)
        return columns_to_state(self.rhs, columns, self.state).reshape(self.shape)

    def solve_columns(self, columns, dt):
        """Solve the selected columns without converting a complete state."""
        columns = columns.clone()
        horizontal = columns.clone()
        horizontal.index_fill_(-1, self.rows, 0)
        right = columns[..., self.rows] + dt / 2 * blocks_matvec(
            *self.blocks, horizontal, periodic=self.rhs.periodic_vertical
        )
        stiff = tuple(block[..., self.rows] for block in self.blocks)
        solve = cyclic_block_solve if self.rhs.periodic_vertical else block_thomas_solve
        columns[..., self.rows] = solve(*stiff, right, dt)
        return columns


class EulerColumnLinearization:
    """Batched column blocks with factors reused at a fixed auxiliary step size."""

    def __init__(self, rhs, state, *, column_batch_size=None):
        self.rhs, self.state = rhs, state
        dimensions = column_dims(rhs, state)
        self.rows = stiff_variable_rows(dimensions.num_solpts, state.device, dimensions.num_var)
        self.coupling_rows = coupling_variable_rows(dimensions.num_solpts, state.device)
        if column_batch_size is None:
            column_batch_size = rhs.config.column_batch_size if state.is_cuda else dimensions.num_columns
        if column_batch_size < 1:
            raise ValueError("Column batch size must be positive")
        self.batches = []
        for start in range(0, dimensions.num_columns, column_batch_size):
            selection = slice(start, min(start + column_batch_size, dimensions.num_columns))
            blocks = EulerVerticalLinearization(rhs, state, columns=selection).blocks
            stiff = tuple(block[..., self.rows].contiguous() for block in blocks)
            coupling = tuple(block[..., self.coupling_rows].contiguous() for block in blocks)
            del blocks
            self.batches.append((selection, stiff, coupling))
        self._dt = None
        self._factors = None
        self._stiff64 = None

    def __call__(self, vector):
        columns = state_to_columns(self.rhs, vector.reshape_as(self.state))
        result = torch.zeros_like(columns)
        periodic = self.rhs.periodic_vertical
        for selection, stiff, coupling in self.batches:
            batch = columns[selection]
            result[selection, :, self.rows] = blocks_matvec(
                *stiff, batch[..., self.rows], periodic=periodic
            ) + blocks_matvec(*coupling, batch[..., self.coupling_rows], periodic=periodic)
        return columns_to_state(self.rhs, result, self.state).flatten()

    def _factor(self, dt):
        if self.rhs.periodic_vertical:
            return [factor_column_blocks(*stiff, dt, periodic=True) for _, stiff, _ in self.batches]
        if self._stiff64 is None and factor_in_float32(self.batches[0][1][1]):
            self._stiff64 = [tuple(block.double() for block in stiff) for _, stiff, _ in self.batches]
        factors = [
            factor_column_blocks(
                *stiff, dt, check_errors=False, blocks64=self._stiff64[index] if self._stiff64 else None
            )
            for index, (_, stiff, _) in enumerate(self.batches)
        ]
        # Combine batch status flags before synchronizing with the host.
        if torch.stack([factor.failures for factor in factors]).any().item():
            raise torch.linalg.LinAlgError("Singular block in vertical column factorization")
        return factors

    def solve(self, vector, dt):
        if dt != self._dt:
            self._factors = None
            self._dt = None
            self._factors = self._factor(dt)
            self._dt = dt
        columns = state_to_columns(self.rhs, vector.reshape_as(self.state)).clone()
        for (selection, _, coupling), factor in zip(self.batches, self._factors):
            batch = columns[selection]
            right = batch[..., self.rows] + dt / 2 * blocks_matvec(
                *coupling, batch[..., self.coupling_rows], periodic=self.rhs.periodic_vertical
            )
            batch[..., self.rows] = factor.solve(right)
        return columns_to_state(self.rhs, columns, self.state).reshape(self.state.shape)


class EulerPartitionLinearization:
    def __init__(self, rhs, state, *, include_explicit=True):
        self.rhs = rhs
        self.state = state
        self.full = rhs.linearize(state) if include_explicit else None
        self._implicit = None

    @property
    def implicit(self):
        if self._implicit is None:
            self._implicit = EulerVerticalLinearization(self.rhs, self.state)
        return self._implicit

    def explicit(self, vector):
        return self.full.explicit(vector)

    def column_operator(self, *, column_batch_size=None):
        return EulerColumnLinearization(self.rhs, self.state, column_batch_size=column_batch_size)

    def release_explicit(self):
        """Release exponential-stage caches before assembling implicit blocks."""
        self.full = None

    def solve(self, vector, dt, *, column_batch_size=None):
        if self._implicit is not None and column_batch_size is None:
            return self._implicit.solve(vector, dt)
        columns = state_to_columns(self.rhs, vector.reshape_as(self.state)).clone()
        if column_batch_size is None:
            column_batch_size = self.rhs.config.column_batch_size if vector.is_cuda else columns.shape[0]
        if column_batch_size < 1:
            raise ValueError("Column batch size must be positive")
        for start in range(0, columns.shape[0], column_batch_size):
            selection = slice(start, min(start + column_batch_size, columns.shape[0]))
            linearization = EulerVerticalLinearization(self.rhs, self.state, columns=selection)
            columns[selection] = linearization.solve_columns(columns[selection], dt)
            del linearization
        return columns_to_state(self.rhs, columns, self.state).reshape(self.state.shape)


class EulerImplicitLinearization(EulerPartitionLinearization):
    """Apply J1 or solve its column system without constructing J2."""

    def __init__(self, rhs, state):
        super().__init__(rhs, state, include_explicit=False)

    def __call__(self, vector):
        return self.implicit(vector)
