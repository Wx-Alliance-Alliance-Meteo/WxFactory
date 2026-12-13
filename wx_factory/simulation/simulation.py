import sys
import traceback
from time import time

import numpy
import torch
from mpi4py import MPI

from ..common import Configuration
from ..context import Context
from ..geometry import DFROperators, GeometryContext, Metric5D, resolve_geometry
from ..geometry.geometry import cast_double_arrays
from ..init.init_state_vars import init_state_vars
from ..integrators import Integrator, resolve as _resolve_integrator
from ..output.input_manager import InputManager
from ..output.registry import OutputContext, resolve_output
from ..pde.euler_reference import configured_reference, shift_scalars, stores_deviations
from ..precondition import PreconditionerContext, resolve_preconditioner
from ..rhs.rhs_selector import RhsContext, resolve_rhs
from ..step_hooks import ScharMountainHook, StepHook
from ..step_hooks.registry import (
    PHASE_GEOMETRY,
    PHASE_STATE,
    StepHookContext,
    resolve_step_hooks,
)
from ..wx_mpi import Conditional, SingleProcess


class Simulation:
    """Initialize model structures from a configuration, then advance with step() or run()."""

    config: Configuration
    step_hooks: dict[type, StepHook]

    def __init__(
        self,
        config: Configuration | str,
        comm: MPI.Comm = MPI.COMM_WORLD,
        print_allowed_pe_counts: bool = False,
        quiet: bool = False,
        context: Context | None = None,
    ) -> None:
        """Create a Simulation object from a certain configuration.

        :type config: Configuration | str
        :param config: All options relevant to the simulation. Can be an already-initialized Configuration object, or
                       the name of a file where to find these options.
        """
        self.comm = comm
        self.rank = self.comm.rank

        self.step_hooks = {}

        if isinstance(config, Configuration):
            self.config = config
        elif isinstance(config, str):
            self.config = InputManager.read_config(config, self.comm)
        else:
            raise TypeError(
                f"Need to provide either a Configuration or a config file name to create a Simulation\n"
                f"(Gave a {type(config)})"
            )

        self._validate_euler()

        if self.rank == 0 and not quiet:
            print(f"{self.config}", flush=True)

        if self.config.grid_file != "":
            self.num_elements_horizontal, self.num_solpts, self.lambda0, self.phi0, self.alpha0 = (
                InputManager.read_grid_params(self.config.grid_file, self.comm)
            )
        else:
            self.num_elements_horizontal = self.config.num_elements_horizontal
            self.num_solpts = self.config.num_solpts
            if self.config.grid_type == "cubed_sphere":
                self.lambda0 = self.config.lambda0
                self.phi0 = self.config.phi0
                self.alpha0 = self.config.alpha0

        self.allowed_pe_counts = (
            [
                i**2 * 6
                for i in range(1, max(self.num_elements_horizontal // 2 + 1, 2))
                if (self.num_elements_horizontal % i) == 0
            ]
            if self.config.grid_file != "" or self.config.grid_type == "cubed_sphere"
            else [1]
        )

        with SingleProcess(self.comm) as s, Conditional(s):
            if print_allowed_pe_counts:
                print(
                    f"Can use the following number of processes to run this configuration:\n  {self.allowed_pe_counts}"
                )
                raise SystemExit(0)

        self._adjust_num_elements()
        self.context = self._make_context(context)

        # Mixed mode stores the model state and most runtime arrays in float32. Static spatial
        # coefficients are constructed in float64 before casting, and accuracy-sensitive solver
        # operations selectively retain or accumulate in float64.
        runtime_dtype = torch.float32 if self.config.precision == "mixed" else torch.float64

        self.context.real_dtype = torch.float64

        self.geometry = resolve_geometry(GeometryContext.from_simulation(self))
        self.process_topo = getattr(self.geometry, "process_topology", None)
        # Geometry-phase step hooks must exist before init_state_vars, which reads them.
        self.step_hooks.update(
            resolve_step_hooks(StepHookContext(config=self.config, geometry=self.geometry), phase=PHASE_GEOMETRY)
        )
        operators_double = DFROperators(self.geometry, self.context)
        self.initial_state = init_state_vars(self.geometry, operators_double, self.config, self.step_hooks)
        self.stores_deviations = self.config.equations == "euler" and stores_deviations(self.config)
        if self.stores_deviations:
            # Subtract in float64, before the cast, so that storage rounds only the deviation.
            self.initial_state.Q = self._stored_state(self.initial_state.Q, torch.float64)

        self.context.real_dtype = runtime_dtype
        if runtime_dtype != torch.float64:
            self.geometry.dtype = runtime_dtype
            cast_double_arrays(self.geometry, runtime_dtype)
            if hasattr(self.initial_state.metric, "to_runtime"):
                self.initial_state.metric.to_runtime(runtime_dtype)
            else:
                cast_double_arrays(self.initial_state.metric, runtime_dtype)
            if self.initial_state.topography is not None:
                cast_double_arrays(self.initial_state.topography, runtime_dtype)
            self.initial_state.Q = self.initial_state.Q.to(runtime_dtype)

        self.operators_real = DFROperators(self.geometry, self.context)
        self.output = resolve_output(
            OutputContext(
                config=self.config,
                context=self.context,
                geometry=self.geometry,
                operators=self.operators_real,
                metric=self.initial_state.metric,
                topography=self.initial_state.topography,
                ptopo=self.process_topo,
            )
        )
        self.initial_state.Q, self.starting_step = self._determine_starting_state()
        if isinstance(self.initial_state.metric, Metric5D) and self.config.enable_schar_mountain:
            hook = self.step_hooks[ScharMountainHook]
            if hook.step_to_completion > 0 and self.starting_step > 0:
                hook.step = min(self.starting_step, hook.step_to_completion)
                hook.apply(hook.step / hook.step_to_completion)
        if self.stores_deviations:
            if self.starting_step > 0:
                # Restart files hold the full state; the reference follows the restored terrain.
                self.initial_state.Q = self._stored_state(self.initial_state.Q, runtime_dtype)
            self.output.physical_state = self._physical_state

        self.Q = self.initial_state.Q.clone()
        self.step_id = self.starting_step

        self.rhs = resolve_rhs(
            RhsContext(
                geom=self.geometry,
                operators_real=self.operators_real,
                metric=self.initial_state.metric,
                topo=self.initial_state.topography,
                ptopo=self.process_topo,
                param=self.config,
                fields_shape=self.initial_state.Q.shape,
            )
        )

        self.preconditioner = resolve_preconditioner(
            PreconditionerContext(
                config=self.config,
                context=self.context,
                geometry=self.geometry,
                operators=self.operators_real,
                rhs=self.rhs,
                metric=self.initial_state.metric,
                topography=self.initial_state.topography,
                ptopo=self.process_topo,
                fields_shape=self.initial_state.Q.shape,
            )
        )

        # State-phase step hooks can now be built (they need the metric and operators).
        self.step_hooks.update(
            resolve_step_hooks(
                StepHookContext(
                    config=self.config,
                    geometry=self.geometry,
                    operators=self.operators_real,
                    metric=self.initial_state.metric,
                ),
                phase=PHASE_STATE,
            )
        )

        self.integrator = self._create_time_integrator(self.config.time_integrator)
        self.integrator.output_manager = self.output
        self.integrator.context = self.context

        self.output.step(self.initial_state.Q, self.starting_step)
        sys.stdout.flush()

        self.t = self.config.dt * self.starting_step
        self.integrator.sim_time = self.t
        self.num_steps = int(numpy.ceil(self.config.t_end / self.config.dt)) - self.starting_step

    def _validate_euler(self):
        """Validate Euler support before geometry construction and MPI exchanges."""
        config = self.config
        if config.equations != "euler":
            return
        if config.grid_type not in ("cubed_sphere", "cartesian3d") or config.grid_file:
            raise ValueError("Euler momentum requires Euler equations on a cubed sphere or Cartesian slab")
        cases = (
            (1, 2, 3, 4, 7, 71, 555, 651, 666)
            if config.grid_type == "cartesian3d"
            else (11, 12, 13, 20, 200, 201, 202, 21, 22, 31, 41, 410, 411, 412, 413, 77)
        )
        external_initialization = (
            config.grid_type == "cubed_sphere" and config.case_number < 0 and config.initial_conditions
        )
        if config.case_number not in cases and not external_initialization:
            raise ValueError(f"Euler initialization on {config.grid_type} supports cases {cases}")
        if config.grid_type == "cartesian3d" and config.z0 != 0:
            raise ValueError("The Cartesian slab currently requires z0 = 0")
        prescribed_transport = config.grid_type == "cubed_sphere" and config.case_number in (11, 12, 13)
        if config.advection_only != prescribed_transport:
            raise ValueError("Euler advection_only must be enabled exactly for DCMIP cases 11, 12 and 13")
        if config.enable_schar_mountain and config.case_number not in (21, 22):
            raise ValueError("The Euler Schar mountain hook is supported for cases 21 and 22")
        if config.time_integrator not in (
            "epi2",
            "epi3",
            "epi4",
            "epi5",
            "epi6",
            *(f"epi_stiff{order}" for order in range(2, 10)),
            "euler1",
            "tvdrk3",
            "partrosexp2",
            "bdf2",
            "crank_nicolson",
            "backward_euler",
            "sdirk",
            "srerk3",
            "srerk4",
            "srerk5",
            "srerk6",
            "srerk7",
            "srerk8",
            "srerk9",
            "ros2",
            "lie",
            "strang",
            "os22",
            "strang_epi2_ros2",
            "strang_ros2_epi2",
        ):
            raise ValueError(
                "Euler currently supports epi2 through epi6, epi_stiff2 through epi_stiff9, euler1, tvdrk3, partrosexp2, bdf2, crank_nicolson, "
                "backward_euler, sdirk, srerk3 through srerk9, ros2, lie, strang, os22, "
                "strang_epi2_ros2 and strang_ros2_epi2"
            )
        if config.time_integrator == "ros2" and config.jacobian != "analytic":
            raise ValueError("Standalone Euler ROS2 currently requires jacobian = analytic")
        if (
            config.grid_type == "cubed_sphere"
            and config.output_freq > 0
            and config.output_format not in ("netcdf", "zarr")
        ):
            raise ValueError("Euler physical output currently supports netcdf and zarr")

    def step(self):
        if self.t < self.config.t_end:
            if self.t + self.config.dt > self.config.t_end:
                self.config.dt = self.config.t_end - self.t
                self.t = self.config.t_end
            else:
                self.t += self.config.dt

            self.step_id += 1

            if self.rank == 0:
                print(f"Step {self.step_id} of {self.num_steps + self.starting_step}", flush=True)

            if hasattr(self.rhs.full, "begin_step"):
                self.rhs.full.begin_step(self.Q)
            self.Q = self.integrator.step(self.Q, self.config.dt)

            if self.rank == 0:
                print(f"Elapsed time for step: {self.integrator.latest_time:.3f} secs", flush=True)

            self._check_for_nan(self.Q)

            for hook_type in self.step_hooks:
                hook = self.step_hooks[hook_type]
                terrain_changed = isinstance(hook, ScharMountainHook) and hook.step < hook.step_to_completion
                euler_terrain_changed = isinstance(self.initial_state.metric, Metric5D) and terrain_changed
                if euler_terrain_changed:
                    if self.stores_deviations:
                        # The nodal state is kept while the reference moves with the terrain.
                        full_state = self._physical_state(self.Q)
                    self.rhs.full.invalidate_geometry()
                self.Q = hook.process(self.Q, self.t)
                if euler_terrain_changed:
                    if self.stores_deviations:
                        self.Q = self._stored_state(full_state, self.Q.dtype)
                    self.rhs.full.refresh_geometry()
                    previous_integrator = self.integrator
                    self.integrator = _resolve_integrator(
                        self.config.time_integrator, self.config, self.rhs, self.preconditioner, self.context
                    )
                    for name in ("sim_time", "latest_time", "failure_flag", "output_manager"):
                        setattr(self.integrator, name, getattr(previous_integrator, name))

            self.output.step(self.Q, self.step_id)
            sys.stdout.flush()

            if self.integrator.failure_flag == 0:
                return True

        return False

    def run(self):
        self.step_id = self.starting_step
        self.Q = self.initial_state.Q

        start_time = time()

        while self.step():
            pass

        # print_times is a diagnostic of the instrumented DFR right-hand side; RhsAdvection2d has no
        # timing instrumentation and does not provide it.
        if self.rank == 0 and hasattr(self.rhs.full, "print_times"):
            self.rhs.full.print_times()

        self.output.finalize(time() - start_time)

    def _make_context(self, context: Context | None) -> Context:
        if context is not None:
            self.comm = context.comm
        else:
            # Forward-mode Jacobian products need autograd, which inference mode disables.
            differentiable = getattr(self.config, "jacobian", None) == "autodiff"
            context = Context(comm=self.comm, device_type=self.config.pytorch_device, differentiable=differentiable)
        Context.set_default(context)
        return context

    def _adjust_num_elements(self):
        """Adjust number of horizontal elements in the parameters so that it corresponds to the
        number *per processor*."""
        if self.comm.size not in self.allowed_pe_counts:
            raise ValueError(
                f"Invalid number of processors for this particular "
                f"problem size ({self.num_elements_horizontal} elements per side). "
                f"\nAllowed counts are {self.allowed_pe_counts}"
            )

        self.total_num_elements_horizontal = self.num_elements_horizontal
        if self.comm.size > 1:
            num_pe_per_tile = self.comm.size // 6
            num_pe_per_line = int(numpy.sqrt(num_pe_per_tile))
            self.num_elements_horizontal = self.total_num_elements_horizontal // num_pe_per_line
            if self.rank == 0:
                if self.total_num_elements_horizontal != self.num_elements_horizontal:
                    print(
                        f"Adjusting horizontal number of elements from {self.total_num_elements_horizontal} "
                        f"(total) to {self.num_elements_horizontal} (per PE)"
                    )
                print(f"allowed_pe_counts = {self.allowed_pe_counts}", flush=True)

    def _determine_starting_state(self):
        """Try to load the state for the given starting step and, if successful, swap it with the initial state.

        All ranks take the same decision: a rank starting over while the others restart would hang
        at the first collective. A missing or mismatched file starts every rank from step 0; any
        other failure stops every rank, after the failing rank prints its traceback.
        """
        if self.config.starting_step <= 0:
            return self.initial_state.Q, 0
        # Only the message is kept: a stored exception would tie this frame, and the simulation, to
        # its traceback until a garbage collection whose timing differs between ranks.
        loaded, message, status = None, "", 0
        try:
            loaded = self.output.load_state_from_file(self.config.starting_step, self.initial_state.Q.shape)
        except (FileNotFoundError, ValueError, SystemExit) as e:
            message, status = str(e), 1
        except Exception:  # noqa: BLE001
            message, status = traceback.format_exc(), 2
            print(f"Rank {self.rank}: loading the restart failed\n{message}", file=sys.stderr, flush=True)
        status = self.comm.allreduce(status, op=MPI.MAX)
        if status == 2:
            raise RuntimeError(f"Restart from step {self.config.starting_step} failed on at least one rank")
        if status == 1:
            if self.rank == 0:
                print(
                    f"WARNING: Tried to start from timestep {self.config.starting_step}, but unable"
                    " to read initial state for that step. Will start from 0 instead."
                    f"\n{message or 'The failure occurred on another rank.'}"
                )
            return self.initial_state.Q, 0
        return loaded

    def _create_time_integrator(self, name: str) -> Integrator:
        if self.comm.rank == 0:
            print(f"Running with time integrator: {name}")
        method = _resolve_integrator(name, self.config, self.rhs, self.preconditioner, self.context)
        from ..integrators.prescribed_transport import PrescribedTransportIntegrator
        from ..rhs.rhs_prescribed_transport import RhsPrescribedTransport

        if isinstance(self.rhs.full, RhsPrescribedTransport):
            return PrescribedTransportIntegrator(self.config, method, self.rhs.full, context=self.context)
        return method

    def _reference_scalars(self):
        """Return the float64 reference rho and rho*theta at the volume points of the current terrain."""
        reference = configured_reference(self.config)
        state = reference(self.initial_state.metric.volume.geopotential, torch.float64)
        return state.density, state.rho_theta

    def _stored_state(self, full_state, dtype):
        """Return the deviation storage of a full state, subtracted in float64 and rounded to dtype."""
        density, rho_theta = self._reference_scalars()
        return shift_scalars(full_state.to(torch.float64), density, rho_theta, -1).to(dtype)

    def _physical_state(self, state):
        """Return the full float64 state of a deviation storage, for output and restart files."""
        density, rho_theta = self._reference_scalars()
        return shift_scalars(state.to(torch.float64), density, rho_theta, 1)

    def _check_for_nan(self, Q):
        # Reduce on-device so we only transfer a single scalar to the host, and avoid
        # a full-state D2H PCIe copy of Q just to scan it for NaNs.
        has_nan = bool(torch.isnan(Q).any().item())
        error_detected = numpy.array([0], dtype=numpy.int32)
        if has_nan:
            print(f"NaN detected on process {self.comm.rank}")
            error_detected[0] = 1
        error_detected_out = numpy.zeros_like(error_detected)
        self.comm.Allreduce(error_detected, error_detected_out, MPI.MAX)
        if error_detected_out[0] > 0:
            raise ValueError("NaN")
