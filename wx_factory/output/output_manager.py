import math
import os
from time import time

import torch
from numpy.typing import NDArray

from ..common.configuration import Configuration
from ..common.euler_state import state_representation
from ..context import Context
from ..geometry import DFROperators, Geometry
from ..wx_mpi import Conditional, SingleProcess
from .state import load_state, save_state


def _readable_time(seconds):
    if seconds == 0.0:
        return "0 s"
    elif seconds < 1e-6:
        return f"{seconds * 1e9:.1f} ns"
    elif seconds < 1e-3:
        return f"{seconds * 1e6:.1f} us"
    elif seconds < 1.0:
        return f"{seconds * 1e3:.1f} ms"
    elif seconds > 1000:
        h_s = int(seconds)
        h = h_s // 3600
        rem = seconds - h_s
        m = rem // 60
        s = rem % 60
        return f"{h}:{m:02d}:{s:02d}"
    else:
        return f"{seconds:.1f} s"


class OutputManager:
    """
    Class that uniformizes different output methods
    """

    def __init__(
        self,
        config: Configuration,
        geometry: Geometry,
        operators: DFROperators,
        context: Context,
    ) -> None:

        self.config = config
        self.geometry = geometry
        self.operators = operators
        self.context = context
        self.comm = context.comm

        self.num_dim = 3 if getattr(geometry, "is_3d_euler_grid", False) else 2

        with SingleProcess(self.comm) as s, Conditional(s):
            output_dir = self.config.output_dir
            try:
                os.makedirs(os.path.abspath(output_dir), exist_ok=True)
            except PermissionError:
                new_name = "results"
                print(f"WARNING: Unable to create directory {output_dir} for output. Will use './{new_name}' instead")
                output_dir = new_name
                os.makedirs(os.path.abspath(output_dir), exist_ok=True)

            s.return_value = output_dir

        self.output_dir = s.return_value

        state_params = (
            config.dt,
            geometry.total_num_elements_horizontal,
            geometry.num_elements_vertical,
            geometry.num_solpts,
        )
        self.config_hash = state_params.__hash__() & 0xFFFFFFFFFFFF

        # Maps a stored state to the full float64 physical state; set when the model stores deviations.
        self.physical_state = None

        self.num_writes = 0
        self.num_save_states = 0
        self.num_blockstats = 0
        self.total_write_time = 0.0
        self.total_save_state_time = 0.0
        self.total_blockstat_time = 0.0

    def state_file_name(self, step_id: int) -> str:
        """Return the name of the file where to save the state vector for the current problem,
        for the given timestep."""
        base_name = f"state_vector_{self.config_hash:012x}"
        return f"{self.output_dir}/{base_name}.{step_id:08d}.npy"

    def load_state_from_file(self, step_id, sh):
        global_state = None
        with SingleProcess(self.comm) as s, Conditional(s):
            filename = self.state_file_name(step_id)
            if self.config.equations == "euler" and not os.path.exists(filename):
                previous_name = f"{self.output_dir}/state_vector_{self.config_hash:012x}_lamb.{step_id:08d}.npy"
                if os.path.exists(previous_name):
                    filename = previous_name
            global_state, saved_config = load_state(filename)
            s.return_value = state_representation(saved_config)

        if s.return_value != state_representation(self.config):
            raise ValueError("Restart momentum representation differs from this simulation")

        starting_state = self._distribute_field(global_state, self.num_dim + 1)

        if starting_state.shape != sh:
            raise ValueError(
                f"ERROR reading state vector from file for step {step_id}. "
                f"The shape is wrong! ({starting_state.shape}, should be {sh})"
            )
        Q = torch.asarray(starting_state)

        if self.comm.rank == 0:
            print(f"Starting simulation from step {step_id} (rather than 0)")
            if step_id * self.config.dt >= self.config.t_end:
                print(
                    f"WARNING: Won't run any steps, since we will stop at step "
                    f"{math.ceil(self.config.t_end / self.config.dt)}"
                )

        return Q, step_id

    def step(self, Q: torch.Tensor, step_id: int) -> None:
        """Output the result of the latest timestep."""
        frequencies = (self.config.output_freq, self.config.save_state_freq, self.config.stat_freq)
        saved_state = Q
        if self.physical_state is not None and any(f > 0 and step_id % f == 0 for f in frequencies):
            # Restart files keep the float64 full state, which returns the stored deviation exactly;
            # diagnostics use the runtime precision of the geometry.
            saved_state = self.physical_state(Q)
            Q = saved_state.to(Q.dtype)
        if self.config.output_freq > 0 and (step_id % self.config.output_freq) == 0:
            if self.comm.rank == 0:
                print(f"=> Writing dynamic output for step {step_id}")

            t0 = time()

            self.__write_result__(Q, step_id)

            self.total_write_time += time() - t0
            self.num_writes += 1

        if self.config.save_state_freq > 0 and (step_id % self.config.save_state_freq) == 0:
            t0 = time()
            total_state = self._gather_field(saved_state, self.num_dim + 1)
            with SingleProcess(self.comm) as s, Conditional(s):
                save_state(total_state, self.config, self.state_file_name(step_id))

            self.total_save_state_time += time() - t0
            self.num_save_states += 1

        if self.config.stat_freq > 0 and (step_id % self.config.stat_freq) == 0:
            t0 = time()
            self.__blockstats__(Q, step_id)
            self.total_blockstat_time += time() - t0
            self.num_blockstats += 1

    def _gather_field(self, field: NDArray, num_dim: int) -> NDArray:
        return field

    def _distribute_field(self, field: NDArray, num_dim: int) -> NDArray:
        return field

    def __write_result__(self, Q: NDArray, step_id: int):
        """Class-specific write implementation."""

    def __blockstats__(self, Q: NDArray, step_id: int):
        """Class-specific blockstats implementation."""

    def finalize(self, total_time: float) -> None:
        """
        Perform any necessary operation to properly finish outputting.
        """
        if self.config.store_total_time and self.comm.rank == 0:
            size = self.comm.size
            method = str(self.config.time_integrator)
            methodOrtho = str(self.config.exponential_solver)
            caseNum = str(self.config.case_number)
            totaltime_name = f"{self.output_dir}/runtime_{methodOrtho}_n{size}_{method}_c{caseNum}.txt"
            with open(totaltime_name, "a") as gg:
                gg.write(f"{total_time}\n")

        if self.config.output_freq > 0:
            self.__finalize__()

        if self.comm.rank == 0:
            per_write = self.total_write_time / self.num_writes if self.num_writes > 0 else 0.0
            per_save = self.total_save_state_time / self.num_save_states if self.num_save_states > 0 else 0.0
            per_blockstat = self.total_blockstat_time / self.num_blockstats if self.num_blockstats > 0 else 0.0
            print(
                f"Output time:\n"
                f" - Write solution: {_readable_time(self.total_write_time)} "
                f"({_readable_time(per_write)}/step)\n"
                f" - Save state: {_readable_time(self.total_save_state_time)} "
                f"({_readable_time(per_save)}/step)\n"
                f" - Blockstats: {_readable_time(self.total_blockstat_time)} "
                f"({_readable_time(per_blockstat)}/step)",
                flush=True,
            )

    def __finalize__(self):
        """Class-specific finalization"""
