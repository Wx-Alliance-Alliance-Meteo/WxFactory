import math
from collections import deque
from collections.abc import Callable

import torch
from numpy.typing import NDArray

from ..common.configuration import Configuration
from ..jacobian import AutodiffJacobian, FiniteDifferenceJacobian, fd_jacobian_matvec
from ..solvers import (
    ExponentialSolverRequest,
    OperatorPartition,
    exode_needs_partition,
    resolve_exponential_solver,
)
from .integrator import Integrator

_COEFF_TABLES = {
    2: [[]],
    3: [[2 / 3]],
    4: [[-3 / 10, 3 / 40], [32 / 5, -11 / 10]],
    5: [[-4 / 5, 2 / 5, -4 / 45], [12, -9 / 2, 8 / 9], [3, 0, -1 / 3]],
    6: [
        [-49 / 60, 351 / 560, -359 / 1260, 367 / 6720],
        [92 / 7, -99 / 14, 176 / 63, -1 / 2],
        [485 / 21, -151 / 14, 23 / 9, -31 / 168],
    ],
}


class Epi(Integrator):
    def __init__(
        self,
        param: Configuration,
        order: int,
        rhs: Callable,
        jac: Callable | None = None,
        init_method=None,
        init_substeps: int = 1,
        *,
        context=None,
    ):
        super().__init__(param, context=context)
        self.rhs = rhs
        self.jac = jac
        self.tol = param.tolerance
        self.krylov_size = 1
        self.krylov_mmax = param.krylov_mmax
        self.exponential_solver = param.exponential_solver
        self.solve_exponential = resolve_exponential_solver(self.exponential_solver)
        self.exode_method = param.exode_method
        self.exode_controller = param.exode_controller

        if order not in _COEFF_TABLES:
            raise ValueError(f"Unsupported order {order} for EPI method. Supported orders: {sorted(_COEFF_TABLES)}")
        self.A = torch.tensor(_COEFF_TABLES[order], dtype=torch.float64)

        k, self.n_prev = self.A.shape
        if order == 2:
            k -= 1
        self.max_phi = k + 1
        self.previous_Q = deque()
        self.previous_rhs = deque()
        self.dt = 0.0

        if init_method or self.n_prev == 0:
            self.init_method = init_method
        else:
            self.init_method = Epi(param, 2, rhs, context=context)

        self.init_substeps = init_substeps

    def _vertical_partition(self, Q, dt: float):
        """Split dt*J into the explicit complement and implicit vertical columns."""
        if self.jac is not None or not hasattr(self.rhs, "linearize_partitions"):
            raise ValueError(f"EXODE method {self.exode_method} needs the analytic Euler partitions")
        partitions = self.rhs.linearize_partitions(Q)
        vertical = partitions.column_operator()

        def solve(value, scale):
            # The column solver uses I - dt*J1/2, so its time argument is doubled.
            return vertical.solve(value, 2 * scale * dt).flatten()

        partition = OperatorPartition(
            explicit=lambda v: dt * partitions.explicit(v),
            implicit=lambda v: dt * vertical(v),
            solve=solve,
        )
        return partition, partitions.full

    def __step__(self, Q: NDArray, dt: float):

        # If dt changes, discard saved value and redo initialization
        if self.dt and abs(self.dt - dt) > 1e-10:
            self.previous_Q = deque()
            self.previous_rhs = deque()
            self.solve_exponential = resolve_exponential_solver(self.exponential_solver)
        self.dt = dt

        self._refresh_history(self.rhs, self.previous_Q, self.previous_rhs)
        if len(self.previous_Q) < self.n_prev:
            self.previous_Q.appendleft(Q)
            self.previous_rhs.appendleft(self.rhs(Q))
            dt /= self.init_substeps
            for i in range(self.init_substeps):
                Q = self.init_method.step(Q, dt)

            return Q

        rhs = self.rhs(Q)
        linearization = None
        partition = None
        if self.exponential_solver == "exode" and exode_needs_partition(self.exode_method):
            partition, linearization = self._vertical_partition(Q, dt)
        elif (
            self.jac is None
            and getattr(self.param, "jacobian", "finite_difference") == "analytic"
            and hasattr(self.rhs, "linearize")
        ):
            linearization = self.rhs.linearize(Q)
        elif self.jac is None and getattr(self.param, "jacobian", None) == "autodiff":
            linearization = AutodiffJacobian(1.0, Q, self.rhs)

        if self.jac is not None:
            matvec_handle = lambda v: self.jac(v, Q, dt)
        elif linearization is not None:
            if getattr(linearization, "supports_scale", False):
                matvec_handle = lambda v: linearization(v, scale=dt)
            else:
                matvec_handle = lambda v: dt * linearization(v)
        else:
            matvec_handle = FiniteDifferenceJacobian(dt, Q, self.rhs)

        vec = torch.zeros((self.max_phi + 1, math.prod(rhs.shape)), dtype=Q.dtype, device=Q.device)
        vec[1, :] = rhs.flatten()
        for i in range(self.n_prev):
            if self.jac is not None:
                J_deltaQ = self.jac(self.previous_Q[i] - Q, Q, 1.0)
            elif linearization is not None:
                J_deltaQ = linearization(self.previous_Q[i] - Q)
            else:
                J_deltaQ = fd_jacobian_matvec(self.previous_Q[i] - Q, 1.0, Q, rhs, self.rhs)

            r = (self.previous_rhs[i] - rhs) - torch.reshape(J_deltaQ, Q.shape)

            for k, alpha in enumerate(self.A[:, i], start=2):
                vec[k, :] += alpha * r.flatten()

        use_recycled_size = self.exponential_solver in ("pmex_ne", "kiops")
        result = self.solve_exponential(
            ExponentialSolverRequest(
                [1.0],
                matvec_handle,
                vec,
                self.tol,
                self.krylov_mmax,
                self.context,
                krylov_minit=self.krylov_size if use_recycled_size else None,
                krylov_mmin=16 if use_recycled_size else None,
                exode_method=self.exode_method,
                exode_controller=self.exode_controller,
                initial_step=lambda: self._initial_exode_step(self.rhs, Q, dt),
                partition=partition,
            )
        )
        phiv = result.value
        if use_recycled_size and result.final_krylov_size is not None:
            self.krylov_size = math.floor(0.7 * result.final_krylov_size + 0.3 * self.krylov_size)

        if self.n_prev > 0:
            self.previous_Q.pop()
            self.previous_Q.appendleft(Q)
            self.previous_rhs.pop()
            self.previous_rhs.appendleft(rhs)

        return Q + torch.reshape(phiv, Q.shape) * dt


def _make_epi_factory(order):
    return lambda cfg, rhs, prec, ctx: Epi(cfg, order, rhs.full, init_substeps=10, context=ctx)


REGISTRY = {f"epi{o}": _make_epi_factory(o) for o in range(2, 7)}
