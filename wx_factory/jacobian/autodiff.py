"""Jacobian-vector products by forward-mode automatic differentiation."""

from collections.abc import Callable

import torch

from .linear_operator import LinearOperator


class AutodiffJacobian(LinearOperator):
    """Represent ``dt * J`` at a fixed state, differentiating the right-hand side in forward mode.

    Exact to round-off for any right-hand side, unlike finite differences, whose error relative to small
    perturbations grows with the size of the state. Requires autograd, so the context must not be in inference
    mode (jacobian = autodiff arranges this).
    """

    def __init__(self, dt: float, Q: torch.Tensor, rhs_handle: Callable[[torch.Tensor], torch.Tensor]) -> None:
        def matvec(vec: torch.Tensor) -> torch.Tensor:
            _, derivative = torch.func.jvp(rhs_handle, (Q,), (vec.reshape(Q.shape).to(Q.dtype),))
            return (dt * derivative).flatten()

        super().__init__(matvec, Q.dtype, Q.shape)
