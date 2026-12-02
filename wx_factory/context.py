"""The context of a simulation: the device on which the model runs (CPU/GPU), the MPI communicator and other
information related to the execution environment.

Now that the whole model is written directly against PyTorch there is a single device type. This
object no longer abstracts an array module; it just holds the process's ``comm``, the torch device
its tensors live on, the working floating-point precision, and a few host/device transfer helpers.
"""

import logging
import os
import warnings
from typing import Any, Self

import torch
from mpi4py import MPI

from .wx_mpi import split_nodes

__all__ = ["Context"]

# WxFactory speaks NumPy-flavoured method names in a few places; make torch tensors answer to them
# too, so the same call works whether an array happens to be a tensor or a host NumPy array.
torch.Tensor.astype = torch.Tensor.to
torch.Tensor.copy = torch.Tensor.clone


def _differentiable_requested() -> bool:
    """Whether the user asked to keep autograd on (opt out of inference mode)."""
    return os.environ.get("WX_FACTORY_DIFFERENTIABLE", "").lower() in ("1", "true", "yes", "on")


class Context:
    """The PyTorch compute device and its MPI communicator."""

    _default: Self = None

    def __init__(self, comm: MPI.Comm, device_type: str = "cuda", differentiable: bool = False) -> None:
        self.comm = comm

        # Putting the model on a GPU is entirely a matter of where the tensors live. Ranks of a node
        # are spread over the available devices.
        if device_type == "cuda" and torch.cuda.is_available():
            node_comm, _ = split_nodes(comm)
            num_devices = torch.cuda.device_count()
            num_per_device = (node_comm.size + num_devices - 1) // num_devices
            self.torch_device = torch.device("cuda", node_comm.rank // num_per_device)
            torch.cuda.set_device(self.torch_device)
        else:
            if device_type == "cuda" and comm.rank == 0:
                print("No GPU available for the Pytorch backend, falling back to the CPU", flush=True)
            self.torch_device = torch.device("cpu")

        # Every tensor the code creates goes through torch's default device.
        torch.set_default_device(self.torch_device)

        # Keep single-precision matrix products in true single precision.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        # Suppress the compiler's suggestion to enable TF32, which is disabled for accuracy.
        warnings.filterwarnings("ignore", message="TensorFloat32 tensor cores for float32 matrix multiplication")
        # Ranks sharing a node race to populate the same Triton cache directory; losing os.replace is benign.
        logging.getLogger("torch._inductor.triton_bundler").setLevel(logging.ERROR)

        # Disable autograd bookkeeping unless WX_FACTORY_DIFFERENTIABLE or the caller requests it.
        if not (differentiable or _differentiable_requested()) and not torch.is_inference_mode_enabled():
            self._inference_mode_guard = torch.inference_mode()
            self._inference_mode_guard.__enter__()

        # Floating-point precision of the whole computation. Defaults to double; the Simulation
        # overrides these from the `precision` configuration option. Single precision halves the
        # memory footprint (and the bandwidth), which is what lets the finer resolutions fit on a GPU.
        self.real_dtype = torch.float64

        if comm.rank == 0:
            print(f"Pytorch backend running on {self.torch_device} (on rank {comm.rank})", flush=True)

    def tensor(self, a) -> torch.Tensor:
        return torch.tensor(a, device=self.torch_device)

    def synchronize(self, **kwargs):
        """Wait for the queued GPU work. A no-op when the tensors are already on the host."""
        if self.torch_device.type == "cuda":
            torch.cuda.synchronize(self.torch_device)

    def array(self, a: Any) -> torch.Tensor:
        """Bring an array-like onto this device as a tensor."""
        return torch.asarray(a, device=self.torch_device)

    def to_host(self, val: torch.Tensor, **kwargs) -> Any:
        """Copy a tensor back to the host as a NumPy array."""
        return val.cpu().numpy().copy()

    @staticmethod
    def set_default(context: "Context") -> None:
        """Set the default context."""
        Context._default = context

    @staticmethod
    def get_default() -> "Context":
        if Context._default is None:
            Context._default = Context(MPI.COMM_WORLD)
        return Context._default
