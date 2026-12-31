# Adapted from SGLang v0.5.20: python/sglang/srt/distributed/communication_op.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: SGLang's GroupCoordinator; the collectives call Loop-SGLang's communicator.

import torch

from .impl import DistributedCommunicator
from .info import get_tp_info


def tensor_model_parallel_all_reduce(input_: torch.Tensor) -> torch.Tensor:
    """All-reduce the input tensor across model parallel group."""
    # Bypass the function if we are using only 1 GPU.
    if get_tp_info().size == 1:
        return input_
    return DistributedCommunicator().all_reduce(input_)


def tensor_model_parallel_all_gather(input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """All-gather the input tensor across model parallel group."""
    world_size = get_tp_info().size
    # Bypass the function if we are using only 1 GPU.
    if world_size == 1:
        return input_
    assert (
        -input_.dim() <= dim < input_.dim()
    ), f"Invalid dim ({dim}) for input tensor with shape {input_.size()}"
    if dim < 0:
        # Convert negative dim to positive.
        dim += input_.dim()
    input_size = input_.size()
    # The communicator concatenates the ranks' tensors along the first dimension.
    output_tensor = DistributedCommunicator().all_gather(input_)
    # Reshape
    output_tensor = output_tensor.reshape((world_size,) + input_size)
    output_tensor = output_tensor.movedim(0, dim)
    output_tensor = output_tensor.reshape(
        input_size[:dim] + (world_size * input_size[dim],) + input_size[dim + 1 :]
    )
    return output_tensor
