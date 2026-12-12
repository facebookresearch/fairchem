"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


def linear_with_folded_batch(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Apply a linear operation after folding batch dimensions for input gradients.

    PyTorch can route a non-contiguous, rank-three activation multiplied by a frozen
    weight through broadcast BMM. UMA force inference differentiates with respect to
    positions while model parameters are frozen, so this path can retain a
    batch-expanded weight for backward. Folding the leading dimensions produces one
    two-dimensional GEMM instead, reducing backward memory and improving latency for
    representative UMA edge counts. When weights require gradients or input
    gradients are not being recorded, the original shape is preserved because the
    native linear path can be faster and has no frozen-weight expansion to avoid.

    Args:
        x: Input to the linear operation.
        weight: Linear weight used to determine whether gradients are required.
        bias: Optional linear bias.

    Returns:
        The linear result with the original leading dimensions restored.
    """
    should_fold = (
        x.ndim > 2
        and torch.is_grad_enabled()
        and x.requires_grad
        and not weight.requires_grad
    )
    x_shape = x.shape
    linear_input = x.flatten(0, -2) if should_fold else x
    output = F.linear(linear_input, weight, bias)
    return output.reshape(*x_shape[:-1], output.shape[-1]) if should_fold else output


# A custom op, so torch.compile (fullgraph too) keeps it as one opaque call
# instead of tracing the precision switch.
@torch.library.custom_op("fairchem::fp32_matmul", mutates_args=())
def fp32_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    a @ b at full FP32 precision in the forward and the backward (to any order),
    even where TF32 matmuls are enabled.

    For small GEMMs whose TF32 rounding the model amplifies, such as the ones
    that build the edge rotations: whether cuBLAS runs a small GEMM on TF32
    tensor cores depends on the GPU, so TF32 results would too.
    """
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        return a @ b
    finally:
        torch.set_float32_matmul_precision(previous)


@fp32_matmul.register_fake
def _(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a.new_empty((*a.shape[:-1], b.shape[-1]))


def _fp32_matmul_setup_context(ctx, inputs, output) -> None:
    # Like aten's mm: keep an operand only if the other one's gradient needs it.
    a, b = inputs
    ctx.save_for_backward(
        a if b.requires_grad else None, b if a.requires_grad else None
    )


def _fp32_matmul_backward(ctx, grad: torch.Tensor):
    a, b = ctx.saved_tensors
    grad_a = fp32_matmul(grad, b.mT) if ctx.needs_input_grad[0] else None
    grad_b = fp32_matmul(a.mT, grad) if ctx.needs_input_grad[1] else None
    return grad_a, grad_b


fp32_matmul.register_autograd(
    _fp32_matmul_backward, setup_context=_fp32_matmul_setup_context
)
