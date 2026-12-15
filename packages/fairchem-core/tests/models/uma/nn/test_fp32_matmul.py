"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

The GEMMs that build the edge rotations stay at full FP32 precision under TF32.

Whether cuBLAS runs a small GEMM on TF32 tensor cores depends on the GPU (H100
and H200 did for these, GB300 did not), and TF32 rounding of the rotations makes
the forces jump as atoms move, which finite-difference Hessians amplify.
"""

from __future__ import annotations

import contextlib

import pytest
import torch

from fairchem.core.models.uma.common.quaternion.wigner_d_custom_kernels import (
    CustomKernelModule,
    quaternion_to_wigner_d_l2_einsum,
)
from fairchem.core.models.uma.nn.execution_backends import ExecutionBackend
from fairchem.core.models.uma.nn.matmul import fp32_matmul


@contextlib.contextmanager
def tf32_allowed():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def _relative_error(value: torch.Tensor, reference: torch.Tensor) -> float:
    reference = reference.double()
    return ((value.double() - reference).abs().max() / reference.abs().max()).item()


def test_fp32_matmul_matches_matmul_and_restores_precision():
    a = torch.randn(7, 256, dtype=torch.float64)
    b = torch.randn(256, 25, dtype=torch.float64)
    previous = torch.get_float32_matmul_precision()
    torch.testing.assert_close(fp32_matmul(a, b), a @ b)
    assert torch.get_float32_matmul_precision() == previous


def test_fp32_matmul_has_higher_order_derivatives():
    # Autograd Hessians differentiate the forces, a second derivative.
    a = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    b = torch.randn(4, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(fp32_matmul, (a, b))
    assert torch.autograd.gradgradcheck(fp32_matmul, (a, b))


def test_prepare_wigner_reorders_exactly():
    # to_m is a permutation matrix: the gather equals the GEMM it replaced.
    num = 9
    to_m = torch.eye(num)[torch.randperm(num)]
    mapping = type("Mapping", (), {"to_m": to_m})()
    wigner = torch.randn(5, num, num)
    wigner_inv = torch.randn(5, num, num)
    out, out_inv = ExecutionBackend.prepare_wigner(wigner, wigner_inv, mapping, None)
    assert torch.equal(out, torch.einsum("mk,nkj->nmj", to_m, wigner))
    assert torch.equal(out_inv, torch.einsum("njk,mk->njm", wigner_inv, to_m))


@pytest.mark.gpu()
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_fp32_matmul_ignores_tf32_in_forward_and_backward():
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(1000, 256, device="cuda", generator=generator, requires_grad=True)
    b = torch.randn(256, 25, device="cuda", generator=generator, requires_grad=True)
    upstream = torch.randn(1000, 25, device="cuda", generator=generator)
    with tf32_allowed():
        out = fp32_matmul(a, b)
        grad_a, grad_b = torch.autograd.grad(out, (a, b), upstream)
    a64 = a.detach().double().requires_grad_()
    b64 = b.detach().double().requires_grad_()
    ref = a64 @ b64
    ref_a, ref_b = torch.autograd.grad(ref, (a64, b64), upstream.double())
    # TF32 rounds operands to 10 mantissa bits (~3e-4 relative); FP32 is ~1e-6.
    for value, reference in ((out, ref), (grad_a, ref_a), (grad_b, ref_b)):
        assert _relative_error(value, reference) < 1e-5


@pytest.mark.gpu()
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_l2_wigner_block_is_fp32_accurate_under_tf32():
    C_l2 = CustomKernelModule().C_l2.cuda()
    generator = torch.Generator(device="cuda").manual_seed(0)
    q = torch.nn.functional.normalize(
        torch.randn(4096, 4, device="cuda", generator=generator), dim=-1
    )
    with tf32_allowed():
        D = quaternion_to_wigner_d_l2_einsum(q, C_l2)
    reference = quaternion_to_wigner_d_l2_einsum(q.double(), C_l2)
    assert _relative_error(D, reference) < 1e-5
