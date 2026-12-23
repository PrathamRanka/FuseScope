from __future__ import annotations

import torch
import torch.nn.functional as F


def residual_block_eager(
    x: torch.Tensor,
    residual: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """A small inference-like pointwise block written as separate PyTorch ops.

    The two additions and GELU are mathematically simple, but eager execution
    can dispatch them as separate device operations. torch.compile may fuse
    compatible pointwise work into fewer generated kernels.
    """
    y = x + residual
    y = y + bias
    return F.gelu(y, approximate="tanh")


def theoretical_traffic_bytes(numel: int, element_size: int) -> tuple[int, int]:
    """Return idealized eager and fully-fused traffic estimates.

    Eager model: add (2 reads + 1 write), add (2 reads + 1 write),
    GELU (1 read + 1 write) = 8 element transfers.
    Fused model: read x/residual/bias and write output = 4 transfers.

    These are logical tensor-traffic estimates, not measured DRAM transactions.
    Caches, compiler decisions, allocator behavior and hardware affect reality.
    """
    eager = numel * element_size * 8
    fused = numel * element_size * 4
    return eager, fused


def make_inputs(
    numel: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(numel, generator=generator, dtype=dtype, device="cpu").to(device)
    residual = torch.randn(numel, generator=generator, dtype=dtype, device="cpu").to(device)
    bias = torch.randn(numel, generator=generator, dtype=dtype, device="cpu").to(device)
    return x.contiguous(), residual.contiguous(), bias.contiguous()
