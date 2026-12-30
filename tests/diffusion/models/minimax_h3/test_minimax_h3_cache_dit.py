# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""H3 Cache-DiT V1 coverage with in-place residual streams."""

import math

import cache_dit
import pytest
import torch
from cache_dit import BlockAdapter, DBCacheConfig

from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
    MiniMaxH3DiTModel,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

_RESIDUAL_DIFF_THRESHOLD = 0.2


class _InPlaceH3Block(torch.nn.Module):
    """Model H3's Pattern-3 and in-place modulation boundary without its kernels."""

    def __init__(self, index: int, *, in_place: bool) -> None:
        super().__init__()
        self.in_place = in_place
        self.scale = 0.8 + index * 0.025
        self.offset = 0.01 * (index + 1)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        if self.in_place:
            return hidden_states.add_(self.offset).mul_(self.scale)
        return hidden_states.add(self.offset).mul(self.scale)


class _ToyH3Transformer(torch.nn.Module):
    _cache_dit_adapter_config = MiniMaxH3DiTModel._cache_dit_adapter_config

    def __init__(self, *, in_place: bool) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([_InPlaceH3Block(index, in_place=in_place) for index in range(4)])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            hidden_states = block(hidden_states)
        return hidden_states


def _input(step: int) -> torch.Tensor:
    return torch.linspace(-1.0, 1.0, 24).reshape(1, 6, 4) * (1.0 + 0.002 * step)


def _run_cached(*, in_place: bool):
    transformer = _ToyH3Transformer(in_place=in_place)
    config = transformer._cache_dit_adapter_config
    ((blocks_name, pattern),) = config.block_forward_patterns.items()
    adapter = BlockAdapter(
        transformer=transformer,
        blocks=getattr(transformer, blocks_name),
        blocks_name=blocks_name,
        forward_pattern=pattern,
        has_separate_cfg=config.has_separate_cfg,
        check_forward_pattern=config.check_forward_pattern,
    )
    cache_dit.enable_cache(
        adapter,
        cache_config=DBCacheConfig(
            Fn_compute_blocks=1,
            Bn_compute_blocks=0,
            max_warmup_steps=1,
            max_cached_steps=-1,
            max_continuous_cached_steps=-1,
            residual_diff_threshold=_RESIDUAL_DIFF_THRESHOLD,
        ),
    )
    try:
        with torch.inference_mode():
            outputs = [transformer(_input(step)) for step in range(3)]
        context = transformer._context_manager.get_context()
        cached_steps = list(context.get_cached_steps())
        residual_diffs = dict(context.get_residual_diffs())
    finally:
        cache_dit.disable_cache(adapter)
    return outputs, cached_steps, residual_diffs


def test_h3_inplace_residuals_match_reference_on_real_cache_hits():
    expected, expected_steps, _ = _run_cached(in_place=False)
    actual, cached_steps, residual_diffs = _run_cached(in_place=True)

    assert expected_steps == cached_steps == [1, 2]
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)
    hit_diffs = [residual_diffs[str(step)] for step in cached_steps]
    assert all(math.isfinite(diff) and 0.0 < diff < _RESIDUAL_DIFF_THRESHOLD for diff in hit_diffs)
