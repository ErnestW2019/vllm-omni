# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MindIE-SD Sol-Attn dispatch for MiniMax-H3 DiT attention."""

from __future__ import annotations

import math

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
)
from vllm_omni.diffusion.data import SolAttnSpec

logger = init_logger(__name__)


def _mindiesd_sol_attn():
    try:
        from mindiesd import sol_attn
    except ImportError as exc:
        raise ImportError("SOL_ATTN requires MindIE-SD exporting its native Ascend sol_attn operator.") from exc
    if not callable(sol_attn):
        raise ImportError("SOL_ATTN requires a callable mindiesd.sol_attn operator.")
    return sol_attn


class SolAttentionBackend(AttentionBackend):
    supported_platforms = ("npu",)

    @classmethod
    def validate_available(cls) -> None:
        _mindiesd_sol_attn()

    @staticmethod
    def get_name() -> str:
        return "SOL_ATTN"

    @staticmethod
    def get_impl_cls() -> type[SolAttentionImpl]:
        return SolAttentionImpl

    @staticmethod
    def get_metadata_cls() -> type[AttentionMetadata]:
        return AttentionMetadata

    @staticmethod
    def get_builder_cls():
        return None

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [128]

    @classmethod
    def supports_packed_mask_free(cls) -> bool:
        return True


class SolAttentionImpl(AttentionImpl):
    """Single-launch Sol-Attn, retaining its native exact/approximate routing.

    The provider owns exact-block selection, the complementary ``sum(V)``
    correction and joint online-softmax normalization. This wrapper only
    validates geometry and forwards the contiguous BF16 tensors unchanged.
    """

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        qkv_layout: str | None = None,
        backend_kwargs: dict | None = None,
        role: str | None = None,
        **extra_impl_args,
    ) -> None:
        if role != "minimax_h3.dit" or not prefix.startswith("blocks."):
            raise ValueError("SOL_ATTN supports MiniMax-H3 DiT blocks only; keep minimax_h3.token_refiner dense.")
        if causal or qkv_layout != "BSND" or num_kv_heads not in (None, num_heads):
            raise ValueError("SOL_ATTN requires noncausal BSND self-attention with equal Q/K/V heads.")
        if head_size != 128:
            raise ValueError(f"SOL_ATTN requires head_size=128, got {head_size}.")
        if not math.isclose(softmax_scale, head_size**-0.5):
            raise ValueError("SOL_ATTN requires the standard head_size**-0.5 scale.")
        self.softmax_scale = softmax_scale
        self.config = SolAttnSpec(**(backend_kwargs or {}).get("sol_attn", {}))
        self.sol_attn = _mindiesd_sol_attn()

    def forward_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        if query.ndim != 4 or query.shape != key.shape or key.shape != value.shape or query.shape[0] != 1:
            raise ValueError("SOL_ATTN requires one square packed request in BSND layout.")
        if query.dtype != torch.bfloat16 or key.dtype != query.dtype or value.dtype != query.dtype:
            raise ValueError("MiniMax-H3 SOL_ATTN requires BF16 Q/K/V.")
        used = query.shape[1]
        if attn_metadata is not None:
            if (
                attn_metadata.attn_mask is not None
                or attn_metadata.full_attn_spans is not None
                or attn_metadata.query_ranges is not None
                or attn_metadata.joint_query is not None
                or attn_metadata.joint_key is not None
                or attn_metadata.joint_value is not None
            ):
                raise ValueError("SOL_ATTN does not support masks, piecewise spans or sharded query ranges.")
            padding = attn_metadata.packed_padding
            if padding is None and "cu_seqlens_q" in attn_metadata.extra:
                raise ValueError("SOL_ATTN packed input requires validated [real, pad] metadata.")
            if padding is not None:
                if padding.q_length != padding.kv_length:
                    raise ValueError("SOL_ATTN does not support compact reference KV or unequal Q/KV lengths.")
                used = padding.q_length
        if not 0 < used <= query.shape[1]:
            raise ValueError("SOL_ATTN valid sequence length is outside the packed tensor.")
        q, k, v = (x[:, :used].contiguous() for x in (query, key, value))
        result = self.sol_attn(
            q,
            k,
            v,
            scale=self.softmax_scale,
            tau=self.config.tau,
            sink_tokens=self.config.sink_tokens,
            sink_start=self.config.sink_start,
        )
        out = torch.zeros_like(query)
        out[:, :used] = result
        logger.info_once(
            "Executed MindIE-SD Sol-Attn: tau=%s sink_tokens=%d sink_start=%s",
            self.config.tau,
            self.config.sink_tokens,
            self.config.sink_start,
        )
        return out
