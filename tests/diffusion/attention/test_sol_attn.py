# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.diffusion.attention.backends import sol_attn
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata
from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
from vllm_omni.diffusion.data import AttentionSpec, SolAttnSpec

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class RecordingSolAttn:
    def __init__(self):
        self.calls = []

    def __call__(self, q, k, v, **kwargs):
        self.calls.append((q, k, v, kwargs))
        return v


def make_impl(**updates):
    options = dict(
        num_heads=2,
        head_size=128,
        softmax_scale=128**-0.5,
        qkv_layout="BSND",
        prefix="blocks.0.attn",
        role="minimax_h3.dit",
    )
    return sol_attn.SolAttentionImpl(**(options | updates))


@pytest.fixture
def impl(monkeypatch):
    provider = RecordingSolAttn()
    monkeypatch.setattr(sol_attn, "_mindiesd_sol_attn", lambda: provider)
    result = make_impl()
    result.provider = provider
    return result


def metadata(used=5):
    cu = torch.tensor([0, used], dtype=torch.int32)
    return AttentionMetadata(packed_padding=PackedPaddingMetadata(used, used, cu, cu))


def test_backend_is_registered_without_importing_native_provider():
    backend = DiffusionAttentionBackendEnum.SOL_ATTN.get_class()
    assert backend is sol_attn.SolAttentionBackend
    assert backend.get_supported_head_sizes() == [128]
    assert backend.supports_packed_mask_free()


def test_attention_spec_defaults_and_overrides():
    assert AttentionSpec("SOL_ATTN").backend_kwargs() == {
        "sol_attn": {"tau": 1.0, "sink_tokens": 0, "sink_start": None}
    }
    spec = AttentionSpec("SOL_ATTN", sol_attn={"tau": 0.5, "sink_tokens": 64, "sink_start": 0})
    assert spec.backend_kwargs()["sol_attn"] == {"tau": 0.5, "sink_tokens": 64, "sink_start": 0}
    with pytest.raises(ValueError, match="require the SOL_ATTN"):
        AttentionSpec("FLASH_ATTN", sol_attn={})


@pytest.mark.parametrize(
    "options",
    [
        {"tau": 0},
        {"tau": float("inf")},
        {"tau": True},
        {"sink_tokens": -1},
        {"sink_tokens": 1.5},
        {"sink_start": True},
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError, match="sol_attn."):
        SolAttnSpec(**options)


def test_layout_padding_and_native_provider_arguments(impl):
    q = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    impl.config = SolAttnSpec(tau=0.75, sink_tokens=64, sink_start=0)
    out = impl.forward_npu(q, q, q, metadata())
    actual_q, actual_k, actual_v, kwargs = impl.provider.calls[-1]
    assert actual_q.shape == (1, 5, 2, 128)
    assert all(x.is_contiguous() for x in (actual_q, actual_k, actual_v))
    assert kwargs == {"scale": 128**-0.5, "tau": 0.75, "sink_tokens": 64, "sink_start": 0}
    torch.testing.assert_close(out[:, :5], q[:, :5])
    assert torch.count_nonzero(out[:, 5:]) == 0


def test_invalid_geometry_rejected_before_provider(impl):
    with pytest.raises(ValueError, match="head_size=128"):
        make_impl(head_size=64, softmax_scale=64**-0.5)
    with pytest.raises(ValueError, match="token_refiner dense"):
        make_impl(role="minimax_h3.token_refiner")
    with pytest.raises(ValueError, match="BF16"):
        impl.forward_npu(*[torch.zeros(1, 5, 2, 128, dtype=torch.float16)] * 3)
    assert not impl.provider.calls


def test_masked_or_compact_kv_rejected(impl):
    q = torch.zeros(1, 5, 2, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="does not support masks"):
        impl.forward_npu(q, q, q, AttentionMetadata(attn_mask=torch.ones(5, 5)))
    cu = torch.tensor([0, 5], dtype=torch.int32)
    compact = AttentionMetadata(packed_padding=PackedPaddingMetadata(5, 4, cu, cu))
    with pytest.raises(ValueError, match="unequal Q/KV"):
        impl.forward_npu(q, q, q, compact)
    assert not impl.provider.calls
