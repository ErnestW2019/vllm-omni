# MiniMax-H3 Sol-Attn on Ascend

`SOL_ATTN` runs MiniMax-H3's main DiT self-attention through the native
MindIE-SD `sol_attn` operator. It is an opt-in approximate attention backend;
keep `minimax_h3.token_refiner` on dense `FLASH_ATTN`.

The provider performs dynamic exact/approximate block routing, the
complementary value-sum correction and joint online-softmax normalization in
one launch. vLLM-Omni passes Q/K/V directly to that operator and does not
substitute RainFusion, generic top-k block sparsity, or a separately
normalized approximation.

## Prerequisites and configuration

Use compatible Ascend hardware, torch-npu, CANN, and a MindIE-SD build that
exports `mindiesd.sol_attn` and its `MindieSolAttn` custom operator. Sol-Attn
requires BF16, noncausal BSND self-attention with head dimension 128 and equal
Q/K/V heads.

```bash
--diffusion-attention-config '{
  "default": {"backend": "FLASH_ATTN"},
  "per_role": {
    "self": {
      "backend": "SOL_ATTN",
      "sol_attn": {"tau": 1.0, "sink_tokens": 0}
    },
    "minimax_h3.token_refiner": {"backend": "FLASH_ATTN"}
  }
}'
```

Select Sol-Attn for the `self` category or exact `minimax_h3.dit` role, not
globally. The options are:

| Option | Default | Meaning |
| --- | --- | --- |
| `tau` | `1.0` | Positive exact-attention threshold; larger values select fewer exact blocks and increase approximation |
| `sink_tokens` | `0` | Number of tokens in a contiguous exact KV sink range |
| `sink_start` | `null` | Start of the sink range; by default the sink covers the final `sink_tokens` tokens |

The backend handles one square packed request at a time. Structural suffix
padding is removed before the provider call and restored as zero rows.
Arbitrary masks, piecewise spans, compact reference KV, unequal Q/KV lengths,
and sharded query ranges are rejected rather than silently changing semantics.

A successful dispatch logs the effective configuration once:

```text
Executed MindIE-SD Sol-Attn: tau=1.0 sink_tokens=0 sink_start=None
```

Sol-Attn changes attention arithmetic. Validate output quality against dense
attention on the target resolution, duration, denoising steps, prompts, and
cache policy before deployment; an operator smoke test is not an end-to-end
quality or performance guarantee.
