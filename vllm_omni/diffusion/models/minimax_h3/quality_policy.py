# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Model-owned request quality policy for MiniMax H3."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from numbers import Integral, Real
from typing import Any

from vllm_omni.diffusion.cache.cachedit import CacheDiTRequestSpec
from vllm_omni.diffusion.data import DiffusionCacheConfig
from vllm_omni.errors import OmniClientError

MINIMAX_H3_GENERIC_CACHE_KEY = "minimax_h3.generic"
MINIMAX_H3_HIGH_CACHE_KEY = "minimax_h3.high"
MINIMAX_H3_FORCE_REFRESH_STEP_HINT_ARG = "force_refresh_step_hint"
MINIMAX_H3_FORCE_REFRESH_STEP_POLICY_ARG = "force_refresh_step_policy"
MINIMAX_H3_FORCE_REFRESH_POLICIES = ("once", "repeat")
MINIMAX_H3_CACHE_CONFIG_ARG = "cache_dit_config"
_MINIMAX_H3_CACHE_CONFIG_FIELDS = {
    "max_warmup_steps": (int, 0),
    "residual_diff_threshold": (float, 0.0),
    "max_continuous_cached_steps": (int, 1),
}


def _high_quality_cache_config() -> DiffusionCacheConfig:
    return DiffusionCacheConfig(
        Fn_compute_blocks=1,
        Bn_compute_blocks=0,
        max_warmup_steps=4,
        residual_diff_threshold=0.04,
        max_continuous_cached_steps=1,
        enable_taylorseer=False,
        scm_steps_mask_policy=None,
    )


def _resolve_force_refresh(
    extra_args: Mapping[str, Any] | None,
    *,
    num_inference_steps: int,
) -> tuple[int, str] | None:
    """Resolve H3's request-scoped Cache-DiT refresh hint.

    These are model-specific ``extra_args`` rather than global sampling fields,
    keeping other diffusion models unchanged.
    """

    if not extra_args:
        return None

    raw_hint = extra_args.get(MINIMAX_H3_FORCE_REFRESH_STEP_HINT_ARG)
    raw_policy = extra_args.get(MINIMAX_H3_FORCE_REFRESH_STEP_POLICY_ARG)

    if raw_hint is None:
        if raw_policy is not None:
            raise OmniClientError("MiniMax H3 force_refresh_step_policy requires force_refresh_step_hint")
        return None
    if isinstance(raw_hint, bool) or not isinstance(raw_hint, Integral):
        raise OmniClientError("MiniMax H3 force_refresh_step_hint must be a positive integer")

    hint = int(raw_hint)
    if not 1 <= hint <= num_inference_steps:
        raise OmniClientError(
            "MiniMax H3 force_refresh_step_hint must be between 1 and "
            f"num_inference_steps ({num_inference_steps}), got {hint}"
        )

    policy = "once" if raw_policy is None else raw_policy
    if not isinstance(policy, str) or policy not in MINIMAX_H3_FORCE_REFRESH_POLICIES:
        raise OmniClientError(
            "MiniMax H3 force_refresh_step_policy must be one of "
            f"{list(MINIMAX_H3_FORCE_REFRESH_POLICIES)}, got {policy!r}"
        )
    return hint, policy


def _resolve_cache_config_overrides(
    extra_args: Mapping[str, Any] | None,
    *,
    num_inference_steps: int,
) -> dict[str, int | float]:
    """Validate the deliberately small H3 cache-search override surface."""

    raw = (extra_args or {}).get(MINIMAX_H3_CACHE_CONFIG_ARG)
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise OmniClientError("MiniMax H3 cache_dit_config must be an object")
    unknown = set(raw) - set(_MINIMAX_H3_CACHE_CONFIG_FIELDS)
    if unknown:
        raise OmniClientError(f"MiniMax H3 cache_dit_config has unsupported fields: {sorted(unknown)}")

    resolved: dict[str, int | float] = {}
    for name, raw_value in raw.items():
        value_type, minimum = _MINIMAX_H3_CACHE_CONFIG_FIELDS[name]
        if isinstance(raw_value, bool) or not isinstance(raw_value, Real):
            raise OmniClientError(f"MiniMax H3 cache_dit_config.{name} must be a number")
        value = float(raw_value)
        if not math.isfinite(value) or value < minimum:
            raise OmniClientError(f"MiniMax H3 cache_dit_config.{name} must be finite and >= {minimum}")
        if value_type is int:
            if not isinstance(raw_value, Integral):
                raise OmniClientError(f"MiniMax H3 cache_dit_config.{name} must be an integer")
            resolved[name] = int(raw_value)
        else:
            if value == 0:
                raise OmniClientError("MiniMax H3 cache_dit_config.residual_diff_threshold must be greater than 0")
            resolved[name] = value
    warmup = resolved.get("max_warmup_steps")
    if warmup is not None and warmup > num_inference_steps:
        raise OmniClientError("MiniMax H3 cache_dit_config.max_warmup_steps cannot exceed num_inference_steps")
    return resolved


def _has_cache_control_args(extra_args: Mapping[str, Any] | None) -> bool:
    if not extra_args:
        return False
    return any(
        extra_args.get(name) is not None
        for name in (
            MINIMAX_H3_FORCE_REFRESH_STEP_HINT_ARG,
            MINIMAX_H3_FORCE_REFRESH_STEP_POLICY_ARG,
            MINIMAX_H3_CACHE_CONFIG_ARG,
        )
    )


def _with_cache_controls(
    cache_config: DiffusionCacheConfig,
    force_refresh: tuple[int, str] | None,
    overrides: Mapping[str, int | float],
) -> DiffusionCacheConfig:
    if force_refresh is None and not overrides:
        return cache_config
    values = dict(overrides)
    if force_refresh is not None:
        hint, policy = force_refresh
        values.update(force_refresh_step_hint=hint, force_refresh_step_policy=policy)
    return replace(cache_config, **values)


def _cache_installation_key(
    base_key: str,
    force_refresh: tuple[int, str] | None,
    overrides: Mapping[str, int | float],
) -> str:
    """Make refresh-policy transitions explicit to the request runtime.

    Cache-DiT cannot clear an existing ``force_refresh_step_hint`` through its
    incremental context update API because ``None`` is treated as "keep the
    old value".  Including the request hint in the installation key therefore
    makes a hint change perform a safe hook reinstall, while repeated requests
    with the same hint still only refresh the context.
    """

    key = base_key
    if force_refresh is not None:
        hint, policy = force_refresh
        key += f":force_refresh={hint}:{policy}"
    if overrides:
        key += ":config=" + json.dumps(overrides, sort_keys=True, separators=(",", ":"))
    return key


@dataclass(frozen=True)
class MiniMaxH3QualityPlan:
    """Resolved execution choices for one MiniMax H3 request."""

    cache_dit: CacheDiTRequestSpec | None


class MiniMaxH3QualityPolicy:
    """Resolve H3 request quality into a declarative Cache-DiT target.

    When the server starts with Cache-DiT, omitted quality selects the
    server-configured profile. Otherwise, omitted quality selects no cache.
    In either case, ``lossless`` selects no cache and ``high`` selects H3's
    high-quality profile. The policy therefore owns whether a request installs
    Cache-DiT; the startup backend only controls the omitted-quality default.
    H3-specific Cache-DiT refresh hints are read from request ``extra_args``;
    they do not change the global diffusion request contract.
    The pipeline owns applying the resulting target at the request boundary.
    """

    def __init__(self, od_config: Any) -> None:
        self._od_config = od_config
        self._configured_backend = str(getattr(od_config, "cache_backend", "none") or "none").lower()

    def resolve(
        self,
        *,
        quality: str | None,
        num_inference_steps: int,
        extra_args: Mapping[str, Any] | None = None,
    ) -> MiniMaxH3QualityPlan:
        if quality == "high":
            base_key = MINIMAX_H3_HIGH_CACHE_KEY
            base_config = _high_quality_cache_config()
        elif self._configured_backend == "cache_dit" and quality is None:
            base_key = MINIMAX_H3_GENERIC_CACHE_KEY
            base_config = self._od_config.cache_config
        else:
            if _has_cache_control_args(extra_args):
                raise OmniClientError("MiniMax H3 cache-control arguments require an active Cache-DiT request target")
            return MiniMaxH3QualityPlan(cache_dit=None)

        force_refresh = _resolve_force_refresh(
            extra_args,
            num_inference_steps=num_inference_steps,
        )
        overrides = _resolve_cache_config_overrides(
            extra_args,
            num_inference_steps=num_inference_steps,
        )
        return MiniMaxH3QualityPlan(
            cache_dit=CacheDiTRequestSpec(
                installation_key=_cache_installation_key(base_key, force_refresh, overrides),
                cache_config=_with_cache_controls(base_config, force_refresh, overrides),
                num_inference_steps=num_inference_steps,
            ),
        )


__all__ = [
    "MINIMAX_H3_GENERIC_CACHE_KEY",
    "MINIMAX_H3_HIGH_CACHE_KEY",
    "MiniMaxH3QualityPlan",
    "MiniMaxH3QualityPolicy",
]
