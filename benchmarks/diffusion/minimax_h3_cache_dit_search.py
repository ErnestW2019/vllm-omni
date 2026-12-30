#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Search MiniMax-H3 request-scoped Cache-DiT parameters on one server.

Only DBCache threshold, warmup, and consecutive-cached-step controls vary.
Every candidate has fresh lossless references and alternating AB/BA latency
pairs. Generation POSTs are never retried. Failed quality or cache-hit gates
exclude a candidate from the final recommendation.
"""

from __future__ import annotations

import argparse
import itertools
import math
import statistics
import subprocess
from argparse import Namespace
from pathlib import Path
from typing import Any

from benchmarks.diffusion.minimax_h3_cache_dit_benchmark import (
    _generate,
    _utc,
    _video_quality,
    _write_json,
)


def _csv(value: str, converter: type[int] | type[float]) -> list[int | float]:
    try:
        values = [converter(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    if not values:
        raise argparse.ArgumentTypeError("expected a non-empty comma-separated list")
    return values


def _int_csv(value: str) -> list[int]:
    return _csv(value, int)


def _float_csv(value: str) -> list[float]:
    return _csv(value, float)


def run(args: Namespace) -> int:
    if args.steps < 1 or args.repetitions < 1:
        raise ValueError("--steps and --repetitions must be positive")
    if not args.thresholds or not args.warmup_steps or not args.max_continuous_cached_steps:
        raise ValueError("search grids must be non-empty")
    if any(warmup < 0 or warmup > args.steps for warmup in args.warmup_steps):
        raise ValueError("warmup steps must be between 0 and --steps")
    if any(not math.isfinite(threshold) or threshold <= 0 for threshold in args.thresholds):
        raise ValueError("thresholds must be finite and positive")
    if any(continuous < 1 for continuous in args.max_continuous_cached_steps):
        raise ValueError("max continuous cached steps must be positive")
    if (args.output_dir / "report.json").exists():
        raise ValueError("Use a fresh output directory")
    args.output_dir.mkdir(parents=True)
    candidates = [
        {
            "max_warmup_steps": warmup,
            "residual_diff_threshold": threshold,
            "max_continuous_cached_steps": continuous,
        }
        for threshold, warmup, continuous in itertools.product(
            args.thresholds,
            args.warmup_steps,
            args.max_continuous_cached_steps,
        )
    ]

    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    report: dict[str, Any] = {
        "status": "running",
        "started_utc": _utc(),
        "source_revision": revision,
        "source_dirty": bool(
            subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        ),
        "search_space": "Cache-DiT only; fixed workload, seed, kernels, and attention backend",
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "candidates": [],
    }
    _write_json(args.output_dir / "report.json", report)
    try:
        for index, cache_config in enumerate(candidates):
            candidate_dir = args.output_dir / f"candidate-{index:03d}"
            (candidate_dir / "requests").mkdir(parents=True)
            (candidate_dir / "videos").mkdir()
            candidate_args = Namespace(**{**vars(args), "output_dir": candidate_dir})
            extra_params = {"cache_dit_config": cache_config}
            result: dict[str, Any] = {
                "candidate": index,
                "cache_dit_config": cache_config,
                "extra_params": extra_params,
                "status": "running",
                "requests": [],
                "pairs": [],
            }
            report["candidates"].append(result)
            _write_json(args.output_dir / "report.json", report)

            # Warm up each newly installed request context before measuring it.
            for quality in ("lossless", "high"):
                record = _generate(
                    candidate_args,
                    quality,
                    -1,
                    0,
                    "warmup",
                    extra_params=extra_params if quality == "high" else None,
                )
                result["requests"].append(record)
                if record["status"] != "success":
                    raise RuntimeError(f"Candidate {index} warmup failed: {record.get('error')}")

            for pair in range(args.repetitions):
                order = ("lossless", "high") if pair % 2 == 0 else ("high", "lossless")
                records = [
                    _generate(
                        candidate_args,
                        quality,
                        pair,
                        repetition,
                        "steady",
                        extra_params=extra_params if quality == "high" else None,
                    )
                    for repetition, quality in enumerate(order)
                ]
                result["requests"].extend(records)
                if any(record["status"] != "success" for record in records):
                    raise RuntimeError(f"Candidate {index} request failed; no generation was retried")
                by_quality = {record["quality"]: record for record in records}
                quality_metrics = _video_quality(
                    candidate_dir / by_quality["lossless"]["video_path"],
                    candidate_dir / by_quality["high"]["video_path"],
                    args.ffmpeg,
                )
                quality_metrics.update(
                    passed=quality_metrics["ssim"] >= args.min_ssim and quality_metrics["psnr_db"] >= args.min_psnr,
                    min_ssim=args.min_ssim,
                    min_psnr_db=args.min_psnr,
                )
                cached_steps = by_quality["high"]["cached_steps"]
                completed_steps = by_quality["high"]["completed_steps"]
                cache_hit = (
                    isinstance(cached_steps, int)
                    and not isinstance(cached_steps, bool)
                    and isinstance(completed_steps, int)
                    and not isinstance(completed_steps, bool)
                    and 0 < cached_steps < completed_steps
                )
                pair_result = {
                    "pair": pair,
                    "order": order,
                    "quality": quality_metrics,
                    "cache_hit": cache_hit,
                    "lossless_latency_s": by_quality["lossless"]["latency_s"],
                    "high_latency_s": by_quality["high"]["latency_s"],
                    "cached_steps": cached_steps,
                    "completed_steps": completed_steps,
                    "stage_durations": {
                        quality: by_quality[quality]["stage_durations"] for quality in ("lossless", "high")
                    },
                    "high_speedup": by_quality["lossless"]["latency_s"] / by_quality["high"]["latency_s"],
                }
                result["pairs"].append(pair_result)
                _write_json(args.output_dir / "report.json", report)

            quality_passing = [pair for pair in result["pairs"] if pair["quality"]["passed"]]
            cache_hitting = [pair for pair in result["pairs"] if pair["cache_hit"]]
            eligible = len(quality_passing) == len(cache_hitting) == args.repetitions
            result["summary"] = {
                "quality_passed_pairs": len(quality_passing),
                "cache_hitting_pairs": len(cache_hitting),
                "required_pairs": args.repetitions,
                "median_lossless_latency_s": statistics.median(pair["lossless_latency_s"] for pair in result["pairs"]),
                "median_high_latency_s": statistics.median(pair["high_latency_s"] for pair in result["pairs"]),
                "median_paired_speedup": statistics.median(pair["high_speedup"] for pair in result["pairs"]),
                "median_cached_steps": statistics.median(pair["cached_steps"] for pair in result["pairs"]),
            }
            if eligible:
                result["status"] = "eligible"
            elif len(quality_passing) != args.repetitions:
                result["status"] = "quality_rejected"
            else:
                result["status"] = "cache_rejected"
            _write_json(args.output_dir / "report.json", report)

        eligible = [candidate for candidate in report["candidates"] if candidate["status"] == "eligible"]
        if eligible:
            best = max(eligible, key=lambda candidate: candidate["summary"]["median_paired_speedup"])
            report["recommendation"] = {
                "candidate": best["candidate"],
                "extra_params": best["extra_params"],
                "median_paired_speedup": best["summary"]["median_paired_speedup"],
                "scope": "selected workload and seed only; validate on the serving workload before adopting",
            }
        else:
            report["recommendation"] = None
        report["status"] = "completed"
        return_code = 0
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        return_code = 1
    report["ended_utc"] = _utc()
    _write_json(args.output_dir / "report.json", report)
    return return_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:9098")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompt", default="A cinematic shot of a red paper boat floating down a quiet stream.")
    parser.add_argument("--aspect-ratio", default="16:9")
    parser.add_argument("--width", type=int, default=1344)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--num-frames", type=int, default=121)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2202)
    parser.add_argument("--generate-sound", action="store_true")
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--thresholds", type=_float_csv, default=[0.02, 0.04, 0.08])
    parser.add_argument("--warmup-steps", type=_int_csv, default=[2, 4])
    parser.add_argument("--max-continuous-cached-steps", type=_int_csv, default=[1, 2])
    parser.add_argument("--min-ssim", type=float, default=0.95)
    parser.add_argument("--min-psnr", type=float, default=30.0)
    parser.add_argument("--poll-interval", type=float, default=2.0)
    parser.add_argument("--request-timeout", type=float, default=60.0)
    parser.add_argument("--job-timeout", type=float, default=7200.0)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
