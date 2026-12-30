#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Paired MiniMax-H3 request-scoped Cache-DiT serving benchmark.

Runs lossless/high in alternating AB/BA order on one server. Generation POSTs
are never retried. The lossless output of each pair is the quality reference;
no NVIDIA or cross-server latency is accepted as Ascend evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _request_json(request: urllib.request.Request, timeout: float) -> dict[str, Any]:
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read().decode(errors='replace')}")
        return json.load(response)


def _multipart(fields: dict[str, Any]) -> tuple[bytes, str]:
    boundary = f"h3-cache-dit-{time.time_ns()}"
    body = bytearray()
    for key, value in fields.items():
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode())
    body.extend(f"--{boundary}--\r\n".encode())
    return bytes(body), f"multipart/form-data; boundary={boundary}"


def _temperatures() -> list[dict[str, Any]]:
    try:
        result = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=20, check=True)
    except (OSError, subprocess.SubprocessError) as error:
        return [{"error": f"{type(error).__name__}: {error}"}]
    readings = []
    for line in result.stdout.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 4 or not cells[0].isdigit():
            continue
        match = re.match(r"([0-9.]+)\s+(\d+)", cells[3])
        if match:
            readings.append(
                {
                    "npu": int(cells[0]),
                    "name": cells[1],
                    "health": cells[2],
                    "power_w": float(match[1]),
                    "temperature_c": int(match[2]),
                }
            )
    return readings


def _recursive_values(value: Any, key: str) -> list[Any]:
    found = []
    if isinstance(value, dict):
        found.extend(item for name, item in value.items() if name == key)
        for item in value.values():
            found.extend(_recursive_values(item, key))
    elif isinstance(value, list):
        for item in value:
            found.extend(_recursive_values(item, key))
    return found


def _one_metric(metadata: dict[str, Any], key: str) -> Any:
    values = [item for item in _recursive_values(metadata.get("metrics"), key) if item is not None]
    if len(set(values)) > 1:
        raise RuntimeError(f"Ambiguous {key} values in response metrics: {values}")
    return values[0] if values else None


def _generate(
    args: argparse.Namespace,
    quality: str,
    pair: int,
    repetition: int,
    phase: str,
    *,
    extra_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    label = f"{phase}-pair{pair:03d}-{repetition:02d}-{quality}"
    fields = {
        "model": args.model,
        "prompt": args.prompt,
        "aspect_ratio": args.aspect_ratio,
        "width": args.width,
        "height": args.height,
        "num_frames": args.num_frames,
        "fps": args.fps,
        "num_inference_steps": args.steps,
        "seed": args.seed,
        "quality": quality,
        "generate_sound": str(args.generate_sound).lower(),
        "return_stage_metrics": "true",
    }
    if extra_params:
        fields["extra_params"] = json.dumps(extra_params, sort_keys=True, separators=(",", ":"))
    body, content_type = _multipart(fields)
    record: dict[str, Any] = {
        "label": label,
        "pair": pair,
        "repetition": repetition,
        "phase": phase,
        "quality": quality,
        "request": fields,
        "started_utc": _utc(),
        "temperatures_before": _temperatures(),
        "status": "intent",
    }
    start = time.perf_counter()
    job_id = None
    try:
        submit = urllib.request.Request(
            args.base_url.rstrip("/") + "/v1/videos", data=body, headers={"Content-Type": content_type}, method="POST"
        )
        submitted = _request_json(submit, args.request_timeout)
        job_id = submitted["id"]
        job_url = args.base_url.rstrip("/") + "/v1/videos/" + job_id
        deadline = time.perf_counter() + args.job_timeout
        while True:
            if time.perf_counter() >= deadline:
                raise TimeoutError(f"Video job {job_id} exceeded {args.job_timeout}s; not retrying")
            time.sleep(args.poll_interval)
            metadata = _request_json(urllib.request.Request(job_url), args.request_timeout)
            if metadata.get("status") in {"completed", "failed"}:
                break
        if metadata.get("status") != "completed":
            raise RuntimeError(f"Video job failed: {metadata}")
        with urllib.request.urlopen(job_url + "/content", timeout=args.request_timeout) as response:
            video = response.read()
        elapsed = time.perf_counter() - start
        path = args.output_dir / "videos" / f"{label}.mp4"
        path.write_bytes(video)
        cached = _one_metric(metadata, "cached_steps")
        completed = _one_metric(metadata, "completed_steps")
        record.update(
            status="success",
            job_id=job_id,
            response_metadata=metadata,
            latency_s=elapsed,
            stage_durations=metadata.get("stage_durations"),
            cached_steps=cached,
            completed_steps=completed,
            video_path=str(path.relative_to(args.output_dir)),
            video_sha256=hashlib.sha256(video).hexdigest(),
            temperatures_after=_temperatures(),
        )
        if quality == "high" and phase == "steady":
            if not isinstance(cached, int) or not isinstance(completed, int) or not 0 < cached < completed:
                raise RuntimeError(f"Expected 0 < cached_steps < completed_steps, got {cached}/{completed}")
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}", elapsed_s=time.perf_counter() - start)
    finally:
        if job_id is not None:
            try:
                delete = urllib.request.Request(job_url, method="DELETE")
                with urllib.request.urlopen(delete, timeout=args.request_timeout):
                    pass
            except Exception as error:
                record["cleanup_error"] = f"{type(error).__name__}: {error}"
    record["ended_utc"] = _utc()
    _write_json(args.output_dir / "requests" / f"{label}.json", record)
    print(f"{label}: {record['status']} latency={record.get('latency_s', record.get('elapsed_s'))}", flush=True)
    return record


def _video_quality(reference: Path, candidate: Path, ffmpeg: str) -> dict[str, float]:
    result = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-i",
            str(candidate),
            "-i",
            str(reference),
            "-lavfi",
            "[0:v][1:v]ssim;[0:v][1:v]psnr",
            "-an",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        timeout=600,
        check=True,
    )
    log = result.stderr
    ssim = re.search(r"SSIM[^\n]*All:([0-9.]+)", log)
    psnr = re.search(r"PSNR[^\n]*average:([0-9.]+|inf)", log)
    if not ssim or not psnr:
        raise RuntimeError(f"Could not parse ffmpeg quality metrics:\n{log[-4000:]}")
    return {"ssim": float(ssim[1]), "psnr_db": float("inf") if psnr[1] == "inf" else float(psnr[1])}


def run(args: argparse.Namespace) -> int:
    if args.pairs < 1:
        raise ValueError("--pairs must be positive")
    if (args.output_dir / "report.json").exists():
        raise ValueError("Use a fresh output directory")
    (args.output_dir / "requests").mkdir(parents=True)
    (args.output_dir / "videos").mkdir()
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    report: dict[str, Any] = {
        "status": "running",
        "started_utc": _utc(),
        "source_revision": revision,
        "source_dirty": bool(
            subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        ),
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "profiler_enabled": os.getenv("VLLM_TORCH_PROFILER_DIR") is not None,
        "measurement": "HTTP submit through complete MP4 download; sequential requests; no retries",
        "requests": [],
        "pairs": [],
    }
    _write_json(args.output_dir / "report.json", report)
    try:
        for quality in ("lossless", "high"):
            phase = "cold" if quality == "lossless" else "warmup"
            record = _generate(args, quality, -1, 0, phase)
            report["requests"].append(record)
            if record["status"] != "success":
                raise RuntimeError(f"Warmup failed: {record.get('error')}")
        for pair in range(args.pairs):
            order = ("lossless", "high") if pair % 2 == 0 else ("high", "lossless")
            pair_records = [
                _generate(args, quality, pair, repetition, "steady") for repetition, quality in enumerate(order)
            ]
            report["requests"].extend(pair_records)
            if any(record["status"] != "success" for record in pair_records):
                raise RuntimeError("Measured request failed; no generation was retried")
            by_quality = {record["quality"]: record for record in pair_records}
            baseline = args.output_dir / by_quality["lossless"]["video_path"]
            candidate = args.output_dir / by_quality["high"]["video_path"]
            quality_metrics = _video_quality(baseline, candidate, args.ffmpeg)
            quality_metrics.update(
                passed=quality_metrics["ssim"] >= args.min_ssim and quality_metrics["psnr_db"] >= args.min_psnr,
                min_ssim=args.min_ssim,
                min_psnr_db=args.min_psnr,
            )
            pair_result = {"pair": pair, "order": order, "quality": quality_metrics, "requests": {}}
            for quality, record in by_quality.items():
                pair_result["requests"][quality] = {
                    "label": record["label"],
                    "latency_s": record["latency_s"],
                    "cached_steps": record["cached_steps"],
                    "completed_steps": record["completed_steps"],
                    "stage_durations": record["stage_durations"],
                }
            pair_result["high_speedup"] = by_quality["lossless"]["latency_s"] / by_quality["high"]["latency_s"]
            report["pairs"].append(pair_result)
            _write_json(args.output_dir / "report.json", report)
            if not quality_metrics["passed"]:
                raise RuntimeError(f"Quality gate failed for pair {pair}: {quality_metrics}")
        passing = [pair for pair in report["pairs"] if pair["quality"]["passed"]]
        report["summary"] = {
            quality: {
                "median_latency_s": statistics.median(pair["requests"][quality]["latency_s"] for pair in passing),
            }
            for quality in ("lossless", "high")
        }
        report["summary"]["median_paired_speedup"] = statistics.median(pair["high_speedup"] for pair in passing)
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
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--min-ssim", type=float, default=0.95)
    parser.add_argument("--min-psnr", type=float, default=30.0)
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--job-timeout", type=float, default=7200.0)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
