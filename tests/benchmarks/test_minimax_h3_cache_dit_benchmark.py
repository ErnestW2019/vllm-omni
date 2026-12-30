# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Local contracts for the paired MiniMax-H3 Cache-DiT benchmark."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.diffusion import minimax_h3_cache_dit_benchmark as benchmark

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _args(output_dir: Path) -> SimpleNamespace:
    return SimpleNamespace(
        base_url="http://127.0.0.1:9098",
        model="MiniMax-H3",
        output_dir=output_dir,
        prompt="test",
        aspect_ratio="16:9",
        width=64,
        height=64,
        num_frames=9,
        fps=8,
        steps=4,
        seed=7,
        generate_sound=False,
        pairs=2,
        min_ssim=0.95,
        min_psnr=30.0,
        poll_interval=0.0,
        request_timeout=1.0,
        job_timeout=1.0,
        ffmpeg="ffmpeg",
    )


def _record(args, quality, pair, repetition, phase):
    latency = 10.0 if quality == "lossless" else 5.0 + pair
    return {
        "label": f"{phase}-{pair}-{repetition}-{quality}",
        "pair": pair,
        "repetition": repetition,
        "phase": phase,
        "quality": quality,
        "status": "success",
        "latency_s": latency,
        "cached_steps": 2 if quality == "high" and phase == "steady" else 0,
        "completed_steps": 4,
        "stage_durations": {"diffusion": latency},
        "video_path": f"videos/{quality}-{pair}-{phase}.mp4",
    }


def test_nested_cache_metrics_must_be_unambiguous():
    metadata = {"metrics": {"stages": [{"execution": {"diffusion": {"cached_steps": 2, "completed_steps": 4}}}]}}
    assert benchmark._one_metric(metadata, "cached_steps") == 2
    assert benchmark._one_metric(metadata, "completed_steps") == 4
    metadata["metrics"]["other"] = {"cached_steps": 3}
    with pytest.raises(RuntimeError, match="Ambiguous cached_steps"):
        benchmark._one_metric(metadata, "cached_steps")


def test_paired_run_alternates_ab_ba_and_reports_median(monkeypatch, tmp_path):
    args = _args(tmp_path / "evidence")
    calls = []

    def generate(args, quality, pair, repetition, phase):
        record = _record(args, quality, pair, repetition, phase)
        calls.append((phase, pair, quality))
        path = args.output_dir / record["video_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(quality.encode())
        return record

    monkeypatch.setattr(benchmark, "_generate", generate)
    monkeypatch.setattr(benchmark, "_temperatures", lambda: [])
    monkeypatch.setattr(
        benchmark,
        "_video_quality",
        lambda reference, candidate, ffmpeg: {"ssim": 0.99, "psnr_db": 35.0},
    )
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="revision\n"))

    assert benchmark.run(args) == 0
    assert calls[2:] == [
        ("steady", 0, "lossless"),
        ("steady", 0, "high"),
        ("steady", 1, "high"),
        ("steady", 1, "lossless"),
    ]
    report = json.loads((args.output_dir / "report.json").read_text())
    assert report["status"] == "completed"
    assert report["summary"]["median_paired_speedup"] == pytest.approx(11 / 6)
    assert all(pair["quality"]["passed"] for pair in report["pairs"])


def test_quality_gate_failure_is_not_a_successful_benchmark(monkeypatch, tmp_path):
    args = _args(tmp_path / "evidence")
    args.pairs = 1
    monkeypatch.setattr(benchmark, "_generate", _record)
    monkeypatch.setattr(benchmark, "_temperatures", lambda: [])
    monkeypatch.setattr(
        benchmark,
        "_video_quality",
        lambda reference, candidate, ffmpeg: {"ssim": 0.9, "psnr_db": 35.0},
    )
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="revision\n"))

    assert benchmark.run(args) == 1
    report = json.loads((args.output_dir / "report.json").read_text())
    assert report["status"] == "failed"
    assert "Quality gate failed" in report["error"]
    assert report["pairs"][0]["quality"]["passed"] is False


def test_generate_never_retries_and_rejects_missing_steady_cache(monkeypatch, tmp_path):
    args = _args(tmp_path)
    (tmp_path / "requests").mkdir()
    (tmp_path / "videos").mkdir()
    monkeypatch.setattr(benchmark, "_temperatures", lambda: [])
    request = Mock(side_effect=RuntimeError("service unavailable"))
    monkeypatch.setattr(benchmark, "_request_json", request)

    failed = benchmark._generate(args, "high", 0, 0, "steady")
    assert failed["status"] == "failed"
    assert request.call_count == 1

    metadata = {
        "id": "job",
        "status": "completed",
        "metrics": {"cached_steps": 0, "completed_steps": 4},
    }
    monkeypatch.setattr(benchmark, "_request_json", Mock(return_value=metadata))
    monkeypatch.setattr(
        benchmark.urllib.request,
        "urlopen",
        Mock(
            return_value=Mock(
                __enter__=Mock(return_value=Mock(read=Mock(return_value=b"mp4"))), __exit__=Mock(return_value=False)
            )
        ),
    )
    no_hits = benchmark._generate(args, "high", 0, 0, "steady")
    assert no_hits["status"] == "failed"
    assert "0 < cached_steps < completed_steps" in no_hits["error"]


def test_generate_serializes_request_scoped_extra_params(monkeypatch, tmp_path):
    args = _args(tmp_path)
    (tmp_path / "requests").mkdir()
    (tmp_path / "videos").mkdir()
    monkeypatch.setattr(benchmark, "_temperatures", lambda: [])
    monkeypatch.setattr(
        benchmark,
        "_request_json",
        Mock(
            side_effect=[
                {"id": "job"},
                {"status": "completed", "metrics": {"cached_steps": 2, "completed_steps": 4}},
            ]
        ),
    )
    monkeypatch.setattr(
        benchmark.urllib.request,
        "urlopen",
        Mock(
            return_value=Mock(
                __enter__=Mock(return_value=Mock(read=Mock(return_value=b"mp4"))),
                __exit__=Mock(return_value=False),
            )
        ),
    )
    extra_params = {"cache_dit_config": {"residual_diff_threshold": 0.08, "max_warmup_steps": 2}}
    record = benchmark._generate(args, "high", 0, 0, "steady", extra_params=extra_params)

    assert record["status"] == "success"
    assert record["request"]["aspect_ratio"] == "16:9"
    assert record["request"]["extra_params"] == (
        '{"cache_dit_config":{"max_warmup_steps":2,"residual_diff_threshold":0.08}}'
    )
    saved = json.loads((tmp_path / "requests" / record["label"]).with_suffix(".json").read_text())
    assert saved["request"]["extra_params"] == record["request"]["extra_params"]


def test_ffmpeg_quality_and_npu_temperature_parsers(monkeypatch):
    completed = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stderr="[SSIM] All:0.987654 (16.2)\n[PSNR] average:34.5 min:30.0 max:inf\n",
    )
    monkeypatch.setattr(benchmark.subprocess, "run", Mock(return_value=completed))
    assert benchmark._video_quality(Path("reference.mp4"), Path("candidate.mp4"), "ffmpeg") == {
        "ssim": 0.987654,
        "psnr_db": 34.5,
    }

    npu_smi = """| 0      | Ascend950PR      | OK            | 195.5       53                0 / 0 |
|        |                  | 0000:81:00.0  | 0           0 / 0          4832 / 86016 |
"""
    monkeypatch.setattr(benchmark.subprocess, "run", Mock(return_value=SimpleNamespace(stdout=npu_smi)))
    assert benchmark._temperatures() == [
        {"npu": 0, "name": "Ascend950PR", "health": "OK", "power_w": 195.5, "temperature_c": 53}
    ]
