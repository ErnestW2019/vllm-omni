# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.diffusion import minimax_h3_cache_dit_search as search

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _args(output_dir: Path) -> Namespace:
    return Namespace(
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
        repetitions=2,
        thresholds=[0.04],
        warmup_steps=[2],
        max_continuous_cached_steps=[1],
        min_ssim=0.95,
        min_psnr=30.0,
        poll_interval=0.0,
        request_timeout=1.0,
        job_timeout=1.0,
        ffmpeg="ffmpeg",
    )


def test_search_pairs_each_candidate_and_recommends_quality_passing_config(monkeypatch, tmp_path):
    args = _args(tmp_path / "evidence")
    calls = []

    def generate(args, quality, pair, repetition, phase, *, extra_params=None):
        calls.append((phase, pair, quality, extra_params))
        label = f"{phase}-{pair}-{repetition}-{quality}"
        path = args.output_dir / "videos" / f"{label}.mp4"
        path.write_bytes(quality.encode())
        return {
            "label": label,
            "status": "success",
            "quality": quality,
            "latency_s": 10.0 if quality == "lossless" else 5.0,
            "cached_steps": 2 if quality == "high" and phase == "steady" else 0,
            "completed_steps": 4,
            "stage_durations": {"diffusion": 5.0},
            "video_path": str(path.relative_to(args.output_dir)),
        }

    monkeypatch.setattr(search, "_generate", generate)
    monkeypatch.setattr(search, "_video_quality", lambda *_args: {"ssim": 0.99, "psnr_db": 35.0})
    monkeypatch.setattr(search.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="revision\n"))

    assert search.run(args) == 0
    assert [(phase, pair, quality) for phase, pair, quality, _ in calls[2:]] == [
        ("steady", 0, "lossless"),
        ("steady", 0, "high"),
        ("steady", 1, "high"),
        ("steady", 1, "lossless"),
    ]
    expected = {"cache_dit_config": args_thresholds()}
    assert calls[1][3] == expected
    assert calls[2][3] is None
    assert calls[3][3] == expected
    report = json.loads((args.output_dir / "report.json").read_text())
    assert report["status"] == "completed"
    assert report["recommendation"]["extra_params"] == expected
    assert report["candidates"][0]["summary"]["median_paired_speedup"] == pytest.approx(2.0)


def args_thresholds():
    return {
        "max_warmup_steps": 2,
        "residual_diff_threshold": 0.04,
        "max_continuous_cached_steps": 1,
    }


def _run_rejected_candidate(monkeypatch, tmp_path, *, cached_steps, quality_metrics):
    args = _args(tmp_path / "evidence")
    args.repetitions = 1

    def generate(args, quality, pair, repetition, phase, *, extra_params=None):
        label = f"{phase}-{pair}-{repetition}-{quality}"
        path = args.output_dir / "videos" / f"{label}.mp4"
        path.write_bytes(quality.encode())
        return {
            "label": label,
            "status": "success",
            "quality": quality,
            "latency_s": 10.0 if quality == "lossless" else 5.0,
            "cached_steps": cached_steps if quality == "high" and phase == "steady" else 0,
            "completed_steps": 4,
            "stage_durations": {"diffusion": 5.0},
            "video_path": str(path.relative_to(args.output_dir)),
        }

    monkeypatch.setattr(search, "_generate", generate)
    monkeypatch.setattr(search, "_video_quality", lambda *_args: quality_metrics)
    monkeypatch.setattr(search.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="revision\n"))
    assert search.run(args) == 0
    return json.loads((args.output_dir / "report.json").read_text())


def test_search_rejects_quality_failure(monkeypatch, tmp_path):
    report = _run_rejected_candidate(
        monkeypatch,
        tmp_path,
        cached_steps=2,
        quality_metrics={"ssim": 0.9, "psnr_db": 35.0},
    )
    assert report["recommendation"] is None
    assert report["candidates"][0]["status"] == "quality_rejected"
    assert report["candidates"][0]["summary"]["quality_passed_pairs"] == 0


def test_search_rejects_candidate_without_real_cache_hits(monkeypatch, tmp_path):
    report = _run_rejected_candidate(
        monkeypatch,
        tmp_path,
        cached_steps=0,
        quality_metrics={"ssim": 0.99, "psnr_db": 35.0},
    )
    assert report["recommendation"] is None
    assert report["candidates"][0]["status"] == "cache_rejected"
    assert report["candidates"][0]["summary"]["cache_hitting_pairs"] == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("steps", 0),
        ("repetitions", 0),
        ("thresholds", []),
        ("thresholds", [0.0]),
        ("thresholds", [float("nan")]),
        ("thresholds", [float("inf")]),
        ("warmup_steps", [5]),
        ("max_continuous_cached_steps", [0]),
    ],
)
def test_search_rejects_invalid_grid_before_creating_output(tmp_path, field, value):
    args = _args(tmp_path / "evidence")
    setattr(args, field, value)
    with pytest.raises(ValueError):
        search.run(args)
    assert not args.output_dir.exists()
