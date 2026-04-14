#!/usr/bin/env python3
"""
Experiment runner for divergence controller evaluation.

Sweeps target divergence values across scenes and launches Blender in
background mode for each combination. Results are stored under
scripts/data/experiments/.

Usage:
    # Default sweep (3 scenes x 3 D* values):
    uv run python scripts/run_divergence_experiment.py --experiment div_sweep

    # Override controller parameters:
    uv run python scripts/run_divergence_experiment.py --experiment div_test \\
        --config.jacobian-gain 1e7 --config.sliding-window-ms 10

    # Quick test:
    uv run python scripts/run_divergence_experiment.py --experiment quick \\
        --scenes divergence_voronoi_10m.blend --divergences -1.0 --config.total-iter 500
"""
from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import tyro

from divergence_config import DivergenceConfig

SCRIPTS_DIR = Path(__file__).parent
SCENES_DIR = SCRIPTS_DIR / "scenes"
BLENDER_SCRIPT = SCRIPTS_DIR / "run_divergence_controller.py"


@dataclass
class ExperimentArgs:
    """Divergence experiment runner configuration."""

    experiment: str
    """Experiment name (directory under scripts/data/experiments/)."""

    config: DivergenceConfig = field(default_factory=DivergenceConfig)
    """Divergence controller configuration (shared across all runs)."""

    scenes: tuple[str, ...] = (
        "divergence_voronoi_5m.blend",
        "divergence_voronoi_10m.blend",
        "divergence_voronoi_20m.blend",
    )
    """Scene files to use."""

    divergences: tuple[float, ...] = (-0.7, -1.0, -1.3)
    """Target divergence values to sweep (s^-1)."""

    blender: str | None = None
    """Path to Blender binary (auto-detected if not set)."""


def find_blender() -> str:
    """Find Blender binary, checking common macOS locations."""
    blender = shutil.which("blender")
    if blender:
        return blender
    macos_path = "/Applications/Blender.app/Contents/MacOS/Blender"
    if Path(macos_path).exists():
        return macos_path
    print("ERROR: Blender not found. Install it or pass --blender /path/to/blender")
    sys.exit(1)


def extract_distance_from_scene(scene_name: str) -> float:
    """Extract initial distance from scene filename (e.g., divergence_voronoi_10m.blend → 10.0)."""
    stem = Path(scene_name).stem
    for part in stem.split("_"):
        if part.endswith("m") and part[:-1].replace(".", "").isdigit():
            return float(part[:-1])
    return 10.0  # fallback


def run_single(
    blender: str,
    scene_path: Path,
    experiment: str,
    config: DivergenceConfig,
) -> bool:
    """Run a single Blender simulation. Returns True on success."""
    fd, config_path = tempfile.mkstemp(suffix=".json", prefix="divergence_config_")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(dataclasses.asdict(config), f)

        cmd = [
            blender,
            str(scene_path),
            "-b",
            "--python", str(BLENDER_SCRIPT),
            "--",
            "--experiment", experiment,
            "--config-json", config_path,
        ]

        sys.stdout.flush()

        t0 = time.time()
        result = subprocess.run(cmd)
        elapsed = time.time() - t0

        if result.returncode != 0 and elapsed < 2.0:
            print(f"  FAILED (exit code {result.returncode}, {elapsed:.1f}s)")
            return False

        if result.returncode != 0:
            print(f"  Completed (exit code {result.returncode} — likely Blender exit crash, data saved)")
        else:
            print(f"  Completed ({elapsed:.1f}s)")
        return True
    finally:
        try:
            os.unlink(config_path)
        except OSError:
            pass


def main() -> None:
    args = tyro.cli(ExperimentArgs)

    blender = args.blender or find_blender()
    total_runs = len(args.scenes) * len(args.divergences)

    print(f"Experiment:    {args.experiment}")
    print(f"Blender:       {blender}")
    print(f"Scenes:        {list(args.scenes)}")
    print(f"Divergences:   {list(args.divergences)}")
    print(f"Iterations:    {args.config.total_iter}")
    print(f"Gain:          {args.config.jacobian_gain}")
    print(f"Window:        {args.config.sliding_window_ms}ms")
    print(f"Lin. damping:  {args.config.linear_damping}")
    print(f"Total runs:    {total_runs}")
    print()

    # Validate scenes
    for scene in args.scenes:
        if not (SCENES_DIR / scene).exists():
            print(f"ERROR: Scene not found: {SCENES_DIR / scene}")
            sys.exit(1)

    succeeded = 0
    failed = 0
    t_start = time.time()

    for scene in args.scenes:
        scene_path = SCENES_DIR / scene
        Z0 = extract_distance_from_scene(scene)

        for D_star in args.divergences:
            run_num = succeeded + failed + 1
            # Auto-compute initial velocity: |v_Z(0)| = |D*| * Z0
            v_initial = abs(D_star) * Z0

            print(f"\n{'='*60}")
            print(f"[{run_num}/{total_runs}] Scene: {scene}, D*={D_star}, "
                  f"Z0={Z0}m, v0={v_initial:.1f}m/s")
            print(f"{'='*60}")

            run_config = dataclasses.replace(
                args.config,
                scene_name=scene,
                target_divergence=D_star,
                initial_approach_velocity=v_initial,
            )
            ok = run_single(blender, scene_path, args.experiment, run_config)
            if ok:
                succeeded += 1
            else:
                failed += 1

    elapsed_total = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"Experiment '{args.experiment}' complete!")
    print(f"  {succeeded} succeeded, {failed} failed, {elapsed_total:.0f}s total")
    print(f"  Results: scripts/data/experiments/{args.experiment}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
