#!/usr/bin/env python3
"""
Plot divergence experiment results.

Loads run logs from an experiment directory and generates plots comparing
actual trajectories against theoretical constant-divergence profiles.

Usage:
    uv run python scripts/plot_divergence_experiment.py --experiment div_sweep
    uv run python scripts/plot_divergence_experiment.py --experiment div_sweep --save
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPTS_DIR = Path(__file__).parent
EXPERIMENTS_DIR = SCRIPTS_DIR / "data" / "experiments"


def load_runs(experiment_name: str) -> list[dict]:
    """Load all run logs from an experiment directory."""
    exp_dir = EXPERIMENTS_DIR / experiment_name
    if not exp_dir.exists():
        print(f"ERROR: Experiment directory not found: {exp_dir}")
        sys.exit(1)

    runs = []
    for run_dir in sorted(exp_dir.iterdir()):
        if not run_dir.is_dir() or not run_dir.name.startswith("run_"):
            continue
        log_path = run_dir / "run_log.npz"
        if not log_path.exists():
            continue

        log = np.load(log_path, allow_pickle=True)
        data = {k: log[k] for k in log.files}

        # Extract key config values
        D_star = float(data.get("config_target_divergence", -1.0))
        scene = str(data.get("config_scene_name", ""))

        runs.append({
            "data": data,
            "D_star": D_star,
            "scene": scene,
            "run_dir": run_dir.name,
        })

    return runs


def plot_experiment(runs: list[dict], save_path: str | None = None) -> None:
    """Plot distance, velocity, and divergence for all runs."""
    if not runs:
        print("No runs to plot!")
        return

    # Group by D*
    D_values = sorted(set(r["D_star"] for r in runs))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(D_values), 1)))

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    ax_dist, ax_vel, ax_div = axes

    for run in runs:
        data = run["data"]
        D_star = run["D_star"]
        scene = run["scene"]
        color_idx = D_values.index(D_star)
        color = colors[color_idx]

        t = data["time_us"] / 1e6
        d = data["distance_to_surface"]
        v = data["approach_velocity"]
        D = data["measured_divergence"]

        label = f"D*={D_star}, {Path(scene).stem}" if scene else f"D*={D_star}"

        # Plot actual data
        ax_dist.plot(t, d, color=color, alpha=0.8, label=label)
        ax_vel.plot(t, v, color=color, alpha=0.8, label=label)
        ax_div.plot(t, D, color=color, alpha=0.8, label=label)

        # Plot theoretical profiles
        Z0 = d[0]
        k = abs(D_star)
        d_theory = Z0 * np.exp(-k * t)
        v_theory = -k * Z0 * np.exp(-k * t)

        ax_dist.plot(t, d_theory, "--", color=color, alpha=0.4, linewidth=1)
        ax_vel.plot(t, v_theory, "--", color=color, alpha=0.4, linewidth=1)

    # Target divergence lines
    for D_star in D_values:
        ax_div.axhline(D_star, color="gray", linestyle=":", alpha=0.5)

    ax_dist.set_ylabel("Distance to surface (m)")
    ax_dist.set_title("Distance (solid=actual, dashed=theory)")
    ax_dist.legend(fontsize=8)
    ax_dist.grid(True, alpha=0.3)

    ax_vel.set_ylabel("Approach velocity v_Z (m/s)")
    ax_vel.set_title("Velocity (solid=actual, dashed=theory)")
    ax_vel.grid(True, alpha=0.3)

    ax_div.set_ylabel("Measured divergence D (s⁻¹)")
    ax_div.set_xlabel("Time (s)")
    ax_div.set_title("Divergence (dotted=target)")
    ax_div.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    else:
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot divergence experiment results")
    parser.add_argument("--experiment", required=True, help="Experiment name")
    parser.add_argument("--save", action="store_true", help="Save plot instead of showing")
    args = parser.parse_args()

    runs = load_runs(args.experiment)
    print(f"Loaded {len(runs)} runs from '{args.experiment}'")
    for r in runs:
        print(f"  {r['run_dir']}: D*={r['D_star']}, scene={r['scene']}")

    save_path = None
    if args.save:
        save_path = str(EXPERIMENTS_DIR / args.experiment / "divergence_results.png")

    plot_experiment(runs, save_path)


if __name__ == "__main__":
    main()
