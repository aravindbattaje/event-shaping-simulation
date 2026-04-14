#!/usr/bin/env python3
"""
Plot results from fixation controller experiments.

Loads all run_NNN/run_log.npz files from an experiment directory and
produces diagnostic plots grouped by scene.

Usage:
    uv run python scripts/plot_experiment.py --experiment velocity_sweep
    uv run python scripts/plot_experiment.py --experiment velocity_sweep --save
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPTS_DIR = Path(__file__).parent
EXPERIMENTS_DIR = SCRIPTS_DIR / "data" / "experiments"


@dataclass
class RunData:
    """Loaded data from a single run."""
    name: str
    data: dict[str, np.ndarray]

    @property
    def velocity(self) -> float:
        return float(self.data["config_target_lateral_velocity"])

    @property
    def velocity_mode(self) -> str:
        if "config_velocity_mode" in self.data:
            return str(self.data["config_velocity_mode"])
        return "constant"

    @property
    def scene(self) -> str:
        return str(self.data["config_scene_name"])

    @property
    def time_s(self) -> np.ndarray:
        return self.data["time_us"] / 1e6

    @property
    def sensor_nx(self) -> int:
        return int(self.data["config_sensor_nx"])

    @property
    def sensor_ny(self) -> int:
        return int(self.data["config_sensor_ny"])

    @property
    def centroid_kp(self) -> float:
        return float(self.data.get("config_centroid_centering_gain", 0.0))

    @property
    def damping(self) -> float:
        return float(self.data.get("config_angular_damping", 0.5))

    @property
    def label(self) -> str:
        """Run label incorporating varying parameters."""
        parts = []
        mode = self.velocity_mode
        if mode == "constant":
            parts.append(f"v={self.velocity:+.0f}")
        elif mode == "sinusoidal":
            amp = float(self.data.get("config_velocity_amplitude", 5.0))
            parts.append(f"sin A={amp:.0f}")
        elif mode == "clipped_sinusoidal":
            amp = float(self.data.get("config_velocity_amplitude", 5.0))
            parts.append(f"clip A={amp:.0f}")
        kp = self.centroid_kp
        if kp > 0:
            parts.append(f"kp={kp}")
        b = self.damping
        if b != 0.5:
            parts.append(f"b={b}")
        return ", ".join(parts) if parts else self.name

    @property
    def sharpness_function(self) -> str:
        if "config_sharpness_function_type" in self.data:
            return str(self.data["config_sharpness_function_type"])
        return "image_area"


def load_experiment(experiment_dir: Path) -> list[RunData]:
    """Load all runs from an experiment directory."""
    runs = []
    for npz_path in sorted(experiment_dir.rglob("run_*/run_log.npz")):
        run_name = npz_path.parent.name
        data = dict(np.load(npz_path, allow_pickle=True))
        runs.append(RunData(name=run_name, data=data))
    return runs


def group_by_scene(runs: list[RunData]) -> dict[str, list[RunData]]:
    """Group runs by scene name, sorted by velocity within each group."""
    groups: dict[str, list[RunData]] = {}
    for run in runs:
        groups.setdefault(run.scene, []).append(run)
    for scene_runs in groups.values():
        scene_runs.sort(key=lambda r: r.velocity)
    return groups


def plot_target_velocity(ax: plt.Axes, runs: list[RunData], scene: str) -> None:
    """Plot commanded lateral velocity over time."""
    for run in runs:
        t = run.time_s
        if "target_vx" in run.data:
            vx = run.data["target_vx"]
        else:
            # Old runs without per-step target_vx: constant
            vx = np.full_like(t, run.velocity)
        ax.plot(t, vx, label=run.label, alpha=0.8)

    ax.set_ylabel("Target vx (m/s)")
    ax.set_title(f"Commanded Velocity — {scene}")
    ax.legend(fontsize=7, ncol=2)
    ax.axhline(0, color="k", linestyle="-", linewidth=0.5, alpha=0.3)


def plot_object_center_drift(ax: plt.Axes, runs: list[RunData], scene: str) -> None:
    """Plot object center x pixel coordinate over time."""
    for run in runs:
        obj = run.data["object_center_px"]
        t = run.time_s
        ax.plot(t, obj[:, 0], label=run.label, alpha=0.8)

    # Image center reference line
    nx = runs[0].sensor_nx
    ax.axhline(nx / 2, color="k", linestyle="--", linewidth=0.8, label="image center")

    ax.set_ylabel("Object x (px)")
    ax.set_title(f"Object Center Drift — {scene}")
    ax.legend(fontsize=7, ncol=2)


def plot_angular_velocity_tracking(ax: plt.Axes, runs: list[RunData], scene: str) -> None:
    """Plot actual vs reference angular velocity."""
    for run in runs:
        t = run.time_s
        wz = run.data["angular_velocity"][:, 2]
        ref = run.data["reference_wz"]
        label = run.label
        line, = ax.plot(t, wz, alpha=0.8, label=f"{label} actual")
        ax.plot(t, ref, linestyle="--", color=line.get_color(), alpha=0.4, label=f"{label} ref")

    ax.set_ylabel("Angular velocity wz (rad/s)")
    ax.set_title(f"Angular Velocity Tracking — {scene}")
    ax.legend(fontsize=6, ncol=2)


def plot_loss(ax: plt.Axes, runs: list[RunData], scene: str) -> None:
    """Plot IWE sharpness loss over time (absolute value for log scale)."""
    for run in runs:
        t = run.time_s
        loss = run.data["loss"]
        ax.plot(t, np.abs(loss), label=run.label, alpha=0.8)

    # Determine loss type for label
    loss_type = runs[0].sharpness_function
    ax.set_ylabel(f"|Loss| ({loss_type})")
    ax.set_xlabel("Time (s)")
    ax.set_title(f"Sharpness Loss — {scene}")
    ax.legend(fontsize=7, ncol=2)
    ax.set_yscale("log")


def plot_scene(runs: list[RunData], scene: str, save_dir: Path | None = None) -> None:
    """Create all plots for a single scene."""
    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
    fig.suptitle(scene, fontsize=14, fontweight="bold")

    plot_target_velocity(axes[0], runs, scene)
    plot_object_center_drift(axes[1], runs, scene)
    plot_angular_velocity_tracking(axes[2], runs, scene)
    plot_loss(axes[3], runs, scene)

    fig.tight_layout()

    if save_dir is not None:
        safe_name = scene.replace(".blend", "").replace(" ", "_")
        fig_path = save_dir / f"{safe_name}.png"
        fig.savefig(fig_path, dpi=150)
        print(f"Saved: {fig_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot fixation controller experiment results")
    parser.add_argument("--experiment", required=True, help="Experiment name")
    parser.add_argument("--save", action="store_true", help="Save figures to experiment directory")
    args = parser.parse_args()

    experiment_dir = EXPERIMENTS_DIR / args.experiment
    if not experiment_dir.exists():
        print(f"ERROR: Experiment not found: {experiment_dir}")
        return

    runs = load_experiment(experiment_dir)
    if not runs:
        print(f"ERROR: No runs found in {experiment_dir}")
        return

    print(f"Loaded {len(runs)} runs from '{args.experiment}'")

    groups = group_by_scene(runs)
    save_dir = experiment_dir if args.save else None

    for scene, scene_runs in groups.items():
        labels = [r.label for r in scene_runs]
        print(f"  {scene}: {len(scene_runs)} runs, {labels}")
        plot_scene(scene_runs, scene, save_dir)

    if not args.save:
        plt.show()


if __name__ == "__main__":
    main()
