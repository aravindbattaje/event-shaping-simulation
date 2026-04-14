#!/usr/bin/env python3
"""
Paper-quality plot: angular velocity tracking error and object center
deviation over time, across a velocity sweep.

Loads runs from one or more experiment directories, groups by |velocity|,
and plots mean ± std bands.

Usage:
    uv run python scripts/plot_paper_errors.py --experiments exp1 exp2 ...
    uv run python scripts/plot_paper_errors.py --experiments exp1 --save
    uv run python scripts/plot_paper_errors.py --experiments exp1 --per-velocity
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

SCRIPTS_DIR = Path(__file__).parent
EXPERIMENTS_DIR = SCRIPTS_DIR / "data" / "experiments"

# Publication-quality style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "lines.linewidth": 1.2,
})

# Color palette for velocity groups
VEL_COLORS = {
    0.5: "#1f77b4",
    1.0: "#ff7f0e",
    1.5: "#2ca02c",
    2.0: "#d62728",
    2.5: "#9467bd",
    3.0: "#8c564b",
}


@dataclass
class RunData:
    name: str
    experiment: str
    data: dict[str, np.ndarray]

    @property
    def velocity(self) -> float:
        return float(self.data["config_target_lateral_velocity"])

    @property
    def abs_velocity(self) -> float:
        return abs(self.velocity)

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
    def wz_error(self) -> np.ndarray:
        """Absolute angular velocity tracking error."""
        wz = self.data["angular_velocity"][:, 2]
        ref = self.data["reference_wz"]
        return np.abs(wz - ref)

    @property
    def obj_deviation(self) -> np.ndarray:
        """Absolute object center deviation from image center (pixels)."""
        obj_x = self.data["object_center_px"][:, 0]
        center = self.sensor_nx / 2.0
        return np.abs(obj_x - center)


def load_experiments(experiment_names: list[str]) -> list[RunData]:
    """Load runs from multiple experiment directories."""
    all_runs = []
    for name in experiment_names:
        exp_dir = EXPERIMENTS_DIR / name
        if not exp_dir.exists():
            print(f"WARNING: Experiment not found: {exp_dir}")
            continue
        for npz_path in sorted(exp_dir.rglob("run_*/run_log.npz")):
            run_name = npz_path.parent.name
            data = dict(np.load(npz_path, allow_pickle=True))
            all_runs.append(RunData(name=run_name, experiment=name, data=data))
    return all_runs


def smooth(signal: np.ndarray, window: int = 50) -> np.ndarray:
    """Causal moving average (no future leakage)."""
    if window <= 1:
        return signal
    kernel = np.ones(window) / window
    # Pad start to avoid edge effects
    padded = np.concatenate([np.full(window - 1, signal[0]), signal])
    return np.convolve(padded, kernel, mode="valid")


def group_by_abs_velocity(runs: list[RunData]) -> dict[float, list[RunData]]:
    """Group runs by |velocity|."""
    groups: dict[float, list[RunData]] = {}
    for run in runs:
        key = round(run.abs_velocity, 2)
        groups.setdefault(key, []).append(run)
    # Sort by velocity
    return dict(sorted(groups.items()))


def group_by_scene(runs: list[RunData]) -> dict[str, list[RunData]]:
    groups: dict[str, list[RunData]] = {}
    for run in runs:
        groups.setdefault(run.scene, []).append(run)
    return groups


def compute_band(
    signals: list[np.ndarray],
    smooth_window: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute mean and ±1σ bands from a list of signals.

    All signals must have the same length. Returns (mean, lower, upper).
    """
    # Truncate to shortest
    min_len = min(len(s) for s in signals)
    arr = np.array([smooth(s[:min_len], smooth_window) for s in signals])
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0)
    return mean, mean - std, mean + std


def plot_summary(
    runs: list[RunData],
    save_path: Path | None = None,
    smooth_window: int = 50,
    title: str | None = None,
) -> None:
    """Main paper plot: 2-panel figure with error bands grouped by |velocity|."""
    vel_groups = group_by_abs_velocity(runs)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)

    for abs_vel, group_runs in vel_groups.items():
        color = VEL_COLORS.get(abs_vel, "#333333")
        label = f"|v| = {abs_vel:.1f} m/s (n={len(group_runs)})"

        # Use shortest run length as reference
        min_len = min(len(r.time_s) for r in group_runs)
        time_s = group_runs[0].time_s[:min_len]

        # Angular velocity error
        wz_errors = [r.wz_error for r in group_runs]
        wz_mean, wz_lo, wz_hi = compute_band(wz_errors, smooth_window)
        ax1.plot(time_s, wz_mean, color=color, label=label)
        ax1.fill_between(time_s, wz_lo, wz_hi, color=color, alpha=0.15)

        # Object deviation
        obj_devs = [r.obj_deviation for r in group_runs]
        obj_mean, obj_lo, obj_hi = compute_band(obj_devs, smooth_window)
        ax2.plot(time_s, obj_mean, color=color, label=label)
        ax2.fill_between(time_s, obj_lo, obj_hi, color=color, alpha=0.15)

    ax1.set_ylabel("Angular velocity error\n$|\\omega_z - \\omega_{z,ref}|$ (rad/s)")
    ax1.legend(loc="upper right")
    ax1.set_ylim(bottom=0)

    ax2.set_ylabel("Object center deviation\n$|x - x_{center}|$ (px)")
    ax2.set_xlabel("Time (s)")
    ax2.legend(loc="upper right")
    ax2.set_ylim(bottom=0)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")


def plot_per_velocity(
    runs: list[RunData],
    save_dir: Path | None = None,
    smooth_window: int = 50,
) -> None:
    """One figure per |velocity|, showing individual runs and scene grouping."""
    vel_groups = group_by_abs_velocity(runs)

    for abs_vel, group_runs in vel_groups.items():
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
        fig.suptitle(
            f"|v| = {abs_vel:.1f} m/s ({len(group_runs)} runs)",
            fontsize=13, fontweight="bold",
        )

        scene_groups = group_by_scene(group_runs)
        colors = plt.cm.tab10(np.linspace(0, 1, max(len(scene_groups), 1)))

        for (scene, scene_runs), color in zip(scene_groups.items(), colors):
            short_scene = scene.replace("fixation_cube", "cube").replace("fixation_voronoi", "voronoi").replace("fixation_checkerboard", "checker").replace(".blend", "")
            for i, run in enumerate(scene_runs):
                t = run.time_s
                vel_sign = "+" if run.velocity >= 0 else "−"
                lbl = f"{short_scene} v={vel_sign}{abs_vel:.1f}" if i == 0 else None

                wz_err = smooth(run.wz_error, smooth_window)
                ax1.plot(t, wz_err, color=color, alpha=0.6, label=lbl)

                obj_dev = smooth(run.obj_deviation, smooth_window)
                ax2.plot(t, obj_dev, color=color, alpha=0.6, label=lbl)

        ax1.set_ylabel("Angular velocity error\n|ωz − ωz,ref| (rad/s)")
        ax1.legend(fontsize=7, loc="upper right")
        ax1.set_ylim(bottom=0)

        ax2.set_ylabel("Object center deviation\n|x − xcenter| (px)")
        ax2.set_xlabel("Time (s)")
        ax2.legend(fontsize=7, loc="upper right")
        ax2.set_ylim(bottom=0)

        for ax in (ax1, ax2):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        fig.tight_layout()

        if save_dir:
            fig_path = save_dir / f"error_vel_{abs_vel:.1f}.png"
            fig.savefig(fig_path)
            print(f"Saved: {fig_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paper-quality error evolution plots",
    )
    parser.add_argument(
        "--experiments", nargs="+", required=True,
        help="Experiment name(s) to load",
    )
    parser.add_argument("--save", action="store_true", help="Save figures")
    parser.add_argument(
        "--per-velocity", action="store_true",
        help="Also generate per-velocity detail plots",
    )
    parser.add_argument(
        "--smooth", type=int, default=50,
        help="Smoothing window size (default: 50)",
    )
    parser.add_argument(
        "--title", type=str, default=None,
        help="Figure title",
    )
    parser.add_argument(
        "--scene-filter", type=str, default=None,
        help="Only include runs from this scene (substring match)",
    )
    args = parser.parse_args()

    runs = load_experiments(args.experiments)
    if not runs:
        print("ERROR: No runs loaded")
        return

    # Optional scene filter
    if args.scene_filter:
        runs = [r for r in runs if args.scene_filter in r.scene]
        if not runs:
            print(f"ERROR: No runs match scene filter '{args.scene_filter}'")
            return

    print(f"Loaded {len(runs)} runs from {len(args.experiments)} experiment(s)")

    vel_groups = group_by_abs_velocity(runs)
    for vel, group in vel_groups.items():
        scenes = set(r.scene for r in group)
        print(f"  |v|={vel:.1f}: {len(group)} runs across {len(scenes)} scene(s)")

    # Main summary plot
    save_path = None
    if args.save:
        save_dir = EXPERIMENTS_DIR / args.experiments[0]
        save_path = save_dir / "paper_error_evolution.png"

    plot_summary(runs, save_path=save_path, smooth_window=args.smooth, title=args.title)

    # Per-velocity detail plots
    if args.per_velocity:
        save_dir = EXPERIMENTS_DIR / args.experiments[0] if args.save else None
        plot_per_velocity(runs, save_dir=save_dir, smooth_window=args.smooth)

    if not args.save:
        plt.show()


if __name__ == "__main__":
    main()
