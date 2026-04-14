"""
Fixation control using Active Contrast Maximization (A-CMAX).

Implements visual fixation by computing angular velocity compensation
from event camera data using the Image Warped Events (IWE) framework.

The camera moves laterally while a control loop adjusts angular velocity
to keep a target object stationary in the image plane.

Uses Blender's modal operator pattern to keep the UI responsive during
simulation. You can pan/zoom the 3D view, and press ESC to cancel early.

Coordinate System Note:
    - Blender/CameraDynamics: Y-forward, Z-up
    - Control loop (IWE): Y and Z flipped
    - Yaw rotation in IWE (about Y) maps to rotation about Z in Blender

Usage:
    blender scripts/scenes/fixation_cube.blend --python scripts/run_fixation_controller.py

    # Background mode with config overrides:
    blender scripts/scenes/fixation_cube.blend -b --python scripts/run_fixation_controller.py -- \\
        --experiment my_experiment --config.target-lateral-velocity -10.0 --config.angular-damping 2.5
"""

from __future__ import annotations

# ---------------------------------------------------------------------------- #
# Blender Python Path Setup (awkward but necessary)
#
# Blender's embedded Python doesn't process .pth files or standard startup
# mechanisms, so we must manually bootstrap the path to find project packages.
# ---------------------------------------------------------------------------- #
import os
import sys

_scripts_dir = os.path.dirname(os.path.abspath(__file__))
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)

import _setup_paths  # noqa: F401 (configures remaining paths)
# ---------------------------------------------------------------------------- #

import dataclasses
import json
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime

import bpy  # pylance: disable=import-error
from bpy_extras.object_utils import world_to_camera_view
import cv2
import numpy as np
import torch
import tyro
from scipy.signal import iirfilter, sosfilt

from iebcs_dvs.event_buffer import EventBuffer
from iebcs_dvs.dvs_sensor_blender import Blender_DvsSensor
from iebcs_dvs.event_display import EventDisplay

from image_warped_events import ImageWarpedEventsEvaluator

from camera_dynamics import CameraDynamics
from fixation_config import FixationConfig

_EXPERIMENTS_DIR = os.path.join(_scripts_dir, "data", "experiments")


@dataclass
class ControllerArgs:
    """Fixation controller CLI arguments."""

    config: FixationConfig = field(default_factory=FixationConfig)
    """Controller configuration."""

    experiment: str | None = None
    """Experiment name (default: auto-generated timestamp)."""

    config_json: str | None = None
    """Path to JSON config file (used as base; --config.* flags override individual fields)."""


def parse_args() -> tuple[str | None, FixationConfig]:
    """Parse CLI args passed after Blender's '--' separator.

    If --config-json is provided, it sets the base defaults for the config.
    Any --config.* CLI flags then override individual fields on top of those
    defaults (rather than being silently discarded).

    Returns:
        (experiment_name or None, resolved FixationConfig)
    """
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []

    # Pre-scan for --config-json so we can load it as base defaults before
    # tyro parses the rest.  This lets --config.* flags override individual
    # fields from the JSON rather than being silently replaced.
    default = ControllerArgs()
    for i, arg in enumerate(argv):
        if arg == "--config-json" and i + 1 < len(argv):
            with open(argv[i + 1]) as f:
                raw = json.load(f)
                # Strip _-prefixed keys (used for comments in config files)
                cfg = {k: v for k, v in raw.items() if not k.startswith("_")}
                default = dataclasses.replace(default, config=FixationConfig(**cfg))
            break

    args = tyro.cli(ControllerArgs, args=argv, default=default)
    return args.experiment, args.config


def setup_experiment_dir(
    experiment_name: str, config: FixationConfig | None = None
) -> str:
    """Create experiment directory structure and return path for this run's log.

    Directory layout:
        scripts/data/experiments/{experiment_name}/
            meta.json         # git hash, creation time (written once)
            run_000/
                config.json   # full fixation config for this run
                run_log.npz
            run_001/
                config.json
                run_log.npz
            ...

    Returns:
        Path to run_log.npz for this run.
    """
    experiment_dir = os.path.join(_EXPERIMENTS_DIR, experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)

    # Write meta.json on first run (experiment-level metadata only)
    meta_path = os.path.join(experiment_dir, "meta.json")
    if not os.path.exists(meta_path):
        git_hash = ""
        git_dirty = False
        try:
            git_hash = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=_scripts_dir,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            git_dirty = bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"],
                    cwd=_scripts_dir,
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass

        meta = {
            "name": experiment_name,
            "git_hash": git_hash,
            "git_dirty": git_dirty,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"Created experiment: {experiment_dir}")

    # Find next run number
    existing = [
        d
        for d in os.listdir(experiment_dir)
        if os.path.isdir(os.path.join(experiment_dir, d)) and d.startswith("run_")
    ]
    next_num = 0
    if existing:
        nums = [
            int(d.split("_", 1)[1]) for d in existing if d.split("_", 1)[1].isdigit()
        ]
        if nums:
            next_num = max(nums) + 1

    run_dir = os.path.join(experiment_dir, f"run_{next_num:03d}")
    os.makedirs(run_dir)

    # Write per-run config
    if config is not None:
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(dataclasses.asdict(config), f, indent=2)

    output_path = os.path.join(run_dir, "run_log.npz")
    print(f"Run directory: {run_dir}")
    return output_path


class FixationControllerState:
    """Holds fixation controller state, separate from the Blender operator."""

    def __init__(
        self,
        config: FixationConfig | None = None,
        headless: bool = False,
        output_path: str | None = None,
    ) -> None:
        self.config = config if config is not None else FixationConfig()
        self.headless = headless
        self.output_path = output_path
        self.scene = bpy.context.scene

        self.DT_US = self.config.dt_us
        self.TOTAL_ITER = self.config.total_iter
        self.SLIDING_WINDOW_US = self.config.sliding_window_ms * 1000
        self.MIN_EVENTS_FOR_COMPENSATION = self.config.min_events_for_compensation
        self.SKIP_COMPENSATION_FIRST_ITERS = 0
        self.JACOBIAN_GAIN = self.config.jacobian_gain
        self.JACOBIAN_ITERATIONS = self.config.jacobian_iterations
        self.JACOBIAN_LR = self.config.jacobian_lr
        self.NORMALIZE_JACOBIAN_BY_EVENTS = self.config.normalize_jacobian_by_events
        self.MIN_EVENTS_FOR_NORMALIZATION = self.config.min_events_for_normalization
        self.CENTROID_CENTERING_GAIN = self.config.centroid_centering_gain
        self.SHARPNESS_FUNCTION_TYPE = self.config.sharpness_function_type
        # Loss functions where lower = sharper (gradient descent = sharpness maximization)
        _descent_losses = {"image_area", "variance", "poisson"}
        # Loss functions where higher = sharper (need gradient ascent)
        # Check base function name (strip -weighted or other suffixes)
        _base_fn = self.SHARPNESS_FUNCTION_TYPE.split("-")[0]
        self.BASE_SIGN = -1 if _base_fn in _descent_losses else 1

        # Replace the default camera with a DVS sensor
        if "Camera" in bpy.data.objects:
            def_cam = bpy.data.objects["Camera"]
            self.dvs_cam = Blender_DvsSensor("EventCamera")
            self.dvs_cam.set_position(def_cam.location)
            self.dvs_cam.set_angle(def_cam.rotation_euler)

            # Initialize the DVS sensor
            self.dvs_cam.set_sensor(
                nx=self.config.sensor_nx,
                ny=self.config.sensor_ny,
                pp=self.config.sensor_pixel_pitch,
            )
            self.dvs_cam.set_dvs_sensor(
                th_pos=self.config.dvs_th_pos,
                th_neg=self.config.dvs_th_neg,
                th_n=0.0,
                lat=0,
                tau=self.config.dvs_tau_us,
                jit=0,
                bgn=0.0001,  # bgn not used anyway
            )
            self.dvs_cam.init_tension()
            self.dvs_cam.use_symmetric_tau = self.config.use_symmetric_tau
            self.dvs_cam.set_sensor_optics(self.config.sensor_focal)
            self.scene.camera = self.dvs_cam.cam

            bpy.data.objects.remove(def_cam)
            self.scene.collection.objects.link(self.dvs_cam.cam)
        else:
            print("A default camera needs to exist in the scene!")
            print("Exiting...")
            raise RuntimeError("Default camera missing")

        self.camera_intrinsics_matrix = torch.tensor(
            [
                [
                    self.dvs_cam.focal / self.dvs_cam.pixel_pitch,
                    0,
                    self.dvs_cam.def_x / 2,
                ],
                [
                    0,
                    self.dvs_cam.focal / self.dvs_cam.pixel_pitch,
                    self.dvs_cam.def_y / 2,
                ],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        self.camera_intrinsics_matrix_inv = torch.inverse(self.camera_intrinsics_matrix)

        self.USE_POLARITY = self.config.use_polarity
        self.LOWPASS_CUTOFF_HZ = self.config.lowpass_cutoff_hz
        self.USE_LOWPASS_FILTER = self.config.use_lowpass_filter

        iwe_sigma = self.config.iwe_gaussian_sigma
        self.iwe_warper = ImageWarpedEventsEvaluator(
            self.camera_intrinsics_matrix,
            self.camera_intrinsics_matrix_inv,
            img_size=(self.dvs_cam.def_y, self.dvs_cam.def_x),
            gauss_kernel_size=11,
            gaussian_sigma=torch.tensor([iwe_sigma, iwe_sigma], dtype=torch.float32),
            motion_model="rotation",
            sharpness_function_type=self.SHARPNESS_FUNCTION_TYPE,
            param_to_eval=[True, True, True],
            accumulation_type="count_with_gaussian_voting",
            iwe_padding=(0, 0),
            use_gpu=False,
            use_polarity=self.USE_POLARITY,
            dvs_threshold=self.config.dvs_th_pos,
        )

        self.scene.render.image_settings.file_format = "PNG"
        self.scene.render.filepath = (
            f"/tmp/blender_render/render_image_{os.getpid()}.png"
        )
        self.scene.render.resolution_x = self.dvs_cam.def_x
        self.scene.render.resolution_y = self.dvs_cam.def_y

        # IIR lowpass filter for smoothing angular acceleration
        sample_rate = (1 / self.DT_US) * 1e6
        effective_cutoff = min(self.LOWPASS_CUTOFF_HZ, sample_rate / 2 - 1)
        self.lowpass_filter_sos = iirfilter(
            2,
            effective_cutoff,
            btype="lowpass",
            ftype="butter",
            fs=sample_rate,
            output="sos",
        )
        self.sos_zs = np.zeros(
            (self.lowpass_filter_sos.shape[0], 2, 2)  # type: ignore[union-attr]
        )  # Stores filter delays

        # Initialize camera dynamics for physics-based control
        initial_position = np.array(self.dvs_cam.cam.location)
        initial_orientation = np.array(self.dvs_cam.cam.rotation_euler)
        inertia_val = self.config.inertia
        self.camera_dynamics = CameraDynamics(
            inertia=np.array([inertia_val, inertia_val, inertia_val]),
            mass=self.config.mass,
            angular_damping=self.config.angular_damping,
            linear_damping=self.config.linear_damping,
            initial_position=initial_position,
            initial_orientation=initial_orientation,
        )

        # Velocity mode configuration
        self.VELOCITY_MODE = self.config.velocity_mode
        self.VELOCITY_AMPLITUDE = self.config.velocity_amplitude
        self.VELOCITY_PERIOD = self.config.velocity_period
        self.VELOCITY_PHASE = self.config.velocity_phase
        self.VELOCITY_CLIP_FACTOR = self.config.velocity_clip_factor
        self.TARGET_LATERAL_VELOCITY = self.config.target_lateral_velocity

        # Set initial target lateral velocity (X-axis in camera frame)
        initial_vx = self._compute_target_vx(0.0)
        self.camera_dynamics.set_target_linear_velocity(
            np.array([initial_vx, 0.0, 0.0])
        )

        # Per-iteration state
        self.iteration = 0
        self.now_event_display = (
            None
            if self.headless
            else EventDisplay(
                "Events this iteration",
                self.dvs_cam.def_x,
                self.dvs_cam.def_y,
                self.DT_US,
            )
        )
        self.main_event_buffer = EventBuffer(0)
        self.dt_seconds = self.DT_US / 1e6
        self.simulation_time = 0.0
        self.dvs_cam_locs: list = []
        self.dvs_cam_rots: list = []
        self.real_time_begin = time.time()

        # Per-step log storage
        self._log: dict[str, list] = {
            "time_us": [],
            "object_center_px": [],  # (2,) pixel coords of target projection
            "camera_position": [],  # (3,)
            "camera_orientation": [],  # (3,) Euler XYZ
            "angular_velocity": [],  # (3,) from dynamics
            "reference_wz": [],  # ideal wz for perfect fixation
            "distance_to_target": [],  # Euclidean distance camera-to-cube
            "angular_accel_command_z": [],  # filtered control signal
            "loss": [],  # IWE sharpness loss
            "jacobian": [],  # (3,) IWE loss gradient
            "num_events": [],  # events in buffer
            "sliding_window_time_ms": [],  # adaptive window size
            "target_vx": [],  # commanded lateral velocity this step
            "event_x_mean": [],  # mean x-coordinate of events in buffer
            "event_x_std": [],  # std of event x-coordinates
            "event_x_median": [],  # median x-coordinate of events
            "disturbance_torque_z": [],  # OU disturbance torque on yaw axis
            "buffer_event_count": [],  # actual buffer.i every step (before compensation check)
        }

        # Instability detection: abort if events exceed threshold for too long
        self.INSTABILITY_EVENT_THRESHOLD = 50000
        self.INSTABILITY_ITER_THRESHOLD = 50
        self._consecutive_high_event_iters = 0
        self._aborted = False

        # Ornstein-Uhlenbeck disturbance torque
        self._disturbance_sigma = self.config.disturbance_torque_sigma
        self._disturbance_tau = self.config.disturbance_torque_tau
        self._disturbance_rng = np.random.default_rng(
            self.config.disturbance_torque_seed
        )
        # OU state: applied on Z-axis (yaw) only
        self._ou_state = 0.0

    def _compute_target_vx(self, time_s: float) -> float:
        """Compute target lateral velocity at a given time based on velocity mode."""
        if self.VELOCITY_MODE == "constant":
            return self.TARGET_LATERAL_VELOCITY
        elif self.VELOCITY_MODE == "sinusoidal":
            return self.VELOCITY_AMPLITUDE * np.sin(
                2.0 * np.pi * time_s / self.VELOCITY_PERIOD + self.VELOCITY_PHASE
            )
        elif self.VELOCITY_MODE == "clipped_sinusoidal":
            raw = (
                self.VELOCITY_CLIP_FACTOR
                * self.VELOCITY_AMPLITUDE
                * np.sin(
                    2.0 * np.pi * time_s / self.VELOCITY_PERIOD + self.VELOCITY_PHASE
                )
            )
            return float(
                np.clip(raw, -self.VELOCITY_AMPLITUDE, self.VELOCITY_AMPLITUDE)
            )
        else:
            raise ValueError(f"Unknown velocity_mode: {self.VELOCITY_MODE}")

    def step(self) -> bool:
        """
        Execute one simulation step.

        Returns:
            True if simulation should continue, False if finished.
        """
        if self.iteration >= self.TOTAL_ITER:
            return False

        ix = self.iteration

        # Per-step log values (NaN for quantities not computed this step)
        step_loss = np.nan
        step_jac = np.full(3, np.nan)
        step_angular_accel_z = np.nan
        step_num_events = 0
        step_reference_wz = np.nan
        step_distance = np.nan
        step_event_x_mean = np.nan
        step_event_x_std = np.nan
        step_event_x_median = np.nan
        step_buffer_event_count = 0

        # Update target lateral velocity for time-varying modes
        current_time_s = self.simulation_time / 1e6
        step_target_vx = self._compute_target_vx(current_time_s)
        self.camera_dynamics.set_target_linear_velocity(
            np.array([step_target_vx, 0.0, 0.0])
        )

        bpy.ops.render.render(write_still=True)

        self.dvs_cam_locs.append(self.dvs_cam.cam.location.copy())
        self.dvs_cam_rots.append(self.dvs_cam.cam.rotation_euler.copy())

        # Project target center onto camera image plane
        cube_loc = bpy.data.objects["Cube"].location
        co_ndc = world_to_camera_view(self.scene, self.dvs_cam.cam, cube_loc)
        # co_ndc: x,y in [0,1] (left-to-right, bottom-to-top), z = depth
        object_px = np.array(
            [
                co_ndc.x * self.dvs_cam.def_x,
                (1.0 - co_ndc.y)
                * self.dvs_cam.def_y,  # flip y: pixel coords are top-down
            ]
        )

        img = cv2.imread(self.scene.render.filepath)
        if img is None:
            raise RuntimeError(
                f"Failed to read rendered image: {self.scene.render.filepath}"
            )
        if not self.headless:
            cv2.imshow("Image", img)

        if ix == 0:
            self.dvs_cam.init_image(img)
        else:
            event_buffer_this_iter = self.dvs_cam.update(img, self.DT_US)
            if self.now_event_display is not None:
                self.now_event_display.update(event_buffer_this_iter, self.DT_US)

            self.main_event_buffer.increase_ev(event_buffer_this_iter)
            self.main_event_buffer.trim_ev(
                self.SLIDING_WINDOW_US,
                int(self.simulation_time),
                use_abs_time=True,
            )
            step_buffer_event_count = self.main_event_buffer.i

            # Instability detection: abort if events stay very high
            if step_buffer_event_count > self.INSTABILITY_EVENT_THRESHOLD:
                self._consecutive_high_event_iters += 1
                if (
                    self._consecutive_high_event_iters
                    >= self.INSTABILITY_ITER_THRESHOLD
                ):
                    print(
                        f"ABORT: Instability detected — buffer has {step_buffer_event_count} events "
                        f"(threshold {self.INSTABILITY_EVENT_THRESHOLD}) "
                        f"for {self._consecutive_high_event_iters} consecutive iterations. "
                        f"Stopping at iteration {ix}."
                    )
                    self._aborted = True
                    return False
            else:
                self._consecutive_high_event_iters = 0

            # Find compensation only when sufficient number of events exist
            if (
                step_buffer_event_count >= self.MIN_EVENTS_FOR_COMPENSATION
                and ix >= self.SKIP_COMPENSATION_FIRST_ITERS
            ):
                events_torch = torch.tensor(
                    np.stack(
                        [
                            self.main_event_buffer.get_x(),
                            self.main_event_buffer.get_y(),
                            self.main_event_buffer.get_ts() * 1e-6,  # to seconds
                            self.main_event_buffer.get_p(),
                        ],
                        axis=1,
                    ),
                    dtype=torch.float32,
                )
                # Make timestamps relative to first event
                events_torch[:, 2] = events_torch[:, 2] - events_torch[0, 2]

                # Log event spatial distribution
                event_xs = events_torch[:, 0].numpy()
                step_event_x_mean = float(np.mean(event_xs))
                step_event_x_std = float(np.std(event_xs))
                step_event_x_median = float(np.median(event_xs))

                delta_angular_accel_wy = 0.0
                with torch.no_grad():
                    jac_eval_point = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)

                    # Compute Jacobian, loss, and warped events at origin
                    jac, loss, warped_events = self.iwe_warper.jacobian_loss_fn(
                        jac_eval_point, events_torch
                    )
                    jac = jac.cpu().numpy()
                    step_loss = float(loss.cpu().numpy())
                    step_jac = jac.copy()
                    step_num_events = int(events_torch.shape[0])

                    if self.JACOBIAN_ITERATIONS > 1:
                        # Multi-iter GD with progressive event sharpening:
                        # Each iteration evaluates the Jacobian at a small
                        # incremental delta on already-warped events, rather
                        # than at the accumulated θ on original events.
                        # This keeps the Jacobian well-conditioned (near
                        # origin) while the events carry cumulative warping.
                        delta = (
                            self.BASE_SIGN
                            * self.JACOBIAN_LR
                            * torch.tensor(jac, dtype=torch.float32)
                        )
                        jac_eval_point = jac_eval_point + delta
                        current_events = warped_events.detach()
                        for _gd_iter in range(1, self.JACOBIAN_ITERATIONS):
                            jac, loss, warped_events = self.iwe_warper.jacobian_loss_fn(
                                delta, current_events
                            )
                            jac = jac.cpu().numpy()
                            delta = (
                                self.BASE_SIGN
                                * self.JACOBIAN_LR
                                * torch.tensor(jac, dtype=torch.float32)
                            )
                            jac_eval_point = jac_eval_point + delta
                            current_events = warped_events.detach()
                        # Update logged values to final optimized state
                        step_loss = float(loss.cpu().numpy())
                        step_jac = jac.copy()
                        # Accumulated motion encodes the sharpness-maximizing
                        # direction — use directly as control signal
                        control_signal = float(jac_eval_point[1].item())
                    else:
                        # Single-iter: apply BASE_SIGN to convert raw
                        # gradient to sharpness-maximizing direction
                        control_signal = self.BASE_SIGN * float(jac[1])

                    print(
                        f"Loss: {step_loss}, Jacobian: {step_jac}, "
                        f"#Events: {step_num_events}, "
                        f"CtrlSignal: {control_signal}, "
                        f"OptPoint: {jac_eval_point.numpy()}"
                    )

                    if self.NORMALIZE_JACOBIAN_BY_EVENTS:
                        effective_n = max(
                            step_num_events, self.MIN_EVENTS_FOR_NORMALIZATION
                        )
                        delta_angular_accel_wy = (
                            self.JACOBIAN_GAIN / effective_n * control_signal
                        )
                    else:
                        delta_angular_accel_wy = self.JACOBIAN_GAIN * control_signal

                    # Apply lowpass filter or bypass
                    if self.USE_LOWPASS_FILTER:
                        # Filter the per-step signal (no accumulation —
                        # sosfilt's zi state handles temporal memory)
                        filter_input = np.array([[0], [delta_angular_accel_wy]])
                        filter_output, self.sos_zs = sosfilt(
                            self.lowpass_filter_sos,
                            filter_input,
                            zi=self.sos_zs,
                        )
                        filtered_angular_accel_wy = float(filter_output[1, 0])
                    else:
                        # No filter: raw control signal as acceleration command.
                        # Camera dynamics damping provides smoothing.
                        filtered_angular_accel_wy = delta_angular_accel_wy

                    # Centroid centering: P-controller on event centroid offset
                    centroid_accel_wy = 0.0
                    if self.CENTROID_CENTERING_GAIN > 0:
                        centroid_x_px = float(np.mean(event_xs))
                        centroid_offset_norm = (
                            centroid_x_px - self.dvs_cam.def_x / 2
                        ) / (self.dvs_cam.focal / self.dvs_cam.pixel_pitch)
                        centroid_accel_wy = (
                            -self.CENTROID_CENTERING_GAIN * centroid_offset_norm
                        )

                    total_accel_wy = filtered_angular_accel_wy + centroid_accel_wy

                    step_angular_accel_z = float(total_accel_wy)

                    # Apply angular acceleration to dynamics
                    # Note: Z-axis in CameraDynamics for yaw rotation
                    angular_acceleration = np.array([0.0, 0.0, total_accel_wy])
                    self.camera_dynamics.set_angular_acceleration(angular_acceleration)

                    if not self.headless:
                        img_iwe_before, _ = self.iwe_warper.compute_iwe(
                            torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32),
                            events_torch,
                        )
                        img_iwe_before_abs_max = torch.max(torch.abs(img_iwe_before))
                        img_iwe_before = (img_iwe_before + img_iwe_before_abs_max) / (
                            2 * img_iwe_before_abs_max
                        )
                        cv2.imshow(
                            "IWE: before action this step", img_iwe_before.cpu().numpy()
                        )

            # Calculate reference angular velocity for comparison
            cam_loc = self.dvs_cam.cam.location
            step_distance = (cube_loc - cam_loc).length
            step_reference_wz = step_target_vx / step_distance

            current_angular_velocity = self.camera_dynamics.get_angular_velocity()
            current_cam_wz = current_angular_velocity[2]

            print("############################################")
            print(f"Reference angular velocity: {step_reference_wz} rad/s")
            print(f"Computed angular velocity: {current_cam_wz} rad/s")
            print("############################################")

            # Ornstein-Uhlenbeck disturbance torque on yaw axis
            if self._disturbance_sigma > 0:
                dt = self.dt_seconds
                tau = self._disturbance_tau
                sigma = self._disturbance_sigma
                # OU discrete update: x(t+dt) = x(t)*exp(-dt/tau) + sigma*sqrt(1-exp(-2dt/tau))*N(0,1)
                decay = np.exp(-dt / tau)
                noise_std = sigma * np.sqrt(1.0 - decay**2)
                self._ou_state = (
                    decay * self._ou_state
                    + noise_std * self._disturbance_rng.standard_normal()
                )
                self.camera_dynamics.set_torque(
                    np.array([0.0, 0.0, self._ou_state])
                )

            # Integrate dynamics and update camera pose
            self.camera_dynamics.step(self.dt_seconds)

            new_position, new_orientation = self.camera_dynamics.get_pose()
            self.dvs_cam.set_position(new_position)
            self.dvs_cam.set_angle(new_orientation)

        # Log this step
        self._log["time_us"].append(self.simulation_time)
        self._log["object_center_px"].append(object_px)
        self._log["camera_position"].append(np.array(self.dvs_cam.cam.location))
        self._log["camera_orientation"].append(
            np.array(self.dvs_cam.cam.rotation_euler)
        )
        self._log["angular_velocity"].append(
            self.camera_dynamics.get_angular_velocity().copy()
        )
        self._log["reference_wz"].append(step_reference_wz)
        self._log["distance_to_target"].append(step_distance)
        self._log["angular_accel_command_z"].append(step_angular_accel_z)
        self._log["loss"].append(step_loss)
        self._log["jacobian"].append(step_jac)
        self._log["num_events"].append(step_num_events)
        self._log["sliding_window_time_ms"].append(
            self.SLIDING_WINDOW_US / 1000.0
        )
        self._log["target_vx"].append(step_target_vx)
        self._log["event_x_mean"].append(step_event_x_mean)
        self._log["event_x_std"].append(step_event_x_std)
        self._log["event_x_median"].append(step_event_x_median)
        self._log["disturbance_torque_z"].append(self._ou_state)
        self._log["buffer_event_count"].append(step_buffer_event_count)

        if not self.headless:
            cv2.waitKey(1)
        self.simulation_time += self.DT_US
        self.iteration += 1
        return True

    def save_log(self, path: str) -> None:
        """Save simulation log to a .npz file."""
        log_arrays = {k: np.array(v) for k, v in self._log.items()}
        # Include full resolved config as metadata (prefixed with config_)
        config_arrays = {
            f"config_{k}": v for k, v in dataclasses.asdict(self.config).items()
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, **log_arrays, **config_arrays)
        print(f"Log saved to {path}")

    def finish(self, write_keyframes: bool = True) -> None:
        """Clean up and optionally write keyframes."""
        if not self.headless:
            cv2.destroyAllWindows()
        print("Simulation finished!")

        real_time_end = time.time()
        print(f"Total real time taken: {real_time_end - self.real_time_begin} seconds")
        print()

        if self.output_path is not None:
            self.save_log(self.output_path)

        if write_keyframes and self.dvs_cam_locs:
            print("Writing keyframes for trajectory...")
            for ix, (loc, rot) in enumerate(zip(self.dvs_cam_locs, self.dvs_cam_rots)):
                self.dvs_cam.cam.location = loc
                self.dvs_cam.cam.rotation_euler = rot
                self.dvs_cam.cam.keyframe_insert(data_path="location", frame=ix)
                self.dvs_cam.cam.keyframe_insert(data_path="rotation_euler", frame=ix)

            self.scene.frame_end = ix + 1

            self.dvs_cam.cam.select_set(True)
            bpy.ops.object.paths_calculate()
            print("Keyframes written!")


class WM_OT_fixation_controller_modal(bpy.types.Operator):
    """
    Blender modal operator for running the fixation controller interactively.

    This is the standard Blender pattern for long-running operations that
    need to keep the UI responsive. The operator:
    - Starts a timer that triggers modal() repeatedly
    - Returns PASS_THROUGH to allow other UI events to process
    - Can be cancelled with ESC
    """

    bl_idname = "wm.fixation_controller_modal"
    bl_label = "Fixation Controller (A-CMAX)"

    _timer = None
    _state: FixationControllerState | None = None
    _finished = False

    _config: FixationConfig | None = None

    def execute(self, context):
        """Called once when the operator starts."""
        try:
            self._state = FixationControllerState(config=self._config)
        except RuntimeError:
            return {"CANCELLED"}

        print("Starting simulation...")
        print(
            f"Simulation will run for {self._state.TOTAL_ITER} iterations = "
            f"{self._state.TOTAL_ITER * self._state.DT_US / 1e6} seconds"
        )

        # Start a timer that triggers modal() at ~1000 Hz
        self._timer = context.window_manager.event_timer_add(
            0.001, window=context.window
        )
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        """Called repeatedly while the operator is running."""
        if event.type in {"ESC"}:
            self._cleanup(context, write_keyframes=False)
            return {"CANCELLED"}

        if event.type == "TIMER":
            if self._state is None or not self._state.step():
                self._cleanup(context, write_keyframes=True)
                return {"FINISHED"}

        # PASS_THROUGH allows other events to be processed (keeps UI responsive)
        return {"PASS_THROUGH"}

    def _cleanup(self, context, write_keyframes: bool) -> None:
        """Clean up timer and state."""
        if self._finished:
            return
        self._finished = True

        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None

        if self._state is not None:
            self._state.finish(write_keyframes=write_keyframes)
            self._state = None


def register():
    """Register the operator with Blender."""
    bpy.utils.register_class(WM_OT_fixation_controller_modal)


def unregister():
    """Unregister the operator from Blender."""
    bpy.utils.unregister_class(WM_OT_fixation_controller_modal)


if __name__ == "__main__":
    experiment_name, config = parse_args()

    if bpy.app.background:
        # Background mode: no event loop, run a simple blocking loop
        if experiment_name is None:
            experiment_name = f"exp_{datetime.now():%Y%m%d_%H%M%S}"
        output_path = setup_experiment_dir(experiment_name, config=config)

        state = FixationControllerState(
            config=config,
            headless=True,
            output_path=output_path,
        )
        print(
            f"Starting simulation (background mode)... "
            f"{state.TOTAL_ITER} iterations = "
            f"{state.TOTAL_ITER * state.DT_US / 1e6} seconds"
        )
        print(f"Config: {config}")
        while state.step():
            pass
        state.finish(write_keyframes=False)
    else:
        # Interactive mode: modal operator keeps UI responsive
        register()
        WM_OT_fixation_controller_modal._config = config
        bpy.ops.wm.fixation_controller_modal()  # type: ignore
