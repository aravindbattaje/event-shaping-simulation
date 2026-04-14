"""
Divergence regulation using Active Contrast Maximization (A-CMAX).

Implements constant-divergence approach by computing linear acceleration
from event camera data using the Image Warped Events (IWE) framework.

The camera approaches a surface while A-CMAX regulates the visual divergence
D = v_Z / Z toward a target value D*, producing exponential deceleration.

Coordinate System Note:
    - Blender/CameraDynamics: Y-forward, Z-up
    - Camera local frame with orientation (pi/2, 0, 0):
        - Camera local -Z = world +Y (viewing/approach direction)
        - linear_velocity[2] < 0 = moving toward surface
    - v_Z = linear_velocity[2] (camera frame Z, negative for approach)
    - Distance Z = surface_Y - camera_Y (positive, decreasing during approach)
    - D = v_Z / Z (negative for approach)

Usage:
    blender scripts/scenes/divergence_voronoi_10m.blend --python scripts/run_divergence_controller.py

    # Background mode with config overrides:
    blender scripts/scenes/divergence_voronoi_10m.blend -b --python scripts/run_divergence_controller.py -- \\
        --experiment my_experiment --config.target-divergence -1.0
"""

from __future__ import annotations

# ---------------------------------------------------------------------------- #
# Blender Python Path Setup
# ---------------------------------------------------------------------------- #
import os
import sys

_scripts_dir = os.path.dirname(os.path.abspath(__file__))
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)

import _setup_paths  # noqa: F401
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
from divergence_config import DivergenceConfig

_EXPERIMENTS_DIR = os.path.join(_scripts_dir, "data", "experiments")


@dataclass
class ControllerArgs:
    """Divergence controller CLI arguments."""

    config: DivergenceConfig = field(default_factory=DivergenceConfig)
    """Controller configuration."""

    experiment: str | None = None
    """Experiment name (default: auto-generated timestamp)."""

    config_json: str | None = None
    """Path to JSON config file (used as base; --config.* flags override individual fields)."""


def parse_args() -> tuple[str | None, DivergenceConfig]:
    """Parse CLI args passed after Blender's '--' separator."""
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []

    default = ControllerArgs()
    for i, arg in enumerate(argv):
        if arg == "--config-json" and i + 1 < len(argv):
            with open(argv[i + 1]) as f:
                raw = json.load(f)
                cfg = {k: v for k, v in raw.items() if not k.startswith("_")}
                default = dataclasses.replace(default, config=DivergenceConfig(**cfg))
            break

    args = tyro.cli(ControllerArgs, args=argv, default=default)
    return args.experiment, args.config


def setup_experiment_dir(
    experiment_name: str, config: DivergenceConfig | None = None
) -> str:
    """Create experiment directory structure and return path for this run's log."""
    experiment_dir = os.path.join(_EXPERIMENTS_DIR, experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)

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
            "controller": "divergence",
            "git_hash": git_hash,
            "git_dirty": git_dirty,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"Created experiment: {experiment_dir}")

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

    if config is not None:
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(dataclasses.asdict(config), f, indent=2)

    output_path = os.path.join(run_dir, "run_log.npz")
    print(f"Run directory: {run_dir}")
    return output_path


class DivergenceControllerState:
    """Holds divergence controller state, separate from the Blender operator."""

    def __init__(
        self,
        config: DivergenceConfig | None = None,
        headless: bool = False,
        output_path: str | None = None,
    ) -> None:
        self.config = config if config is not None else DivergenceConfig()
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
        self.SHARPNESS_FUNCTION_TYPE = self.config.sharpness_function_type
        self.TARGET_DIVERGENCE = self.config.target_divergence

        _descent_losses = {"image_area", "variance", "poisson"}
        _base_fn = self.SHARPNESS_FUNCTION_TYPE.split("-")[0]
        self.BASE_SIGN = -1 if _base_fn in _descent_losses else 1

        # Replace the default camera with a DVS sensor
        if "Camera" in bpy.data.objects:
            def_cam = bpy.data.objects["Camera"]
            self.dvs_cam = Blender_DvsSensor("EventCamera")
            self.dvs_cam.set_position(def_cam.location)
            self.dvs_cam.set_angle(def_cam.rotation_euler)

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
                bgn=0.0001,
            )
            self.dvs_cam.init_tension()
            self.dvs_cam.use_symmetric_tau = self.config.use_symmetric_tau
            self.dvs_cam.set_sensor_optics(self.config.sensor_focal)
            self.scene.camera = self.dvs_cam.cam

            bpy.data.objects.remove(def_cam)
            self.scene.collection.objects.link(self.dvs_cam.cam)
        else:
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
            motion_model="translation_divergence",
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

        # IIR lowpass filter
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
            (self.lowpass_filter_sos.shape[0], 2, 2)
        )

        # Initialize camera dynamics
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

        # Compute initial distance (surface at Y=0)
        self._surface_y = 0.0
        # Use Cube location Y as surface reference if available
        if "Cube" in bpy.data.objects:
            self._surface_y = bpy.data.objects["Cube"].location.y
        self._initial_distance = self._surface_y - initial_position[1]

        # Set initial approach velocity
        v_initial = self.config.initial_approach_velocity
        if v_initial == 0.0:
            # Auto-compute: v_Z = D* * Z0 (negative for approach)
            v_initial = abs(self.TARGET_DIVERGENCE) * self._initial_distance
        # Camera frame Z negative = forward (approach)
        self.camera_dynamics.set_linear_velocity(
            np.array([0.0, 0.0, -v_initial])
        )

        # Keep lateral axes at zero, forward axis free for A-CMAX
        self.camera_dynamics.set_target_linear_velocity(
            np.array([0.0, 0.0, 0.0]),
            axis_mask=np.array([True, True, False]),
        )

        print(f"Initial distance: {self._initial_distance:.2f} m")
        print(f"Target divergence: {self.TARGET_DIVERGENCE} s^-1")
        print(f"Initial approach velocity: {v_initial:.2f} m/s")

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
            "camera_position": [],
            "camera_orientation": [],
            "linear_velocity": [],
            "distance_to_surface": [],
            "approach_velocity": [],
            "measured_divergence": [],
            "target_divergence": [],
            "linear_accel_command_z": [],
            "loss": [],
            "jacobian": [],
            "num_events": [],
            "sliding_window_time_ms": [],
            "buffer_event_count": [],
        }

        # Instability detection (-1 = disabled)
        self.INSTABILITY_EVENT_THRESHOLD = self.config.instability_event_threshold
        self.INSTABILITY_ITER_THRESHOLD = self.config.instability_iter_threshold
        self._consecutive_high_event_iters = 0
        self._aborted = False

    def step(self) -> bool:
        """Execute one simulation step. Returns True if should continue."""
        if self.iteration >= self.TOTAL_ITER:
            return False

        ix = self.iteration

        # Per-step log values
        step_loss = np.nan
        step_jac = np.full(1, np.nan)
        step_linear_accel_z = np.nan
        step_num_events = 0
        step_buffer_event_count = 0

        bpy.ops.render.render(write_still=True)

        self.dvs_cam_locs.append(self.dvs_cam.cam.location.copy())
        self.dvs_cam_rots.append(self.dvs_cam.cam.rotation_euler.copy())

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

            # Instability detection (skip if threshold is -1)
            if (
                self.INSTABILITY_EVENT_THRESHOLD >= 0
                and step_buffer_event_count > self.INSTABILITY_EVENT_THRESHOLD
            ):
                self._consecutive_high_event_iters += 1
                if (
                    self._consecutive_high_event_iters
                    >= self.INSTABILITY_ITER_THRESHOLD
                ):
                    print(
                        f"ABORT: Instability — {step_buffer_event_count} events "
                        f"for {self._consecutive_high_event_iters} iterations."
                    )
                    self._aborted = True
                    return False
            else:
                self._consecutive_high_event_iters = 0

            # Compensation
            if (
                step_buffer_event_count >= self.MIN_EVENTS_FOR_COMPENSATION
                and ix >= self.SKIP_COMPENSATION_FIRST_ITERS
            ):
                events_torch = torch.tensor(
                    np.stack(
                        [
                            self.main_event_buffer.get_x(),
                            self.main_event_buffer.get_y(),
                            self.main_event_buffer.get_ts() * 1e-6,
                            self.main_event_buffer.get_p(),
                        ],
                        axis=1,
                    ),
                    dtype=torch.float32,
                )
                events_torch[:, 2] = events_torch[:, 2] - events_torch[0, 2]

                delta_linear_accel_z = 0.0
                with torch.no_grad():
                    # Evaluate Jacobian at target divergence D*
                    jac_eval_point = torch.tensor(
                        [self.TARGET_DIVERGENCE], dtype=torch.float32
                    )

                    jac, loss, warped_events = self.iwe_warper.jacobian_loss_fn(
                        jac_eval_point, events_torch
                    )
                    jac = jac.cpu().numpy()
                    step_loss = float(loss.cpu().numpy())
                    step_jac = jac.copy()
                    step_num_events = int(events_torch.shape[0])

                    if self.JACOBIAN_ITERATIONS > 1:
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
                        step_loss = float(loss.cpu().numpy())
                        step_jac = jac.copy()
                        control_signal = float(jac_eval_point[0].item())
                    else:
                        control_signal = self.BASE_SIGN * float(jac[0])

                    # |v_Z| scaling)
                    v_z_current = self.camera_dynamics.get_linear_velocity()[2]
                    v_z_abs = abs(v_z_current)

                    if self.NORMALIZE_JACOBIAN_BY_EVENTS:
                        effective_n = max(
                            step_num_events, self.MIN_EVENTS_FOR_NORMALIZATION
                        )
                        delta_linear_accel_z = (
                            self.JACOBIAN_GAIN / effective_n
                            * control_signal
                            * v_z_abs
                        )
                    else:
                        delta_linear_accel_z = (
                            self.JACOBIAN_GAIN * control_signal * v_z_abs
                        )

                    # Apply lowpass filter
                    if self.USE_LOWPASS_FILTER:
                        filter_input = np.array([[0], [delta_linear_accel_z]])
                        filter_output, self.sos_zs = sosfilt(
                            self.lowpass_filter_sos,
                            filter_input,
                            zi=self.sos_zs,
                        )
                        filtered_accel_z = float(filter_output[1, 0])
                    else:
                        filtered_accel_z = delta_linear_accel_z

                    step_linear_accel_z = filtered_accel_z

                    # Apply linear acceleration on camera Z-axis.
                    # Negate: the IWE divergence parameter and the camera-frame
                    # Z-axis point in opposite directions (IWE D > 0 = expansion
                    # toward camera, camera Z < 0 = forward/approach). This is
                    # the divergence analogue of the IWE-ω_y → Blender-(-ω_z)
                    # mapping that fixation gets implicitly from coordinates.
                    self.camera_dynamics.set_linear_acceleration(
                        np.array([0.0, 0.0, -filtered_accel_z])
                    )

                    print(
                        f"Loss: {step_loss:.6f}, Jac: {step_jac}, "
                        f"#Events: {step_num_events}, "
                        f"CtrlSignal: {control_signal:.6f}, "
                        f"|v_Z|: {v_z_abs:.4f}, "
                        f"Accel: {filtered_accel_z:.6f}"
                    )

                    if not self.headless:
                        img_iwe, _ = self.iwe_warper.compute_iwe(
                            torch.tensor(
                                [self.TARGET_DIVERGENCE], dtype=torch.float32
                            ),
                            events_torch,
                        )
                        img_iwe_abs_max = torch.max(torch.abs(img_iwe))
                        if img_iwe_abs_max > 0:
                            img_iwe = (img_iwe + img_iwe_abs_max) / (
                                2 * img_iwe_abs_max
                            )
                        cv2.imshow(
                            "IWE at target D*", img_iwe.cpu().numpy()
                        )
            else:
                print(
                    f"[SKIP] iter={ix}, buffer events={step_buffer_event_count} "
                    f"(need >={self.MIN_EVENTS_FOR_COMPENSATION})"
                )

            # Integrate dynamics and update camera pose
            self.camera_dynamics.step(self.dt_seconds)
            new_position, new_orientation = self.camera_dynamics.get_pose()
            self.dvs_cam.set_position(new_position)
            self.dvs_cam.set_angle(new_orientation)

        # Compute current distance and divergence for logging
        cam_pos = np.array(self.dvs_cam.cam.location)
        distance = self._surface_y - cam_pos[1]
        v_z = self.camera_dynamics.get_linear_velocity()[2]
        measured_div = v_z / distance if distance > 0.1 else np.nan

        # Minimum distance termination
        if distance <= self.config.min_distance:
            print(
                f"STOP: Camera within {self.config.min_distance}m of surface "
                f"(distance={distance:.3f}m) at iteration {ix}."
            )
            self._aborted = True
            # Still log this final step before returning False

        # Log this step
        self._log["time_us"].append(self.simulation_time)
        self._log["camera_position"].append(cam_pos)
        self._log["camera_orientation"].append(
            np.array(self.dvs_cam.cam.rotation_euler)
        )
        self._log["linear_velocity"].append(
            self.camera_dynamics.get_linear_velocity().copy()
        )
        self._log["distance_to_surface"].append(distance)
        self._log["approach_velocity"].append(v_z)
        self._log["measured_divergence"].append(measured_div)
        self._log["target_divergence"].append(self.TARGET_DIVERGENCE)
        self._log["linear_accel_command_z"].append(step_linear_accel_z)
        self._log["loss"].append(step_loss)
        self._log["jacobian"].append(step_jac)
        self._log["num_events"].append(step_num_events)
        self._log["sliding_window_time_ms"].append(
            self.SLIDING_WINDOW_US / 1000.0
        )
        self._log["buffer_event_count"].append(step_buffer_event_count)

        if ix % 100 == 0:
            print(
                f"[{ix}/{self.TOTAL_ITER}] "
                f"dist={distance:.3f}m, v_z={v_z:.4f}m/s, "
                f"D={measured_div:.4f} (target={self.TARGET_DIVERGENCE})"
            )

        if self._aborted:
            return False

        if not self.headless:
            cv2.waitKey(1)
        self.simulation_time += self.DT_US
        self.iteration += 1
        return True

    def save_log(self, path: str) -> None:
        """Save simulation log to a .npz file."""
        log_arrays = {k: np.array(v) for k, v in self._log.items()}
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


class WM_OT_divergence_controller_modal(bpy.types.Operator):
    """Blender modal operator for running the divergence controller interactively."""

    bl_idname = "wm.divergence_controller_modal"
    bl_label = "Divergence Controller (A-CMAX)"

    _timer = None
    _state: DivergenceControllerState | None = None
    _finished = False
    _config: DivergenceConfig | None = None

    def execute(self, context):
        try:
            self._state = DivergenceControllerState(config=self._config)
        except RuntimeError:
            return {"CANCELLED"}

        print("Starting divergence simulation...")
        print(
            f"Simulation will run for {self._state.TOTAL_ITER} iterations = "
            f"{self._state.TOTAL_ITER * self._state.DT_US / 1e6} seconds"
        )

        self._timer = context.window_manager.event_timer_add(
            0.001, window=context.window
        )
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type in {"ESC"}:
            self._cleanup(context, write_keyframes=False)
            return {"CANCELLED"}

        if event.type == "TIMER":
            if self._state is None or not self._state.step():
                self._cleanup(context, write_keyframes=True)
                return {"FINISHED"}

        return {"PASS_THROUGH"}

    def _cleanup(self, context, write_keyframes: bool) -> None:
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
    bpy.utils.register_class(WM_OT_divergence_controller_modal)


def unregister():
    bpy.utils.unregister_class(WM_OT_divergence_controller_modal)


if __name__ == "__main__":
    experiment_name, config = parse_args()

    if bpy.app.background:
        if experiment_name is None:
            experiment_name = f"div_{datetime.now():%Y%m%d_%H%M%S}"
        output_path = setup_experiment_dir(experiment_name, config=config)

        state = DivergenceControllerState(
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
        register()
        WM_OT_divergence_controller_modal._config = config
        bpy.ops.wm.divergence_controller_modal()
