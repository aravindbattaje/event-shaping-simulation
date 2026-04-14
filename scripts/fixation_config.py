"""Shared configuration for the fixation controller (A-CMAX).

Both run_fixation_controller.py and run_experiment.py import from here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from tyro.conf import Suppress


@dataclass
class FixationConfig:
    """Configuration for the fixation controller."""

    # --- Simulation ---
    total_iter: int = 1000
    """Number of simulation iterations."""

    dt_us: Suppress[int] = 1000
    """Simulation time step in microseconds (fixed at 1ms, not user-configurable).
    The DVS sensor model, sliding window, and control gains are all calibrated
    for this value. Logged in config.json for reproducibility."""

    # --- Camera dynamics ---
    angular_damping: float = 0.5
    """Angular velocity damping coefficient."""

    linear_damping: float = 0.5
    """Linear velocity damping coefficient."""

    mass: float = 0.5
    """Camera mass in kg."""

    inertia: float = 0.2
    """Moment of inertia (scalar, applied to all axes)."""

    # --- Event buffer ---
    sliding_window_ms: int = 5
    """Sliding window duration in milliseconds. The event buffer keeps this many
    milliseconds of recent events for IWE computation (each simulation step is 1ms).
    Larger values give smoother gradients; smaller values give faster response."""

    min_events_for_compensation: int = 10
    """Minimum events required to run compensation."""

    # --- Sensor ---
    sensor_nx: int = 346
    """Sensor width in pixels."""

    sensor_ny: int = 260
    """Sensor height in pixels."""

    sensor_pixel_pitch: float = 0.015
    """Pixel pitch in mm."""

    sensor_focal: float = 8.0
    """Focal length in mm."""

    dvs_tau_us: Suppress[float] = 1000.0
    """DVS photoreceptor time constant in microseconds (fixed, not user-configurable).
    Matched to the 1ms simulation step for realistic continuous event timing."""

    # --- DVS thresholds ---
    dvs_th_pos: float = 0.05
    """DVS positive threshold (log change)."""

    dvs_th_neg: float = 0.05
    """DVS negative threshold (log change)."""

    # --- Control law ---
    jacobian_gain: float = 1e7
    """Jacobian gain for control signal (works across all scene types with variance)."""

    jacobian_iterations: int = 1
    """Number of gradient descent iterations per step."""

    jacobian_lr: float = 0.1
    """Learning rate for multi-iteration gradient descent."""

    normalize_jacobian_by_events: bool = True
    """Normalize jacobian by event count."""

    min_events_for_normalization: int = 200
    """Floor for event-count normalization (prevents gain explosion)."""

    # --- IWE ---
    sharpness_function_type: str = "variance"
    """Loss function for IWE sharpness (variance, image_area, mean_square, etc.)."""

    iwe_gaussian_sigma: float = 0.5
    """Gaussian kernel sigma for IWE voting."""

    # --- Lowpass filter ---
    lowpass_cutoff_hz: float = 450.0
    """Lowpass filter cutoff frequency in Hz."""

    use_lowpass_filter: bool = False
    """Enable lowpass filter on control signal."""

    # --- DVS features ---
    use_polarity: bool = True
    """Use event polarity in IWE accumulation."""

    use_symmetric_tau: bool = False
    """Experimental: avg(old,new) brightness for DVS tau_p."""

    # --- Centroid centering ---
    centroid_centering_gain: float = 400.0
    """P-gain for centroid-based centering (0 = disabled). Adds acceleration
    proportional to the event centroid's offset from image center."""

    # --- Disturbance torque (Ornstein-Uhlenbeck process) ---
    disturbance_torque_sigma: float = 0.0
    """Steady-state std of the OU disturbance torque in N*m (0 = disabled).
    Controls the amplitude of random angular disturbances applied to the camera."""

    disturbance_torque_tau: float = 0.1
    """Correlation time of the OU process in seconds. Larger values give
    slower, more sustained gusts; smaller values give faster, jittery noise."""

    disturbance_torque_seed: int = 42
    """RNG seed for reproducible disturbance sequences."""

    # --- Velocity ---
    velocity_mode: Literal["constant", "sinusoidal", "clipped_sinusoidal"] = "sinusoidal"
    """Velocity mode for camera lateral motion."""

    velocity_amplitude: float = 5.0
    """Amplitude for sinusoidal modes in m/s."""

    velocity_period: float = 2.0
    """Period for sinusoidal modes in seconds."""

    velocity_phase: float = -math.pi / 2
    """Phase offset in radians for sinusoidal modes."""

    velocity_clip_factor: float = 2.0
    """For clipped_sinusoidal: sine amplitude = clip_factor * amplitude, clipped to +/-amplitude."""

    target_lateral_velocity: float = -5.0
    """Target lateral velocity in m/s (for constant mode)."""

    # --- Metadata (internal, not exposed on CLI) ---
    scene_name: Suppress[str] = ""
    """Scene name (set by experiment runner, logged in npz)."""
