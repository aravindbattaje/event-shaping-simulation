"""Shared configuration for the divergence controller (A-CMAX).

Both run_divergence_controller.py and run_divergence_experiment.py import from here.
"""
from __future__ import annotations

from dataclasses import dataclass

from tyro.conf import Suppress


@dataclass
class DivergenceConfig:
    """Configuration for the divergence controller."""

    # --- Simulation ---
    total_iter: int = 3000
    """Number of simulation iterations."""

    dt_us: Suppress[int] = 1000
    """Simulation time step in microseconds (fixed at 1ms, not user-configurable)."""

    # --- Camera dynamics ---
    angular_damping: float = 0.5
    """Angular velocity damping coefficient."""

    linear_damping: float = 0.05
    """Linear velocity damping coefficient."""

    mass: float = 0.5
    """Camera mass in kg."""

    inertia: float = 0.2
    """Moment of inertia (scalar, applied to all axes)."""

    # --- Divergence control ---
    target_divergence: float = -1.0
    """Target visual divergence D* in s^-1 (negative for approach)."""

    initial_approach_velocity: float = 0.0
    """Initial approach speed |v_Z(0)| in m/s (positive number).
    If 0, auto-computed as |D*| * Z0 (ideal start for constant divergence)."""

    # --- Event buffer ---
    sliding_window_ms: int = 10
    """Sliding window duration in milliseconds."""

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
    """DVS photoreceptor time constant in microseconds."""

    # --- DVS thresholds ---
    dvs_th_pos: float = 0.1
    """DVS positive threshold (log change)."""

    dvs_th_neg: float = 0.1
    """DVS negative threshold (log change)."""

    # --- Control law ---
    jacobian_gain: float = 5e6
    """Jacobian gain for control signal. Lower than fixation (1e7) because
    the |v_Z| scaling amplifies the effective gain at high approach velocities."""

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
    """Loss function for IWE sharpness."""

    iwe_gaussian_sigma: float = 1.0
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

    # --- Instability detection ---
    instability_event_threshold: int = -1
    """Abort if buffer events exceed this for instability_iter_threshold consecutive
    iterations. Set to -1 to disable instability detection."""

    instability_iter_threshold: int = 50
    """Number of consecutive high-event iterations before aborting."""

    min_distance: float = 0.5
    """Stop simulation when camera is within this distance of the surface (meters)."""

    # --- Metadata (internal, not exposed on CLI) ---
    scene_name: Suppress[str] = ""
    """Scene name (set by experiment runner, logged in npz)."""
