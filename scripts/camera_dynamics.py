"""
Camera Dynamics Simulator.

Provides rigid body dynamics simulation for camera control in Blender.
Since Blender only allows setting position/orientation directly, this module
maintains physics state (velocity, acceleration) and integrates to compute poses.

Control Input Options:
    1. Direct acceleration (set_linear_acceleration / set_angular_acceleration):
       - Bypasses mass/inertia parameters entirely
       - The input IS the acceleration used for integration
       - Use when your control law already outputs acceleration

    2. Force/torque (set_force / set_torque):
       - Uses mass/inertia: acceleration = force/mass, alpha = torque/inertia
       - More physically realistic (models actuator forces on a body)
       - Use when you want inertia to affect responsiveness

Coordinate System:
    This module uses BLENDER'S coordinate convention:
        - X: Right (lateral)
        - Y: Forward
        - Z: Up

    IMPORTANT: The control loop (image_warped_events) uses a DIFFERENT convention
    where Y and Z are swapped:
        - Control loop X → Blender X (lateral)
        - Control loop Y → Blender Z (up)
        - Control loop Z → Blender Y (forward, negated depending on context)

    When mapping angular velocities from the control loop to CameraDynamics:
        - Control loop yaw (about Y-up) → Blender rotation about Z-axis

Usage:
    dynamics = CameraDynamics(
        angular_damping=0.5,  # friction coefficient for rotation
        linear_damping=0.5    # friction coefficient for translation
    )

    # In control loop:
    dynamics.set_angular_acceleration(np.array([0, 0, alpha_z]))  # from control law
    dynamics.step(dt)

    position, orientation = dynamics.get_pose()
    # Apply to Blender camera...
"""
from __future__ import annotations

from typing import Optional

import numpy as np


class CameraDynamics:
    """
    Simulates 6-DOF rigid body dynamics for a camera.

    State:
        - position (3D): Camera position in world frame
        - orientation (3D): Camera orientation as Euler angles (XYZ order) in radians
        - linear_velocity (3D): Linear velocity in camera frame [vx, vy, vz]
        - angular_velocity (3D): Angular velocity in camera frame [wx, wy, wz] (rad/s)

    Control inputs:
        - Linear acceleration (3D) or force (3D)
        - Angular acceleration (3D) or torque (3D)

    Dynamics model:
        linear_acceleration = (force / mass) - linear_damping * linear_velocity
        angular_acceleration = (torque / inertia) - angular_damping * angular_velocity

    For direct acceleration control (bypassing mass/inertia):
        Use set_linear_acceleration() and set_angular_acceleration()

    Coordinate frame (camera, Blender convention):
        - X: Right-left (lateral) motion
        - Y: Forward-backward motion
        - Z: Up-down motion
    """

    def __init__(
        self,
        inertia: Optional[np.ndarray] = None,
        mass: float = 1.0,
        angular_damping: float = 0.5,
        linear_damping: float = 0.5,
        initial_position: Optional[np.ndarray] = None,
        initial_orientation: Optional[np.ndarray] = None,
    ) -> None:
        """
        Initialize camera dynamics.

        Args:
            inertia: Moment of inertia for each axis [Ix, Iy, Iz] (kg*m^2).
                     Used when applying torques. Default: [1.0, 1.0, 1.0]
            mass: Mass of the camera (kg). Used when applying forces. Default: 1.0
            angular_damping: Damping coefficient for angular velocity (1/s).
                            Higher values = more resistance to rotation. Default: 0.5
            linear_damping: Damping coefficient for linear velocity (1/s).
                           Higher values = more resistance to translation. Default: 0.5
            initial_position: Initial position [x, y, z]. Default: [0, 0, 0]
            initial_orientation: Initial orientation as Euler XYZ [rx, ry, rz] in radians.
                                Default: [0, 0, 0]
        """
        # Physical parameters
        self.inertia = inertia if inertia is not None else np.array([1.0, 1.0, 1.0])
        self.mass = mass
        self.angular_damping = angular_damping
        self.linear_damping = linear_damping

        # State variables
        self.position = (
            initial_position.copy() if initial_position is not None else np.zeros(3)
        )
        self.orientation = (
            initial_orientation.copy() if initial_orientation is not None else np.zeros(3)
        )
        self.linear_velocity = np.zeros(3)
        self.angular_velocity = np.zeros(3)

        # Control inputs (set each step, reset after integration)
        self._linear_acceleration_input = np.zeros(3)
        self._angular_acceleration_input = np.zeros(3)
        self._force_input = np.zeros(3)
        self._torque_input = np.zeros(3)

        # Velocity tracking targets (for maintaining constant velocity against damping)
        self._target_linear_velocity: Optional[np.ndarray] = None
        self._target_angular_velocity: Optional[np.ndarray] = None
        self._velocity_tracking_gain = 1000.0  # P-gain for velocity tracking

    # =========================================================================
    # Control Input Methods
    # =========================================================================

    def set_linear_acceleration(self, acceleration: np.ndarray) -> None:
        """
        Set direct linear acceleration (bypasses mass).

        Note: The 'mass' parameter has no effect when using this method.
        Use set_force() if you want mass to affect the dynamics.

        Args:
            acceleration: Linear acceleration [ax, ay, az] in m/s^2, camera frame
        """
        self._linear_acceleration_input = np.asarray(acceleration).copy()

    def set_angular_acceleration(self, acceleration: np.ndarray) -> None:
        """
        Set direct angular acceleration (bypasses inertia).

        Note: The 'inertia' parameter has no effect when using this method.
        Use set_torque() if you want inertia to affect the dynamics.

        Args:
            acceleration: Angular acceleration [alpha_x, alpha_y, alpha_z] in rad/s^2
        """
        self._angular_acceleration_input = np.asarray(acceleration).copy()

    def set_force(self, force: np.ndarray) -> None:
        """
        Set force input (will be divided by mass to get acceleration).

        Unlike set_linear_acceleration(), this uses the mass parameter:
        resulting acceleration = force / mass

        Args:
            force: Force vector [Fx, Fy, Fz] in Newtons, camera frame
        """
        self._force_input = np.asarray(force).copy()

    def set_torque(self, torque: np.ndarray) -> None:
        """
        Set torque input (will be divided by inertia to get angular acceleration).

        Unlike set_angular_acceleration(), this uses the inertia parameter:
        resulting acceleration = torque / inertia (element-wise)

        Args:
            torque: Torque vector [Tx, Ty, Tz] in N*m
        """
        self._torque_input = np.asarray(torque).copy()

    # =========================================================================
    # Velocity Tracking Methods
    # =========================================================================

    def set_target_linear_velocity(
        self,
        velocity: Optional[np.ndarray],
        axis_mask: Optional[np.ndarray] = None,
    ) -> None:
        """
        Set a target linear velocity to maintain against damping.

        An internal P-controller will generate acceleration to track this velocity.
        This is useful for maintaining constant motion (e.g., lateral movement)
        while the external control law handles other aspects.

        Args:
            velocity: Target velocity [vx, vy, vz] in m/s, camera frame.
                     Pass None to disable velocity tracking.
            axis_mask: Optional boolean mask [mx, my, mz] to only track specific axes.
                      Default: track all axes where velocity is non-zero.

        Example:
            # Maintain constant lateral velocity of 10 m/s
            dynamics.set_target_linear_velocity(np.array([10.0, 0.0, 0.0]))
        """
        if velocity is None:
            self._target_linear_velocity = None
        else:
            self._target_linear_velocity = np.asarray(velocity).copy()
            if axis_mask is not None:
                # Store mask as part of target (non-tracked axes set to NaN)
                self._target_linear_velocity = np.where(
                    axis_mask, self._target_linear_velocity, np.nan
                )

    def set_target_angular_velocity(
        self,
        velocity: Optional[np.ndarray],
        axis_mask: Optional[np.ndarray] = None,
    ) -> None:
        """
        Set a target angular velocity to maintain against damping.

        An internal P-controller will generate angular acceleration to track this.

        Args:
            velocity: Target angular velocity [wx, wy, wz] in rad/s.
                     Pass None to disable velocity tracking.
            axis_mask: Optional boolean mask [mx, my, mz] to only track specific axes.
        """
        if velocity is None:
            self._target_angular_velocity = None
        else:
            self._target_angular_velocity = np.asarray(velocity).copy()
            if axis_mask is not None:
                self._target_angular_velocity = np.where(
                    axis_mask, self._target_angular_velocity, np.nan
                )

    def set_velocity_tracking_gain(self, gain: float) -> None:
        """
        Set the P-gain for velocity tracking.

        Higher gain = faster tracking but potential overshoot.
        Lower gain = slower, smoother tracking.

        Args:
            gain: Proportional gain (default: 10.0)
        """
        self._velocity_tracking_gain = gain

    # =========================================================================
    # State Query Methods
    # =========================================================================

    def get_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Get current camera pose.

        Returns:
            Tuple of (position, orientation) where:
                - position: [x, y, z] in world frame
                - orientation: Euler angles [rx, ry, rz] in radians (XYZ order)
        """
        return self.position.copy(), self.orientation.copy()

    def get_linear_velocity(self) -> np.ndarray:
        """Get current linear velocity [vx, vy, vz] in m/s, camera frame."""
        return self.linear_velocity.copy()

    def get_angular_velocity(self) -> np.ndarray:
        """Get current angular velocity [wx, wy, wz] in rad/s."""
        return self.angular_velocity.copy()

    def set_pose(self, position: np.ndarray, orientation: np.ndarray) -> None:
        """
        Directly set the camera pose (useful for initialization).

        Args:
            position: [x, y, z] in world frame
            orientation: Euler angles [rx, ry, rz] in radians (XYZ order)
        """
        self.position = np.asarray(position).copy()
        self.orientation = np.asarray(orientation).copy()

    def set_linear_velocity(self, velocity: np.ndarray) -> None:
        """
        Directly set linear velocity (useful for initialization).

        Args:
            velocity: [vx, vy, vz] in m/s, camera frame
        """
        self.linear_velocity = np.asarray(velocity).copy()

    def set_angular_velocity_state(self, velocity: np.ndarray) -> None:
        """
        Directly set angular velocity state (useful for initialization).

        Note: Named differently from set_target_angular_velocity to avoid confusion.

        Args:
            velocity: [wx, wy, wz] in rad/s
        """
        self.angular_velocity = np.asarray(velocity).copy()

    # =========================================================================
    # Integration
    # =========================================================================

    def step(self, dt: float) -> None:
        """
        Advance the simulation by one timestep.

        Integrates dynamics using semi-implicit Euler method (symplectic Euler):
            velocity(t+dt) = velocity(t) + acceleration(t) * dt
            position(t+dt) = position(t) + velocity(t+dt) * dt  # Uses NEW velocity

        This method is more stable than explicit Euler, especially with damping,
        and better preserves energy in oscillatory systems.

        Args:
            dt: Timestep in seconds
        """
        # Compute total accelerations
        linear_accel = self._compute_linear_acceleration()
        angular_accel = self._compute_angular_acceleration()

        # === Semi-Implicit Euler Integration ===
        # Key difference from explicit Euler: position/orientation updates use
        # the UPDATED velocities, not the old ones. This improves stability.

        # Update velocities FIRST (v_new = v_old + a * dt)
        self.linear_velocity += linear_accel * dt
        self.angular_velocity += angular_accel * dt

        # Update pose using the NEW velocities (semi-implicit)
        # Position update: transform camera-frame velocity to world-frame
        rotation_matrix = self._euler_to_rotation_matrix(self.orientation)
        world_velocity = rotation_matrix @ self.linear_velocity
        self.position += world_velocity * dt

        # Orientation update: uses NEW angular velocity (small angle approximation)
        # For large rotations, should use quaternion integration
        self.orientation += self.angular_velocity * dt

        # Normalize angles to [-pi, pi] to avoid numerical issues
        self.orientation = np.mod(self.orientation + np.pi, 2 * np.pi) - np.pi

        # Reset control inputs for next step
        self._clear_inputs()

    def _compute_linear_acceleration(self) -> np.ndarray:
        """Compute total linear acceleration from all sources."""
        # Direct acceleration input
        accel = self._linear_acceleration_input.copy()

        # Force input (divided by mass)
        accel += self._force_input / self.mass

        # Velocity tracking P-controller
        if self._target_linear_velocity is not None:
            for i in range(3):
                if not np.isnan(self._target_linear_velocity[i]):
                    error = self._target_linear_velocity[i] - self.linear_velocity[i]
                    accel[i] += self._velocity_tracking_gain * error

        # Damping (opposes motion)
        accel -= self.linear_damping * self.linear_velocity

        return accel

    def _compute_angular_acceleration(self) -> np.ndarray:
        """Compute total angular acceleration from all sources."""
        # Direct acceleration input
        accel = self._angular_acceleration_input.copy()

        # Torque input (divided by inertia, element-wise)
        accel += self._torque_input / self.inertia

        # Velocity tracking P-controller
        if self._target_angular_velocity is not None:
            for i in range(3):
                if not np.isnan(self._target_angular_velocity[i]):
                    error = self._target_angular_velocity[i] - self.angular_velocity[i]
                    accel[i] += self._velocity_tracking_gain * error

        # Damping (opposes motion)
        accel -= self.angular_damping * self.angular_velocity

        return accel

    def _clear_inputs(self) -> None:
        """Reset control inputs after integration step."""
        self._linear_acceleration_input = np.zeros(3)
        self._angular_acceleration_input = np.zeros(3)
        self._force_input = np.zeros(3)
        self._torque_input = np.zeros(3)

    @staticmethod
    def _euler_to_rotation_matrix(euler: np.ndarray) -> np.ndarray:
        """
        Convert Euler angles (XYZ order) to rotation matrix.

        Args:
            euler: Euler angles [rx, ry, rz] in radians

        Returns:
            3x3 rotation matrix
        """
        rx, ry, rz = euler

        # Rotation matrices for each axis
        cx, sx = np.cos(rx), np.sin(rx)
        cy, sy = np.cos(ry), np.sin(ry)
        cz, sz = np.cos(rz), np.sin(rz)

        # Combined rotation matrix (XYZ order: first X, then Y, then Z)
        # R = Rz @ Ry @ Rx
        R = np.array([
            [cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz],
            [cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz],
            [-sy, sx * cy, cx * cy],
        ])

        return R
