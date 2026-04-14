"""
Blender integration for DVS sensor simulation.

Provides a DVS sensor class that integrates with Blender's camera system.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import bpy
import mathutils
import numpy as np

from .dvs_sensor import DvsSensor

if TYPE_CHECKING:
    from numpy.typing import NDArray


class Blender_DvsSensor(DvsSensor):
    """DVS sensor with Blender camera integration.

    Extends DvsSensor to work with Blender's 3D environment, handling
    camera positioning, orientation, and optical parameters.

    Attributes:
        pixel_pitch: Pixel pitch in mm
        focal: Focal length in mm
        def_x: Sensor width in pixels
        def_y: Sensor height in pixels
        position: Camera position in Blender units [x, y, z]
        angle: Camera Euler angles in radians [rx, ry, rz]
        speed: Linear velocity in Blender units per second
        angular_speed: Angular velocity in radians per second
    """

    def __init__(self, name: str, use_numba: bool = True) -> None:
        """Create a new Blender-integrated DVS camera.

        Args:
            name: Name of the camera object in Blender
            use_numba: Use Numba JIT for event generation (2-5x faster per frame)
        """
        super().__init__(name, use_numba=use_numba)

        # Sensor parameters
        self.pixel_pitch: float = 0.015  # mm
        self.focal: float = 8.0  # mm
        self.def_x: int = 640  # pixels
        self.def_y: int = 640  # pixels

        # Camera state
        self.position: NDArray[np.float64] = np.array([0.0, 0.0, 0.0], dtype=float)
        self.angle: NDArray[np.float64] = np.array([0.0, 0.0, 0.0], dtype=float)
        self.speed: NDArray[np.float64] = np.array([0.0, 0.0, 0.0], dtype=float)
        self.angular_speed: NDArray[np.float64] = np.array([0.0, 0.0, 0.0], dtype=float)

        # Create Blender camera
        cam_data = bpy.data.cameras.new(name)
        self.cam = bpy.data.objects.new(name, cam_data)

    def set_sensor(self, nx: int, ny: int, pp: float) -> None:
        """Set the sensor resolution and pixel pitch.

        Args:
            nx: Width in pixels
            ny: Height in pixels
            pp: Pixel pitch in mm
        """
        self.pixel_pitch = pp
        self.def_x = nx
        self.def_y = ny
        self.cam.data.sensor_height = self.pixel_pitch * self.def_y
        self.cam.data.sensor_width = self.pixel_pitch * self.def_x
        self.shape = (nx, ny)

    def set_sensor_optics(self, focal: float) -> None:
        """Set the camera optics based on focal length.

        Args:
            focal: Focal length in mm
        """
        self.focal = focal
        self.cam.data.angle_x = 2 * math.atan(self.cam.data.sensor_width / (2 * self.focal))
        self.cam.data.angle_y = 2 * math.atan(self.cam.data.sensor_height / (2 * self.focal))

    def update_cam(self) -> None:
        """Update the Blender camera position and orientation from stored values."""
        self.cam.location = mathutils.Vector((self.position[0], self.position[1], self.position[2]))
        self.cam.rotation_euler = mathutils.Euler((self.angle[0], self.angle[1], self.angle[2]))

    def set_position(self, position: list[float] | NDArray[np.float64] | mathutils.Vector) -> None:
        """Set the camera position.

        Args:
            position: Position in Blender units [x, y, z]
        """
        self.position = np.array(position)
        self.cam.location = mathutils.Vector((position[0], position[1], position[2]))

    def set_angle(self, angle: list[float] | NDArray[np.float64] | mathutils.Euler) -> None:
        """Set the camera orientation.

        Args:
            angle: Euler angles in radians [rx, ry, rz]
        """
        self.angle = np.array(angle)
        self.cam.rotation_euler = mathutils.Euler((angle[0], angle[1], angle[2]))

    def set_speeds(
        self,
        speed: list[float] | NDArray[np.float64],
        angular_speed: list[float] | NDArray[np.float64],
    ) -> None:
        """Set the camera velocities.

        Args:
            speed: Linear velocity in Blender units per second [vx, vy, vz]
            angular_speed: Angular velocity in radians per second [wx, wy, wz]
        """
        self.speed = np.array(speed)
        self.angular_speed = np.array(angular_speed)

    def update_time(self, dt: float) -> None:
        """Advance the camera state by dt seconds.

        Updates position and orientation based on current velocities.

        Args:
            dt: Time step in seconds
        """
        self.position = self.position + self.speed * dt
        self.angle = self.angle + self.angular_speed * dt
        self.update_cam()

    def print_position(self) -> None:
        """Print the current camera position and orientation."""
        s1 = " x : %f, y : %f, z : %f \n" % (self.position[0], self.position[1], self.position[2])
        print(s1)
        s2 = " a1 : %f, a2 : %f, a3 : %f \n" % (self.angle[0], self.angle[1], self.angle[2])
        print(s2)
