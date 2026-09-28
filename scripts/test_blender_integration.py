"""
Simple closed-loop test for DVS camera with fixation.

A basic test that moves the camera laterally while maintaining
angular velocity to keep a target object in view. Uses CameraDynamics
for physics-based motion instead of direct mathutils pose manipulation.

This script is useful for verifying that:
1. The DVS sensor generates events correctly
2. The camera dynamics integration works
3. The basic control loop structure is correct

Usage:
    blender scripts/scenes/fixation_cube.blend --python scripts/test_blender_integration.py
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

import bpy
import cv2
import numpy as np

from iebcs_dvs.dvs_sensor import EventBuffer
from iebcs_dvs.dvs_sensor_blender import Blender_DvsSensor
from iebcs_dvs.event_display import EventDisplay

from camera_dynamics import CameraDynamics


class SimpleClosedLoop:
    """Simple closed-loop camera control with DVS sensor."""

    def __init__(self) -> None:
        self.scene = bpy.context.scene

        # Replace the default camera with a DVS sensor
        if "Camera" in bpy.data.objects:
            def_cam = bpy.data.objects["Camera"]
            self.dvs_cam = Blender_DvsSensor("EventCamera")
            self.dvs_cam.set_position(def_cam.location)
            self.dvs_cam.set_angle(def_cam.rotation_euler)

            # Initialize the DVS sensor
            self.dvs_cam.set_sensor(nx=360, ny=240, pp=0.015)
            self.dvs_cam.set_dvs_sensor(
                th_pos=0.15,
                th_neg=0.15,
                th_n=0.05,
                lat=500,
                tau=300,
                jit=100,
                bgn=0.0001,
            )
            self.dvs_cam.set_sensor_optics(10)
            self.scene.camera = self.dvs_cam.cam

            bpy.data.objects.remove(def_cam)
            self.scene.collection.objects.link(self.dvs_cam.cam)
        else:
            print("A default camera needs to exist in the scene!")
            print("Exiting...")
            sys.exit(-2)

        self.scene.render.image_settings.file_format = "PNG"
        self.scene.render.filepath = "/tmp/blender_render/render_image.png"
        self.scene.render.resolution_x = self.dvs_cam.def_x
        self.scene.render.resolution_y = self.dvs_cam.def_y

        # Initialize camera dynamics for physics-based control
        initial_position = np.array(self.dvs_cam.cam.location)
        initial_orientation = np.array(self.dvs_cam.cam.rotation_euler)
        self.camera_dynamics = CameraDynamics(
            angular_damping=0.5,
            linear_damping=0.5,
            initial_position=initial_position,
            initial_orientation=initial_orientation,
        )

    def start(self) -> None:
        """Start the simulation."""
        self._run()

    def _run(self) -> None:
        """Main simulation loop."""
        DT_US = 1000
        TOTAL_ITER = 100
        event_display = EventDisplay(
            "Events", self.dvs_cam.def_x, self.dvs_cam.def_y, DT_US
        )
        event_buffer = EventBuffer(0)

        print("Starting simulation...")
        print(
            f"Simulation will run for {TOTAL_ITER} iterations = "
            f"{TOTAL_ITER * DT_US / 1e6} seconds"
        )

        dvs_cam_locs: list = []
        dvs_cam_rots: list = []
        dt_seconds = DT_US / 1e6

        # Target lateral velocity (X-axis in camera frame)
        TARGET_VX = 100.0  # m/s

        for ix in range(TOTAL_ITER):
            self.dvs_cam.print_position()

            bpy.ops.render.render(write_still=True)

            dvs_cam_locs.append(self.dvs_cam.cam.location.copy())
            dvs_cam_rots.append(self.dvs_cam.cam.rotation_euler.copy())

            img = cv2.imread(self.scene.render.filepath)

            if ix == 0:
                self.dvs_cam.init_image(img)
            else:
                events = self.dvs_cam.update(img, DT_US)
                event_display.update(events, DT_US)
                event_buffer.increase_ev(events)

                # Calculate distance between the camera and the cube
                cube_loc = bpy.data.objects["Cube"].location
                cam_loc = self.dvs_cam.cam.location
                distance = (cube_loc - cam_loc).length

                # Angular velocity for fixation: w = v / r
                target_wz = TARGET_VX / distance

                # Set target velocities in camera dynamics
                # X-axis: lateral motion, Z-axis: yaw rotation (Blender convention)
                self.camera_dynamics.set_target_linear_velocity(
                    np.array([TARGET_VX, 0.0, 0.0])
                )
                self.camera_dynamics.set_target_angular_velocity(
                    np.array([0.0, 0.0, target_wz])
                )

                # Integrate dynamics
                self.camera_dynamics.step(dt_seconds)

                # Apply new pose to Blender camera
                new_position, new_orientation = self.camera_dynamics.get_pose()
                self.dvs_cam.set_position(new_position)
                self.dvs_cam.set_angle(new_orientation)

            cv2.imshow("Image", img)
            cv2.waitKey(1)

        cv2.destroyAllWindows()
        print("Simulation finished!")

        print("Writing keyframes for trajectory...")
        for ix, (loc, rot) in enumerate(zip(dvs_cam_locs, dvs_cam_rots)):
            self.dvs_cam.cam.location = loc
            self.dvs_cam.cam.rotation_euler = rot
            self.dvs_cam.cam.keyframe_insert(data_path="location", frame=ix)
            self.dvs_cam.cam.keyframe_insert(data_path="rotation_euler", frame=ix)
        print("Keyframes written!")


if __name__ == "__main__":
    scl = SimpleClosedLoop()
    scl.start()
