"""
IEBCS DVS Simulator - Dynamic Vision Sensor simulation with Blender integration.

This package provides tools for simulating DVS (Dynamic Vision Sensor) cameras,
including event generation, noise modeling, and integration with Blender.

Main components:
- DvsSensor: Core DVS simulation implementing ICNS and ESIM models
- Blender_DvsSensor: Blender-integrated DVS camera
- EventBuffer: Efficient storage and manipulation of DVS events
- EventDisplay: OpenCV-based event visualization
"""

from .dvs_sensor import NOISE_FREQ, NOISE_MEASURE, DvsSensor
from .event_buffer import EventBuffer
from .event_display import EventDisplay

# Blender-dependent imports are not included in __all__ to avoid import errors
# when Blender is not available. Import them explicitly when needed:
#   from iebcs_dvs.dvs_sensor_blender import Blender_DvsSensor

__all__ = [
    # Core classes
    "DvsSensor",
    "EventBuffer",
    "EventDisplay",
    # Constants
    "NOISE_FREQ",
    "NOISE_MEASURE",
]
