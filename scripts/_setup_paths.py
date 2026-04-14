"""
Path setup for Blender scripts.

Import this module at the top of any Blender script to ensure
all project packages are available, regardless of how Blender
was invoked.

Usage:
    import _setup_paths  # noqa: F401 (must be first import)

    # Then import project packages normally
    from iebcs_dvs.dvs_sensor import EventBuffer
    from image_warped_events import ImageWarpedEventsEvaluator
"""
import os
import sys

# Get the project root (parent of scripts/)
_scripts_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_scripts_dir)

# Paths to add for editable installs to work in Blender
_paths_to_add = [
    _scripts_dir,                                    # For camera_dynamics, etc.
    os.path.join(_project_root, "simulator", "src"), # For iebcs_dvs
    os.path.join(_project_root, "iwe", "src"),       # For image_warped_events
]

# Also add site-packages for third-party deps (numpy, torch, cv2, etc.)
# Try to find the virtualenv's site-packages
_venv_candidates = [".venv", ".env", "venv"]
for _venv_name in _venv_candidates:
    _venv_path = os.path.join(_project_root, _venv_name)
    if os.path.isdir(_venv_path):
        # Find site-packages (handles different Python versions)
        _lib_path = os.path.join(_venv_path, "lib")
        if os.path.isdir(_lib_path):
            for _pydir in os.listdir(_lib_path):
                if _pydir.startswith("python"):
                    _site_packages = os.path.join(_lib_path, _pydir, "site-packages")
                    if os.path.isdir(_site_packages):
                        _paths_to_add.append(_site_packages)
                        break
        break

# Add paths to sys.path (prepend to take precedence)
for _path in reversed(_paths_to_add):
    if _path not in sys.path:
        sys.path.insert(0, _path)
