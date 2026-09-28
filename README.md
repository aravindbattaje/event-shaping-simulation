# A-CMAX (Active Contrast Maximization) in a Simulated Environment

This repository contains **A-IEBCS**, a closed-loop event-camera simulator, together with reference implementations of A-CMAX controllers for fixation and constant-divergence approach, and the Blender scenes used in the accompanying experiments.

A-CMAX inverts the Contrast Maximization framework for real-time control: instead of searching for the motion parameter that best explains a recorded event stream, the target parameter is fixed at the value corresponding to a desired behavior (fixation, constant divergence), and the sharpness gradient at that target is used as an acceleration command that physically reshapes the event stream toward the target shape.

A-IEBCS extends [IEBCS](https://github.com/neuromorphicsystems/IEBCS) — the ICNS event-generation model used here is ported from IEBCS — by wrapping it in a closed loop with Blender: each simulation step renders the current camera view, generates events, passes them to the A-CMAX controller, and applies the resulting command to the camera's 6-DOF dynamics before the next render. This lets A-CMAX be tested in its native acceleration-level setting on a lightweight simulated actuator, which is not otherwise easy to do on physical hardware.

## License

This project is licensed under **GPL-3.0** (see `LICENSE`). The copyleft is inherited from IEBCS, which is itself GPL-3.0; the `iebcs_dvs` package under `simulator/src/` is a derivative of IEBCS and retains that license. Please credit both this work and IEBCS if you build on it.

## Project Structure

```
event-shaping-simulation/
├── iwe/                    # Image Warped Events library (PyTorch-based)
│   └── src/
│       └── image_warped_events/
├── simulator/              # A-IEBCS DVS simulator (derived from IEBCS)
│   └── src/
│       └── iebcs_dvs/
└── scripts/                # Closed-loop controllers, experiment runners, plots
    ├── scenes/             # Blender scene files (.blend)
    └── data/               # DVS noise distributions (experiments go here at runtime)
```

## Installation

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

### Prerequisites

- [uv](https://docs.astral.sh/uv/getting-started/installation/) (Python and venv are managed automatically)
- Blender 4.5.x LTS (for running simulations)

### Setup

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh
# ...or follow your favorite way to install uv

# Sync the project (downloads Python 3.11, creates .venv, installs all deps)
uv sync
```

This will:

- Download Python 3.11 (pinned to match Blender 4.5.x's bundled Python)
- Create a `.venv/` virtual environment
- Install all dependencies (numpy, torch, opencv-python, etc.)

### Running Scripts with Blender

```bash
blender scripts/scenes/fixation_cube.blend --python scripts/test_blender_integration.py
```

Or for the full fixation control:

```bash
blender scripts/scenes/fixation_cube.blend --python scripts/run_fixation_controller.py
```

**Note**: The `run_*.py` and `test_*.py` Blender scripts include a path setup
preamble at the top. This is necessary because Blender's embedded Python doesn't
process `.pth` files or standard Python startup mechanisms, so paths must be
bootstrapped manually. See `_setup_paths.py` for the actual path configuration.

## Available Scripts

| Script | Description |
|--------|-------------|
| `run_fixation_controller.py` | Fixation control using A-CMAX (angular velocity regulation) |
| `run_divergence_controller.py` | Divergence control using A-CMAX (constant-divergence approach) |
| `run_experiment.py` | Fixation experiment runner — sweeps velocities across scenes |
| `run_divergence_experiment.py` | Divergence experiment runner — sweeps D* values across scenes |
| `plot_experiment.py` | Plots fixation experiment results |
| `plot_divergence_experiment.py` | Plots divergence results with theoretical overlays |
| `plot_paper_errors.py` | Paper-quality error plots with mean ± std bands across velocity groups |
| `fixation_config.py` | `FixationConfig` dataclass — fixation controller parameters |
| `divergence_config.py` | `DivergenceConfig` dataclass — divergence controller parameters |
| `camera_dynamics.py` | Physics-based 6-DOF camera dynamics module |
| `test_blender_integration.py` | Blender integration smoke test with DVS and camera dynamics |
| `test_divergence_iwe.py` | Divergence IWE model verification (standalone, no Blender) |
| `test_divergence_dynamics.py` | Camera dynamics forward-translation verification (standalone) |
| `scenes/create_scene.py` | Generates Blender scenes with configurable geometry, textures, distance, and lighting (Blender script) |
| `_setup_paths.py` | Auto-configures Python paths for Blender compatibility (imported by scripts) |

## Available Scenes

### Fixation scenes

| Scene | Description |
|-------|-------------|
| `fixation_cube.blend` | Hand-made cube target with image texture, centered |
| `fixation_cube_offset.blend` | Hand-made cube target, 1.0m X offset |
| `fixation_voronoi_{geom}_{dist}m.blend` | Generated 3D objects with baked voronoi texture |
| `fixation_voronoi_{geom}_{dist}m_offset.blend` | Same, with 1.0m X offset |

Generated fixation scenes cover 3 geometry types (`cube3d`, `capsule`, `sphere`) at 5 distances (`4m`, `6m`, `10m`, `16m`, `25m`), with centered and offset variants (30 scenes total). Object sizes are scaled with distance to maintain ~50px apparent size at f=4mm.

### Divergence scenes

| Scene | Description |
|-------|-------------|
| `divergence_voronoi_5m.blend` | Voronoi plane at 5m, uniform lighting |
| `divergence_voronoi_10m.blend` | Voronoi plane at 10m, uniform lighting |
| `divergence_voronoi_20m.blend` | Voronoi plane at 20m, uniform lighting |

Large (10m) textured planes with baked voronoi texture (scale=25) and uniform lighting. The camera approaches along the optical axis toward the plane.

### Generating custom scenes

`scripts/scenes/create_scene.py` generates Blender scenes with configurable geometry, textures, camera distance, lighting, and naming.

Available geometry types:

- **plane** (default): Flat plane facing camera (legacy)
- **cube3d**: 3D cube with slight rotation for diverse edge orientations
- **capsule**: Vertical cylinder
- **sphere**: UV sphere

Available texture types:

- **voronoi** (default): Voronoi cell pattern with edges at diverse orientations. Ideal for DVS.
- **checkerboard**: Regular grid pattern.
- **plain**: Uniform brightness (debugging).

**Important**: Use `--bake-textures` for all generated scenes. This bakes procedural textures (voronoi, checkerboard) into image textures, eliminating per-frame GPU shader compilation overhead (`MTLCompilerService` on macOS). Without baking, procedural textures cause ~100% CPU overhead from continuous shader recompilation.

```bash
# 3D cube with voronoi texture at 10m, baked (recommended)
blender -b --python scripts/scenes/create_scene.py -- \
    --geometry-type cube3d --object-type voronoi --distance 10 \
    --object-size 1.9 --bake-textures --name fixation_voronoi_cube3d_10m

# Sphere at 25m with offset, uniform lighting, baked
blender -b --python scripts/scenes/create_scene.py -- \
    --geometry-type sphere --distance 25 --object-size 4.7 \
    --target-offset 1.0 0 0 --lighting-mode uniform \
    --bake-textures --name fixation_voronoi_sphere_25m_offset

# Legacy flat plane (without baking for example)
blender -b --python scripts/scenes/create_scene.py -- \
    --object-type plain --name fixation_plain
```

Run `blender -b --python scripts/scenes/create_scene.py -- --help` for all options.

## Running Experiments

The fixation controller supports background (headless) execution and configurable
parameters, enabling automated evaluation sweeps.

### Single background run

```bash
blender scripts/scenes/fixation_cube.blend -b --python scripts/run_fixation_controller.py
```

Override parameters with `--config.<param>` flags (everything after `--` is passed to the script):

```bash
blender scripts/scenes/fixation_cube.blend -b --python scripts/run_fixation_controller.py -- \
    --experiment my_experiment --config.target-lateral-velocity -10.0 --config.angular-damping 2.5
```

You can also load a full config from a JSON file (CLI flags still override individual fields on top):

```bash
blender scripts/scenes/fixation_cube.blend -b --python scripts/run_fixation_controller.py -- \
    --experiment my_experiment --config-json path/to/config.json --config.angular-damping 3.0
```

Results are saved under `scripts/data/experiments/<experiment_name>/run_NNN/run_log.npz`.
Each experiment directory also contains an `experiment.json` with the git hash at the
time of creation.

### Experiment runner

`run_experiment.py` automates sweeping parameters across scenes. It spawns one
Blender background process per combination. All controller parameters from
`FixationConfig` are available as `--config.<param>` flags.

```bash
# Default sweep: 2 scenes × sinusoidal velocity, 1000 iterations each
uv run python scripts/run_experiment.py --experiment velocity_sweep

# Constant velocity mode with velocity sweep
uv run python scripts/run_experiment.py --experiment const_sweep \
    --config.velocity-mode constant --velocities -10 -5 0 5 10

# Override controller parameters
uv run python scripts/run_experiment.py --experiment gain_sweep \
    --config.jacobian-gain 1e8 --config.use-polarity

# Quick test (fewer iterations, single scene)
uv run python scripts/run_experiment.py --experiment quick_test \
    --scenes fixation_cube.blend --config.total-iter 100
```

### Plotting fixation results

`plot_experiment.py` loads all runs from an experiment and generates per-scene plots:

- **Object center drift** — projected target position on the image plane over time
- **Angular velocity tracking** — actual vs reference angular velocity
- **Sharpness loss** — IWE loss convergence (log scale)

```bash
uv run python scripts/plot_experiment.py --experiment velocity_sweep
uv run python scripts/plot_experiment.py --experiment velocity_sweep --save
```

### Fixation parameters

All parameters are defined in `scripts/fixation_config.py` (`FixationConfig` dataclass)
and exposed as `--config.<param>` CLI flags via [tyro](https://brentyi.github.io/tyro/).

Key parameters:

| CLI flag | Default | Description |
|----------|---------|-------------|
| `--config.target-lateral-velocity` | -5.0 | Camera lateral velocity (m/s, for constant mode) |
| `--config.velocity-mode` | sinusoidal | `constant`, `sinusoidal`, or `clipped_sinusoidal` |
| `--config.angular-damping` | 0.5 | Angular velocity damping coefficient |
| `--config.jacobian-gain` | 1e7 | Jacobian gain for control signal |
| `--config.sharpness-function-type` | variance | Loss function (`variance`, `image_area`, `poisson`) |
| `--config.total-iter` | 1000 | Number of simulation steps (each step = 1ms) |
| `--config.sliding-window-ms` | 5 | Event buffer sliding window duration in milliseconds |
| `--config.dvs-th-pos` / `--config.dvs-th-neg` | 0.05 | DVS event thresholds |
| `--config.centroid-centering-gain` | 0.0 | P-gain for centroid-based position centering (0 = disabled) |
| `--config.disturbance-torque-sigma` | 0.0 | OU disturbance torque amplitude in N·m (0 = disabled) |

## Divergence Controller

The divergence controller regulates visual divergence D = v_Z / Z during approach
to a surface. Maintaining constant D produces exponential deceleration without
measuring distance or velocity — the A-CMAX gradient signal alone drives the behavior.

Both controllers implement the same control law (`a = -γ · ∂f/∂θ`), with the
sign mapping from IWE parameter space to Blender actuator space handled explicitly
at the acceleration command step.

### Single divergence run

```bash
blender scripts/scenes/divergence_voronoi_10m.blend -b \
    --python scripts/run_divergence_controller.py -- \
    --experiment my_div_experiment --config.target-divergence -1.0
```

### Divergence experiment runner

`run_divergence_experiment.py` sweeps target divergence values across scenes.
Initial approach velocity is auto-computed as |D\*| × Z₀ by default.

```bash
# Default sweep: 3 scenes × 3 D* values
uv run python scripts/run_divergence_experiment.py --experiment div_sweep

# Custom D* values and scenes
uv run python scripts/run_divergence_experiment.py --experiment div_test \
    --scenes divergence_voronoi_10m.blend --divergences -0.7 -1.0 -1.3

# Quick test
uv run python scripts/run_divergence_experiment.py --experiment div_quick \
    --scenes divergence_voronoi_10m.blend --divergences -1.0 --config.total-iter 500
```

### Plotting divergence results

```bash
uv run python scripts/plot_divergence_experiment.py --experiment div_sweep
uv run python scripts/plot_divergence_experiment.py --experiment div_sweep --save
```

Plots distance, velocity, and measured divergence over time, with theoretical
constant-divergence profiles overlaid.

### Divergence parameters

Defined in `scripts/divergence_config.py` (`DivergenceConfig` dataclass).

| CLI flag | Default | Description |
|----------|---------|-------------|
| `--config.target-divergence` | -1.0 | Target D\* in s⁻¹ (negative for approach) |
| `--config.initial-approach-velocity` | 0.0 | Initial \|v_Z\| in m/s (0 = auto from \|D\*\| × Z₀) |
| `--config.jacobian-gain` | 5e6 | Jacobian gain (\|v_Z\| scaling makes effective gain higher) |
| `--config.linear-damping` | 0.05 | Linear velocity damping (low for approach axis) |
| `--config.sliding-window-ms` | 10 | Event buffer window (larger than fixation for stable gradient) |
| `--config.dvs-th-pos` / `--config.dvs-th-neg` | 0.1 | DVS event thresholds |
| `--config.total-iter` | 3000 | Simulation steps (each = 1ms) |
| `--config.min-distance` | 0.5 | Stop when camera is within this distance of surface (m) |
| `--config.instability-event-threshold` | -1 | Max buffer events before abort (-1 = disabled) |

## Coordinate System Note

**Important**: There is a coordinate system difference between modules:

- **Blender & camera_dynamics**: Standard Blender convention (Y-forward, Z-up)
- **Control loop & image_warped_events**: Different convention (Y and Z are flipped)

See documentation in individual modules for coordinate transformation details.
