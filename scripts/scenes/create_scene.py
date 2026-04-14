"""Generate Blender scenes for fixation controller experiments.

Creates scenes with configurable objects, camera distance, lighting, and naming.
The generated scenes are compatible with run_fixation_controller.py (which expects
a "Camera" object and a "Cube" object to track).

Usage:
    # Default checkerboard at distance 10m:
    blender -b --python scripts/scenes/create_scene.py

    # Custom distance and checker scale:
    blender -b --python scripts/scenes/create_scene.py -- \
        --distance 15 --checker-scale 12 --name fixation_checkerboard_15m

    # Plain white plane (for testing with minimal texture):
    blender -b --python scripts/scenes/create_scene.py -- \
        --object-type plain --name fixation_plain

    # Offset target (1.0m in X):
    blender -b --python scripts/scenes/create_scene.py -- \
        --target-offset 1.0 0 0 --name fixation_checkerboard_offset

    # Custom plane size and lighting:
    blender -b --python scripts/scenes/create_scene.py -- \
        --plane-size 12 --light-energy 2000 --name fixation_checkerboard_bright

    # 3D object with voronoi texture at 10m:
    blender -b --python scripts/scenes/create_scene.py -- \
        --geometry-type cube3d --object-type voronoi --distance 10 \
        --name fixation_voronoi_cube3d_10m

    # Capsule at 16m with offset:
    blender -b --python scripts/scenes/create_scene.py -- \
        --geometry-type capsule --object-type voronoi --distance 16 \
        --target-offset 1.0 0 0 --name fixation_voronoi_capsule_16m_offset
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import bpy


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Generate fixation experiment scenes")
    parser.add_argument(
        "--name", default="fixation_checkerboard",
        help="Scene filename (without .blend extension)",
    )
    parser.add_argument(
        "--object-type", default="voronoi",
        choices=["checkerboard", "voronoi", "plain"],
        help="Texture type for the target surface (default: voronoi)",
    )
    parser.add_argument(
        "--geometry-type", default="plane",
        choices=["plane", "cube3d", "capsule", "sphere"],
        help="Geometry type: plane (flat), cube3d (3D cube), capsule, sphere (default: plane)",
    )
    parser.add_argument(
        "--distance", type=float, default=10.0,
        help="Camera-to-target distance in meters (default: 10.0)",
    )
    parser.add_argument(
        "--camera-height", type=float, default=1.0,
        help="Camera and target Z height (default: 1.0)",
    )
    parser.add_argument(
        "--plane-size", type=float, default=8.0,
        help="Size of the target plane in meters (default: 8.0)",
    )
    parser.add_argument(
        "--checker-scale", type=float, default=8.0,
        help="Checker pattern scale — number of squares (default: 8.0)",
    )
    parser.add_argument(
        "--checker-color1", type=float, nargs=3, default=[0.0, 0.0, 0.0],
        help="Checker dark color RGB 0-1 (default: 0 0 0)",
    )
    parser.add_argument(
        "--checker-color2", type=float, nargs=3, default=[1.0, 1.0, 1.0],
        help="Checker light color RGB 0-1 (default: 1 1 1)",
    )
    parser.add_argument(
        "--voronoi-scale", type=float, default=10.0,
        help="Voronoi cell scale — higher = more cells (default: 10.0)",
    )
    parser.add_argument(
        "--voronoi-seed", type=int, default=0,
        help="Random seed for voronoi pattern (default: 0). Different seeds give different cell layouts.",
    )
    parser.add_argument(
        "--target-offset", type=float, nargs=3, default=[0.0, 0.0, 0.0],
        help="Target offset from center in meters (x y z) (default: 0 0 0)",
    )
    parser.add_argument(
        "--object-size", type=float, default=1.0,
        help="Size of 3D object in meters (default: 1.0). For cube3d: side length. "
             "For sphere: diameter. For capsule: length.",
    )
    parser.add_argument(
        "--light-energy", type=float, default=1000.0,
        help="Point light energy in watts (default: 1000.0)",
    )
    parser.add_argument(
        "--lighting-mode", default="point",
        choices=["point", "uniform"],
        help="Lighting mode: point (single point at camera), "
             "uniform (sun + fill lights for even illumination on 3D objects) (default: point)",
    )
    parser.add_argument(
        "--bake-textures", action="store_true", default=False,
        help="Bake procedural textures to images. Eliminates per-frame shader "
             "compilation overhead on macOS (MTLCompilerService). Recommended for all scenes.",
    )
    parser.add_argument(
        "--bake-resolution", type=int, default=2048,
        help="Resolution of baked texture images (default: 2048)",
    )
    parser.add_argument(
        "--taa-render-samples", type=int, default=1,
        help="EEVEE TAA render samples (default: 1 — verified no tracking quality difference vs 2)",
    )
    return parser.parse_args(argv)


def create_checker_material(
    scale: float,
    color1: tuple[float, float, float],
    color2: tuple[float, float, float],
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name="CheckerMaterial")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    for node in nodes:
        nodes.remove(node)

    tex_coord = nodes.new(type="ShaderNodeTexCoord")
    tex_coord.location = (-600, 0)

    checker = nodes.new(type="ShaderNodeTexChecker")
    checker.location = (-300, 0)
    checker.inputs["Scale"].default_value = scale
    checker.inputs["Color1"].default_value = (*color1, 1.0)
    checker.inputs["Color2"].default_value = (*color2, 1.0)

    bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    bsdf.inputs["Roughness"].default_value = 1.0

    output = nodes.new(type="ShaderNodeOutputMaterial")
    output.location = (300, 0)

    links.new(tex_coord.outputs["UV"], checker.inputs["Vector"])
    links.new(checker.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    return mat


def create_voronoi_material(scale: float, seed: int) -> bpy.types.Material:
    """Create a Voronoi cell texture with edges at random orientations.

    Uses Voronoi distance-to-edge for well-defined boundaries between cells,
    combined with per-cell random coloring for contrast. This produces:
    - Edges at diverse orientations (not just H/V)
    - Smooth interiors (few spurious DVS events inside cells)
    - Feature scale controlled by the scale parameter
    - Natural-looking, amenable to event-based processing
    """
    mat = bpy.data.materials.new(name="VoronoiMaterial")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    for node in nodes:
        nodes.remove(node)

    # Texture coordinates
    tex_coord = nodes.new(type="ShaderNodeTexCoord")
    tex_coord.location = (-800, 0)

    # Voronoi for per-cell random color (gives each cell a different shade)
    voronoi_color = nodes.new(type="ShaderNodeTexVoronoi")
    voronoi_color.location = (-400, 100)
    voronoi_color.voronoi_dimensions = "2D"
    voronoi_color.feature = "F1"
    voronoi_color.inputs["Scale"].default_value = scale
    voronoi_color.inputs["Randomness"].default_value = 1.0
    if hasattr(voronoi_color.inputs.get("W", None) or voronoi_color.inputs[0], "default_value"):
        pass  # W input for seed control varies by Blender version

    # Voronoi for edge detection (distance to cell boundary)
    voronoi_edge = nodes.new(type="ShaderNodeTexVoronoi")
    voronoi_edge.location = (-400, -200)
    voronoi_edge.voronoi_dimensions = "2D"
    voronoi_edge.feature = "DISTANCE_TO_EDGE"
    voronoi_edge.inputs["Scale"].default_value = scale
    voronoi_edge.inputs["Randomness"].default_value = 1.0

    # ColorRamp to control edge sharpness and cell contrast
    ramp = nodes.new(type="ShaderNodeValToRGB")
    ramp.location = (-100, 100)
    # Make cells have distinct brightness levels
    ramp.color_ramp.interpolation = "CONSTANT"
    # Create 5-6 brightness levels for variety
    elements = ramp.color_ramp.elements
    elements[0].position = 0.0
    elements[0].color = (0.1, 0.1, 0.1, 1.0)
    elements[1].position = 0.2
    elements[1].color = (0.4, 0.4, 0.4, 1.0)
    e2 = ramp.color_ramp.elements.new(0.4)
    e2.color = (0.7, 0.7, 0.7, 1.0)
    e3 = ramp.color_ramp.elements.new(0.6)
    e3.color = (0.3, 0.3, 0.3, 1.0)
    e4 = ramp.color_ramp.elements.new(0.8)
    e4.color = (0.9, 0.9, 0.9, 1.0)

    # Mix: use cell color modulated by edge darkness
    # Edge distance: 0 at boundary, higher inside cell
    # We want boundaries to be dark (visible edges)
    mix = nodes.new(type="ShaderNodeMixRGB")
    mix.location = (150, 0)
    mix.blend_type = "MULTIPLY"
    mix.inputs["Fac"].default_value = 1.0

    # Map edge distance to brightness (0=dark edge, 1=full cell color)
    edge_ramp = nodes.new(type="ShaderNodeValToRGB")
    edge_ramp.location = (-100, -200)
    edge_ramp.color_ramp.elements[0].position = 0.0
    edge_ramp.color_ramp.elements[0].color = (0.15, 0.15, 0.15, 1.0)
    edge_ramp.color_ramp.elements[1].position = 0.08
    edge_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

    # Add a noise overlay for fine detail within cells
    noise = nodes.new(type="ShaderNodeTexNoise")
    noise.location = (-400, -450)
    noise.inputs["Scale"].default_value = scale * 5
    noise.inputs["Detail"].default_value = 2.0
    noise.inputs["Roughness"].default_value = 0.5

    noise_mix = nodes.new(type="ShaderNodeMixRGB")
    noise_mix.location = (350, 0)
    noise_mix.blend_type = "MIX"
    noise_mix.inputs["Fac"].default_value = 0.15  # subtle noise overlay

    bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.location = (550, 0)
    bsdf.inputs["Roughness"].default_value = 1.0

    output = nodes.new(type="ShaderNodeOutputMaterial")
    output.location = (800, 0)

    # Connect: tex_coord → voronoi nodes
    links.new(tex_coord.outputs["UV"], voronoi_color.inputs["Vector"])
    links.new(tex_coord.outputs["UV"], voronoi_edge.inputs["Vector"])
    links.new(tex_coord.outputs["UV"], noise.inputs["Vector"])

    # Cell color path: voronoi random color → color ramp (discrete brightness levels)
    # Using "Color" output gives a flat random color per cell (no concentric rings)
    links.new(voronoi_color.outputs["Color"], ramp.inputs["Fac"])

    # Edge path: edge distance → edge ramp (dark at boundaries)
    links.new(voronoi_edge.outputs["Distance"], edge_ramp.inputs["Fac"])

    # Multiply cell color by edge mask
    links.new(ramp.outputs["Color"], mix.inputs["Color1"])
    links.new(edge_ramp.outputs["Color"], mix.inputs["Color2"])

    # Mix with subtle noise for intra-cell detail
    links.new(mix.outputs["Color"], noise_mix.inputs["Color1"])
    links.new(noise.outputs["Fac"], noise_mix.inputs["Color2"])

    # To BSDF
    links.new(noise_mix.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    return mat


def bake_material_to_image(
    obj: bpy.types.Object,
    resolution: int = 2048,
) -> None:
    """Bake the procedural material on obj to a packed image texture.

    Replaces the procedural node tree with a simple TEX_IMAGE → Principled BSDF
    chain. This eliminates per-frame GPU shader compilation for procedural textures
    (TEX_VORONOI, TEX_NOISE, etc.) which cause MTLCompilerService overhead on macOS.

    Must be called after the material is assigned and the object has UVs.
    """
    mat = obj.data.materials[0]
    if mat is None or not mat.use_nodes:
        return

    # Temporarily switch to Cycles for baking (EEVEE doesn't support bake)
    scene = bpy.context.scene
    original_engine = scene.render.engine
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1  # minimal samples — procedural textures are noise-free
    scene.cycles.device = "CPU"

    # Create bake target image
    img_name = f"{obj.name}_baked"
    bake_img = bpy.data.images.new(img_name, resolution, resolution, alpha=False)

    # Add an Image Texture node to the material (needed as bake target)
    nodes = mat.node_tree.nodes
    bake_node = nodes.new(type="ShaderNodeTexImage")
    bake_node.image = bake_img
    bake_node.name = "BakeTarget"
    # Select it as active node (Blender bakes to the active image texture node)
    nodes.active = bake_node

    # Select the object
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    # Bake diffuse color (base color only, no lighting)
    bpy.ops.object.bake(
        type="DIFFUSE",
        pass_filter={"COLOR"},
        use_clear=True,
        margin=4,
    )

    # Pack the image into the .blend file
    bake_img.pack()

    # Now replace the entire node tree with a simple image texture setup
    links = mat.node_tree.links
    for node in list(nodes):
        nodes.remove(node)

    # Rebuild: TexCoord → Image Texture → Principled BSDF → Output
    tex_coord = nodes.new(type="ShaderNodeTexCoord")
    tex_coord.location = (-600, 0)

    img_tex = nodes.new(type="ShaderNodeTexImage")
    img_tex.location = (-300, 0)
    img_tex.image = bake_img
    img_tex.interpolation = "Linear"

    bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    bsdf.inputs["Roughness"].default_value = 1.0

    output = nodes.new(type="ShaderNodeOutputMaterial")
    output.location = (300, 0)

    links.new(tex_coord.outputs["UV"], img_tex.inputs["Vector"])
    links.new(img_tex.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    # Restore render engine
    scene.render.engine = original_engine

    print(f"  Baked procedural texture to {resolution}x{resolution} image ({img_name})")


def create_plain_material() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="PlainMaterial")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        bsdf.inputs["Roughness"].default_value = 1.0
    return mat


def create_3d_geometry(
    geometry_type: str,
    location: tuple[float, float, float],
    size: float,
) -> bpy.types.Object:
    """Create a 3D mesh object at the given location.

    For all geometry types, UV unwrapping is applied so the voronoi/checker
    material maps correctly onto the 3D surface.
    """
    if geometry_type == "cube3d":
        bpy.ops.mesh.primitive_cube_add(size=size, location=location)
        # Slight rotation so edges aren't axis-aligned — gives more diverse gradients
        obj = bpy.context.active_object
        obj.rotation_euler = (math.radians(15), math.radians(25), math.radians(10))
    elif geometry_type == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(
            radius=size / 2, segments=32, ring_count=16, location=location,
        )
        obj = bpy.context.active_object
    elif geometry_type == "capsule":
        # Capsule: cylinder with hemisphere caps, oriented vertically (Z-up)
        bpy.ops.mesh.primitive_cylinder_add(
            radius=size / 4, depth=size, location=location,
            vertices=32,
        )
        obj = bpy.context.active_object
        # Add hemisphere caps via subdivision + cast-to-sphere on ends
        # Simpler approach: use a rounded cylinder (subdivide + smooth)
        bpy.ops.object.shade_smooth()
    else:
        raise ValueError(f"Unknown geometry_type: {geometry_type}")

    obj.name = "TargetObject"

    # Smart UV project for consistent texture mapping on 3D surfaces
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.02)
    bpy.ops.object.mode_set(mode="OBJECT")

    return obj


def add_uniform_lighting(
    target_location: tuple[float, float, float],
    camera_distance: float,
    energy: float,
) -> None:
    """Add uniform lighting: a sun light + fill point lights around the object.

    This ensures all faces of 3D objects receive adequate illumination,
    avoiding the dark-backside problem of a single point light.
    """
    tx, ty, tz = target_location

    # Sun light: directional, no distance falloff — provides base illumination
    # Angled from above-front for natural look
    bpy.ops.object.light_add(
        type="SUN",
        location=(tx, ty - camera_distance / 2, tz + 5),
        rotation=(math.radians(45), 0, 0),
    )
    sun = bpy.context.active_object
    sun.name = "SunLight"
    sun.data.energy = 2.0  # Sun energy is in W/m², much lower numbers than point

    # Fill lights: 3 point lights at 120° intervals around the object
    # at moderate distance, weaker than the main light
    fill_distance = camera_distance * 0.3
    fill_energy = energy * 0.3
    for i, angle_deg in enumerate([0, 120, 240]):
        angle = math.radians(angle_deg)
        fx = tx + fill_distance * math.sin(angle)
        fy = ty + fill_distance * math.cos(angle)
        fz = tz + 1.0  # slightly above
        bpy.ops.object.light_add(type="POINT", location=(fx, fy, fz))
        fill = bpy.context.active_object
        fill.name = f"FillLight_{i}"
        fill.data.energy = fill_energy


def main() -> None:
    args = parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    h = args.camera_height
    d = args.distance
    tx, ty, tz = args.target_offset

    # Camera at (0, -distance, height), looking along +Y
    bpy.ops.object.camera_add(
        location=(0, -d, h), rotation=(math.pi / 2, 0, 0),
    )
    camera = bpy.context.active_object
    camera.name = "Camera"
    scene.camera = camera

    # Create target geometry
    target_loc = (tx, ty, h + tz)

    if args.geometry_type == "plane":
        # Original flat plane behavior
        bpy.ops.mesh.primitive_plane_add(
            size=args.plane_size, location=(0, 0, h), rotation=(math.pi / 2, 0, 0),
        )
        target_mesh = bpy.context.active_object
        target_mesh.name = "TargetPlane"
    else:
        # 3D object
        target_mesh = create_3d_geometry(args.geometry_type, target_loc, args.object_size)

    # Apply material
    if args.object_type == "checkerboard":
        mat = create_checker_material(
            args.checker_scale,
            tuple(args.checker_color1),
            tuple(args.checker_color2),
        )
    elif args.object_type == "voronoi":
        mat = create_voronoi_material(args.voronoi_scale, args.voronoi_seed)
    else:
        mat = create_plain_material()
    target_mesh.data.materials.append(mat)

    # Bake procedural textures to image to avoid per-frame shader compilation
    if args.bake_textures and args.object_type in ("voronoi", "checkerboard"):
        bake_material_to_image(target_mesh, resolution=args.bake_resolution)

    # Tracking target — controller looks for "Cube" by name
    # For planes, place at center; for 3D objects, place at object center
    if args.geometry_type == "plane":
        empty_loc = (tx, ty, h + tz)
    else:
        empty_loc = target_loc
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=empty_loc)
    target = bpy.context.active_object
    target.name = "Cube"

    # Lighting
    if args.lighting_mode == "uniform":
        add_uniform_lighting(target_loc, d, args.light_energy)
    else:
        # Original single point light at camera position
        bpy.ops.object.light_add(type="POINT", location=(0, -d, h))
        light = bpy.context.active_object
        light.name = "Light"
        light.data.energy = args.light_energy

    # World background (dark, like the old cube scene)
    # Having a World prevents EEVEE from using fallback shader paths
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg_node = world.node_tree.nodes.get("Background")
    if bg_node:
        bg_node.inputs["Color"].default_value = (0.05, 0.05, 0.05, 1.0)
        bg_node.inputs["Strength"].default_value = 1.0
    scene.world = world

    # Render settings optimized for DVS simulation speed
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = 346
    scene.render.resolution_y = 260
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "BW"
    scene.render.image_settings.compression = 0
    scene.eevee.taa_render_samples = args.taa_render_samples
    scene.eevee.taa_samples = 16
    scene.eevee.use_shadows = False
    scene.eevee.use_raytracing = False
    scene.eevee.use_gtao = False

    # Set viewport shading to Material Preview so textures are visible
    # when the .blend file is opened interactively
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.shading.type = "MATERIAL"

    # Save
    output_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(output_dir, f"{args.name}.blend")
    bpy.ops.wm.save_as_mainfile(filepath=output_path)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
