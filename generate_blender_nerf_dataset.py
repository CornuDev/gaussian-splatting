import bpy
import os
import sys
import json
import math
from tqdm import tqdm
from mathutils import Vector

OUTPUT_DIR = "../data/blender_harder_scene_nerf"
NUM_VIEWS = 72
RESOLUTION = 192
CAMERA_ANGLE_X = 0.75

OBJECT_IDS = [2, 3, 4, 5, 6, 7]


def clean_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def look_at(obj, target):
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def make_mat(name, color):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = color
    return mat


def set_material(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def add_object(shape, name, loc, scale, material):
    if shape == "cube":
        bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    elif shape == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, location=loc)
    elif shape == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.5, depth=1.0, location=loc)
    else:
        raise ValueError(f"Unknown shape: {shape}")

    obj = bpy.context.object
    obj.name = name
    obj.scale = scale
    set_material(obj, material)
    return obj


def render_binary_mask(scene, output_path, target_obj_id, objects_by_id, floor, white_mat, black_mat):
    set_material(floor, black_mat)

    for obj in objects_by_id.values():
        set_material(obj, black_mat)

    set_material(objects_by_id[target_obj_id], white_mat)

    scene.render.filepath = output_path
    bpy.ops.render.render(write_still=True)


def restore_rgb_materials(floor, floor_mat, objects_by_id, object_materials):
    set_material(floor, floor_mat)

    for obj_id, mat in object_materials.items():
        set_material(objects_by_id[obj_id], mat)


def main():
    os.makedirs(f"{OUTPUT_DIR}/train", exist_ok=True)

    for obj_id in OBJECT_IDS:
        os.makedirs(f"{OUTPUT_DIR}/masks/obj_{obj_id}", exist_ok=True)

    clean_scene()

    scene = bpy.context.scene
    scene.render.resolution_x = RESOLUTION
    scene.render.resolution_y = RESOLUTION
    scene.render.film_transparent = False

    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "FLAT"
    scene.display.shading.color_type = "MATERIAL"

    # Camera
    bpy.ops.object.camera_add()
    camera = bpy.context.object
    scene.camera = camera
    camera.data.angle_x = CAMERA_ANGLE_X

    # Materials
    red = make_mat("red", (0.85, 0.10, 0.10, 1))
    blue = make_mat("blue", (0.10, 0.15, 0.90, 1))
    green = make_mat("green", (0.10, 0.75, 0.20, 1))
    yellow = make_mat("yellow", (0.90, 0.75, 0.10, 1))
    purple = make_mat("purple", (0.55, 0.20, 0.85, 1))
    orange = make_mat("orange", (0.95, 0.45, 0.10, 1))
    gray = make_mat("gray", (0.65, 0.65, 0.65, 1))

    white_mask = make_mat("white_mask", (1, 1, 1, 1))
    black_mask = make_mat("black_mask", (0, 0, 0, 1))

    # Floor
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -0.55))
    floor = bpy.context.object
    floor.name = "floor"
    floor.scale = (6, 6, 0.05)
    set_material(floor, gray)

    # Harder object layout:
    # - more objects
    # - mixed shapes
    # - partial occlusion from some views
    # - different sizes
    object_specs = [
        # name, shape, location, scale, material, id
        ("red_cube", "cube", (-1.1, -0.25, 0.0), (0.55, 0.55, 0.55), red, 2),
        ("blue_sphere", "sphere", (0.15, -0.15, 0.0), (0.55, 0.55, 0.55), blue, 3),
        ("green_cylinder", "cylinder", (1.05, -0.25, 0.0), (0.45, 0.45, 0.85), green, 4),

        # Back row, partially occluded by front row
        ("yellow_cube", "cube", (-0.65, 0.85, 0.0), (0.45, 0.45, 0.75), yellow, 5),
        ("purple_sphere", "sphere", (0.55, 0.85, 0.0), (0.45, 0.45, 0.45), purple, 6),

        # Small object near larger object
        ("orange_cylinder", "cylinder", (1.35, 0.65, -0.05), (0.25, 0.25, 0.45), orange, 7),
    ]

    objects_by_id = {}
    object_materials = {}
    metadata = {}

    for name, shape, loc, scale, material, idx in object_specs:
        obj = add_object(shape, name, loc, scale, material)
        objects_by_id[idx] = obj
        object_materials[idx] = material

        metadata[idx] = {
            "name": name,
            "shape": shape,
            "location": loc,
            "scale": scale,
        }

    frames = []

    for i in tqdm(range(NUM_VIEWS), desc="Rendering"):
        theta = 2 * math.pi * i / NUM_VIEWS
        radius = 4.5
        height = 2.2 + 0.35 * math.sin(theta * 2.0)

        camera.location = (
            radius * math.cos(theta),
            radius * math.sin(theta),
            height,
        )
        look_at(camera, (0.1, 0.2, 0.0))

        restore_rgb_materials(floor, gray, objects_by_id, object_materials)

        # RGB
        scene.render.filepath = f"{OUTPUT_DIR}/train/r_{i:03d}.png"
        bpy.ops.render.render(write_still=True, use_viewport=False)

        # Binary masks
        for obj_id in OBJECT_IDS:
            mask_output_path = f"{OUTPUT_DIR}/masks/obj_{obj_id}/m_{i:03d}.png"
            render_binary_mask(
                scene,
                mask_output_path,
                obj_id,
                objects_by_id,
                floor,
                white_mask,
                black_mask,
            )

        restore_rgb_materials(floor, gray, objects_by_id, object_materials)

        c2w = camera.matrix_world
        transform_matrix = [[c2w[row][col] for col in range(4)] for row in range(4)]

        frames.append({
            "file_path": f"./train/r_{i:03d}",
            "transform_matrix": transform_matrix,
        })

    transforms = {
        "camera_angle_x": CAMERA_ANGLE_X,
        "frames": frames,
    }

    with open(f"{OUTPUT_DIR}/transforms_train.json", "w") as f:
        json.dump(transforms, f, indent=4)

    with open(f"{OUTPUT_DIR}/transforms_test.json", "w") as f:
        json.dump(transforms, f, indent=4)

    with open(f"{OUTPUT_DIR}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    # print(f"Saved harder dataset to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()