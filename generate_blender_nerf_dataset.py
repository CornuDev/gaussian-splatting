import bpy
import os
import json
import math
from mathutils import Vector

OUTPUT_DIR = "../data/blender_static_scene_nerf"
NUM_VIEWS = 48
RESOLUTION = 128
CAMERA_ANGLE_X = 0.7

OBJECT_IDS = [2, 3, 4]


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
        os.makedirs(f"{OUTPUT_DIR}/instance_masks/obj_{obj_id}", exist_ok=True)

    clean_scene()

    scene = bpy.context.scene
    scene.render.resolution_x = RESOLUTION
    scene.render.resolution_y = RESOLUTION
    scene.render.film_transparent = False

    # Workbench is stable for simple color/mask rendering
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "FLAT"
    scene.display.shading.color_type = "MATERIAL"

    # Camera
    bpy.ops.object.camera_add()
    camera = bpy.context.object
    scene.camera = camera
    camera.data.angle_x = CAMERA_ANGLE_X

    # Materials
    red = make_mat("red", (0.8, 0.1, 0.1, 1))
    blue = make_mat("blue", (0.1, 0.1, 0.9, 1))
    green = make_mat("green", (0.1, 0.8, 0.1, 1))
    gray = make_mat("gray", (0.7, 0.7, 0.7, 1))

    white_mask = make_mat("white_mask", (1, 1, 1, 1))
    black_mask = make_mat("black_mask", (0, 0, 0, 1))

    # Floor
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -0.55))
    floor = bpy.context.object
    floor.name = "floor"
    floor.scale = (5, 5, 0.05)
    set_material(floor, gray)

    # Objects
    object_specs = [
        ("red_cube", (-1.0, 0.0, 0.0), red, 2),
        ("blue_cube", (1.0, 0.0, 0.0), blue, 3),
        ("green_cube", (0.0, 1.1, 0.0), green, 4),
    ]

    objects_by_id = {}
    object_materials = {}
    metadata = {}

    for name, loc, material, idx in object_specs:
        bpy.ops.mesh.primitive_cube_add(size=0.8, location=loc)
        obj = bpy.context.object
        obj.name = name
        set_material(obj, material)

        objects_by_id[idx] = obj
        object_materials[idx] = material

        metadata[idx] = {
            "name": name,
            "location": loc,
        }

    frames = []

    for i in range(NUM_VIEWS):
        theta = 2 * math.pi * i / NUM_VIEWS
        radius = 4.0
        height = 2.0

        camera.location = (
            radius * math.cos(theta),
            radius * math.sin(theta),
            height,
        )
        look_at(camera, (0, 0, 0))

        # Restore RGB materials before RGB render
        restore_rgb_materials(floor, gray, objects_by_id, object_materials)

        # RGB render
        scene.render.filepath = f"{OUTPUT_DIR}/train/r_{i:03d}.png"
        bpy.ops.render.render(write_still=True)

        # Binary masks
        for obj_id in OBJECT_IDS:
            mask_output_path = f"{OUTPUT_DIR}/instance_masks/obj_{obj_id}/m_{i:03d}.png"
            render_binary_mask(
                scene,
                mask_output_path,
                obj_id,
                objects_by_id,
                floor,
                white_mask,
                black_mask,
            )

        # Restore RGB materials after masks
        restore_rgb_materials(floor, gray, objects_by_id, object_materials)

        # Camera pose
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

    print(f"Saved dataset to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()