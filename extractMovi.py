import os
import json
import numpy as np
import tensorflow_datasets as tfds
from PIL import Image
from scipy.spatial.transform import Rotation as R

# 設定路徑
DATASET_PATH = "../data/movi_a/128x128/1.0.0/"
OUTPUT_DIR = "../data/movi_a/128x128_movi_nerf_format"
SCENE_INDEX = 0  # 你想提取哪一個場景（MOVi 包含很多小短片）

def save_movi_to_nerf():
    ds = tfds.load("movi_a/128x128", data_dir="../data/", split="train")
    
    scene = list(ds.skip(SCENE_INDEX).take(1))[0]
    
    os.makedirs(f"{OUTPUT_DIR}/train", exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/masks", exist_ok=True)

    frames_info = []

    video = scene['video'].numpy()
    segmentations = scene['segmentations'].numpy()

    H, W = video.shape[1], video.shape[2]

    focal_length = scene['camera']['focal_length'].numpy()
    if np.ndim(focal_length) > 0:
        focal_length = float(focal_length[0])
    else:
        focal_length = float(focal_length)

    camera_angle_x = 0.7

    print("video shape:", video.shape)
    print("segmentation shape:", segmentations.shape)
    print("focal_length:", focal_length)
    print("camera_angle_x:", camera_angle_x)

    positions = scene['camera']['positions'].numpy()
    quaternions = scene['camera']['quaternions'].numpy()

    for i in range(len(video)):
        # 保存 RGB 影像
        img_name = f"r_{i}.png"
        mask_name = f"m_{i}.png"
        Image.fromarray(video[i]).save(f"{OUTPUT_DIR}/train/{img_name}")
        
        # 保存 Instance Mask (這對你的 Slot Grouping 至關重要)
        # MOVi 的 Mask 是 instance ID，我們轉成灰階保存
        mask_img = Image.fromarray(segmentations[i].squeeze().astype(np.uint8))
        mask_img.save(f"{OUTPUT_DIR}/masks/{mask_name}")

        # 計算 C2W 矩陣
        # Kubric 四元數順序通常是 [w, x, y, z]
        q = quaternions[i]
        r = R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        t = positions[i]

        # 建立 4x4 矩陣 (Blender 座標系)
        c2w = np.eye(4)
        c2w[:3, :3] = r
        c2w[:3, 3] = t

        # 關鍵：座標轉換 (Blender/Kubric -> NeRF/OpenGL)
        # NeRF 期望 X 向右, Y 向上, Z 向後
        # Kubric 則是 Z 向上
        flip_mat = np.array([
            [1, 0, 0, 0],
            [0, -1, 0, 0],
            [0, 0, -1, 0],
            [0, 0, 0, 1]
        ])
        c2w_nerf = c2w @ flip_mat

        frames_info.append({
            "file_path": f"./train/r_{i}",
            "transform_matrix": c2w_nerf.tolist()
        })

    # 存成 transforms.json
    transforms = {
        "camera_angle_x": float(camera_angle_x),
        "frames": frames_info
    }

    with open(f"{OUTPUT_DIR}/transforms_train.json", 'w') as f:
        json.dump(transforms, f, indent=4)
    with open(f"{OUTPUT_DIR}/transforms_test.json", 'w') as f:
        json.dump(transforms, f, indent=4)

    print(f"成功將場景 {SCENE_INDEX} 轉換至 {OUTPUT_DIR}")

if __name__ == "__main__":
    save_movi_to_nerf()