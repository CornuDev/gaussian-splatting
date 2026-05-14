import torch
import os
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams
from utils.slot_utils import render_slot_map, hungarian_match
import numpy as np
from PIL import Image
from tqdm import tqdm
from scipy.ndimage import label
from scipy.spatial import KDTree

def load_masks_nested(source_path, cam_image_name):
    """
    Load masks from the nested obj_X/m_XXX.png structure.
    Returns a stack of binary masks [M, H, W].
    """
    instance_masks_dir = os.path.join(source_path, "instance_masks")
    if not os.path.exists(instance_masks_dir):
        return None
    
    # Map image name like 'r_000' to mask name like 'm_000'
    mask_filename = cam_image_name.replace("r_", "m_") + ".png"
    
    masks = []
    # Iterate through each object folder (obj_2, obj_3, etc.)
    if os.path.exists(instance_masks_dir):
        for obj_folder in sorted(os.listdir(instance_masks_dir)):
            obj_path = os.path.join(instance_masks_dir, obj_folder)
            if not os.path.isdir(obj_path):
                continue
                
            mask_path = os.path.join(obj_path, mask_filename)
            if os.path.exists(mask_path):
                mask_img = Image.open(mask_path).convert('L')
                mask_np = np.array(mask_img)
                # Threshold to binary
                mask_binary = torch.from_numpy(mask_np > 128).float().cuda()
                masks.append(mask_binary)
        
    if len(masks) == 0:
        return None
        
    return torch.stack(masks)

def evaluate_fragmentation(dataset, pipe, checkpoint, output_path):
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=checkpoint)
    
    K = gaussians.get_slot_logits.shape[1]
    print(f"Evaluating {K} slots for fragmentation...")
    
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    
    test_cams = scene.getTestCameras()
    if len(test_cams) == 0:
        print("No test cameras found, using train cameras for evaluation.")
        test_cams = scene.getTrainCameras()
        
    os.makedirs(output_path, exist_ok=True)
    
    all_ious = []
    all_purities = []
    all_components = []
    
    for idx, cam in enumerate(tqdm(test_cams, desc="Evaluating Views")):
        # 1. Render Slots
        rendered_slots = render_slot_map(cam, gaussians, pipe, background, K, normalize=True)
        hard_mask = torch.argmax(rendered_slots, dim=0) # [H, W]
        
        # 2. Load GT
        gt_masks = load_masks_nested(dataset.source_path, cam.image_name)
        if gt_masks is None or gt_masks.shape[0] == 0:
            continue
            
        # 3. Hungarian Matching for IoU
        slot_idx, mask_idx = hungarian_match(rendered_slots, gt_masks)
        
        if slot_idx is not None:
            # IoU
            matched_rendered = rendered_slots[slot_idx] > 0.5
            matched_gt = gt_masks[mask_idx] > 0.5
            intersection = (matched_rendered & matched_gt).sum(dim=[1, 2])
            union = (matched_rendered | matched_gt).sum(dim=[1, 2])
            iou = intersection / (union + 1e-6)
            all_ious.extend(iou.cpu().numpy().tolist())
            
            # Purity
            # For each matched slot, what % of its area belongs to the matched GT mask?
            for i, s_idx in enumerate(slot_idx):
                slot_mask = (hard_mask == s_idx)
                if slot_mask.sum() == 0:
                    all_purities.append(0.0)
                    continue
                overlap = (slot_mask & matched_gt[i].bool()).sum().float()
                purity = overlap / slot_mask.sum().float()
                all_purities.append(purity.item())
        
        # 4. Connected Components (2D)
        # Average number of components across all non-background slots (assuming last slot is bg if K=4)
        view_components = []
        for k in range(K):
            slot_binary = (hard_mask == k).cpu().numpy()
            if slot_binary.sum() > 10: # Ignore tiny noise
                _, num_feat = label(slot_binary)
                view_components.append(num_feat)
        if view_components:
            all_components.append(np.mean(view_components))

    # 5. 3D Neighbor Smoothness
    print("Computing 3D Neighbor Smoothness (K=8)...")
    xyz = gaussians.get_xyz.detach().cpu().numpy()
    tree = KDTree(xyz)
    _, indices = tree.query(xyz, k=9) # include self
    neighbor_indices = indices[:, 1:] # [N, 8]
    
    slot_labels = torch.argmax(gaussians.get_slot_logits, dim=1).cpu().numpy()
    neighbor_labels = slot_labels[neighbor_indices] # [N, 8]
    
    # Check how many neighbors have the same label as the point itself
    matches = (neighbor_labels == slot_labels[:, None])
    smoothness = matches.mean()

    # Summary
    m_iou = np.mean(all_ious) if all_ious else 0.0
    m_purity = np.mean(all_purities) if all_purities else 0.0
    m_comp = np.mean(all_components) if all_components else 0.0
    
    report = f"""
Segmentation Quality Report (Iter {checkpoint})
---------------------------------------------
Mean IoU:            {m_iou:.4f} (Target > 0.8)
Purity:              {m_purity:.4f} (Target > 0.9)
Connected Components: {m_comp:.2f} (Target < 2.0 for simple objects)
3D Smoothness:       {smoothness:.4f} (Target > 0.9)
---------------------------------------------
"""
    print(report)
    with open(os.path.join(output_path, "fragmentation_report.txt"), "w") as f:
        f.write(report)

if __name__ == "__main__":
    parser = ArgumentParser(description="Fragmentation evaluation for Gaussian-to-Slot Assignment")
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--checkpoint', default=-1, type=int)
    parser.add_argument('--output_path', default="eval_fragmentation", type=str)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(sys.argv[1:])
    
    safe_state(args.quiet)
    evaluate_fragmentation(lp.extract(args), pp.extract(args), args.checkpoint, args.output_path)
