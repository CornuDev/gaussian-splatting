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
    for obj_folder in sorted(os.listdir(instance_masks_dir)):
        obj_path = os.path.join(instance_masks_dir, obj_folder)
        if not os.path.isdir(obj_path):
            continue
            
        mask_path = os.path.join(obj_path, mask_filename)
        if os.path.exists(mask_path):
            mask_img = Image.open(mask_path).convert('L')
            mask_np = np.array(mask_img)
            # Threshold to binary (assuming mask is not already binary)
            mask_binary = torch.from_numpy(mask_np > 128).float().cuda()
            masks.append(mask_binary)
        
    if len(masks) == 0:
        return None
        
    return torch.stack(masks)

def evaluate(dataset, pipe, checkpoint, output_path):
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=checkpoint)
    
    K = gaussians.get_slot_logits.shape[1]
    print(f"Evaluating {K} slots...")
    
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    
    test_cams = scene.getTestCameras()
    if len(test_cams) == 0:
        print("No test cameras found, using train cameras for evaluation.")
        test_cams = scene.getTrainCameras()
        
    os.makedirs(output_path, exist_ok=True)
    
    all_ious = []
    
    for idx, cam in enumerate(tqdm(test_cams, desc="Evaluating")):
        rendered_slots = render_slot_map(cam, gaussians, pipe, background, K)
        
        # Hard mask via argmax
        hard_mask = torch.argmax(rendered_slots, dim=0) # [H, W]
        
        # Save visualization
        # Map each slot to a color
        vis_mask = (hard_mask.cpu().numpy() * (255 // K)).astype(np.uint8)
        Image.fromarray(vis_mask).save(os.path.join(output_path, f"{cam.image_name}_slots.png"))
        
        # Load GT masks
        gt_masks = load_masks_nested(dataset.source_path, cam.image_name)
        
        if gt_masks is not None and gt_masks.shape[0] > 0:
            slot_idx, mask_idx = hungarian_match(rendered_slots, gt_masks)
            if slot_idx is not None:
                # Compute IoU
                # Using thresholded rendered slots for IoU
                matched_rendered = rendered_slots[slot_idx] > 0.5
                matched_gt = gt_masks[mask_idx] > 0.5
                
                intersection = (matched_rendered & matched_gt).sum(dim=[1, 2])
                union = (matched_rendered | matched_gt).sum(dim=[1, 2])
                iou = intersection / (union + 1e-6)
                all_ious.extend(iou.cpu().numpy().tolist())
                
    mean_iou = np.mean(all_ious) if all_ious else 0.0
    print(f"\nMean IoU over matched slots: {mean_iou:.4f}")
    
    # Save results
    with open(os.path.join(output_path, "results.txt"), "w") as f:
        f.write(f"Mean IoU: {mean_iou:.4f}\n")

if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluation script for Gaussian-to-Slot Assignment")
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--checkpoint', default=-1, type=int)
    parser.add_argument('--output_path', default="output_slots", type=str)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(sys.argv[1:])
    
    safe_state(args.quiet)
    evaluate(lp.extract(args), pp.extract(args), args.checkpoint, args.output_path)
