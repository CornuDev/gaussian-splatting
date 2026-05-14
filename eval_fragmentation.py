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
from collections import Counter

def load_masks_nested(source_path, cam_image_name):
    instance_masks_dir = os.path.join(source_path, "instance_masks")
    if not os.path.exists(instance_masks_dir):
        return None
    mask_filename = cam_image_name.replace("r_", "m_") + ".png"
    masks = []
    if os.path.exists(instance_masks_dir):
        for obj_folder in sorted(os.listdir(instance_masks_dir)):
            obj_path = os.path.join(instance_masks_dir, obj_folder)
            if not os.path.isdir(obj_path): continue
            mask_path = os.path.join(obj_path, mask_filename)
            if os.path.exists(mask_path):
                mask_img = Image.open(mask_path).convert('L')
                mask_np = np.array(mask_img)
                mask_binary = torch.from_numpy(mask_np > 128).float().cuda()
                masks.append(mask_binary)
    return torch.stack(masks) if masks else None

def evaluate_fragmentation(dataset, pipe, checkpoint, output_path):
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=checkpoint)
    K = gaussians.get_slot_logits.shape[1]
    print(f"Evaluating {K} slots...")
    
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    test_cams = scene.getTestCameras()
    if len(test_cams) == 0: test_cams = scene.getTrainCameras()
        
    os.makedirs(output_path, exist_ok=True)
    
    all_ious = []
    all_purities = []
    all_components = []
    
    # For Identity Consistency
    # slot_mappings[frame_idx][slot_k] = object_j
    slot_mappings = []
    
    for idx, cam in enumerate(tqdm(test_cams, desc="Evaluating Views")):
        rendered_slots = render_slot_map(cam, gaussians, pipe, background, K, normalize=True)
        hard_mask = torch.argmax(rendered_slots, dim=0)
        gt_masks = load_masks_nested(dataset.source_path, cam.image_name)
        if gt_masks is None: continue
            
        slot_idx, mask_idx = hungarian_match(rendered_slots, gt_masks)
        
        current_frame_mapping = {}
        if slot_idx is not None:
            # 1. IoU & Purity
            matched_rendered = rendered_slots[slot_idx] > 0.5
            matched_gt = gt_masks[mask_idx] > 0.5
            intersection = (matched_rendered & matched_gt).sum(dim=[1, 2])
            union = (matched_rendered | matched_gt).sum(dim=[1, 2])
            iou = intersection / (union + 1e-6)
            all_ious.extend(iou.cpu().numpy().tolist())
            
            for i, s_idx in enumerate(slot_idx):
                current_frame_mapping[int(s_idx)] = int(mask_idx[i])
                slot_mask = (hard_mask == s_idx)
                if slot_mask.sum() > 0:
                    purity = (slot_mask & matched_gt[i].bool()).sum().float() / slot_mask.sum().float()
                    all_purities.append(purity.item())
        
        slot_mappings.append(current_frame_mapping)
        
        # 2. Connected Components
        view_comp = [label((hard_mask == k).cpu().numpy())[1] for k in range(K) if (hard_mask == k).sum() > 10]
        if view_comp: all_components.append(np.mean(view_comp))

    # --- Identity Consistency Calculation ---
    num_frames = len(slot_mappings)
    slot_history = {k: [] for k in range(K)}
    for mapping in slot_mappings:
        for k in range(K):
            if k in mapping: slot_history[k].append(mapping[k])
            else: slot_history[k].append(-1) # -1 means unmatched/background
            
    global_consensus = {}
    switch_count = 0
    consistency_scores = []
    
    for k in range(K):
        history = [obj_id for obj_id in slot_history[k] if obj_id != -1]
        if not history:
            consistency_scores.append(0.0)
            continue
        # Find most frequent object ID for this slot
        most_common_obj, count = Counter(history).most_common(1)[0]
        global_consensus[k] = most_common_obj
        consistency = count / num_frames
        consistency_scores.append(consistency)
        
        # Count switches (deviations from consensus)
        for obj_id in slot_history[k]:
            if obj_id != most_common_obj:
                switch_count += 1

    # 3D Neighbor Smoothness
    xyz = gaussians.get_xyz.detach().cpu().numpy()
    tree = KDTree(xyz)
    _, indices = tree.query(xyz, k=9)
    slot_labels = torch.argmax(gaussians.get_slot_logits, dim=1).cpu().numpy()
    smoothness = (slot_labels[indices[:, 1:]] == slot_labels[:, None]).mean()

    m_iou = np.mean(all_ious) if all_ious else 0.0
    m_purity = np.mean(all_purities) if all_purities else 0.0
    m_comp = np.mean(all_components) if all_components else 0.0
    m_ic = np.mean(consistency_scores)

    report = f"""
Experiment 5: Slot Identity & Persistence Report
---------------------------------------------
Target Iteration:     {checkpoint}
Slot Count (K):       {K}
---------------------------------------------
Mean IoU:             {m_iou:.4f}
Purity:               {m_purity:.4f}
Connected Components: {m_comp:.2f}
3D Smoothness:        {smoothness:.4f}
---------------------------------------------
Identity Consistency: {m_ic:.2%}" (High is better)
Slot Switching Count: {switch_count} (Low is better)
---------------------------------------------
Global Consensus Mapping:
"""
    for k, obj in global_consensus.items():
        report += f"  Slot {k} -> Object {obj}\n"

    print(report)
    with open(os.path.join(output_path, "identity_report.txt"), "w") as f:
        f.write(report)

if __name__ == "__main__":
    parser = ArgumentParser(description="Identity consistency evaluation")
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--checkpoint', default=-1, type=int)
    parser.add_argument('--output_path', default="eval_identity", type=str)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(sys.argv[1:])
    safe_state(args.quiet)
    evaluate_fragmentation(lp.extract(args), pp.extract(args), args.checkpoint, args.output_path)
