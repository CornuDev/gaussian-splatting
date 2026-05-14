import torch
import torch.nn.functional as F
from gaussian_renderer import render
from scipy.optimize import linear_sum_assignment
import numpy as np
from PIL import Image
import os

def render_slot_map(viewpoint_camera, pc, pipe, bg_color, K, normalize=True):
    """
    Project Gaussian slot probabilities into image space.
    Output shape: [K, H, W]
    """
    # Get slot probabilities: [N, K]
    slot_probs = F.softmax(pc.get_slot_logits, dim=1)
    
    H = int(viewpoint_camera.image_height)
    W = int(viewpoint_camera.image_width)
    
    rendered_slots = torch.zeros((K, H, W), device="cuda")
    
    # Render in batches of 3 channels (RGB)
    for i in range(0, K, 3):
        num_channels = min(3, K - i)
        
        # Prepare "colors" for this batch: [N, 3]
        batch_probs = torch.zeros((slot_probs.shape[0], 3), device="cuda")
        batch_probs[:, :num_channels] = slot_probs[:, i:i+num_channels]
        
        # Use the standard render function but override color with slot probabilities
        zero_bg = torch.zeros(3, device="cuda")
        rendering = render(viewpoint_camera, pc, pipe, zero_bg, override_color=batch_probs)["render"]
        
        rendered_slots[i:i+num_channels] = rendering[:num_channels]
    
    if normalize:
        # Alpha normalization to avoid "gray" results due to low opacity
        # The sum of all slot maps is equivalent to the accumulated alpha map
        total_alpha = rendered_slots.sum(dim=0, keepdim=True)
        rendered_slots = rendered_slots / (total_alpha + 1e-6)
        
    return rendered_slots

def visualize_slots(rendered_slots, output_path, prefix, K):
    """
    Save hard (argmax) and soft slot visualizations.
    """
    os.makedirs(os.path.join(output_path, "soft"), exist_ok=True)
    os.makedirs(os.path.join(output_path, "hard"), exist_ok=True)
    
    # 1. Hard Visualization (Argmax)
    hard_mask = torch.argmax(rendered_slots, dim=0).cpu().numpy()
    H, W = hard_mask.shape
    vis_hard = np.zeros((H, W, 3), dtype=np.uint8)
    
    # Fixed colors for slots 0-3 (R, G, B, Gray)
    colors = [
        [255, 0, 0],     # Slot 0: Red
        [0, 255, 0],     # Slot 1: Green
        [0, 0, 255],     # Slot 2: Blue
        [128, 128, 128], # Slot 3: Gray (Background)
    ]
    # For K > 4, add more colors
    if K > 4:
        np.random.seed(42)
        extra_colors = np.random.randint(0, 255, size=(K - 4, 3), dtype=np.uint8).tolist()
        colors.extend(extra_colors)

    for k in range(K):
        vis_hard[hard_mask == k] = colors[k]
        
    Image.fromarray(vis_hard).save(os.path.join(output_path, "hard", f"{prefix}_hard.png"))
    
    # 2. Soft Visualization (per slot)
    for k in range(min(K, 8)): # Limit to first 8 for space
        soft_map = (rendered_slots[k].detach().cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(soft_map).save(os.path.join(output_path, "soft", f"{prefix}_slot_{k}.png"))

def hungarian_match(rendered_slots, gt_masks, cost_type="iou"):
    """
    Match K rendered slots to M GT masks.
    rendered_slots: [K, H, W]
    gt_masks: [M, H, W]
    """
    K = rendered_slots.shape[0]
    M = gt_masks.shape[0]
    
    if M == 0:
        return None, None
    
    # Flatten masks for easier computation
    rendered_slots_f = rendered_slots.view(K, -1)
    gt_masks_f = gt_masks.view(M, -1)
    
    # Compute cost matrix [K, M]
    if cost_type == "iou":
        intersection = torch.matmul(rendered_slots_f, gt_masks_f.T)
        union = rendered_slots_f.sum(dim=1, keepdim=True) + gt_masks_f.sum(dim=1) - intersection
        iou = intersection / (union + 1e-6)
        cost_matrix = 1.0 - iou
    elif cost_type == "bce":
        cost_matrix = torch.zeros((K, M), device="cuda")
        for m in range(M):
            cost_matrix[:, m] = F.binary_cross_entropy(rendered_slots, gt_masks[m:m+1].expand(K, -1, -1), reduction='none').mean(dim=[1, 2])
    else:
        # L2 cost
        cost_matrix = torch.cdist(rendered_slots_f, gt_masks_f, p=2)
        
    cost_matrix_cpu = cost_matrix.detach().cpu().numpy()
    slot_idx, mask_idx = linear_sum_assignment(cost_matrix_cpu)
    
    return slot_idx, mask_idx

def get_slot_losses(rendered_slots, gt_masks, pc, slot_idx=None, mask_idx=None, 
                    lambda_entropy=0.005, lambda_diversity=0.0, mode="fixed"):
    """
    Compute losses for slot assignment.
    mode: "fixed" for direct mapping, "hungarian" for matching.
    """
    # 1. Mask reconstruction loss (BCE)
    if mode == "fixed":
        # Fixed mapping: slot 0->mask 0, slot 1->mask 1, etc.
        M = min(rendered_slots.shape[0], gt_masks.shape[0])
        matched_rendered = rendered_slots[:M]
        matched_gt = gt_masks[:M]
    else:
        # Hungarian matching
        if slot_idx is None:
            return torch.tensor(0.0).cuda(), torch.tensor(0.0).cuda(), torch.tensor(0.0).cuda()
        matched_rendered = rendered_slots[slot_idx]
        matched_gt = gt_masks[mask_idx]
        
    mask_loss = F.binary_cross_entropy(matched_rendered.clamp(1e-6, 1-1e-6), matched_gt)
    
    # 2. Entropy loss (Sharp assignment)
    # Applied to every Gaussian's slot probability distribution
    slot_probs = F.softmax(pc.get_slot_logits, dim=1)
    entropy = -(slot_probs * torch.log(slot_probs + 1e-8)).sum(dim=1).mean()
    entropy_loss = lambda_entropy * entropy
    
    # 3. Diversity / Balance loss
    if lambda_diversity > 0:
        avg_probs = slot_probs.mean(dim=0)
        diversity_loss = -lambda_diversity * torch.sum(avg_probs * torch.log(avg_probs + 1e-10))
    else:
        diversity_loss = torch.tensor(0.0, device="cuda")
    
    return mask_loss, entropy_loss, diversity_loss
