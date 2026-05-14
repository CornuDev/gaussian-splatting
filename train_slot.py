import os
import torch
from random import randint
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from tqdm import tqdm
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from utils.slot_utils import render_slot_map, hungarian_match, get_slot_losses, visualize_slots
import numpy as np
from PIL import Image
from scipy.spatial import KDTree

def load_masks(source_path, cam_image_name, add_background=True):
    """
    Load masks from the nested obj_X/m_XXX.png structure.
    Returns a stack of binary masks [M, H, W].
    If add_background is True, the last mask is 1 - union(all_obj_masks).
    """
    instance_masks_dir = os.path.join(source_path, "instance_masks")
    if not os.path.exists(instance_masks_dir):
        return None
    
    # Map image name like 'r_000' to mask name like 'm_000'
    mask_filename = cam_image_name.replace("r_", "m_") + ".png"
    
    masks = []
    # Iterate through each object folder (obj_2, obj_3, obj_4)
    if os.path.exists(instance_masks_dir):
        for obj_folder in sorted(os.listdir(instance_masks_dir)):
            obj_path = os.path.join(instance_masks_dir, obj_folder)
            if not os.path.isdir(obj_path):
                continue
                
            mask_path = os.path.join(obj_path, mask_filename)
            if os.path.exists(mask_path):
                mask_img = Image.open(mask_path).convert('L')
                mask_np = np.array(mask_img)
                mask_binary = torch.from_numpy(mask_np > 128).float().cuda()
                masks.append(mask_binary)
        
    if len(masks) == 0:
        return None
    
    mask_stack = torch.stack(masks)
    
    if add_background:
        union_mask = torch.max(mask_stack, dim=0)[0]
        bg_mask = 1.0 - union_mask
        mask_stack = torch.cat([mask_stack, bg_mask.unsqueeze(0)], dim=0)
        
    return mask_stack

def calc_iou(pred_mask, gt_mask):
    intersection = (pred_mask & gt_mask).sum().float()
    union = (pred_mask | gt_mask).sum().float()
    return intersection / (union + 1e-6)

def training(dataset, opt, pipe, iterations, checkpoint, debug_from, args):
    first_iter = 0
    gaussians = GaussianModel(dataset.sh_degree)
    
    if args.source_model_path:
        # Load cameras into the NEW model_path, but geometry from SOURCE
        scene = Scene(dataset, gaussians, load_iteration=None)
        source_ply = os.path.join(args.source_model_path, "point_cloud", f"iteration_{checkpoint}", "point_cloud.ply")
        print(f"Loading base geometry from: {source_ply}")
        if not os.path.exists(source_ply):
            print(f"Error: Source PLY not found at {source_ply}")
            sys.exit(1)
        gaussians.load_ply(source_ply, dataset.train_test_exp)
        gaussians.setup_exposure(scene.getTrainCameras())
    else:
        scene = Scene(dataset, gaussians, load_iteration=checkpoint)
    
    K = dataset.num_slots
    if gaussians.get_slot_logits.shape[0] == 0:
        print(f"Initializing {K} slots for {gaussians.get_xyz.shape[0]} Gaussians...")
        gaussians.initialize_slots(K)
    
    gaussians.training_setup(opt)
    
    print("Freezing all parameters except slot_logits...")
    for group in gaussians.optimizer.param_groups:
        if group["name"] != "slot_logits":
            for param in group["params"]:
                param.requires_grad = False
        else:
            for param in group["params"]:
                param.requires_grad = True

    # Precompute KNN indices for Spatial Consistency Loss
    knn_indices = None
    if args.lambda_knn > 0:
        print(f"Precomputing KNN (K=8) for {gaussians.get_xyz.shape[0]} points...")
        xyz_np = gaussians.get_xyz.detach().cpu().numpy()
        tree = KDTree(xyz_np)
        # k=9 because the first neighbor is the point itself
        _, indices = tree.query(xyz_np, k=9)
        knn_indices = torch.from_numpy(indices[:, 1:]).long().cuda()
        print("KNN precomputation complete.")

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    viewpoint_stack = None
    progress_bar = tqdm(range(first_iter, iterations), desc="Slot Training progress")
    
    for iteration in range(first_iter + 1, iterations + 1):
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        rendered_slots = render_slot_map(viewpoint_cam, gaussians, pipe, background, K, normalize=True)
        gt_masks = load_masks(dataset.source_path, viewpoint_cam.image_name, add_background=args.use_bg_mask)
        
        if gt_masks is None or gt_masks.shape[0] == 0:
            continue

        mode = "fixed" if args.controlled_mvp else "hungarian"
        slot_idx, mask_idx = None, None
        if mode == "hungarian":
            slot_idx, mask_idx = hungarian_match(rendered_slots, gt_masks, cost_type="iou")
        
        mask_loss, entropy_loss, knn_loss, div_loss = get_slot_losses(
            rendered_slots, gt_masks, gaussians, 
            knn_indices=knn_indices,
            slot_idx=slot_idx, mask_idx=mask_idx,
            lambda_entropy=args.lambda_entropy, 
            lambda_diversity=args.lambda_diversity,
            lambda_knn=args.lambda_knn,
            mode=mode
        )
        
        loss = mask_loss + entropy_loss + knn_loss + div_loss
        loss.backward()
        
        gaussians.optimizer.step()
        gaussians.optimizer.zero_grad(set_to_none=True)
        
        if iteration % 10 == 0:
            progress_bar.set_postfix({
                "Loss": f"{loss.item():.4f}", 
                "M": f"{mask_loss.item():.4f}", 
                "E": f"{entropy_loss.item():.4f}",
                "K": f"{knn_loss.item():.4f}"
            })
        progress_bar.update(1)

        if iteration % args.eval_interval == 0 or iteration == iterations:
            print(f"\n[ITER {iteration}] Evaluating...")
            eval_path = os.path.join(scene.model_path, f"eval_slots_iter_{iteration}")
            visualize_slots(rendered_slots, eval_path, viewpoint_cam.image_name, K)
            
            ious = []
            M = min(K, gt_masks.shape[0])
            for i in range(M):
                pred_binary = (rendered_slots[i] > 0.5)
                gt_binary = (gt_masks[i] > 0.5)
                iou = calc_iou(pred_binary, gt_binary)
                ious.append(iou.item())
            
            mean_iou = np.mean(ious)
            print(f"  Mean IoU: {mean_iou:.4f}")

        if iteration % 1000 == 0:
            scene.save(iteration)

    print("\nTraining complete.")

if __name__ == "__main__":
    parser = ArgumentParser(description="Training script for Gaussian-to-Slot Assignment")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    
    parser.add_argument('--slot_iterations', default=5000, type=int)
    parser.add_argument('--checkpoint', default=-1, type=int)
    parser.add_argument('--source_model_path', default=None, type=str, help="Path to the model containing the checkpoint")
    parser.add_argument('--debug_from', default=-1, type=int)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--quiet", action="store_true")
    # Controlled MVP arguments
    parser.add_argument('--controlled_mvp', action='store_true', help="Use fixed slot mapping and K=4")
    parser.add_argument('--no_controlled_mvp', action='store_false', dest='controlled_mvp', help="Use Hungarian matching")
    parser.set_defaults(controlled_mvp=True)
    
    parser.add_argument('--lambda_entropy', default=0.05, type=float)
    parser.add_argument('--lambda_diversity', default=0.0, type=float)
    parser.add_argument('--lambda_knn', default=0.05, type=float)
    parser.add_argument('--use_bg_mask', action='store_true', default=True)
    parser.add_argument('--eval_interval', default=500, type=int)

    args = parser.parse_args(sys.argv[1:])

    # Only force num_slots=4 if user hasn't specified something else
    if args.controlled_mvp and args.num_slots == 16: # 16 is ModelParams default
        args.num_slots = 4

    print(f"Optimizing {args.num_slots} Slots for " + args.model_path)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.slot_iterations, args.checkpoint, args.debug_from, args)
