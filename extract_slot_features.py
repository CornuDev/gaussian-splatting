import os
import torch
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams
from utils.slot_utils import render_slot_map
from utils.clip_utils import CLIPHandler
from gaussian_renderer import render
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch.nn.functional as F

def get_bbox(mask, threshold=0.5):
    """
    Find bounding box of the mask.
    mask: [H, W] tensor
    """
    binary_mask = (mask > threshold)
    if not binary_mask.any():
        return None
    
    # Get indices of non-zero elements
    rows = torch.any(binary_mask, dim=1)
    cols = torch.any(binary_mask, dim=0)
    rmin, rmax = torch.where(rows)[0][[0, -1]]
    cmin, cmax = torch.where(cols)[0][[0, -1]]
    
    return rmin.item(), rmax.item(), cmin.item(), cmax.item()

def extract_features(dataset, pipe, checkpoint, device="cuda"):
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=checkpoint)
    
    K = gaussians.get_slot_logits.shape[1]
    print(f"Extracting features for {K} slots...")
    
    clip_handler = CLIPHandler(device=device)
    if clip_handler.model is None:
        print("Error: CLIP not available. Please install 'open-clip-torch' or 'clip'.")
        return

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    
    # Use training cameras to get more diverse views
    cams = scene.getTrainCameras()
    
    # slot_features_list[k] = [feat1, feat2, ...]
    slot_features_list = [[] for _ in range(K)]
    
    for idx, cam in enumerate(tqdm(cams, desc="Processing Views")):
        # 1. Render Slot Map and RGB
        rendered_slots = render_slot_map(cam, gaussians, pipe, background, K, normalize=True)
        # Standard RGB render
        render_pkg = render(cam, gaussians, pipe, background)
        rgb = render_pkg["render"] # [3, H, W]
        
        for k in range(K):
            mask = rendered_slots[k] # [H, W]
            bbox = get_bbox(mask)
            
            if bbox is not None:
                rmin, rmax, cmin, cmax = bbox
                # Add some padding (e.g., 10%)
                h, w = rmax - rmin, cmax - cmin
                pad_h, pad_w = int(h * 0.1), int(w * 0.1)
                
                rmin = max(0, rmin - pad_h)
                rmax = min(rgb.shape[1], rmax + pad_h)
                cmin = max(0, cmin - pad_w)
                cmax = min(rgb.shape[2], cmax + pad_w)
                
                # Crop
                crop = rgb[:, rmin:rmax+1, cmin:cmax+1]
                
                # Convert to PIL for CLIP preprocess
                crop_np = (crop.permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
                crop_pil = Image.fromarray(crop_np)
                
                # Encode
                feat = clip_handler.encode_image(crop_pil)
                slot_features_list[k].append(feat)

    # 2. Pooling
    pooled_features = []
    for k in range(K):
        if len(slot_features_list[k]) > 0:
            # Mean pooling
            feats = torch.cat(slot_features_list[k], dim=0) # [N_views, D]
            mean_feat = feats.mean(dim=0, keepdim=True)
            pooled_features.append(F.normalize(mean_feat, p=2, dim=-1))
        else:
            # Placeholder for empty slots
            pooled_features.append(torch.zeros((1, 512), device=device))
            
    pooled_features = torch.cat(pooled_features, dim=0) # [K, D]
    
    # Save
    out_path = os.path.join(dataset.model_path, "slot_features.pt")
    torch.save(pooled_features, out_path)
    print(f"Features saved to {out_path}")

if __name__ == "__main__":
    parser = ArgumentParser(description="Extract CLIP features for slots")
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--checkpoint', default=-1, type=int)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(sys.argv[1:])
    
    safe_state(args.quiet)
    extract_features(lp.extract(args), pp.extract(args), args.checkpoint)
