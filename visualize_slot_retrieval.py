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

def visualize_retrieval(dataset, pipe, checkpoint, feature_path, query):
    if not os.path.exists(feature_path):
        print(f"Error: Features not found at {feature_path}")
        return

    # 1. Setup Model and CLIP
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=checkpoint)
    slot_features = torch.load(feature_path) # [K, D]
    K = slot_features.shape[0]
    
    clip_handler = CLIPHandler()
    if clip_handler.model is None: return

    # 2. Retrieval
    query_feat = clip_handler.encode_text(query)
    similarities = torch.matmul(query_feat, slot_features.T).squeeze(0) # [K]
    best_slot = torch.argmax(similarities).item()
    score = similarities[best_slot].item()
    
    print(f"Query: '{query}'")
    print(f"Best Slot: {best_slot} with similarity score: {score:.4f}")

    # 3. Render and Visualize
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    
    # Pick a sample camera (e.g., the first train camera)
    cam = scene.getTrainCameras()[0]
    
    # Render slot maps
    rendered_slots = render_slot_map(cam, gaussians, pipe, background, K, normalize=True)
    mask = rendered_slots[best_slot] # [H, W]
    
    # Standard RGB render
    render_pkg = render(cam, gaussians, pipe, background)
    rgb = render_pkg["render"]
    
    # Visualization: Side-by-side (Original, Mask, Highlighted Crop)
    rgb_np = (rgb.permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
    mask_np = (mask.detach().cpu().numpy() * 255).astype(np.uint8)
    
    # Highlight mask on RGB
    highlight = rgb_np.copy()
    # Mask is [H, W], colors are [255, 0, 0] for red highlight
    highlight[mask_np > 128] = highlight[mask_np > 128] // 2 + np.array([127, 0, 0], dtype=np.uint8)
    
    # Combine
    combined = np.concatenate([rgb_np, np.stack([mask_np]*3, axis=-1), highlight], axis=1)
    
    out_dir = "retrieval_results"
    os.makedirs(out_dir, exist_ok=True)
    safe_query = query.replace(" ", "_")
    out_path = os.path.join(out_dir, f"query_{safe_query}.png")
    Image.fromarray(combined).save(out_path)
    print(f"Visualization saved to {out_path}")

if __name__ == "__main__":
    parser = ArgumentParser(description="Visualize CLIP retrieval for slots")
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--checkpoint', default=-1, type=int)
    parser.add_argument("--features", required=True, type=str)
    parser.add_argument("--query", required=True, type=str)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(sys.argv[1:])
    
    safe_state(args.quiet)
    visualize_retrieval(lp.extract(args), pp.extract(args), args.checkpoint, args.features, args.query)
