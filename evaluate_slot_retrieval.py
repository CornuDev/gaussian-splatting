import torch
import os
import json
from argparse import ArgumentParser
from utils.clip_utils import CLIPHandler
import numpy as np
import torch.nn.functional as F

def evaluate_retrieval(feature_path, source_path):
    if not os.path.exists(feature_path):
        print(f"Error: Features not found at {feature_path}")
        return

    # Load pooled slot features [K, D]
    slot_features = torch.load(feature_path)
    K = slot_features.shape[0]
    
    # Load metadata.json
    meta_path = os.path.join(source_path, "metadata.json")
    if not os.path.exists(meta_path):
        print(f"Error: metadata.json not found at {meta_path}")
        return
    
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    
    # Determine slot-to-object mapping (same as train_slot.py)
    instance_masks_dir = os.path.join(source_path, "instance_masks")
    obj_folders = sorted([d for d in os.listdir(instance_masks_dir) if os.path.isdir(os.path.join(instance_masks_dir, d))])
    
    # object_names[slot_k] = name
    gt_names = []
    for i, folder in enumerate(obj_folders):
        obj_id = folder.replace("obj_", "")
        if obj_id in metadata:
            gt_names.append(metadata[obj_id]["name"].replace("_", " "))
        else:
            gt_names.append(f"object {obj_id}")
            
    # Add "background" if K > len(gt_names)
    while len(gt_names) < K:
        gt_names.append("background")
    
    print(f"GT Mapping: {gt_names}")

    # CLIP Retrieval
    clip_handler = CLIPHandler()
    if clip_handler.model is None: return

    # Encode all GT names as queries
    query_features = []
    for name in gt_names:
        query_features.append(clip_handler.encode_text(name))
    query_features = torch.cat(query_features, dim=0) # [M, D] where M is num_objects
    
    # Similarity matrix [M, K]
    # M queries, K slots
    similarity = torch.matmul(query_features, slot_features.T) # [M, K]
    
    # 1. Top-1/Top-3 Accuracy
    # For each query j, is the best slot k == j?
    M = len(gt_names)
    top1_correct = 0
    top3_correct = 0
    
    # We only evaluate objects (not background)
    num_eval = 0
    for j in range(M):
        if gt_names[j] == "background": continue
        num_eval += 1
        
        vals, indices = torch.topk(similarity[j], k=min(3, K))
        if indices[0] == j:
            top1_correct += 1
        if j in indices:
            top3_correct += 1
            
    print(f"\nTop-1 Accuracy: {top1_correct / num_eval:.4f} ({top1_correct}/{num_eval})")
    print(f"Top-3 Accuracy: {top3_correct / num_eval:.4f} ({top3_correct}/{num_eval})")

    # 2. Similarity Matrix Visualization (Text)
    print("\nSimilarity Matrix:")
    header = " " * 20 + "".join([f"Slot{k: <4}" for k in range(K)])
    print(header)
    for j in range(M):
        row = f"{gt_names[j]: <20}"
        for k in range(K):
            row += f"{similarity[j, k]:.4f}  "
        print(row)

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--features", required=True, type=str)
    parser.add_argument("-s", "--source_path", required=True, type=str)
    args = parser.parse_args()
    
    evaluate_retrieval(args.features, args.source_path)
