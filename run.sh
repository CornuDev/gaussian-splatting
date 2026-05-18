#!/bin/bash

python train_slot.py \
    -s ../data/blender_harder_scene_nerf \
    -m output/experiment_fixed \
    --source_model_path output/6d5d663f-d \
    --checkpoint 30000 \
    --slot_iterations 3000 \
    --num_slots 7 \
    --controlled_mvp

python train_slot.py \
    -s ../data/blender_harder_scene_nerf \
    -m output/experiment_hungarian \
    --source_model_path output/6d5d663f-d \
    --checkpoint 30000 \
    --slot_iterations 3000 \
    --num_slots 7 \
    --no_controlled_mvp

python eval_fragmentation.py -s ../data/blender_harder_scene_nerf -m output/experiment_fixed --checkpoint 3000 --output_path output/experiment_fixed/identity_report
python eval_fragmentation.py -s ../data/blender_harder_scene_nerf -m output/experiment_hungarian --checkpoint 3000 --output_path output/experiment_hungarian/identity_report

