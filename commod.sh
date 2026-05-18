python eval_slot.py -s ../data/blender_static_scene_nerf -m output/08399798-a --checkpoint 5000 --output_path output/08399798-a/eval_slots

python train_slot.py -s ../data/blender_static_scene_nerf -m output/08399798-a --checkpoint 30000 --iterations 5000
 blender --background --python generate_blender_nerf_dataset.py


blender --background --python-expr "import sys; print(sys.executable)"

blender --background --python generate_blender_nerf_dataset.py > /dev/null

python eval_slot.py -s ../data/blender_harder_scene_nerf -m output/6d5d663f-d --checkpoint 5000 --output_path output/08399798-a/eval_slots

python eval_fragmentation.py -s ../data/blender_harder_scene_nerf -m output/6d5d663f-d --checkpoint 3000 --output_path output/6d5d663f-d/frag_report

python train_slot.py \
    -s ../data/blender_harder_scene_nerf \
    -m output/6d5d663f-d \
    --checkpoint 30000 \
    --slot_iterations 3000 \
    --num_slots 7 \
    --controlled_mvp \
    --lambda_entropy 0.1 \
    --lambda_knn 0.1


第一步：抽取並建立語義特徵
python extract_slot_features.py \
    -m output/6d5d663f-d \
    -s ../data/blender_harder_scene_nerf \
    --checkpoint 3000

 第二步：評估檢索準確度

python evaluate_slot_retrieval.py \
    --features output/6d5d663f-d/slot_features.pt \
    -s ../data/blender_harder_scene_nerf

  第三步：手動查詢視覺化

python visualize_slot_retrieval.py \
-m output/6d5d663f-d \
-s ../data/blender_harder_scene_nerf \
--checkpoint 3000 \
--features output/6d5d663f-d/slot_features.pt \
--query "red cube"