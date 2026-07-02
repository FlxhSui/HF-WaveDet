import json
from pathlib import Path

anno_path = Path("/data/liaohuan/data/VTUAV_v1.0/images/visible/val/vtuav.json")
pred_path = Path("/data/liaohuan/project/YOLOv11-RGBT-master/runs/val/vtuav_rgb_smooth_ir_adaptive/vtuav/predictions_fixed.json")

with open(anno_path) as f:
    anno = json.load(f)
with open(pred_path) as f:
    pred = json.load(f)

# 提取标注的所有 id 和 file_name
id_to_fname = {img['id']: img['file_name'] for img in anno['images']}
fname_to_id = {img['file_name']: img['id'] for img in anno['images']}

# 提取预测的所有 image_id
pred_ids = sorted(set(p['image_id'] for p in pred))
print("预测 image_id 范围:", min(pred_ids), max(pred_ids), "数量:", len(pred_ids))

# 按文件名排序，假设预测是按字母顺序排列的
val_images = sorted(fname_to_id.keys())
print("标注图片数量:", len(val_images))
print("前5个文件名:", val_images[:5])
# 如果预测 image_id 是从 0 开始的连续整数，可以这样建立映射
if pred_ids == list(range(len(val_images))):
    print("✅ 预测 image_id 是 0-based 顺序索引")
else:
    # 尝试文件名数字匹配
    for fid in val_images[:5]:
        num = int(Path(fid).stem)  # 去掉 .jpg 后转 int
        print(fid, "→ 数字:", num)
    print("请手动对比 pred_ids 前几个:", pred_ids[:5])