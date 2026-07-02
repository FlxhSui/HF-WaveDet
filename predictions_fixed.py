import json
from pathlib import Path

# 路径设置
anno_path = Path("/data/liaohuan/data/VTUAV_v1.0/images/visible/val/vtuav.json")
pred_path = Path("/data/liaohuan/project/YOLOv11-RGBT-master/runs/val/vtuav_rgb_smooth_ir_adaptive/vtuav/predictions.json")
output_path = pred_path.with_name("predictions_fixed.json")

# 加载原始预测
with open(pred_path) as f:
    preds = json.load(f)

# 过滤无效类别并修正 image_id
valid_cats = {1, 2, 3}   # 标注中的有效类别，若你不想评估 crowd 可改为 {1,2}
fixed_preds = []
invalid_cat_count = 0

for p in preds:
    if p['category_id'] not in valid_cats:
        invalid_cat_count += 1
        continue
    # 将整数 image_id 转换为 5 位字符串
    p['image_id'] = f"{p['image_id']:05d}"
    fixed_preds.append(p)

print(f"原始预测框数: {len(preds)}")
print(f"过滤无效类别: {invalid_cat_count} 个")
print(f"有效预测框数: {len(fixed_preds)}")

# 保存修复后的文件
with open(output_path, 'w') as f:
    json.dump(fixed_preds, f)

print(f"\n修复文件已保存至: {output_path}")