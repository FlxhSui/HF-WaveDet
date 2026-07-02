import json
from pathlib import Path

# 路径设置
anno_path = Path("/data/liaohuan/data/VTUAV_v1.0/images/visible/val/vtuav.json")
pred_path = Path("/data/liaohuan/project/YOLOv11-RGBT-master/runs/val/vtuav_rgb_smooth_ir_adaptive/vtuav/predictions.json")
output_path = pred_path.with_name("predictions_fixed.json")

# 1. 读取标注文件，构建【文件名 -> 真实字符串 image_id】的映射字典
print(f"正在读取标注文件: {anno_path}")
with open(anno_path, 'r', encoding='utf-8') as f:
    anno_data = json.load(f)

filename_to_gt_id = {}
for img in anno_data['images']:
    # 注：标注中的 image_id 就是字符串，我们直接保持字符串形式
    filename_to_gt_id[img['file_name']] = str(img['id'])

# 2. 读取原始预测
print(f"正在读取预测文件: {pred_path}")
with open(pred_path, 'r', encoding='utf-8') as f:
    preds = json.load(f)

# 3. 过滤类别并进行 ID 映射
valid_cats = {1, 2, 3}
fixed_preds = []
invalid_cat_count = 0
id_missing_count = 0

for p in preds:
    # 过滤无效类别
    if p['category_id'] not in valid_cats:
        invalid_cat_count += 1
        continue

    # 核心修正：根据预测的 int 索引推断文件名，并到字典中查找真实的 GT 字符串 ID
    pred_idx = int(p['image_id'])  # 确保是纯数字，例如 1
    file_name = f"{pred_idx:05d}.jpg"  # 格式化为 '00001.jpg'

    if file_name in filename_to_gt_id:
        # 🚨 替换为标注文件中的真实 image_id（字符串）
        p['image_id'] = filename_to_gt_id[file_name]
        fixed_preds.append(p)
    else:
        id_missing_count += 1

# 4. 打印统计信息
print(f"\n原始预测框总数: {len(preds)}")
print(f"过滤无效类别数量: {invalid_cat_count} 个")
print(f"ID 映射异常丢弃: {id_missing_count} 个")
print(f"有效预测框总数: {len(fixed_preds)}")

# 5. 保存修复后的文件
with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(fixed_preds, f, indent=4)

print(f"\n✅ 修复文件已保存至: {output_path}")