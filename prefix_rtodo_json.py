# class_id + 1

import json

pred_path = '/data/liaohuan/project/DEYOLO-main/runs/val/rtdod_deyolo/rtdod2/predictions.json'
fixed_path = '/data/liaohuan/project/DEYOLO-main/runs/val/rtdod_deyolo/rtdod2/_predictions_fixed.json'

with open(pred_path, 'r') as f:
    preds = json.load(f)

# 你的 _predictions.json 是列表，每个元素是一个预测框
for p in preds:
    p['category_id'] += 1   # 0→1, 1→2, ..., 9→10

with open(fixed_path, 'w') as f:
    json.dump(preds, f, indent=2)

print(f'修正完成，保存至 {fixed_path}')