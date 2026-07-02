import json
from pathlib import Path
from collections import Counter


def analyze_coco_ids(anno_path, pred_path):
    """
    对比COCO标注文件和预测文件的image_id，找出所有不匹配问题
    """
    print("=" * 70)
    print("COCO image_id 对比分析工具")
    print("=" * 70)

    # ==================== 1. 分析标注文件 ====================
    print("\n📄 【标注文件分析】", anno_path)
    print("-" * 50)

    with open(anno_path, 'r', encoding='utf-8') as f:
        coco_anno = json.load(f)

    # 提取标注中的image_id
    anno_ids = []
    anno_id_to_name = {}
    anno_name_to_id = {}

    for img in coco_anno['images']:
        img_id = img['id']
        file_name = img['file_name']
        anno_ids.append(img_id)
        anno_id_to_name[img_id] = file_name
        anno_name_to_id[file_name] = img_id
        # 同时存储不带后缀和分支标识的文件名
        base_name = Path(file_name).stem
        anno_name_to_id[base_name] = img_id
        # 去掉_visible/_thermal后缀
        clean_name = base_name.replace('_visible', '').replace('_thermal', '')
        anno_name_to_id[clean_name] = img_id

    anno_id_set = set(anno_ids)
    anno_id_type = type(next(iter(anno_id_set))) if anno_id_set else None

    print(f"总图片数: {len(anno_id_set)}")
    print(f"image_id类型: {anno_id_type.__name__}")
    print(f"前10个image_id: {list(anno_id_set)[:10]}")
    print(f"后10个image_id: {list(anno_id_set)[-10:]}")

    # 检查标注中的类别
    print("\n标注文件类别信息:")
    for cat in coco_anno['categories']:
        print(f"  {cat['id']}: {cat['name']}")

    # ==================== 2. 分析预测文件 ====================
    print("\n📄 【预测文件分析】", pred_path)
    print("-" * 50)

    with open(pred_path, 'r', encoding='utf-8') as f:
        coco_pred = json.load(f)

    # 提取预测中的image_id
    pred_ids = []
    pred_id_count = Counter()
    pred_category_count = Counter()

    for pred in coco_pred:
        img_id = pred['image_id']
        pred_ids.append(img_id)
        pred_id_count[img_id] += 1
        pred_category_count[pred['category_id']] += 1

    pred_id_set = set(pred_ids)
    pred_id_type = type(next(iter(pred_id_set))) if pred_id_set else None

    print(f"总预测框数: {len(coco_pred)}")
    print(f"涉及图片数: {len(pred_id_set)}")
    print(f"image_id类型: {pred_id_type.__name__}")
    print(f"前10个image_id: {list(pred_id_set)[:10]}")
    print(f"后10个image_id: {list(pred_id_set)[-10:]}")

    print("\n预测类别分布:")
    for cat_id, count in sorted(pred_category_count.items()):
        print(f"  类别 {cat_id}: {count} 个预测框")

    # ==================== 3. 对比分析 ====================
    print("\n🔍 【对比分析结果】")
    print("-" * 50)

    common_ids = anno_id_set & pred_id_set
    only_in_anno = anno_id_set - pred_id_set
    only_in_pred = pred_id_set - anno_id_set

    print(f"✅ 匹配的image_id数量: {len(common_ids)}")
    print(f"❌ 仅在标注中存在: {len(only_in_anno)} 个")
    print(f"❌ 仅在预测中存在: {len(only_in_pred)} 个")

    # 检查类型不匹配问题
    if anno_id_type != pred_id_type:
        print("\n⚠️  严重问题：image_id类型不匹配！")
        print(f"   标注文件: {anno_id_type.__name__}")
        print(f"   预测文件: {pred_id_type.__name__}")

        # 尝试类型转换后重新匹配
        print("\n尝试类型转换匹配...")
        try:
            if anno_id_type == int and pred_id_type == str:
                converted_pred_ids = set(int(id) for id in pred_id_set if id.isdigit())
            elif anno_id_type == str and pred_id_type == int:
                converted_pred_ids = set(str(id) for id in pred_id_set)
            else:
                converted_pred_ids = set()

            converted_common = anno_id_set & converted_pred_ids
            print(f"类型转换后匹配数量: {len(converted_common)}")

            if len(converted_common) > 0:
                print("✅ 类型转换后可以匹配！这就是问题根源")
        except Exception as e:
            print(f"类型转换失败: {e}")

    # 显示不匹配的示例
    if len(only_in_anno) > 0:
        print(f"\n仅在标注中存在的id示例: {list(only_in_anno)[:10]}")
    if len(only_in_pred) > 0:
        print(f"仅在预测中存在的id示例: {list(only_in_pred)[:10]}")

    # ==================== 4. 问题诊断与建议 ====================
    print("\n💡 【问题诊断与修复建议】")
    print("-" * 50)

    if len(common_ids) == 0:
        print("❌ 完全没有匹配的image_id！这是导致评估失败的直接原因")
        print("   最可能的原因:")
        print("   1. YOLOv11自动将文件名转换为数字id，但标注中是字符串id")
        print("   2. 标注基于可见光分支，预测基于红外分支，文件名不同")
        print("   3. 文件名格式不匹配（如标注是00001.jpg，预测是1）")

        # 尝试智能匹配
        print("\n🔧 尝试智能文件名匹配...")
        matched_count = 0
        for pred_id in pred_id_set:
            # 尝试各种常见格式
            for fmt in [f"{pred_id}.jpg", f"{pred_id:05d}.jpg", f"{pred_id:06d}.jpg",
                        f"{pred_id}_visible.jpg", f"{pred_id}_thermal.jpg",
                        str(pred_id)]:
                if fmt in anno_name_to_id:
                    matched_count += 1
                    break

        print(f"智能匹配成功数量: {matched_count}")
        if matched_count > 0:
            print("✅ 可以通过文件名转换解决！使用我之前提供的修复脚本即可")

    elif len(common_ids) < len(anno_id_set) * 0.8:
        print("⚠️  大部分image_id不匹配，可能是数据集拆分错误")
        print("   检查:")
        print("   1. 评估使用的val集是否与训练时的val集一致")
        print("   2. 标注文件是否对应正确的数据集拆分")

    else:
        print("✅ 大部分image_id匹配，评估应该可以正常运行")
        print("   如果仍然报错，检查:")
        print("   1. 预测文件中是否有无效的category_id")
        print("   2. bbox格式是否正确（x,y,w,h，0-1范围）")

    # 检查类别不匹配
    anno_categories = set(cat['id'] for cat in coco_anno['categories'])
    pred_categories = set(pred_category_count.keys())

    invalid_cats = pred_categories - anno_categories
    if invalid_cats:
        print(f"\n❌ 预测中存在无效类别id: {invalid_cats}")
        print("   标注文件中只包含类别: {anno_categories}")

    return {
        'anno_ids': anno_id_set,
        'pred_ids': pred_id_set,
        'common_ids': common_ids,
        'only_in_anno': only_in_anno,
        'only_in_pred': only_in_pred
    }


if __name__ == "__main__":
    # 替换为你的实际文件路径
    ANNOTATION_PATH = "/data/liaohuan/data/RTDOD/images/visible/val/rtdod.json"
    PREDICTION_PATH = "/data/liaohuan/project/DEYOLO-main/runs/val/rtdod_deyolo/rtdod2/predictions.json"

    # 运行分析
    result = analyze_coco_ids(ANNOTATION_PATH, PREDICTION_PATH)