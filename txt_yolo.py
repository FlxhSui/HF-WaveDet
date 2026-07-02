import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def validate_json_file(file_path: Path) -> Tuple[bool, str]:
    """验证JSON文件"""
    if not file_path.exists():
        return False, f"文件不存在 → {file_path}"
    if not file_path.is_file():
        return False, f"不是有效文件 → {file_path}"
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            json.load(f)
        return True, "JSON文件验证通过"
    except json.JSONDecodeError as e:
        return False, f"JSON格式错误 → {str(e)}"
    except Exception as e:
        return False, f"文件读取失败 → {str(e)}"


def run_custom_coco_eval(coco_anno, coco_pred, iou_thrs, area_rng):
    """
    根据自定义的 IoU 阈值和面积范围运行 COCOeval
    """
    eval_obj = COCOeval(coco_anno, coco_pred, "bbox")
    eval_obj.params.iouThrs = iou_thrs

    # pycocotools 要求 areaRng 必须有 4 个区间。我们把 4 个槽位都设为我们自定义的区间以防报错。
    if area_rng is not None:
        eval_obj.params.areaRng = [area_rng[0], area_rng[0], area_rng[0], area_rng[0]]

    eval_obj.evaluate()
    eval_obj.accumulate()
    return eval_obj.stats[0]  # 返回我们自定义面积区间的 AP


def print_iou50_size_metrics(stats: np.ndarray) -> None:
    """打印 IoU=0.5 的详细尺寸指标"""
    size_desc = {
        "small": "小目标（面积 < 32×32）",
        "medium": "中目标（32×32 ≤ 面积 < 96×96）",
        "large": "大目标（面积 ≥ 96×96）"
    }
    print("\n" + "=" * 60)
    print("📊 IoU=0.5 阈值下 大/中/小目标 专项评估结果")
    print("=" * 60)
    print(f"{'目标尺寸':<20} {'AP@0.5':<10} {'AR@0.5':<10}")
    print("-" * 60)
    print(f"{size_desc['small']:<20} {stats[3]:<10.4f} {stats[9]:<10.4f}")
    print(f"{size_desc['medium']:<20} {stats[4]:<10.4f} {stats[10]:<10.4f}")
    print(f"{size_desc['large']:<20} {stats[5]:<10.4f} {stats[11]:<10.4f}")
    print("-" * 60)
    print(f"{'整体目标':<20} {stats[1]:<10.4f} {stats[7]:<10.4f}")


def print_overall_summary(stats: np.ndarray, class_names: List[str]) -> None:
    """打印基础完整 COCO 汇总"""
    metrics = [
        ("AP@[0.5:0.95]", "所有IoU阈值平均精度"),
        ("AP@0.5", "IoU=0.5平均精度"),
        ("AP@0.75", "IoU=0.75平均精度"),
        ("AP小目标", "IoU[0.5:0.95]小目标精度"),
        ("AP中目标", "IoU[0.5:0.95]中目标精度"),
        ("AP大目标", "IoU[0.5:0.95]大目标精度"),
        ("AR@[0.5:0.95]", "所有IoU阈值平均召回率"),
        ("AR@0.5", "IoU=0.5平均召回率"),
        ("AR@0.75", "IoU=0.75平均召回率"),
        ("AR小目标", "IoU[0.5:0.95]小目标召回率"),
        ("AR中目标", "IoU[0.5:0.95]中目标召回率"),
        ("AR大目标", "IoU[0.5:0.95]大目标召回率")
    ]
    print("\n" + "=" * 60)
    print(f"📋 完整评估结果汇总（检测类别：{', '.join(class_names)}）")
    print("=" * 60)
    for i, (metric_name, metric_desc) in enumerate(metrics):
        print(f"{metric_name:<15} | {metric_desc:<25} | {stats[i]:.4f}")


def evaluate_coco(pred_json: Path, anno_json: Path):
    """核心评估逻辑：直接读取 JSON 格式的预测文件"""
    print(f"\n[开始评估]")
    print(f"标注文件路径 → {anno_json}")
    print(f"预测文件路径 → {pred_json}")

    for file in [pred_json, anno_json]:
        valid, msg = validate_json_file(file)
        if not valid:
            raise ValueError(f"文件验证失败：{msg}")

    try:
        start_time = time.time()

        coco_anno = COCO(str(anno_json))
        coco_pred = coco_anno.loadRes(str(pred_json))
        cat_ids = coco_anno.getCatIds()
        cat_info = coco_anno.loadCats(cat_ids)
        class_names = [cat["name"] for cat in cat_info]

        # 1. 执行默认标准评估
        print("\n" + "-" * 80)
        print("🔍 pycocotools 原始评估结果（详细）")
        print("-" * 80)
        coco_eval = COCOeval(coco_anno, coco_pred, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        default_stats = coco_eval.stats

        # 2. 计算缺失的 mAP_all^25
        map_all_25 = run_custom_coco_eval(coco_anno, coco_pred, iou_thrs=[0.25], area_rng=None)

        # 3. 计算缺失的 mAP_tiny^50, mAP_tiny1^50, mAP_tiny2^50, mAP_tiny3^50
        # （基于 TinyPerson 论文标准面积范围，若不同可自行修改区间数字）
        def get_tiny_stats(rng):
            return run_custom_coco_eval(coco_anno, coco_pred, iou_thrs=[0.50], area_rng=[rng])

        map_tiny_50 = get_tiny_stats([0 ** 2, 32 ** 2])  # Tiny 整体
        map_tiny1_50 = get_tiny_stats([0 ** 2, 20 ** 2])  # 微小 (<20x20)
        map_tiny2_50 = get_tiny_stats([20 ** 2, 32 ** 2])  # 较小 (20~32x32)
        map_tiny3_50 = get_tiny_stats([32 ** 2, 64 ** 2])  # 中小 (32~64x64)

        # 4. 打印与你图片完全一致的指标表
        print("\n" + "=" * 80)
        print("📊 论文级完整指标汇总 (可直接贴入表格)")
        print("=" * 80)
        # default_stats[1] 为 AP@0.5 整体，default_stats[3] 为 AP@0.5 小目标 (COCO标准<32x32)
        print(
            f"{'Method':<25} | {'mAP_all^50':<10} | {'mAP_tiny^50':<10} | {'mAP_tiny1^50':<10} | {'mAP_tiny2^50':<10} | {'mAP_tiny3^50':<10} | {'mAP_small^50':<12} | {'mAP_all^25':<10}")
        print("-" * 80)
        print(
            f"{'Your_Model':<25} | {default_stats[1]:<10.4f} | {map_tiny_50:<10.4f} | {map_tiny1_50:<10.4f} | {map_tiny2_50:<10.4f} | {map_tiny3_50:<10.4f} | {default_stats[3]:<12.4f} | {map_all_25:<10.4f}")
        print("-" * 80)

        # 5. 打印额外的详细分析
        print_iou50_size_metrics(default_stats)
        print_overall_summary(default_stats, class_names)

        end_time = time.time()
        cost_time = end_time - start_time
        print(f"\n[评估完成] 总耗时：{cost_time:.2f}秒")

    except Exception as e:
        raise RuntimeError(f"评估过程出错：{str(e)}") from e


def main():
    parser = argparse.ArgumentParser(
        description="COCO 格式预测 JSON 评估工具 (支持 mAP^25, Tiny1/2/3 专项指标)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    # 这里的参数和你之前的一模一样，预测路径指向 JSON 文件
    parser.add_argument('--annotations', type=str,
                        default="/data/liaohuan/data/RTDOD/images/visible/val/rtdod.json", # /data/liaohuan/data/VTUAV_v1.0/images/visible/val/vtuav.json
                        help='COCO格式的标注文件路径')
    parser.add_argument('--predictions', type=str,
                        default="/data/liaohuan/project/ICAFusion-main/runs/train/exp41/_predictions_fixed.json",
                        help='预测结果的 JSON 文件路径')
    parser.add_argument(
        "--verbose", "-v", action="store_true", default=False,
        help="启用详细模式：显示更多评估过程日志"
    )

    args = parser.parse_args()

    pred_json = Path(args.predictions).resolve()
    anno_json = Path(args.annotations).resolve()

    try:
        if args.verbose:
            coco_anno = COCO(str(anno_json))
            print(f"\n[详细信息] 数据集包含：")
            print(f"图像数量 → {len(coco_anno.getImgIds())}张")
            print(f"类别数量 → {len(coco_anno.getCatIds())}类")

        evaluate_coco(pred_json, anno_json)
    except Exception as e:
        print(f"\n❌ 评估失败：{str(e)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()