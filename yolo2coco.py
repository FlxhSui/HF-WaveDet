import os
import json
import glob
import cv2
from tqdm import tqdm
from PIL import Image
import argparse
import numpy as np
from datetime import datetime


def yolo2coco(label_dir, image_dir, output_json_path):
    """
    将YOLO格式标签转换为COCO格式
    （固定类别：0→brain，读取指定标签文件夹下所有txt，自动匹配图像）
    Args:
        label_dir: YOLO标签txt文件所在文件夹路径（必填）
        image_dir: 对应图像文件所在文件夹路径（必填）
        output_json_path: 输出COCO格式JSON文件路径
    """
    # -------------------------- 1. 固定类别映射（根据需求修改这里） --------------------------
    # 直接定义类别ID→类别名称的映射，0对应brain（可根据实际需求添加更多类别）
    class_mapping = {
        # 0: "person",
        # 1: "bicycle",
        # 2: "car",
        # 3: "motorcycle",
        # 4: "bus",
        # 5: "truck",
        # 6: "boat",
        # 7: "dog",
        # 8: "sports ball",
        # 9: "baby carriage"
        # 若有其他类别，可继续添加，如：1: "tumor", 2: "blood_vessel"
        0: "person"
        # 1: "rider",
        # 2: "crowd"
    }
    # 生成COCO所需的类别列表（ID从1开始，符合COCO规范）
    coco_categories = []
    for yolo_cls_id, cls_name in class_mapping.items():
        coco_categories.append({
            "id": yolo_cls_id + 1,  # COCO类别ID从1开始，避免与背景冲突
            "name": cls_name,
            "supercategory": "medical"  # 超类别可根据需求修改（如"MRI"）
        })
    # 生成“YOLO类别ID→COCO类别ID”的映射（用于后续标注转换）
    yolo2coco_cls = {yolo_id: yolo_id + 1 for yolo_id in class_mapping.keys()}

    # -------------------------- 2. 初始化COCO数据结构 --------------------------
    coco_data = {
        "info": {
            "description": "MRI Brain Dataset (YOLO→COCO)",
            "url": "",
            "version": "1.0",
            "year": datetime.now().year,
            "contributor": "",
            "date_created": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        },
        "licenses": [
            {
                "id": 1,
                "name": "Unknown",
                "url": ""
            }
        ],
        "categories": coco_categories,
        "images": [],
        "annotations": []
    }

    # -------------------------- 3. 读取所有标签文件 --------------------------
    # 获取标签文件夹下所有.txt文件（仅处理txt，避免其他文件干扰）
    label_files = glob.glob(os.path.join(label_dir, "*.txt"))
    if not label_files:
        raise FileNotFoundError(f"在标签文件夹 {label_dir} 中未找到任何.txt标签文件")
    print(f"找到 {len(label_files)} 个标签文件，开始匹配图像并转换...")

    # -------------------------- 4. 处理每个标签+对应图像 --------------------------
    ann_id = 0  # COCO标注ID（自增，唯一标识每个标注）
    # 支持的图像格式（可根据实际添加，如.bmp/.tiff）
    support_img_ext = [".jpg", ".jpeg", ".png"]

    for label_path in tqdm(label_files, desc="处理标签→图像→COCO"):
        # 4.1 解析标签文件名（用于匹配图像）
        label_filename = os.path.basename(label_path)  # 如"img_001.txt"
        img_name_without_ext = os.path.splitext(label_filename)[0]  # 如"img_001"

        # 4.2 寻找对应图像（匹配标签文件名+支持的图像格式）
        img_path = None
        for ext in support_img_ext:
            temp_img_path = os.path.join(image_dir, img_name_without_ext + ext)
            if os.path.exists(temp_img_path):
                img_path = temp_img_path
                break
        # 若未找到对应图像，跳过并提示
        if not img_path:
            print(f"警告：标签文件 {label_filename} 未找到对应图像（支持格式：{support_img_ext}），跳过该标签")
            continue

        # 4.3 获取图像信息（尺寸、文件名等，COCO必填）
        try:
            with Image.open(img_path) as img:
                img_width, img_height = img.size  # 图像宽高（像素）
                img_filename = os.path.basename(img_path)  # 图像文件名（如"img_001.jpg"）
        except Exception as e:
            print(f"警告：无法读取图像 {img_path}（错误：{str(e)}），跳过该标签")
            continue

        # 4.4 添加图像信息到COCO（用“标签文件名（无后缀）”作为image_id，确保唯一）
        coco_data["images"].append({
            "id": img_name_without_ext,
            "file_name": img_filename,
            "width": img_width,
            "height": img_height,
            "license": 1,
            "date_captured": ""
        })

        # 4.5 解析标签文件，生成COCO标注
        try:
            with open(label_path, 'r', encoding='utf-8') as f:
                # 读取标签行（跳过空行和注释行）
                label_lines = [
                    line.strip() for line in f.readlines()
                    if line.strip() and not line.startswith("#")
                ]
            # 处理每行标签（YOLO格式：cls_id x_center y_center width height）
            for line in label_lines:
                parts = line.split()
                # 验证YOLO格式（必须是5个元素：类别ID + 4个坐标参数）
                if len(parts) != 5:
                    print(f"警告：标签文件 {label_filename} 中该行格式错误（{line}），跳过该行")
                    continue

                # 解析YOLO参数（注意：YOLO坐标是“归一化后的值”，需转成像素值）
                yolo_cls_id = int(parts[0])
                # 检查类别ID是否在预定义的class_mapping中
                if yolo_cls_id not in class_mapping:
                    print(
                        f"警告：标签文件 {label_filename} 中类别ID {yolo_cls_id} 未定义（仅支持{list(class_mapping.keys())}），跳过该行")
                    continue
                # 转换为COCO类别ID（从1开始）
                coco_cls_id = yolo2coco_cls[yolo_cls_id]

                # YOLO归一化坐标（x_center, y_center, width, height）
                x_center_norm = float(parts[1])
                y_center_norm = float(parts[2])
                width_norm = float(parts[3])
                height_norm = float(parts[4])

                # 转换为COCO格式（左上角坐标x/y + 宽高w/h，像素值）
                x = (x_center_norm - width_norm / 2) * img_width  # 左上角x
                y = (y_center_norm - height_norm / 2) * img_height  # 左上角y
                w = width_norm * img_width  # 目标宽度
                h = height_norm * img_height  # 目标高度

                # 4.6 添加标注到COCO
                coco_data["annotations"].append({
                    "id": ann_id,
                    "image_id": img_name_without_ext,  # 与images中的id对应
                    "category_id": coco_cls_id,  # 与categories中的id对应
                    "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],  # 保留2位小数，避免冗余
                    "area": round(w * h, 2),  # 目标面积（像素）
                    "segmentation": [],  # 若无需分割，留空（符合COCO规范）
                    "iscrowd": 0  # 0=单个目标，1=密集目标（此处默认0）
                })
                ann_id += 1  # 标注ID自增

        except Exception as e:
            print(f"警告：处理标签文件 {label_filename} 时出错（错误：{str(e)}），跳过该标签")
            continue

    # -------------------------- 5. 保存COCO JSON文件 --------------------------
    # 确保输出目录存在（若不存在则创建）
    output_dir = os.path.dirname(output_json_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # 保存JSON（ensure_ascii=False支持中文，indent=2格式化显示）
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(coco_data, f, ensure_ascii=False, indent=2)

    # 输出转换结果统计
    print(f"\n转换完成！")
    print(f"统计信息：")
    print(f" - 处理标签文件：{len(label_files)} 个")
    print(f" - 成功匹配图像：{len(coco_data['images'])} 张")
    print(f" - 生成标注：{len(coco_data['annotations'])} 个")
    print(f" - COCO文件保存路径：{output_json_path}")


def main():
    # 命令行参数配置（直接通过终端传入路径，无需修改代码）
    parser = argparse.ArgumentParser(description="YOLO标签→COCO格式（固定类别：0→brain）")
    # 必选参数：标签文件夹路径（你的txt标签所在目录）
    parser.add_argument("--label_dir", type=str, default="/data/liaohuan/data/VTUAV_v1.0/labels/visible/val",
                        help="YOLO标签txt文件所在文件夹的绝对路径（如：/home/tgf/labels）")
    # 必选参数：图像文件夹路径（与标签对应的图像所在目录）
    parser.add_argument("--image_dir", type=str, default="/data/liaohuan/data/VTUAV_v1.0/images/visible/val",
                        help="对应图像文件所在文件夹的绝对路径（如：/home/tgf/images）")
    # 可选参数：输出JSON路径（默认保存在当前目录，可自定义）
    parser.add_argument("--output", type=str,
                        default="/data/liaohuan/data/VTUAV_v1.0/images/visible/val/vtuav.json",
                        help="输出COCO格式JSON的路径（默认：当前目录/instances_val2017.json）")
    args = parser.parse_args()

    # 调用转换函数
    yolo2coco(args.label_dir, args.image_dir, args.output)


if __name__ == "__main__":
    main()