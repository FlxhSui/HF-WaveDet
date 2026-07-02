# import cv2
# import os
# import sys
# import numpy as np
# from tqdm import tqdm
#
# # 定义类别名称映射
# names = {
#     # 0: "car",
#     # 1: "truck",
#     # 2: "bus",
#     # 3: "van",
#     # 4: "freight_car"
#     0: "seal"
# }
#
# # 定义输入文件夹和输出文件夹路径 DroneVehicle_hbb_remove_white DroneVehicle_hbb_remove_white
# input_img_folder = "/data/liaohuan/data/NOAA-Seal/images/visible/train"
# input_txt_folder = "/data/liaohuan/data/NOAA-Seal/labels/visible/train"
# output_folder = "/data/liaohuan/data/NOAA-Seal/picture_labels_visible_NOAA-Seal_val"
#
# # 创建输出文件夹
# os.makedirs(output_folder, exist_ok=True)
#
# # 获取输入文件夹中的所有图片文件名
# img_files = [f for f in os.listdir(input_img_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
#
# print(f"Found {len(img_files)} images to process...")
#
# # 进度条初始化
# progress_bar = tqdm(img_files, desc="Processing images", unit="img", file=sys.stdout)
# processed_count = 0
# skipped_count = 0
#
# # 定义边界框颜色
# box_colors = {
#     0: (0, 255, 0),  # 车 - 绿色
#     # 1: (255, 0, 0),  # 卡车 - 蓝色
#     # 2: (0, 0, 255),  # 巴士 - 红色
#     # 3: (255, 255, 0),  # 货车 - 青色
#     # 4: (255, 0, 255)  # 货车车厢 - 紫色
# }
#
# # 定义浅色背景 (与边界框颜色相同但更浅)
# light_colors = {
#     0: (180, 255, 180),  # 车 - 浅绿色
#     # 1: (220, 220, 255),  # 卡车 - 浅蓝色
#     # 2: (220, 180, 180),  # 巴士 - 浅红色
#     # 3: (255, 255, 220),  # 货车 - 浅黄色
#     # 4: (255, 220, 255)  # 货车车厢 - 浅紫色
# }
#
#
# # 计算颜色的亮度 (用于确定文本颜色)
# def get_luminance(color):
#     b, g, r = color
#     return (0.2126 * r + 0.7152 * g + 0.0722 * b)
#
#
# # 遍历每张图片
# for img_file in progress_bar:
#     img_name = os.path.splitext(img_file)[0]
#     img_path = os.path.join(input_img_folder, img_file)
#     txt_path = os.path.join(input_txt_folder, img_name + ".txt")
#
#     # 读取图片
#     try:
#         img = cv2.imread(img_path)
#         if img is None:
#             raise ValueError(f"Failed to read image: {img_path}")
#         img_height, img_width = img.shape[:2]
#     except Exception as e:
#         skipped_count += 1
#         progress_bar.write(f"Error loading image {img_file}: {str(e)}")
#         continue
#
#     # 检查对应的标注文件是否存在
#     if not os.path.exists(txt_path):
#         skipped_count += 1
#         progress_bar.write(f"Annotation file missing: {os.path.basename(txt_path)}")
#         # 如果不存在标注文件，保存原始图片
#         output_path = os.path.join(output_folder, img_file)
#         cv2.imwrite(output_path, img)
#         continue
#
#     # 读取标注数据
#     try:
#         with open(txt_path, 'r') as f:
#             lines = f.readlines()
#
#         # 在图片上绘制真实框和类别标签
#         for line in lines:
#             data = line.strip().split()
#             if len(data) != 5:  # 确保有5个数值 (类别 + xywh)
#                 continue
#
#             try:
#                 category = int(data[0])
#                 x, y, w, h = map(float, data[1:])
#
#                 # 计算真实框的坐标
#                 left = int((x - w / 2) * img_width)
#                 top = int((y - h / 2) * img_height)
#                 right = int((x + w / 2) * img_width)
#                 bottom = int((y + h / 2) * img_height)
#
#                 # 确保坐标在图像范围内
#                 left = max(0, min(left, img_width - 1))
#                 top = max(0, min(top, img_height - 1))
#                 right = max(left + 1, min(right, img_width - 1))
#                 bottom = max(top + 1, min(bottom, img_height - 1))
#
#                 # 绘制边界框 (使用原始颜色)
#                 color = box_colors.get(category, (0, 255, 0))  # 默认绿色
#                 thickness = 2
#                 cv2.rectangle(img, (left, top), (right, bottom), color, thickness)
#
#                 # 获取类别名称
#                 label = names.get(category, f"class_{category}")
#
#                 # 获取对应的浅色背景
#                 bg_color = light_colors.get(category, (180, 255, 180))
#
#                 # 根据背景亮度选择文本颜色
#                 if get_luminance(bg_color) > 150:  # 浅色背景用深色文字
#                     text_color = (0, 0, 0)  # 黑色
#                 else:  # 深色背景用浅色文字
#                     text_color = (255, 255, 255)  # 白色
#
#                 # 在框顶部显示类别名称
#                 font = cv2.FONT_HERSHEY_SIMPLEX
#                 font_scale = 0.7
#                 text_thickness = 1
#
#                 # 计算文本大小
#                 (text_width, text_height), baseline = cv2.getTextSize(
#                     label, font, font_scale, text_thickness)
#
#                 # 计算背景框位置
#                 padding = 3
#                 bg_top = max(0, top - text_height - padding - 5)  # 保持5像素间距
#                 bg_bottom = top - 5
#                 bg_left = left
#                 bg_right = min(img_width - 1, left + text_width + padding * 2)
#
#                 # 绘制文本背景 (带透明度)
#                 overlay = img.copy()
#                 alpha = 0.7  # 70%不透明度
#                 cv2.rectangle(overlay, (bg_left, bg_top), (bg_right, bg_bottom), bg_color, -1)
#                 img = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
#
#                 # 绘制类别文本
#                 cv2.putText(
#                     img,
#                     label,
#                     (bg_left + padding, bg_bottom - padding),
#                     font,
#                     font_scale,
#                     text_color,  # 自适应文本颜色
#                     text_thickness,
#                     cv2.LINE_AA
#                 )
#
#             except Exception as e:
#                 progress_bar.write(f"Error processing annotation in {img_file}: {line.strip()} - {str(e)}")
#
#     except Exception as e:
#         skipped_count += 1
#         progress_bar.write(f"Error loading annotations for {img_file}: {str(e)}")
#         # 如果标注文件出错，仍然保存图片（不绘制标注）
#
#     # 保存带有真实框的图片到输出文件夹
#     output_path = os.path.join(output_folder, img_file)
#     cv2.imwrite(output_path, img)
#     processed_count += 1
#
# # 更新进度条状态
# progress_bar.close()
#
# print(f"\nProcessing completed!")
# print(f"Total images: {len(img_files)}")
# print(f"Successfully processed: {processed_count}")
# print(f"Skipped: {skipped_count}")
# print(f"Output saved to: {output_folder}")

import os
import cv2
import glob
from tqdm import tqdm
from ultralytics.utils.plotting import Colors

# 您的路径
img_folder = "/data/liaohuan/data/RGBT-3M/images/infrared/val"
txt_folder = "/data/liaohuan/data/RGBT-3M/labels/infrared/val"
output_folder = "/data/liaohuan/data/labels/picture_labels_infrared_RGBT_3M_val"

# 类别名称映射
# class_names = ["car", "truck", "bus", "van", "freight_car"]
class_names = ["smoke",'fire','person']
# 创建输出文件夹
os.makedirs(output_folder, exist_ok=True)

# 初始化颜色
colors = Colors()

# 获取所有图片
image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.JPG', '*.JPEG', '*.PNG']
image_files = []
for ext in image_extensions:
    image_files.extend(glob.glob(os.path.join(img_folder, ext)))

print(f"找到 {len(image_files)} 张图片")

# 使用tqdm显示进度
for img_path in tqdm(image_files, desc="处理图片"):
    img_name = os.path.basename(img_path)
    img_base_name = os.path.splitext(img_name)[0]

    # 对应的标签文件
    txt_path = os.path.join(txt_folder, img_base_name + ".txt")
    output_path = os.path.join(output_folder, img_name)

    try:
        # 读取图片
        img = cv2.imread(img_path)
        if img is None:
            print(f"警告: 无法读取图片: {img_path}")
            continue

        height, width = img.shape[:2]

        # 读取标签
        if os.path.exists(txt_path):
            with open(txt_path, 'r') as f:
                lines = f.readlines()

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                # 解析YOLO格式
                parts = line.split()
                if len(parts) < 5:
                    continue

                class_id = int(float(parts[0]))
                x_center = float(parts[1]) * width
                y_center = float(parts[2]) * height
                w = float(parts[3]) * width
                h = float(parts[4]) * height

                # 计算边界框
                x1 = int(x_center - w / 2)
                y1 = int(y_center - h / 2)
                x2 = int(x_center + w / 2)
                y2 = int(y_center + h / 2)

                # 确保坐标在范围内
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(width - 1, x2)
                y2 = min(height - 1, y2)

                # 获取颜色
                color = colors(class_id, bgr=True)

                # 绘制边界框
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

                # 绘制标签 - 使用类别名称
                if 0 <= class_id < len(class_names):
                    label = class_names[class_id]
                else:
                    label = f"Class {class_id}"

                # 计算文本尺寸
                font_scale = 0.5
                thickness = 1
                (text_w, text_h), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
                )

                # 确保标签不会超出图片顶部
                label_y = max(y1 - text_h - 5, 0)

                # 绘制标签背景
                cv2.rectangle(img, (x1, label_y),
                              (x1 + text_w, y1), color, -1)

                # 绘制标签文本
                cv2.putText(img, label, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                            (255, 255, 255), thickness)

        # 保存图片
        cv2.imwrite(output_path, img)

    except Exception as e:
        print(f"处理图片 {img_path} 时出错: {e}")

print(f"\n处理完成！所有图片已保存到: {output_folder}")
print(f"共处理了 {len(image_files)} 张图片")