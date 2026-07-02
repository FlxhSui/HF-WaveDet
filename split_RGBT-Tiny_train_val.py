"""
用于根据labels目录中的train/val结构划分images文件夹
"""

import os
import shutil

# 直接在代码中设置路径（请根据你的实际情况修改这些路径）
IMAGES_DIR = '/data/liaohuan/zip/RGBT-Tiny/images'  # 原始images文件夹路径
LABELS_ROOT = '/data/liaohuan/zip/RGBT-Tiny/labels/visible'  # labels根目录路径
OUTPUT_DIR = '/data/liaohuan/zip/RGBT-Tiny/images'  # 输出目录路径


def copy_images_with_structure(src_images, labels_root, dest_root):
    """
    根据labels中的train/val结构复制images文件夹

    参数:
        src_images: 原始images文件夹路径
        labels_root: labels根目录路径
        dest_root: 目标根目录路径
    """
    # 确保目标目录存在
    os.makedirs(dest_root, exist_ok=True)

    # 处理train和val两个部分
    for split in ['train', 'val']:
        split_path = os.path.join(labels_root, split)
        dest_split = os.path.join(dest_root, split)

        # 确保目标split目录存在
        os.makedirs(dest_split, exist_ok=True)

        # 遍历labels中的每个文件夹
        for folder in os.listdir(split_path):
            folder_path = os.path.join(split_path, folder)

            # 只处理目录
            if os.path.isdir(folder_path):
                src_img_folder = os.path.join(src_images, folder)

                # 检查images中是否存在对应文件夹
                if os.path.exists(src_img_folder):
                    dest_folder = os.path.join(dest_split, folder)

                    # 复制整个文件夹（包括所有子目录和文件）
                    if os.path.exists(dest_folder):
                        shutil.rmtree(dest_folder)
                    shutil.copytree(src_img_folder, dest_folder)
                    print(f"已复制: {src_img_folder} -> {dest_folder}")
                else:
                    print(f"警告: images中不存在对应文件夹 {src_img_folder}")


print("开始划分images文件夹...")
print(f"源images路径: {IMAGES_DIR}")
print(f"labels根目录: {LABELS_ROOT}")
print(f"输出目录: {OUTPUT_DIR}")

copy_images_with_structure(
    src_images=IMAGES_DIR,
    labels_root=LABELS_ROOT,
    dest_root=OUTPUT_DIR
)

print("\n操作完成！")
print(f"划分后的images已保存到: {OUTPUT_DIR}/train 和 {OUTPUT_DIR}/val")