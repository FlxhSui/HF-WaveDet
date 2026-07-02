import os
import shutil
from pathlib import Path
from collections import Counter


def clean_yolo_labels_safe(labels_dir, exclude_classes=[3], backup_suffix=".bak"):
    """
    安全清理YOLO格式标签，自动备份原文件，检测无效标签
    """
    labels_dir = Path(labels_dir)
    stats = {
        "total_files": 0,
        "modified_files": 0,
        "empty_files_removed": 0,
        "removed_boxes": Counter(),
        "invalid_lines": [],
        "backed_up_files": 0
    }

    if not labels_dir.exists():
        print(f"⚠️  文件夹不存在: {labels_dir}")
        return stats

    for label_file in labels_dir.glob("*.txt"):
        if label_file.suffix == backup_suffix:
            continue

        stats["total_files"] += 1
        backup_file = label_file.with_suffix(backup_suffix)

        with open(label_file, "r", encoding="utf-8") as f:
            lines = f.readlines()

        new_lines = []
        file_has_invalid = False

        for line_num, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) != 5:
                stats["invalid_lines"].append(f"{label_file.name}:{line_num} - 格式错误")
                file_has_invalid = True
                continue

            try:
                cls = int(parts[0])
                x, y, w, h = map(float, parts[1:])

                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                    stats["invalid_lines"].append(f"{label_file.name}:{line_num} - 坐标越界")
                    file_has_invalid = True
                    continue

                if cls not in exclude_classes:
                    new_lines.append(line + "\n")
                else:
                    stats["removed_boxes"][cls] += 1

            except ValueError:
                stats["invalid_lines"].append(f"{label_file.name}:{line_num} - 数值解析失败")
                file_has_invalid = True
                continue

        if len(new_lines) != len(lines) or file_has_invalid:
            if not backup_file.exists():
                shutil.copy2(label_file, backup_file)
                stats["backed_up_files"] += 1

            with open(label_file, "w", encoding="utf-8") as f:
                f.writelines(new_lines)

            stats["modified_files"] += 1

            if len(new_lines) == 0:
                stats["empty_files_removed"] += 1

    return stats


def print_stats(stats, branch_name, exclude_classes):
    print(f"\n{'=' * 40}")
    print(f"【{branch_name}分支】清理统计")
    print(f"{'=' * 40}")
    print(f"总文件数: {stats['total_files']}")
    print(f"备份文件数: {stats['backed_up_files']}")
    print(f"修改文件数: {stats['modified_files']}")
    print(f"空文件数: {stats['empty_files_removed']}")
    print(f"删除类别3标注框: {stats['removed_boxes'].get(3, 0)} 个")
    print(f"无效标签行: {len(stats['invalid_lines'])}")

    if stats["invalid_lines"]:
        print("\n无效标签详情:")
        for err in stats["invalid_lines"][:10]:  # 最多显示10条
            print(f"  - {err}")
        if len(stats["invalid_lines"]) > 10:
            print(f"  - ... 还有 {len(stats['invalid_lines']) - 10} 条")


if __name__ == "__main__":
    # 你的数据集根目录
    DATASET_ROOT = Path("/data/liaohuan/data/RGBTDronePerson")
    # 要删除的类别
    EXCLUDE_CLASSES = [3]
    # RGBT双分支
    BRANCHES = ["visible"]
    # 数据集拆分
    SPLITS = ["train", "val"]

    print(f"开始清理RGBT数据集标签，根目录: {DATASET_ROOT}")
    print(f"将删除所有类别 {EXCLUDE_CLASSES} 的标注框\n")

    for branch in BRANCHES:
        for split in SPLITS:
            labels_path = DATASET_ROOT / "labels" / branch / split
            print(f"\n正在处理 {branch}/{split} ...")
            stats = clean_yolo_labels_safe(labels_path, EXCLUDE_CLASSES)
            print_stats(stats, f"{branch}/{split}", EXCLUDE_CLASSES)

    print("\n" + "=" * 50)
    print("✅ 所有标签清理完成！")
    print("⚠️  原文件已自动备份为 .bak 格式，如有问题可删除.txt并将.bak改回.txt恢复")
    print("❗ 下一步：删除所有YOLO缓存文件，然后修改配置文件")
    print("=" * 50)