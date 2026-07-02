from pathlib import Path

def restore_original_txt(labels_dir):
    """用无扩展名的原始备份文件覆盖修改后的 .txt，并删除多余文件"""
    labels_dir = Path(labels_dir)
    no_ext_files = [f for f in labels_dir.iterdir() if f.is_file() and not f.suffix]
    restored = 0

    for no_ext in no_ext_files:
        target_txt = no_ext.with_suffix(".txt")
        # 如果存在旧的修改版 .txt，直接删除
        if target_txt.exists():
            target_txt.unlink()
        # 将原始备份重命名为 .txt
        no_ext.rename(target_txt)
        restored += 1
        print(f"✅ {no_ext.name}  ->  {target_txt.name}")

    print(f"\n共恢复 {restored} 个文件，所有原始标注已变为 .txt，修改版已删除。")

if __name__ == "__main__":
    DATASET_ROOT = Path("/data/liaohuan/data/RGBTDronePerson")
    for branch in ["visible"]:
        for split in ["train", "val"]:
            p = DATASET_ROOT / "labels" / branch / split
            print(f"\n处理 {branch}/{split} ...")
            restore_original_txt(p)