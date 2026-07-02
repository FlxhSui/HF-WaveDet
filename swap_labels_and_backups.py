from pathlib import Path

def swap_labels_and_backups(labels_dir, backup_suffix=".bak"):
    labels_dir = Path(labels_dir)
    if not labels_dir.exists():
        print(f"⚠️  文件夹不存在: {labels_dir}")
        return

    bak_files = list(labels_dir.glob(f"*{backup_suffix}"))
    for bak_file in bak_files:
        txt_file = bak_file.with_suffix(".txt")   # 04899.bak -> 04899.txt
        if txt_file.exists():
            # 交换文件名
            temp = txt_file.with_suffix(".temp_swap")
            txt_file.rename(temp)
            bak_file.rename(txt_file)
            temp.rename(bak_file)
            print(f"🔄 交换: {txt_file.name} <-> {bak_file.name}")
        else:
            # 只有 .bak 没有 .txt，直接重命名为 .txt
            bak_file.rename(txt_file)
            print(f"📄 重命名: {bak_file.name} -> {txt_file.name}")

if __name__ == "__main__":
    DATASET_ROOT = Path("/data/liaohuan/data/RGBTDronePerson")
    BRANCHES = ["visible"]
    SPLITS = ["train", "val"]

    for branch in BRANCHES:
        for split in SPLITS:
            labels_path = DATASET_ROOT / "labels" / branch / split
            print(f"\n处理 {branch}/{split} ...")
            swap_labels_and_backups(labels_path)