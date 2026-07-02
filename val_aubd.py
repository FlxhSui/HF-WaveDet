import warnings

warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    # 加载训练好的模型
    model = YOLO('runs/AUBD/AUBD-yolo11-RGBRGB6C-earlyfusion-second-conv-ctrgc-hbb2/weights/best.pt')

    # 在 TEST测试集 上评估
    model.val(
        data=r'ultralytics/cfg/datasets/AUBD.yaml',
        split='test',  # ✅ 核心修改：val → test（使用测试集）
        imgsz=320,
        batch=32,
        use_simotm="RGBRGB6C",
        workers=8,
        device='2,3',
        channels=6,
        project='runs/test/aubd_early_fusion',
        name='aubd_early_fusion_test',  # ✅ 命名加TEST，区分验证集结果
        # rect=False,
        # save_json=True,
    )