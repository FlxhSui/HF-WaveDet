import warnings

warnings.filterwarnings('ignore')
from ultralytics import YOLO
#
# runs/rtdod/rtdod-yolo11-RGBRGB6C-p2-rgb-smooth-ir-adaptive-mfm-spatial-mid-mfm-first-second-third-add2/weights/best.pt
# runs/rgbt_person/rgbt-person-yolo11n-RGBRGB6C-midfusion3/weights/best.pt
# runs/rtdod/rtdod-yolo11-RGBRGB6C-p2-rgb-smooth-ir-adaptive-mid-RIfusion-add2/weights/best.pt RTDOD rgb-smooth+ir-adaptive + Baseline
# runs/rtdod/rtdod-yolo11-RGBRGB6C-mid-RIfusion-mfm-channel-spatial-first-second-and-channel-third/weights/best.pt RTDOD Baseline + mfm(first-second-spatialAndChannel third-Channel)
# runs/rtdod/rtdod-yolo11-RGBRGB6C-mid-CMCE-add.yaml/weights/best.pt RTDOD Baseline + CMCE + CFW
# runs/rtdod/rtdod-yolo11-RGBRGB6C-p2-rgb-smooth-ir-adaptive-RIfusion-mfm-spatial-first-second-third/weights/best.pt RTDOD Baseline + rgb-ir-mfm
if __name__ == '__main__':
    # 加载训练好的模型
    model = YOLO('runs/rtdod/rtdod-yolo11-RGBRGB6C-p2-rgb-smooth-ir-adaptive-RIfusion-mfm-spatial-first-second-third/weights/best.pt')

    # 在 TEST测试集 上评估
    model.val(
        data=r'ultralytics/cfg/datasets/RTDOD.yaml',
        split='val',  # ✅ 核心修改：val → test（使用测试集）
        imgsz=640,
        batch=32,
        use_simotm=  "RGBRGB6C",
        workers=8,
        device='2,3',
        channels=6,
        project='runs/val/rtdod_rgb_ir_mfm',
        name='rtdod',  # ✅ 命名加TEST，区分验证集结果
        # rect=False,
        save_json=True,
    )