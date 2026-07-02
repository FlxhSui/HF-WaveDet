import warnings

warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/11-RGBT/yolo11-RGBRGB6C-earlyfusion-second-conv-freq-obb.yaml')
    # model.info(True,True)
    model.load('yolo11n.pt')  # loading pretrain weights

    model.train(data=R'ultralytics/cfg/datasets/umod.yaml',
                cache=False,
                imgsz=640,
                epochs=200,
                batch=32,
                close_mosaic=0,
                workers=8,
                device='2,3',
                optimizer='SGD',  # using SGD
                # resume='', # last.pt path
                # amp=False, # close amp
                # fraction=0.2,
                use_simotm="RGBRGB6C",
                channels=6,  #
                project='runs/umod_early_fusion',
                name='umod-early-fusion-yolo11-RGBRGB6C-earlyfusion-second-conv-freq-ctrgc-obb',
                )
