import warnings



warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/11-RGBT/yolo11-RGBRGB6C-mid-CMCE-CFW-add.yaml')
    # model.info(True,True)
    model.load('yolo11n.pt')  # loading pretrain weights

    model.train(data=R'ultralytics/cfg/datasets/RTDOD.yaml',
                cache=False,
                imgsz=640,
                epochs=2,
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
                project='runs/rtdod',
                name='rtdod-yolo11-RGBRGB6C-mid-CMCE-CFW-add.yaml',
                )
