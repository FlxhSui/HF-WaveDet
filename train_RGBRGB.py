import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/11-RGBT/yolo11-RGBT-midfusion-CFT3_add.yaml')
    # model.info(True,True)
    # model.load('yolo11n.pt')  # loading pretrain weights
    model.train(data=R'ultralytics/cfg/datasets/LLVIP.yaml',
                cache=False,
                imgsz=640,
                epochs=200,
                batch=128,
                close_mosaic=0,
                workers=8,
                device='0,1,2,3',
                optimizer='SGD',  # using SGD
                # resume='', # last.pt path
                # amp=False, # close amp
                # fraction=0.2,
                use_simotm="RGBRGB6C",
                channels=6,  #
                project='runs/LLVIP',
                name='yolo11-RGBT-midfusion-CFT3_add',
                )