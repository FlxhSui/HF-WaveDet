import warnings
#import sys

#sys.path.append("/data/liaohuan/project/YOLOv11-RGBT-master/")
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/11-RGBT/yolo11-RGBRGB6C-midfusion.yaml')
    # model.info(True,True)
    model.load('yolov8n.pt') # loading pretrain weights
    model.train(data=R'ultralytics/cfg/datasets/VTUAV.yaml',
                cache=False,
                imgsz=640,
                epochs=200,
                batch=32,
                close_mosaic=10,
                workers=8,
                device='0,1,2,3',
                optimizer='SGD',  # using SGD
                # lr0=0.002,
                # resume='', # last.pt path
                # amp=False, # close amp
                # fraction=0.2,
                use_simotm="RGBT",
                channels=6,
                project='runs/LLVIP_r20',
                name='LLVIP_r20-yolo11n-RGBT-midfusion-',
                )