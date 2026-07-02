import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/v5-RGBT/yolov5s-RGBRGB6C-midfusion-CFT.yaml')
    # model.info(True,True)
    model.load('yolov5s.pt')  # loading pretrain weights
    model.train(data=R'ultralytics/cfg/datasets/VTSaR.yaml',
                cache=False,
                imgsz=640,
                epochs=200,
                batch=32,
                close_mosaic=0,
                workers=8,
                device='0,1',
                optimizer='SGD',  # using SGD
                # resume='', # last.pt path
                # amp=False, # close amp
                # fraction=0.2,
                use_simotm="RGBRGB6C",
                channels=6,  #
                project='runs/VTSaR',
                name='VTSaR-yolov5s-RGBRGB6C-midfusion-CFT',
                )
