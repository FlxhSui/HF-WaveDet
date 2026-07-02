import warnings



warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/11/yolo11n.yaml')
    # model.info(True,True)
    model.load('yolo11n.pt')  # loading pretrain weights

    model.train(data=R'ultralytics/cfg/datasets/smoke-single.yaml',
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
                use_simotm="RGB",
                channels=3,  #
                project='runs/smoke',
                name='smoke_boarder-yolov11n-IR',
                )
