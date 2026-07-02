import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/v7-RGBT/yolov7-tiny-RGBT-earlyfusion.yaml')
    # model.info(True,True)
    # model.load('yolov8n.pt')  # loading pretrain weights
    model.train(data=R'ultralytics/cfg/datasets/ODinMJ.yaml',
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
                project='runs/ODinMJ',
                name='ODinMJ_boarder-yolov7-earlyfusion',
                )
