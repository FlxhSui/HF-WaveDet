import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/v8-RGBT/yolov8s-RGBRGB6C-mid-rifusion-waveletTexture-add-s.yaml')
    # model.info(True,True)
    model.load('yolov8s.pt')  # loading pretrain weights
    model.train(data=R'ultralytics/cfg/datasets/drone_vehicle.yaml',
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
                project='runs/drone_vehicle',
                name='drone_vehicle-yolov8-RGBRGB6C-mid-rifusion-waveletTexture-add-s-dilation-1',
                )
