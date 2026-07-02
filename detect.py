import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("runs/ODinMJ/ODinMJ_boarder-yolov4-RGB/weights/best.pt") # select your model.pt path
    model.predict(source='/data/liaohuan/data/ODinMJ/images/visible/val',
                  imgsz=640,
                  project='runs/detect',
                  name='YOLOv4_RGB_ODinMJ',
                  show=False,
                  save_frames=False,
                  use_simotm="RGB",
                  channels=3,
                  save=True,
                  # conf=0.2,
                  # visualize=True # visualize model features maps
                )