import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO
# /data/liaohuan/data/ODinMJ/images/visible/val /data/liaohuan/data/DroneVehicle_hbb_remove_white/images/visible/va
# runs/ODinMJ/ODinMJ-yolo11-RGBRGB6C-mid-hyperfusion-dsc3k2-add-n/weights/best.pt  runs/drone_vehicle/drone_vehicle-yolo11-RGBRGB6C-mid-hyperfusion-dsc3k2-add-n/weights/best.pt
# runs/drone_vehicle/drone_vehicle_hbb_remove_white_boarder-yolov8s-RGBRGB6C-mid-hyperfusion-MSAAM-MFMadd/weights/best.pt
# runs/drone_vehicle/drone_vehicle_hbb_remove_white_boarder-yolov8n-RGBRGB6C-mid-rifusion-add-n/weights/best.pt
# runs/drone_vehicle/drone_vehicle_hbb_remove_white_boarder-yolov8s-RGBRGB6C-mid-hyperfusion-MSAAM-MFMadd/weights/best.pt
# runs/ODinMJ/ODinMJ-yolov8n-RGBRGB6C-mid-RIfusion-add-n2/weights/best.pt
# runs/ODinMJ/drone_vehicle_hbb_remove_white_boarder-yolov8s-RGBRGB6C-mid-hyperfusion-MSAAM-add2/weights/best.pt HF-WaveDet-ODinMJ
# runs/VTSaR/VTSaR-yolo8n-RGBRGB6C-midfusion2/weights/best.pt
# runs/VTSaR/VTSaR_hbb_remove_white_boarder-yolov8s-RGBRGB6C-mid-hyperfusion-MSAAM-add/weights/best.pt  HF-WaveDet-VTSaR
# runs/ODinMJ/ODinMJ-yolo11n-RGBRGB6C-mid-RIfusion-add-n/weights/best.pt DEYOLO-ODinMJ
# runs/ODinMJ/ODinMJ_boarder-yolov5-RGBRGB6C-midfusion-CDC/weights/best.pt ICAFusion-ODinMJ
# runs/VTSaR/VTSaR_boarder-yolov5s-RGBRGB6C-midfusion2/weights/best.pt DEYOLO-VTSaR
# runs/drone_vehicle/VTSaR-yolov8-RGBRGB6C-mid-rifusion-add-s/weights/best.pt ICAFusion-VTSaR
if __name__ == '__main__':
    model = YOLO("runs/drone-vehicle-yolo11-RGBRGB6C-mid-light-cfw-ctrgc-add/weights/best.pt") # select your model.pt path
    model.predict(source='/data/liaohuan/data/DroneVehicle_hbb_remove_white/images/visible/val',
                  imgsz=640,
                  project='runs/detect',
                  name='CFG-Net-drone-vehicle',
                  show=False,
                  save_frames=False,
                  use_simotm="RGBRGB6C",
                  channels=6,
                  save=True,
                  show_conf=False,
                  # conf=0.2,
                  # visualize=True # visualize model features maps
                )