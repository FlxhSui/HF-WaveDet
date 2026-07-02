"""
picture Loss mAP
@author Liao Huan
@date 2024/8/21
优化说明：
1. 使用函数封装重复逻辑
2. 统一数据加载方式
3. 明确图片保存路径为当前目录下的plots文件夹
"""
import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# 配置参数 ------------------------------------------------------------
OUTPUT_DIR = 'plots'  # 图片输出目录
os.makedirs(OUTPUT_DIR, exist_ok=True)  # 自动创建输出目录

MODEL_CONFIG = {
    'YOLOv11n-ADD': {
        'path': 'runs/drone_vehicle/drone_vehicle-yolo11n-RGBRGB6C-mid-RIfusion-add-n2/results.csv',  # 实际路径需填写
        'format': 'csv',
        'metrics': {
            'mAP50': 6,
            'mAP50-95': 7,
            'loss': {'box': 8, 'obj': 9, 'cls': 10}  # 需要求和的loss分量
        }
    },
    'MSDroneDet': {
        'path': 'runs/drone_vehicle/drone_vehicle-yolo11-RGBRGB6C-mid-hyperfusion-dsc3k2-add-n/results.csv',  # 实际路径需填写
        'format': 'csv',
        'metrics': {
            'mAP50': 6,
            'mAP50-95': 7,
            'loss': {'box': 8, 'obj': 9, 'cls': 10}
        }
    }
}

# 工具函数 ------------------------------------------------------------
def load_data(model_config, metric):
    """通用数据加载函数"""
    file_path = model_config['path']
    ext = model_config['format']

    # 处理不同指标类型
    if metric == 'loss':
        if ext == 'csv':
            box = pd.read_csv(file_path, usecols=[model_config['metrics']['loss']['box']]).values.ravel()
            obj = pd.read_csv(file_path, usecols=[model_config['metrics']['loss']['obj']]).values.ravel()
            cls = pd.read_csv(file_path, usecols=[model_config['metrics']['loss']['cls']]).values.ravel()
            return np.round(box + obj + cls, 5)
        else:  # txt格式
            with open(file_path, 'r') as f:
                return np.array([float(line.split()[5]) for line in f])
    else:  # mAP指标
        col = model_config['metrics'][metric]
        if ext == 'csv':
            return pd.read_csv(file_path, usecols=[col]).values.ravel()
        else:  # txt格式
            with open(file_path, 'r') as f:
                return np.array([float(line.split()[col]) for line in f])

# 绘图逻辑 ------------------------------------------------------------
def plot_metric(metric_name, ylabel):
    plt.figure()
    for model_name, config in MODEL_CONFIG.items():
        data = load_data(config, metric_name)
        plt.plot(range(len(data)), data, label=model_name, linewidth=1)

    plt.xlabel('Epochs')
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid()

    # 保存路径：输出到plots目录下
    save_path = os.path.join(OUTPUT_DIR, f'{metric_name}.png')
    plt.savefig(save_path, dpi=600)
    plt.close()
    print(f'Saved {metric_name} plot to: {os.path.abspath(save_path)}')

if __name__ == '__main__':
    # 绘制所有指标
    plot_metric('mAP50', 'mAP@0.5')
    plot_metric('mAP50-95', 'mAP@.95')
    plot_metric('loss', 'Loss')