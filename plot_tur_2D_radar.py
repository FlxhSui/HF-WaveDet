# plot_tur_2D_radar.py 开头添加
import matplotlib

matplotlib.use('Agg')  # 必须在其他matplotlib导入前
import matplotlib.pyplot as plt
import numpy as np


def create_radar_chart(data, colors, markers, markersizes, order_models, order_metrics, output_file):
    """
    Creates a radar chart from the provided data and saves it to a file.

    Args:
        data (dict): Dictionary containing models, metrics, and values
        colors (list): List of colors in the same order as order_metrics
        markers (list): List of marker styles for each metric in the same order as order_metrics
        markersizes (list): List of marker sizes for each metric in the same order as order_metrics
        order_models (list): List of models in the desired display order
        order_metrics (list): List of metrics in the desired display order
        output_file (str): Output filename for the saved plot including path
    """
    # 设置字体为新罗马字体
    plt.rcParams['font.family'] = 'Times New Roman'

    # 获取模型和指标
    models = order_models
    metrics = order_metrics

    # 准备调整后的指标数据
    adjusted_data = []

    # 为每个指标找到对应的原始索引并重排数据
    for metric in metrics:
        if metric not in data['metrics']:
            print(f"Warning: Metric '{metric}' not found in data dictionary")
            continue

        # 对每个模型按照新顺序重排数据
        metric_values = []
        for model in models:
            if model in data['models']:
                # 获取模型在原始数据中的索引
                model_idx = data['models'].index(model)
                # 获取该模型对应指标的值
                metric_values.append(data[metric][model_idx])
            else:
                print(f"Warning: Model '{model}' not found in data dictionary")
                metric_values.append(0)  # 默认值

        adjusted_data.append(metric_values)

    # 找到所有指标的全局最小和最大值
    all_values = [val for sublist in adjusted_data for val in sublist]
    global_min = min(all_values) - 2  # 扩大范围以增加视觉对比
    global_max = max(all_values) + 2

    # 线性映射：将范围从[global_min, global_max]映射到[40, 90]
    normalized_data = [
        [40 + (value - global_min) / (global_max - global_min) * 50 for value in metric_data]
        for metric_data in adjusted_data
    ]

    # 雷达图坐标计算
    angles = np.linspace(0, 2 * np.pi, len(models), endpoint=False).tolist()
    angles += angles[:1]  # 闭合图形

    fig = plt.figure(figsize=(9, 8), facecolor='white')
    ax = fig.add_subplot(111, polar=True)

    # 设置背景颜色和透明度
    ax.set_facecolor('white')

    # # 高亮特定型号（如果是our模型）
    # highlight_model = "PAD-DETR(our)"
    # highlight_index = order_models.index(highlight_model) if highlight_model in order_models else -1

    # 绘制每个指标
    for idx, metric in enumerate(metrics):
        values = normalized_data[idx] + [normalized_data[idx][0]]  # 闭合数据

        # 绘制线条（更亮、更宽）
        ax.plot(angles, values, color=colors[idx], linewidth=3.0, label=metric,
                marker=markers[idx], markersize=markersizes[idx] + 3,
                markeredgecolor='white', markeredgewidth=1.0)

        # 填充颜色（更透明）
        ax.fill(angles, values, color=colors[idx], alpha=0.20)

    # # 高亮显示我们的模型所在位置
    # if highlight_index >= 0:
    #     for idx, metric in enumerate(metrics):
    #         # 再次高亮出我们的模型的标记点
    #         highlight_angle = angles[highlight_index]
    #         highlight_value = normalized_data[idx][highlight_index]
    #         ax.plot([highlight_angle], [highlight_value], marker=markers[idx],
    #                 markersize=markersizes[idx] + 5, color=colors[idx],
    #                 markeredgecolor='white', markeredgewidth=1.5, zorder=10)

    # 极坐标设置
    ax.set_theta_offset(np.pi / 2)  # 设置0度方向为顶部
    ax.set_theta_direction(-1)  # 顺时针方向
    ax.set_xticks(angles[:-1])

    # 美化模型名称标签
    ax.set_xticklabels(models, fontsize=13, fontweight='bold')
    ax.tick_params(axis='x', pad=15)  # 调整标签位置

    # 美化径向轴设置和网格
    ax.set_rlabel_position(67.5)  # 调整径向标签位置

    # 设置径向刻度标签（百分比格式）
    r_ticks = [40, 50, 60, 70, 80, 90]
    plt.yticks(r_ticks, [f"{tick}%" for tick in r_ticks], color="#444444", fontsize=12)
    plt.ylim(40, 90)  # 设置Y轴扩展范围为40-90，以增加对比度

    # 设置精细网格
    for rtick in r_ticks:
        ax.plot(np.linspace(0, 2 * np.pi, 100), [rtick] * 100, color='gray',
                linestyle='-', linewidth=0.5, alpha=0.3)

    # 为主要刻度添加额外的径向线（轴向线）
    for angle in angles[:-1]:
        ax.plot([angle, angle], [50, 90], color='gray', linestyle='-', linewidth=0.7, alpha=0.3)

    # 添加图例，使用更加美观的布局
    legend = plt.legend(loc='upper right', bbox_to_anchor=(1.15, 1.10),
                        fontsize=12, frameon=True, facecolor='white',
                        edgecolor='lightgray')
    legend.get_frame().set_alpha(0.9)

    # 为图表添加标题
    plt.title('Object Detection Models Performance Comparison',
              fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', pad_inches=0.5)
    # plt.show()
    plt.close()


if __name__ == "__main__":
    data = {
        'models': ["YOLOv4", "YOLOv7", "Faster R-CNN", "Spare R-CNN",
                   "MADet", "AMFD", "EAEFNet", "TFDet", "CFT", "MSDroneDet(Ours)"],
        # 'models': ["CDC-YOLOFusion", "SuperYOLO", "GHOST", "ADCNet",
        #            "ICAFusion", "GM-DETR", "CFT", "MSDroneDet(Ours)"],
        #'metrics': ["mAP@0.5","mAP"],
        'metrics': ["mAP"],
        # 'mAP@0.5': [84.9, 81.4, 81.4, 77.6, 85.1, 81.5, 84.8, 85.5],
        # 'mAP': [62.8, 59.5, 59.4, 54.7, 62.1, 55.9, 63.3, 64.6],
        'mAP': [40.7 ,56.2 ,44.3, 48.1, 48.5, 52.1, 53.1, 61.1, 64.2, 73.4],
    }

    # 定义显示顺序（可以自由调整）
    # order_models = ["CDC-YOLOFusion", "SuperYOLO", "GHOST", "ADCNet",
    #                 "ICAFusion", "GM-DETR", "CFT", "MSDroneDet(Ours)"]
    order_models = ["YOLOv4", "YOLOv7", "Faster R-CNN", "Spare R-CNN",
                   "MADet", "AMFD", "EAEFNet", "TFDet", "CFT", "MSDroneDet(Ours)"]
    #order_metrics = ["mAP@0.5", "mAP"]
    order_metrics = ["mAP"]
    # 自定义颜色 - 与 order_metrics 一一对应 (搭配建议，这个图随便搭配，颜色不是很怪就可以，个人倾向，纯色渐变)
    # colors = ['#5EB2F7', '#369FF4', '#0E8CF2', '#0B75CB'] ## 深蓝
    # colors = ['#03A9F4', '#28B9FD', '#58C9FD', '#88D8FE'] ## 淡蓝
    # colors = ['#449A47', '#55B458', '#71C174', '#8ECD90'] ## 绿色
    colors = ['#91ACE0', '#DBCFFE', '#EF949E', '#FFC56D']  ## 橘色
    # colors = ['#78BC9F', '#74C69D', '#95D5B2', '#B7E4C7'] ## 淡绿
    # colors = ['#5EA0C7', '#6BC179', '#BEDEAB', '#B4D7E5']  ## NATURE
    # colors = ['#E07F86', '#F8BC7E', '#8FA2CD', '#CC976B'] ## NATURE1

    # 标记和标记大小
    markers = ['o', 's', '^']  # 圆形、方形、三角形
    markersizes = [9, 9, 9]  # 更大的标记尺寸

    # 设置输出路径和文件名
    output_file = 'plots/model_comparison_radar_improved_ODinMJ.png'

    # 创建雷达图
    create_radar_chart(data, colors, markers, markersizes, order_models, order_metrics, output_file)
