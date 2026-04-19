import os
import pandas as pd
import numpy as np
from collections import defaultdict


def downsample_balanced_by_time(
    sensors_file, 
    timemap_file=None, 
    label_column='label',
    timestamp_column='TimeStamp',
    verbose=True
):
    """
    对数据集进行时间序列下采样，使不同类别的样本数量平衡，同时保持时间顺序
    
    参数:
        sensors_file: 传感器数据文件路径
        timemap_file: 时间戳映射文件路径，用于确保图像和传感器数据对齐
        label_column: 标签列名
        timestamp_column: 时间戳列名
        verbose: 是否打印详细信息
    
    返回:
        balanced_timestamps: 下采样后的平衡时间戳列表
    """
    # 读取传感器数据
    if verbose:
        print(f"读取传感器数据: {sensors_file}")
    sensors_data = pd.read_csv(sensors_file)
    
    # 确保必要的列存在
    if label_column not in sensors_data.columns:
        raise ValueError(f"传感器数据中缺少标签列: {label_column}")
    if timestamp_column not in sensors_data.columns:
        raise ValueError(f"传感器数据中缺少时间戳列: {timestamp_column}")
    
    # 读取时间戳映射文件（如果提供）
    time_mapping = None
    if timemap_file and os.path.exists(timemap_file):
        if verbose:
            print(f"读取时间戳映射文件: {timemap_file}")
        time_mapping = pd.read_csv(timemap_file)
    
    # 确保数据按时间戳排序
    sensors_data[timestamp_column] = sensors_data[timestamp_column].astype(str)
    sensors_data = sensors_data.sort_values(by=timestamp_column)
    
    # 按标签分组，保持时间顺序
    label_groups = defaultdict(list)
    timestamps_by_label = defaultdict(list)
    
    for _, row in sensors_data.iterrows():
        label = row[label_column]
        timestamp = row[timestamp_column]
        label_groups[label].append(row)
        timestamps_by_label[label].append(timestamp)
    
    # 统计各标签的样本数量
    label_counts = {label: len(timestamps) for label, timestamps in timestamps_by_label.items()}
    if verbose:
        print(f"原始标签分布: {label_counts}")
    
    # 找出样本数量最少的类别
    min_count = min(label_counts.values())
    if verbose:
        print(f"每个类别将下采样至 {min_count} 个样本")
    
    # 下采样处理，保持时间顺序
    balanced_timestamps = []
    
    for label, timestamps in timestamps_by_label.items():
        if len(timestamps) > min_count:
            # 保持时间顺序的下采样
            # 方法：按固定间隔选择样本，而不是随机选择
            total = len(timestamps)
            # 计算下采样间隔
            step = total / min_count
            # 选择索引
            indices = [int(i * step) for i in range(min_count)]
            # 确保不超出范围
            indices = [min(i, total - 1) for i in indices]
            # 获取对应的时间戳
            sampled_timestamps = [timestamps[i] for i in indices]
            balanced_timestamps.extend(sampled_timestamps)
        else:
            # 样本数已经小于等于目标数量，全部保留
            balanced_timestamps.extend(timestamps)
    
    # 按时间戳排序，保持时间顺序
    balanced_timestamps = sorted(balanced_timestamps)
    
    if verbose:
        print(f"下采样后的时间戳数量: {len(balanced_timestamps)}")
        
        # 计算下采样后的标签分布
        balanced_labels = []
        for ts in balanced_timestamps:
            label = sensors_data[sensors_data[timestamp_column] == ts][label_column].iloc[0]
            balanced_labels.append(label)
        
        balanced_counts = {}
        for label in set(balanced_labels):
            balanced_counts[label] = balanced_labels.count(label)
        
        print(f"下采样后的标签分布: {balanced_counts}")
    
    return balanced_timestamps


def verify_alignment(sensors_file, image_dir, balanced_timestamps, verbose=True):
    """
    验证下采样后的时间戳与图像文件是否对齐
    
    参数:
        sensors_file: 传感器数据文件路径
        image_dir: 图像目录路径
        balanced_timestamps: 下采样后的时间戳列表
        verbose: 是否打印详细信息
    
    返回:
        aligned_count: 成功对齐的数量
    """
    if not os.path.exists(image_dir):
        if verbose:
            print(f"图像目录不存在: {image_dir}")
        return 0
    
    # 获取图像文件列表
    image_files = []
    for root, _, files in os.walk(image_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_files.append(os.path.join(root, file))
    
    if verbose:
        print(f"找到 {len(image_files)} 个图像文件")
    
    # 提取图像文件名（不带扩展名）作为时间戳
    image_timestamps = set()
    for img_path in image_files:
        filename = os.path.basename(img_path)
        img_ts = os.path.splitext(filename)[0]
        # 将图像时间戳中的下划线转换为冒号，以匹配传感器时间戳
        sensor_format = img_ts.replace('_', ':')
        image_timestamps.add(sensor_format)
    
    # 检查对齐情况
    aligned_timestamps = set(balanced_timestamps).intersection(image_timestamps)
    aligned_count = len(aligned_timestamps)
    
    if verbose:
        print(f"下采样后的时间戳: {len(balanced_timestamps)}")
        print(f"图像时间戳: {len(image_timestamps)}")
        print(f"成功对齐的时间戳: {aligned_count}")
        
        if len(balanced_timestamps) > 0:
            alignment_rate = aligned_count / len(balanced_timestamps) * 100
            print(f"对齐率: {alignment_rate:.2f}%")
    
    return aligned_count


if __name__ == "__main__":
    # 示例用法
    source_dir = "../mnt/alldata"
    sensors_file = os.path.join(source_dir, "sensors_cleaned_labeled.csv")
    timemap_file = os.path.join(source_dir, "new_timemapping_labeled.csv")
    image_dir = os.path.join(source_dir, "images")
    
    # 执行下采样
    balanced_timestamps = downsample_balanced_by_time(
        sensors_file=sensors_file,
        timemap_file=timemap_file,
        label_column='label',
        timestamp_column='TimeStamp',
        verbose=True
    )
    
    # 验证对齐情况
    verify_alignment(
        sensors_file=sensors_file,
        image_dir=image_dir,
        balanced_timestamps=balanced_timestamps,
        verbose=True
    ) 