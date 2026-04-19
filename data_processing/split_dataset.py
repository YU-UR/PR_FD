import os
import pandas as pd
import shutil
import numpy as np
import argparse
import re
from pathlib import Path
from sklearn.model_selection import train_test_split
from datetime import datetime
# 导入下采样模块
try:
    from .downsampling import downsample_balanced_by_time, verify_alignment
except ImportError:
    # 尝试绝对导入
    from project.data_processing.downsampling import downsample_balanced_by_time, verify_alignment


def create_directories(base_dir):
    """创建数据集划分后的目录结构"""
    for split in ['train', 'test', 'verify']:
        for data_type in ['camera1', 'camera2', 'sensors']:
            dir_path = os.path.join(base_dir, split, data_type)
            os.makedirs(dir_path, exist_ok=True)
    print(f"目录结构已创建在 {base_dir}")


def normalize_timestamp(timestamp):
    """标准化时间戳格式，尝试多种格式匹配"""
    # 如果是纯数字，直接返回
    if timestamp.isdigit():
        return timestamp
    
    # 尝试将ISO格式转换为Unix时间戳
    try:
        # 替换T和下划线，适应不同格式
        ts_str = timestamp.replace('T', ' ').replace('_', ':')
        
        # 处理毫秒部分
        if '.' in ts_str:
            # 只保留3位毫秒精度
            main_part, ms_part = ts_str.split('.')
            if len(ms_part) > 3:
                ms_part = ms_part[:3]
            ts_str = f"{main_part}.{ms_part}"
            
            # 尝试解析带毫秒的时间
            try:
                dt = datetime.strptime(ts_str, '%Y-%m-%d %H:%M:%S.%f')
                return str(int(dt.timestamp()))
            except:
                pass
        
        # 尝试不带毫秒的时间
        try:
            dt = datetime.strptime(ts_str, '%Y-%m-%d %H:%M:%S')
            return str(int(dt.timestamp()))
        except:
            pass
        
        # 尝试只有日期的情况
        try:
            dt = datetime.strptime(ts_str, '%Y-%m-%d')
            return str(int(dt.timestamp()))
        except:
            pass
    except:
        pass
    
    # 如果都失败了，返回原始时间戳
    return timestamp


def find_matching_timestamp(img_ts, sensor_timestamps):
    """查找与图像时间戳匹配的传感器时间戳"""
    # 直接将图像文件名中的下划线转换为冒号，以匹配传感器时间戳
    sensor_format = img_ts.replace('_', ':')
    
    # 检查转换后的格式是否存在于传感器时间戳中
    if sensor_format in sensor_timestamps:
        return sensor_format
    
    # 如果没有找到匹配，返回None
    return None


def split_dataset(source_dir, target_dir, train_ratio=0.7, test_ratio=0.2, val_ratio=0.1, random_seed=42, use_downsampling=False):
    """
    将数据集划分为训练集、测试集和验证集
    
    参数:
        source_dir: 原始数据集目录
        target_dir: 划分后数据集存放目录
        train_ratio: 训练集比例
        test_ratio: 测试集比例
        val_ratio: 验证集比例
        random_seed: 随机数种子
        use_downsampling: 是否使用下采样平衡数据
    """
    # 确保比例之和为1
    assert abs(train_ratio + test_ratio + val_ratio - 1.0) < 1e-5, "比例之和必须为1"
    
    # 检查源目录是否存在
    if not os.path.exists(source_dir):
        raise FileNotFoundError(f"源数据目录 {source_dir} 不存在")
    
    print(f"使用源数据目录: {os.path.abspath(source_dir)}")
    
    # 设置随机种子
    np.random.seed(random_seed)
    
    # 创建目标目录结构
    create_directories(target_dir)
    
    # 读取传感器数据 - 使用固定的路径
    sensors_file = os.path.join(source_dir, 'sensors_cleaned_labeled.csv')
    if not os.path.exists(sensors_file):
        raise FileNotFoundError(f"传感器数据文件 {sensors_file} 不存在")
    
    print(f"读取传感器数据文件: {sensors_file}")
    sensors_data = pd.read_csv(sensors_file)
    
    print(f"传感器数据列名: {sensors_data.columns.tolist()}")
    print(f"传感器数据记录数: {len(sensors_data)}")
    
    # 检查传感器数据中是否包含TimeStamp列
    if "TimeStamp" not in sensors_data.columns:
        raise ValueError(f"传感器数据中没有'TimeStamp'列，可用的列: {sensors_data.columns.tolist()}")
    
    # 修改获取所有传感器时间戳的部分，建立直接的查找表
    print("处理传感器时间戳...")
    sensors_data["TimeStamp"] = sensors_data["TimeStamp"].astype(str)
    
    # 创建时间戳映射（将传感器时间戳转换为图像文件名格式）
    sensor_to_image_format = {}
    image_to_sensor_format = {}
    
    # 获取所有唯一的传感器时间戳
    sensor_timestamps = sensors_data["TimeStamp"].unique()
    print(f"传感器数据中包含 {len(sensor_timestamps)} 个唯一时间戳")
    print(f"传感器时间戳示例: {sensor_timestamps[:3] if len(sensor_timestamps) >= 3 else sensor_timestamps}")
    
    # 创建映射（将冒号替换为下划线，使传感器时间戳格式与图像文件名匹配）
    for ts in sensor_timestamps:
        # 传感器格式转图像格式（将冒号替换为下划线）
        image_format = ts.replace(':', '_')
        sensor_to_image_format[ts] = image_format
        
        # 图像格式转传感器格式（将下划线替换为冒号）
        image_to_sensor_format[image_format] = ts
    
    # 判断是否使用下采样
    if use_downsampling:
        print("使用下采样平衡数据集...")
        # 检查时间戳映射文件是否存在
        timemap_file = os.path.join(source_dir, 'new_timemapping_labeled.csv')
        if not os.path.exists(timemap_file):
            print(f"警告: 时间戳映射文件 {timemap_file} 不存在，下采样过程中将不使用该文件")
            timemap_file = None
        
        # 执行下采样
        balanced_timestamps = downsample_balanced_by_time(
            sensors_file=sensors_file,
            timemap_file=timemap_file,
            label_column='label' if 'label' in sensors_data.columns else None,
            timestamp_column='TimeStamp',
            verbose=True
        )
        
        # 验证图像和传感器数据对齐
        images_dir = os.path.join(source_dir, 'images')
        if os.path.exists(images_dir):
            aligned_count = verify_alignment(
                sensors_file=sensors_file,
                image_dir=images_dir,
                balanced_timestamps=balanced_timestamps,
                verbose=True
            )
            print(f"下采样后有 {aligned_count} 个时间戳与图像对齐")
        
        # 使用下采样后的时间戳
        sensor_timestamps = balanced_timestamps
        print(f"下采样后的时间戳数量: {len(sensor_timestamps)}")
    
    # 划分数据集
    train_ts, remaining_ts = train_test_split(list(sensor_timestamps), train_size=train_ratio, random_state=random_seed)
    
    # 修正测试集和验证集的比例计算
    total_count = len(sensor_timestamps)
    test_count = int(total_count * test_ratio)
    val_count = int(total_count * val_ratio)
    
    # 确保测试集和验证集的总数不超过剩余数据量
    if test_count + val_count > len(remaining_ts):
        # 按比例缩减
        scale = len(remaining_ts) / (test_count + val_count)
        test_count = int(test_count * scale)
        val_count = len(remaining_ts) - test_count
    
    # 从剩余数据中划分测试集和验证集
    test_ts = remaining_ts[:test_count]
    val_ts = remaining_ts[test_count:test_count+val_count]
    
    print(f"数据集划分结果: 训练集 {len(train_ts)} 个, 测试集 {len(test_ts)} 个, 验证集 {len(val_ts)} 个")
    print(f"实际比例: 训练集 {len(train_ts)/total_count:.1%}, 测试集 {len(test_ts)/total_count:.1%}, 验证集 {len(val_ts)/total_count:.1%}")
    
    # 将时间戳映射到对应的集合
    ts_to_split = {}
    for ts in train_ts:
        ts_to_split[ts] = 'train'
    for ts in test_ts:
        ts_to_split[ts] = 'test'
    for ts in val_ts:
        ts_to_split[ts] = 'verify'
    
    # 图像数据路径 - 使用固定的路径
    images_dir = os.path.join(source_dir, 'images')
    if not os.path.exists(images_dir):
        raise FileNotFoundError(f"图像目录 {images_dir} 不存在")
    
    print(f"使用图像目录: {images_dir}")
    
    # 获取图像文件列表
    all_images = []
    for root, _, files in os.walk(images_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                all_images.append(os.path.join(root, file))
    
    print(f"找到 {len(all_images)} 个图像文件")
    
    if len(all_images) == 0:
        raise ValueError(f"在目录 {images_dir} 中没有找到任何图像文件")
    
    # 显示一些图像文件名，帮助调试
    print("图像文件名示例:")
    for i, img_path in enumerate(all_images[:5]):
        print(f"  {i+1}. {os.path.basename(img_path)}")
    
    # 分类camera1和camera2图像
    camera1_images = []
    camera2_images = []
    
    # 直接根据路径中的Camera1和Camera2来分类图像
    for img_path in all_images:
        if 'Camera1' in img_path or 'camera1' in img_path or '_cam1' in os.path.basename(img_path).lower():
            camera1_images.append(img_path)
        elif 'Camera2' in img_path or 'camera2' in img_path or '_cam2' in os.path.basename(img_path).lower():
            camera2_images.append(img_path)
    
    print(f"按照文件夹名称分类结果: {len(camera1_images)} 个Camera1图像, {len(camera2_images)} 个Camera2图像")
    
    # 如果无法通过文件夹名称分类，尝试其他方法
    if len(camera1_images) == 0 or len(camera2_images) == 0:
        camera1_images = []
        camera2_images = []
        
        # 检查是否每个时间戳有两张图片
        image_by_timestamp = {}
        for img_path in all_images:
            filename = os.path.basename(img_path)
            img_ts = os.path.splitext(filename)[0]
            if img_ts not in image_by_timestamp:
                image_by_timestamp[img_ts] = []
            image_by_timestamp[img_ts].append(img_path)
        
        # 检查是否每个时间戳恰好有两张图片
        has_pairs = True
        for ts, imgs in image_by_timestamp.items():
            if len(imgs) != 2:
                has_pairs = False
                break
        
        if has_pairs:
            print("检测到每个时间戳有两张图片，将它们分别视为camera1和camera2")
            # 对每个时间戳，按文件名排序后，第一个为camera1，第二个为camera2
            for ts, imgs in image_by_timestamp.items():
                sorted_imgs = sorted(imgs)
                camera1_images.append(sorted_imgs[0])
                camera2_images.append(sorted_imgs[1])
        else:
            # 如果不是成对出现，则按照索引奇偶分
            print("按照图像索引奇偶分配相机视角")
            sorted_images = sorted(all_images)
            for i, img_path in enumerate(sorted_images):
                if i % 2 == 0:
                    camera1_images.append(img_path)
                else:
                    camera2_images.append(img_path)
    
    print(f"最终分类结果: {len(camera1_images)} 个camera1图像, {len(camera2_images)} 个camera2图像")
    
    if len(camera1_images) == 0 and len(camera2_images) == 0:
        print("警告: 未能按规则区分camera1和camera2图像，将所有图像视为camera1")
        camera1_images = all_images
    
    # 处理camera1图像
    processed_cam1 = 0
    for img_path in camera1_images:
        # 提取文件名（不带扩展名）
        filename = os.path.basename(img_path)
        img_ts = os.path.splitext(filename)[0]
        
        # 查找匹配的传感器时间戳
        sensor_ts = find_matching_timestamp(img_ts, ts_to_split.keys())
        
        if not sensor_ts:
            # 输出一些调试信息以了解不匹配的原因
            if processed_cam1 < 3:  # 只显示前3个不匹配的例子
                print(f"无法匹配的camera1图像: {filename}")
                print(f"提取的时间戳: {img_ts}")
                print(f"尝试匹配的传感器格式: {img_ts.replace('_', ':')}")
            continue
        
        split_type = ts_to_split[sensor_ts]
        target_path = os.path.join(target_dir, split_type, 'camera1', filename)
        shutil.copy2(img_path, target_path)
        processed_cam1 += 1
    
    print(f"处理了 {processed_cam1}/{len(camera1_images)} 个camera1图像")
    
    # 处理camera2图像
    processed_cam2 = 0
    for img_path in camera2_images:
        # 提取文件名（不带扩展名）
        filename = os.path.basename(img_path)
        img_ts = os.path.splitext(filename)[0]
        
        # 查找匹配的传感器时间戳
        sensor_ts = find_matching_timestamp(img_ts, ts_to_split.keys())
        
        if not sensor_ts:
            # 输出一些调试信息以了解不匹配的原因
            if processed_cam2 < 3:  # 只显示前3个不匹配的例子
                print(f"无法匹配的camera2图像: {filename}")
                print(f"提取的时间戳: {img_ts}")
                print(f"尝试匹配的传感器格式: {img_ts.replace('_', ':')}")
            continue
        
        split_type = ts_to_split[sensor_ts]
        target_path = os.path.join(target_dir, split_type, 'camera2', filename)
        shutil.copy2(img_path, target_path)
        processed_cam2 += 1
    
    print(f"处理了 {processed_cam2}/{len(camera2_images)} 个camera2图像")
    
    # 处理传感器数据
    # 根据时间戳分割传感器数据
    train_sensors = sensors_data[sensors_data["TimeStamp"].isin(train_ts)]
    test_sensors = sensors_data[sensors_data["TimeStamp"].isin(test_ts)]
    val_sensors = sensors_data[sensors_data["TimeStamp"].isin(val_ts)]
    
    print(f"传感器数据划分结果: 训练集 {len(train_sensors)} 条, 测试集 {len(test_sensors)} 条, 验证集 {len(val_sensors)} 条")
    
    # 保存传感器数据到CSV文件
    train_sensors.to_csv(os.path.join(target_dir, 'train', 'sensors', 'sensors.csv'), index=False)
    test_sensors.to_csv(os.path.join(target_dir, 'test', 'sensors', 'sensors.csv'), index=False)
    val_sensors.to_csv(os.path.join(target_dir, 'verify', 'sensors', 'sensors.csv'), index=False)
    
    # 打印统计信息
    print(f"\n数据集划分完成！")
    print(f"训练集: {len(train_ts)} 个样本 ({train_ratio*100:.1f}%)")
    print(f"测试集: {len(test_ts)} 个样本 ({test_ratio*100:.1f}%)")
    print(f"验证集: {len(val_ts)} 个样本 ({val_ratio*100:.1f}%)")
    print(f"数据已保存到目录: {os.path.abspath(target_dir)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="数据集划分工具")
    parser.add_argument("--source", type=str, default="../mnt/alldata", help="原始数据集目录")
    parser.add_argument("--target", type=str, default="../splitdata", help="划分后数据集目录")
    parser.add_argument("--train", type=float, default=0.7, help="训练集比例")
    parser.add_argument("--test", type=float, default=0.2, help="测试集比例")
    parser.add_argument("--val", type=float, default=0.1, help="验证集比例")
    parser.add_argument("--seed", type=int, default=42, help="随机数种子")
    parser.add_argument("--downsample", action="store_true", help="是否使用下采样平衡数据")
    
    args = parser.parse_args()
    
    # 确保目标目录存在
    if not os.path.exists(args.target):
        os.makedirs(args.target)
    
    try:
        # 执行数据集划分
        split_dataset(
            args.source, 
            args.target, 
            args.train, 
            args.test, 
            args.val, 
            args.seed,
            args.downsample
        )
    except Exception as e:
        print(f"错误: {e}")
        print("请检查源数据目录结构和文件格式") 