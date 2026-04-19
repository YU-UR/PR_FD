import os
import pandas as pd
import numpy as np
import cv2
import zipfile
from typing import List, Tuple, Dict
import shutil
import argparse
import sys

class DataPreprocessor:
    """数据预处理类，用于处理和清洗UP-Fall数据集
    
    该类提供方法来：
    1. 清洗传感器数据（只保留加速度计和陀螺仪数据）
    2. 提取并处理双视角图像
    3. 构建时间同步的多模态数据集
    """
    
    def __init__(self, raw_data_path: str, output_path: str):
        """初始化预处理器
        
        Args:
            raw_data_path: 原始数据目录路径
            output_path: 处理后数据输出目录路径
        """
        self.raw_data_path = raw_data_path
        self.output_path = output_path
        
        # 创建输出目录结构
        os.makedirs(os.path.join(output_path, 'sensors'), exist_ok=True)
        os.makedirs(os.path.join(output_path, 'images', 'camera1'), exist_ok=True)
        os.makedirs(os.path.join(output_path, 'images', 'camera2'), exist_ok=True)
        
        # 指定我们感兴趣的传感器位置
        self.sensor_positions = ['Ankle', 'RightPocket', 'Belt', 'Neck', 'Wrist']
        # 指定我们需要的传感器类型
        self.sensor_types = ['Accelerometer', 'AngularVelocity']
    
    def clean_sensor_data(self, file_path: str) -> pd.DataFrame:
        """清洗传感器数据，只保留加速度计和陀螺仪数据，同时保留原始标签列
        
        Args:
            file_path: 传感器数据文件路径
            
        Returns:
            清洗后的传感器数据DataFrame
        """
        try:
            print(f"开始处理文件: {os.path.basename(file_path)}")
            
            # 直接使用固定列索引提取数据
            # 从第三行开始读取数据
            data = pd.read_csv(file_path, skiprows=2, header=None, engine='python')
            print(f"数据部分列数: {len(data.columns)}")
            
            # 创建新的DataFrame存储清洗后的数据
            cleaned_df = pd.DataFrame()
            
            # 保留第一列（时间戳）
            cleaned_df["TimeStamp"] = data.iloc[:, 0]
            print(f"保留第一列作为时间戳: TimeStamp")
            
            # 根据固定列索引提取传感器数据
            # 根据图像观察和之前的分析，设定各传感器位置的列索引
            sensor_map = {
                'Ankle': {
                    'Accelerometer': {'x': 1, 'y': 2, 'z': 3},
                    'AngularVelocity': {'x': 4, 'y': 5, 'z': 6}
                },
                'RightPocket': {
                    'Accelerometer': {'x': 8, 'y': 9, 'z': 10},
                    'AngularVelocity': {'x': 11, 'y': 12, 'z': 13}
                },
                'Belt': {
                    'Accelerometer': {'x': 15, 'y': 16, 'z': 17},
                    'AngularVelocity': {'x': 18, 'y': 19, 'z': 20}
                },
                'Neck': {
                    'Accelerometer': {'x': 22, 'y': 23, 'z': 24},
                    'AngularVelocity': {'x': 25, 'y': 26, 'z': 27}
                },
                'Wrist': {
                    'Accelerometer': {'x': 29, 'y': 30, 'z': 31},
                    'AngularVelocity': {'x': 32, 'y': 33, 'z': 34}
                }
            }
            
            # 遍历传感器位置和类型，提取数据
            for position in self.sensor_positions:
                if position not in sensor_map:
                    continue
                
                for sensor_type in self.sensor_types:
                    if sensor_type not in sensor_map[position]:
                        continue
                    
                    for axis, idx in sensor_map[position][sensor_type].items():
                        # 确保索引在有效范围内
                        if idx < len(data.columns) - 1:  # 减1以避免取到标签列
                            col_name = f"{position}_{sensor_type}_{axis}"
                            cleaned_df[col_name] = data.iloc[:, idx]
                            print(f"添加 {col_name} 数据 (列索引: {idx})")
            
            # 保留最后一列作为标签
            cleaned_df['label'] = data.iloc[:, -1]
            print(f"保留最后一列作为标签: label")
            
            # 报告列数变化
            print(f"原始数据: {len(data.columns)} 列 -> 清洗后: {len(cleaned_df.columns)} 列")
            
            # 验证是否成功提取了所需的数据
            if len(cleaned_df.columns) <= 2:  # 只有时间戳和标签列
                print("警告: 未找到任何传感器数据列，尝试备用方法")
                # 尝试读取前两行分析表头
                with open(file_path, 'r') as f:
                    header_lines = [f.readline().strip() for _ in range(2)]
                
                print(f"第一行表头: {header_lines[0][:100]}...")
                print(f"第二行表头: {header_lines[1][:100]}...")
                
                # 打印部分数据列
                print("数据前5列:")
                for i in range(min(5, len(data.columns))):
                    print(f"列 {i}: {data.iloc[0, i]}")
                
                print("尝试基于文件名和经验解析数据列...")
                
                # 进行一些基本验证
                filename = os.path.basename(file_path)
                print(f"处理文件: {filename}")
                
                # 根据文件名和经验重新设置列索引
                # 尝试提取所有可能的列
                for position in self.sensor_positions:
                    for sensor_type in self.sensor_types:
                        for axis in ['x', 'y', 'z']:
                            # 尝试多个可能的列索引位置
                            if sensor_type == 'Accelerometer':
                                possible_indices = [
                                    1 + self.sensor_positions.index(position) * 7 + (['x', 'y', 'z'].index(axis)),
                                    1 + self.sensor_positions.index(position) * 3 + (['x', 'y', 'z'].index(axis))
                                ]
                            else:  # AngularVelocity
                                possible_indices = [
                                    4 + self.sensor_positions.index(position) * 7 + (['x', 'y', 'z'].index(axis)),
                                    1 + self.sensor_positions.index(position) * 6 + 3 + (['x', 'y', 'z'].index(axis))
                                ]
                            
                            # 尝试每个可能的索引
                            for idx in possible_indices:
                                if idx < len(data.columns) - 1:
                                    col_name = f"{position}_{sensor_type}_{axis}"
                                    if col_name not in cleaned_df.columns:
                                        cleaned_df[col_name] = data.iloc[:, idx]
                                        print(f"尝试添加 {col_name} 数据 (列索引: {idx})")
            
            return cleaned_df
        
        except Exception as e:
            print(f"处理文件 {file_path} 时出错: {str(e)}")
            print("使用最简单的备用方法...")
            
            try:
                # 直接读取CSV文件，跳过表头分析
                df = pd.read_csv(file_path, skiprows=2, header=None, engine='python')
                
                # 创建新的DataFrame
                cleaned_df = pd.DataFrame()
                
                # 保留第一列（时间戳）和最后一列（标签）
                cleaned_df["TimeStamp"] = df.iloc[:, 0]
                cleaned_df["label"] = df.iloc[:, -1]
                
                # 根据固定位置提取传感器数据
                sensor_positions = ['Ankle', 'RightPocket', 'Belt', 'Neck', 'Wrist']
                
                # 为每个传感器位置设置基础索引
                base_indices = {
                    'Ankle': 1,        # Ankle加速度计x轴索引
                    'RightPocket': 8,  # RightPocket加速度计x轴索引
                    'Belt': 15,        # Belt加速度计x轴索引
                    'Neck': 22,        # Neck加速度计x轴索引
                    'Wrist': 29        # Wrist加速度计x轴索引
                }
                
                # 添加加速度计数据
                for position in sensor_positions:
                    if position in base_indices:
                        base_idx = base_indices[position]
                        
                        # 添加x, y, z轴加速度数据
                        for i, axis in enumerate(['x', 'y', 'z']):
                            idx = base_idx + i
                            if idx < len(df.columns) - 1:
                                col_name = f"{position}_Accelerometer_{axis}"
                                cleaned_df[col_name] = df.iloc[:, idx]
                                print(f"备用方法：添加 {col_name} (索引: {idx})")
                        
                        # 添加x, y, z轴角速度数据
                        for i, axis in enumerate(['x', 'y', 'z']):
                            idx = base_idx + 3 + i  # 假设角速度数据在加速度数据后3列
                            if idx < len(df.columns) - 1:
                                col_name = f"{position}_AngularVelocity_{axis}"
                                cleaned_df[col_name] = df.iloc[:, idx]
                                print(f"备用方法：添加 {col_name} (索引: {idx})")
                
                print("备用方法处理完成")
                return cleaned_df
                
            except Exception as backup_error:
                print(f"备用方法也失败: {str(backup_error)}")
                return pd.DataFrame()
    
    def process_sensors(self):
        """处理所有传感器数据文件"""
        sensor_dir = os.path.join(self.raw_data_path, 'sensors')
        output_dir = os.path.join(self.output_path, 'sensors')
        
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"传感器数据目录: {sensor_dir}")
        print(f"当前工作目录: {os.getcwd()}")
        
        # 检查目录是否存在
        if not os.path.exists(sensor_dir):
            print(f"错误: 传感器目录不存在: {sensor_dir}")
            
            # 尝试查找可能的数据目录
            current_dir = os.getcwd()
            possible_paths = [
                os.path.join(current_dir, 'org', 'data', 'sensors'),
                os.path.join(current_dir, 'data', 'sensors'),
                os.path.join(os.path.dirname(current_dir), 'org', 'data', 'sensors')
            ]
            
            print("正在检查可能的数据目录位置:")
            for path in possible_paths:
                if os.path.exists(path):
                    print(f"找到可能的数据目录: {path}")
                    sensor_dir = path
                    break
                else:
                    print(f"  - {path} 不存在")
            
            if not os.path.exists(sensor_dir):
                print("无法找到传感器数据目录，请检查路径")
                return
        
        # 遍历所有传感器数据文件
        for filename in os.listdir(sensor_dir):
            if filename.endswith('.csv'):
                file_path = os.path.join(sensor_dir, filename)
                
                # 清洗数据
                cleaned_df = self.clean_sensor_data(file_path)
                
                # 保存清洗后的数据
                output_file = os.path.join(output_dir, filename)
                cleaned_df.to_csv(output_file, index=False)
                
                print(f"已处理传感器数据: {filename}")
    
    def extract_and_copy_images(self):
        """提取和复制图像数据"""
        images_dir = os.path.join(self.raw_data_path, 'images')
        output_images_dir = os.path.join(self.output_path, 'images')
        
        # 清理旧的输出目录
        if os.path.exists(output_images_dir):
            print(f"清理旧的输出目录: {output_images_dir}")
            shutil.rmtree(output_images_dir)
        
        # 确保输出目录存在
        os.makedirs(output_images_dir, exist_ok=True)
        
        print(f"图像数据目录: {images_dir}")
        
        # 检查目录是否存在
        if not os.path.exists(images_dir):
            print(f"错误: 图像目录不存在: {images_dir}")
            
            # 使用与传感器处理相同的目录替换策略
            current_dir = os.getcwd()
            possible_paths = [
                os.path.join(current_dir, 'org', 'data', 'images'),
                os.path.join(current_dir, 'data', 'images'),
                os.path.join(os.path.dirname(current_dir), 'org', 'data', 'images')
            ]
            
            print("正在检查可能的图像目录位置:")
            for path in possible_paths:
                if os.path.exists(path):
                    print(f"找到可能的图像目录: {path}")
                    images_dir = path
                    break
                else:
                    print(f"  - {path} 不存在")
            
            if not os.path.exists(images_dir):
                print("无法找到图像数据目录，跳过图像处理")
                return
        
        # 检查Camera1和Camera2子目录
        camera_dirs = []
        
        camera1_dir = os.path.join(images_dir, 'Camera1')
        camera2_dir = os.path.join(images_dir, 'Camera2')
        
        if os.path.exists(camera1_dir):
            camera_dirs.append(('Camera1', camera1_dir))
        
        if os.path.exists(camera2_dir):
            camera_dirs.append(('Camera2', camera2_dir))
        
        if not camera_dirs:
            # 如果没有找到Camera子目录，则在当前目录寻找zip文件
            zip_files = [f for f in os.listdir(images_dir) if f.endswith('.zip')]
            if not zip_files:
                print(f"警告: 在 {images_dir} 中未找到ZIP文件或Camera子目录")
                print(f"目录内容: {os.listdir(images_dir)}")
                return
            
            # 处理当前目录中的zip文件
            self._process_zip_files(images_dir, output_images_dir, zip_files)
        else:
            # 处理每个相机目录
            for camera_name, camera_dir in camera_dirs:
                print(f"处理 {camera_name} 目录: {camera_dir}")
                
                # 获取该目录下的所有zip文件
                zip_files = [f for f in os.listdir(camera_dir) if f.endswith('.zip')]
                
                if not zip_files:
                    print(f"警告: 在 {camera_dir} 中未找到ZIP文件")
                    print(f"目录内容: {os.listdir(camera_dir)}")
                    continue
                
                # 为每个相机创建对应的输出目录
                camera_output_dir = os.path.join(output_images_dir, camera_name)
                os.makedirs(camera_output_dir, exist_ok=True)
                
                # 处理该相机目录下的所有zip文件
                self._process_zip_files(camera_dir, camera_output_dir, zip_files)
    
    def _process_zip_files(self, source_dir, output_dir, zip_files):
        """处理指定目录下的所有zip文件
        
        Args:
            source_dir: 源目录，包含zip文件的目录
            output_dir: 输出目录，解压后的图像将保存到该目录
            zip_files: zip文件列表
        """
        print(f"在 {source_dir} 中找到 {len(zip_files)} 个ZIP文件")
        
        # 处理每个压缩文件
        for filename in zip_files:
            file_path = os.path.join(source_dir, filename)
            print(f"处理图像压缩包: {filename}")
            
            # 创建输出子目录，去掉Camera1或Camera2后缀
            zip_basename = os.path.splitext(filename)[0]  # 移除.zip扩展名
            
            # 移除Camera1或Camera2后缀
            if zip_basename.endswith('Camera1'):
                zip_basename = zip_basename[:-7]  # 去掉"Camera1"
            elif zip_basename.endswith('Camera2'):
                zip_basename = zip_basename[:-7]  # 去掉"Camera2"
                
            zip_output_dir = os.path.join(output_dir, zip_basename)
            os.makedirs(zip_output_dir, exist_ok=True)
            
            # 解压文件
            try:
                with zipfile.ZipFile(file_path, 'r') as zip_ref:
                    zip_ref.extractall(zip_output_dir)
                
                # 统计提取的图像数量
                extracted_files = [f for f in os.listdir(zip_output_dir) 
                                  if f.endswith(('.jpg', '.png', '.jpeg', '.bmp'))]
                
                if not extracted_files:
                    print(f"警告: 从 {filename} 中未提取到图像文件")
                else:
                    print(f"已解压 {filename} 到 {zip_output_dir}，提取了 {len(extracted_files)} 个图像文件")
                    
            except Exception as e:
                print(f"处理 {filename} 时出错: {str(e)}")
    
    def process_all(self):
        """处理所有数据"""
        self.process_sensors()
        self.extract_and_copy_images()
        print("所有数据处理完成！")


if __name__ == "__main__":
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description="数据预处理工具")
    parser.add_argument("--raw_data", type=str, default=None,
                       help="原始数据目录路径")
    parser.add_argument("--output", type=str, default=None,
                       help="处理后数据输出目录路径")
    
    args = parser.parse_args()
    
    # 获取当前工作目录
    current_dir = os.getcwd()
    print(f"当前工作目录: {current_dir}")
    
    # 如果未指定原始数据路径，尝试多个可能的路径
    if args.raw_data is None:
        possible_raw_paths = [
            os.path.join(current_dir, 'org', 'data'),
            os.path.join(current_dir, 'data'),
            os.path.abspath(os.path.join(current_dir, '..', 'org', 'data')),
            os.path.abspath(os.path.join(current_dir, '..', '..', 'org', 'data')),
            os.path.abspath(os.path.join(os.path.dirname(current_dir), 'org', 'data'))
        ]
        
        # 尝试每个路径
        raw_data_path = None
        for path in possible_raw_paths:
            if os.path.exists(path):
                raw_data_path = path
                print(f"自动找到原始数据路径: {raw_data_path}")
                break
        
        if raw_data_path is None:
            print("无法自动找到原始数据路径，请手动指定 --raw_data 参数")
            possible_paths_str = "\n  ".join(possible_raw_paths)
            print(f"尝试过的路径:\n  {possible_paths_str}")
            sys.exit(1)
    else:
        raw_data_path = args.raw_data
    
    # 如果未指定输出路径，使用默认设置
    if args.output is None:
        # 在原始数据同级目录创建输出目录
        output_path = os.path.join(os.path.dirname(raw_data_path), 'unpackclean')
    else:
        output_path = args.output
    
    print(f"原始数据路径: {raw_data_path}")
    print(f"输出数据路径: {output_path}")
    
    # 创建预处理器并处理所有数据
    preprocessor = DataPreprocessor(raw_data_path, output_path)
    preprocessor.process_all() 