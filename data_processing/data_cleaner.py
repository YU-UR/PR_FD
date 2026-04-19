#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据清理脚本
根据时间戳映射文件删除没有对应关系的数据
"""

import os
import pandas as pd
import shutil
from pathlib import Path
import logging

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data_cleaner.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)

class DataCleaner:
    def __init__(self, base_path="project/mnt/alldata"):
        """
        初始化数据清理器
        
        Args:
            base_path: 数据根目录路径
        """
        self.base_path = Path(base_path)
        self.timestamp_mapping_file = self.base_path / "alignment" / "timestamp_mapping.csv"
        self.sensors_file = self.base_path / "sensors.csv"
        self.camera1_dir = self.base_path / "images" / "Camera1"
        self.camera2_dir = self.base_path / "images" / "Camera2"
        
        # 统计信息
        self.stats = {
            'total_mapping_entries': 0,
            'total_sensor_entries': 0,
            'total_camera1_images': 0,
            'total_camera2_images': 0,
            'deleted_sensor_entries': 0,
            'deleted_camera1_images': 0,
            'deleted_camera2_images': 0,
            'missing_sensor_entries': 0,
            'missing_camera1_images': 0,
            'missing_camera2_images': 0
        }
    
    def load_timestamp_mapping(self):
        """加载时间戳映射文件"""
        try:
            logging.info(f"加载时间戳映射文件: {self.timestamp_mapping_file}")
            mapping_df = pd.read_csv(self.timestamp_mapping_file)
            self.stats['total_mapping_entries'] = len(mapping_df)
            logging.info(f"时间戳映射文件包含 {len(mapping_df)} 条记录")
            return mapping_df
        except Exception as e:
            logging.error(f"加载时间戳映射文件失败: {e}")
            return None
    
    def load_sensors_data(self):
        """加载传感器数据"""
        try:
            logging.info(f"加载传感器数据文件: {self.sensors_file}")
            sensors_df = pd.read_csv(self.sensors_file)
            self.stats['total_sensor_entries'] = len(sensors_df)
            logging.info(f"传感器数据文件包含 {len(sensors_df)} 条记录")
            return sensors_df
        except Exception as e:
            logging.error(f"加载传感器数据文件失败: {e}")
            return None
    
    def get_existing_images(self, camera_dir):
        """获取指定相机目录中存在的图像文件"""
        if not camera_dir.exists():
            logging.warning(f"相机目录不存在: {camera_dir}")
            return set()
        
        image_files = set()
        for file_path in camera_dir.glob("*.png"):
            image_files.add(file_path.name)
        
        logging.info(f"{camera_dir.name} 目录包含 {len(image_files)} 个图像文件")
        return image_files
    
    def clean_sensors_data(self, mapping_df, sensors_df):
        """清理传感器数据，删除没有对应时间戳映射的记录"""
        if mapping_df is None or sensors_df is None:
            return None
        
        # 获取映射文件中的传感器时间戳
        mapping_timestamps = set(mapping_df['SensorTimestamp'].tolist())
        
        # 获取传感器数据中的时间戳
        sensor_timestamps = set(sensors_df['TimeStamp'].tolist())
        
        # 找出没有对应映射的传感器记录
        orphaned_sensor_timestamps = sensor_timestamps - mapping_timestamps
        missing_sensor_timestamps = mapping_timestamps - sensor_timestamps
        
        self.stats['deleted_sensor_entries'] = len(orphaned_sensor_timestamps)
        self.stats['missing_sensor_entries'] = len(missing_sensor_timestamps)
        
        if orphaned_sensor_timestamps:
            logging.info(f"发现 {len(orphaned_sensor_timestamps)} 条没有对应映射的传感器记录")
            logging.info(f"将被删除的时间戳: {sorted(list(orphaned_sensor_timestamps))[:10]}...")
        
        if missing_sensor_timestamps:
            logging.warning(f"发现 {len(missing_sensor_timestamps)} 条映射中缺失的传感器记录")
            logging.warning(f"缺失的时间戳: {sorted(list(missing_sensor_timestamps))[:10]}...")
        
        # 过滤传感器数据，只保留有对应映射的记录
        cleaned_sensors_df = sensors_df[sensors_df['TimeStamp'].isin(mapping_timestamps)].copy()
        
        logging.info(f"传感器数据清理完成: {len(sensors_df)} -> {len(cleaned_sensors_df)} 条记录")
        
        return cleaned_sensors_df
    
    def clean_camera_images(self, mapping_df, camera_dir, camera_column):
        """清理相机图像，删除没有对应时间戳映射的图像文件"""
        if mapping_df is None:
            return
        
        # 获取映射文件中指定相机的图像文件名
        mapping_images = set(mapping_df[camera_column].tolist())
        
        # 获取实际存在的图像文件
        existing_images = self.get_existing_images(camera_dir)
        
        # 找出没有对应映射的图像文件
        orphaned_images = existing_images - mapping_images
        missing_images = mapping_images - existing_images
        
        if camera_column == 'Camera1Image':
            self.stats['deleted_camera1_images'] = len(orphaned_images)
            self.stats['missing_camera1_images'] = len(missing_images)
        else:
            self.stats['deleted_camera2_images'] = len(orphaned_images)
            self.stats['missing_camera2_images'] = len(missing_images)
        
        if orphaned_images:
            logging.info(f"发现 {len(orphaned_images)} 个没有对应映射的 {camera_dir.name} 图像文件")
            logging.info(f"将被删除的图像: {sorted(list(orphaned_images))[:10]}...")
            
            # 删除没有对应映射的图像文件
            deleted_count = 0
            for image_name in orphaned_images:
                image_path = camera_dir / image_name
                try:
                    image_path.unlink()
                    deleted_count += 1
                except Exception as e:
                    logging.error(f"删除图像文件失败 {image_path}: {e}")
            
            logging.info(f"成功删除 {deleted_count} 个 {camera_dir.name} 图像文件")
        
        if missing_images:
            logging.warning(f"发现 {len(missing_images)} 个映射中缺失的 {camera_dir.name} 图像文件")
            logging.warning(f"缺失的图像: {sorted(list(missing_images))[:10]}...")
    
    def save_cleaned_sensors_data(self, cleaned_sensors_df):
        """保存清理后的传感器数据"""
        if cleaned_sensors_df is None:
            return
        
        # 创建备份
        backup_file = self.sensors_file.with_suffix('.csv.backup')
        if not backup_file.exists():
            try:
                shutil.copy2(self.sensors_file, backup_file)
                logging.info(f"已创建传感器数据备份: {backup_file}")
            except Exception as e:
                logging.error(f"创建传感器数据备份失败: {e}")
                return
        
        # 保存清理后的数据
        try:
            cleaned_sensors_df.to_csv(self.sensors_file, index=False)
            logging.info(f"已保存清理后的传感器数据: {self.sensors_file}")
        except Exception as e:
            logging.error(f"保存清理后的传感器数据失败: {e}")
    
    def print_summary(self):
        """打印清理总结"""
        logging.info("=" * 50)
        logging.info("数据清理总结")
        logging.info("=" * 50)
        logging.info(f"时间戳映射文件记录数: {self.stats['total_mapping_entries']}")
        logging.info(f"原始传感器记录数: {self.stats['total_sensor_entries']}")
        logging.info(f"删除的传感器记录数: {self.stats['deleted_sensor_entries']}")
        logging.info(f"缺失的传感器记录数: {self.stats['missing_sensor_entries']}")
        logging.info(f"删除的Camera1图像数: {self.stats['deleted_camera1_images']}")
        logging.info(f"删除的Camera2图像数: {self.stats['deleted_camera2_images']}")
        logging.info(f"缺失的Camera1图像数: {self.stats['missing_camera1_images']}")
        logging.info(f"缺失的Camera2图像数: {self.stats['missing_camera2_images']}")
        logging.info("=" * 50)
    
    def run_cleanup(self, dry_run=False):
        """运行数据清理流程"""
        logging.info("开始数据清理流程")
        
        if dry_run:
            logging.info("DRY RUN 模式 - 不会实际删除文件")
        
        # 加载数据
        mapping_df = self.load_timestamp_mapping()
        sensors_df = self.load_sensors_data()
        
        if mapping_df is None:
            logging.error("无法加载时间戳映射文件，清理终止")
            return False
        
        # 清理传感器数据
        cleaned_sensors_df = self.clean_sensors_data(mapping_df, sensors_df)
        
        # 清理相机图像
        if not dry_run:
            self.clean_camera_images(mapping_df, self.camera1_dir, 'Camera1Image')
            self.clean_camera_images(mapping_df, self.camera2_dir, 'Camera2Image')
            self.save_cleaned_sensors_data(cleaned_sensors_df)
        else:
            # Dry run 模式下只统计，不删除
            self.clean_camera_images(mapping_df, self.camera1_dir, 'Camera1Image')
            self.clean_camera_images(mapping_df, self.camera2_dir, 'Camera2Image')
        
        # 打印总结
        self.print_summary()
        
        logging.info("数据清理流程完成")
        return True

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='数据清理工具')
    parser.add_argument('--base-path', default='project/mnt/alldata',
                       help='数据根目录路径 (默认: project/mnt/alldata)')
    parser.add_argument('--dry-run', action='store_true',
                       help='试运行模式，不实际删除文件')
    
    args = parser.parse_args()
    
    # 创建数据清理器
    cleaner = DataCleaner(args.base_path)
    
    # 运行清理
    success = cleaner.run_cleanup(dry_run=args.dry_run)
    
    if success:
        logging.info("数据清理成功完成")
    else:
        logging.error("数据清理失败")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main()) 