#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据清理脚本
功能：
1. 根据delete.csv中的TimeStamp列，删除sensors_cleaned_labeled.csv和new_timemapping_labeled.csv中相同时间戳的数据行
2. 删除Camera1和Camera2文件夹中与时间戳相同的图像文件
3. 根据change_l.csv中的TimeStamp列，修改sensors_cleaned_labeled.csv和new_timemapping_labeled.csv中相同时间戳数据行的Label列
"""

import pandas as pd
import os
import shutil
from pathlib import Path
import logging

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataCleanupScript:
    def __init__(self, base_path="./project/T/alldata"):
        """
        初始化数据清理脚本
        
        Args:
            base_path (str): 数据文件的基础路径
        """
        self.base_path = Path(base_path)
        self.delete_csv_path = self.base_path / "delete.csv"
        self.change_l_csv_path = self.base_path / "change_l.csv"
        self.sensors_csv_path = self.base_path / "sensors_cleaned_labeled.csv"
        self.timemapping_csv_path = self.base_path / "new_timemapping_labeled.csv"
        self.camera1_path = self.base_path / "images" / "Camera1"
        self.camera2_path = self.base_path / "images" / "Camera2"
        
        # 验证文件存在性
        self._validate_files()
    
    def _validate_files(self):
        """验证所需文件是否存在"""
        required_files = [
            self.delete_csv_path,
            self.change_l_csv_path,
            self.sensors_csv_path,
            self.timemapping_csv_path
        ]
        
        for file_path in required_files:
            if not file_path.exists():
                raise FileNotFoundError(f"文件不存在: {file_path}")
        
        if not self.camera1_path.exists():
            raise (f"Camera1文件夹不存在: {self.camera1_path}")
        
        if not self.camera2_path.exists():
            raise FileNotFoundError(f"Camera2文件夹不存在: {self.camera2_path}")
        
        logger.info("所有必需文件验证通过")
    
    def load_delete_timestamps(self):
        """加载需要删除的时间戳列表"""
        try:
            df = pd.read_csv(self.delete_csv_path)
            timestamps = df['TimeStamp'].tolist()
            logger.info(f"从delete.csv加载了{len(timestamps)}个需要删除的时间戳")
            return timestamps
        except Exception as e:
            logger.error(f"加载delete.csv失败: {e}")
            raise
    
    def load_change_timestamps(self):
        """加载需要修改标签的时间戳列表"""
        try:
            df = pd.read_csv(self.change_l_csv_path)
            timestamps = df['TimeStamp'].tolist()
            logger.info(f"从change_l.csv加载了{len(timestamps)}个需要修改标签的时间戳")
            return timestamps
        except Exception as e:
            logger.error(f"加载change_l.csv失败: {e}")
            raise
    
    def delete_csv_rows(self, timestamps):
        """删除CSV文件中指定时间戳的数据行"""
        # 处理sensors_cleaned_labeled.csv
        try:
            df_sensors = pd.read_csv(self.sensors_csv_path)
            original_count = len(df_sensors)
            
            # 删除指定时间戳的行
            df_sensors = df_sensors[~df_sensors['TimeStamp'].isin(timestamps)]
            
            # 保存修改后的文件
            df_sensors.to_csv(self.sensors_csv_path, index=False)
            deleted_count = original_count - len(df_sensors)
            logger.info(f"sensors_cleaned_labeled.csv: 删除了{deleted_count}行数据")
            
        except Exception as e:
            logger.error(f"处理sensors_cleaned_labeled.csv失败: {e}")
            raise
        
        # 处理new_timemapping_labeled.csv
        try:
            df_timemapping = pd.read_csv(self.timemapping_csv_path)
            original_count = len(df_timemapping)
            
            # 删除指定时间戳的行
            df_timemapping = df_timemapping[~df_timemapping['SensorTimestamp'].isin(timestamps)]
            
            # 保存修改后的文件
            df_timemapping.to_csv(self.timemapping_csv_path, index=False)
            deleted_count = original_count - len(df_timemapping)
            logger.info(f"new_timemapping_labeled.csv: 删除了{deleted_count}行数据")
            
        except Exception as e:
            logger.error(f"处理new_timemapping_labeled.csv失败: {e}")
            raise
    
    def delete_image_files(self, timestamps):
        """删除与时间戳相同的图像文件"""
        deleted_camera1 = 0
        deleted_camera2 = 0
        
        for timestamp in timestamps:
            # 将时间戳转换为图像文件名格式
            # 格式转换：2018-07-04T12:04:17.738369 -> 2018-07-04T12_04_17.738369.png
            image_filename = timestamp.replace(':', '_') + '.png'
            
            # 删除Camera1中的图像
            camera1_image_path = self.camera1_path / image_filename
            logger.info(f"检查Camera1图像: {image_filename}, 存在: {camera1_image_path.exists()}")
            if camera1_image_path.exists():
                try:
                    camera1_image_path.unlink()
                    deleted_camera1 += 1
                    logger.info(f"删除了Camera1图像: {image_filename}")
                except Exception as e:
                    logger.error(f"删除Camera1图像失败 {image_filename}: {e}")
            
            # 删除Camera2中的图像
            camera2_image_path = self.camera2_path / image_filename
            logger.info(f"检查Camera2图像: {image_filename}, 存在: {camera2_image_path.exists()}")
            if camera2_image_path.exists():
                try:
                    camera2_image_path.unlink()
                    deleted_camera2 += 1
                    logger.info(f"删除了Camera2图像: {image_filename}")
                except Exception as e:
                    logger.error(f"删除Camera2图像失败 {image_filename}: {e}")
        
        logger.info(f"删除了{deleted_camera1}个Camera1图像文件")
        logger.info(f"删除了{deleted_camera2}个Camera2图像文件")
    
    def change_labels(self, timestamps):
        """修改指定时间戳的标签（0变1，1变0）"""
        # 处理sensors_cleaned_labeled.csv
        try:
            df_sensors = pd.read_csv(self.sensors_csv_path)
            changed_count = 0
            
            for timestamp in timestamps:
                mask = df_sensors['TimeStamp'] == timestamp
                if mask.any():
                    # 找到匹配的行，修改label列
                    df_sensors.loc[mask, 'label'] = df_sensors.loc[mask, 'label'].apply(
                        lambda x: 1 if x == 0 else 0
                    )
                    changed_count += 1
            
            # 保存修改后的文件
            df_sensors.to_csv(self.sensors_csv_path, index=False)
            logger.info(f"sensors_cleaned_labeled.csv: 修改了{changed_count}个时间戳的标签")
            
        except Exception as e:
            logger.error(f"修改sensors_cleaned_labeled.csv标签失败: {e}")
            raise
        
        # 处理new_timemapping_labeled.csv
        try:
            df_timemapping = pd.read_csv(self.timemapping_csv_path)
            changed_count = 0
            
            for timestamp in timestamps:
                mask = df_timemapping['SensorTimestamp'] == timestamp
                if mask.any():
                    # 找到匹配的行，修改Label列
                    df_timemapping.loc[mask, 'Label'] = df_timemapping.loc[mask, 'Label'].apply(
                        lambda x: 1 if x == 0 else 0
                    )
                    changed_count += 1
            
            # 保存修改后的文件
            df_timemapping.to_csv(self.timemapping_csv_path, index=False)
            logger.info(f"new_timemapping_labeled.csv: 修改了{changed_count}个时间戳的标签")
            
        except Exception as e:
            logger.error(f"修改new_timemapping_labeled.csv标签失败: {e}")
            raise
    
    def run(self):
        """执行完整的数据清理流程"""
        logger.info("开始执行数据清理脚本...")
        
        try:
            # 1. 删除数据行和图像文件
            delete_timestamps = self.load_delete_timestamps()
            if delete_timestamps:
                logger.info("步骤1: 删除指定时间戳的数据行和图像文件")
                self.delete_csv_rows(delete_timestamps)
                self.delete_image_files(delete_timestamps)
            else:
                logger.info("没有需要删除的时间戳")
            
            # 2. 修改标签
            change_timestamps = self.load_change_timestamps()
            if change_timestamps:
                logger.info("步骤2: 修改指定时间戳的标签")
                self.change_labels(change_timestamps)
            else:
                logger.info("没有需要修改标签的时间戳")
            
            logger.info("数据清理脚本执行完成！")
            
        except Exception as e:
            logger.error(f"数据清理脚本执行失败: {e}")
            raise

def main():
    """主函数"""
    try:
        # 创建数据清理脚本实例
        cleanup_script = DataCleanupScript()
        
        # 执行清理流程
        cleanup_script.run()
        
    except Exception as e:
        logger.error(f"脚本执行失败: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main()) 