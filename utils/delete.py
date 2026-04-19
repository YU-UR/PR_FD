#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据清理脚本
根据 project/T/alldata/map.csv 的数据更新相关文件
只保留 map.csv 中存在的数据和图片，删除其他所有不在 map.csv 中的内容
"""

import os
import pandas as pd
import shutil
import argparse
from pathlib import Path
import logging

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('delete_cleaner.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)


class DataCleaner:
    def __init__(self, base_path="project/T/alldata"):
        self.base_path = Path(base_path)
        self.map_file = self.base_path / "map.csv"
        self.testsplit_file = self.base_path / "testsplit.csv"
        self.camera1_dir = self.base_path / "images" / "Camera1"
        self.camera2_dir = self.base_path / "images" / "Camera2"

        self.stats = {
            'total_map_entries': 0,
            'total_testsplit_entries': 0,
            'total_camera1_images': 0,
            'total_camera2_images': 0,
            'deleted_testsplit_entries': 0,
            'deleted_camera1_images': 0,
            'deleted_camera2_images': 0
        }

    def load_map_data(self):
        """加载map.csv文件"""
        if not self.map_file.exists():
            raise FileNotFoundError(f"map.csv 文件不存在: {self.map_file}")

        map_df = pd.read_csv(self.map_file)
        logging.info(f"成功加载 map.csv，共 {len(map_df)} 条记录")

        # 获取有效的时间戳（保持原始格式）
        timestamp_columns = [col for col in map_df.columns if 'timestamp' in col.lower() or 'time' in col.lower()]
        if not timestamp_columns:
            timestamp_columns = [map_df.columns[0]]
        valid_timestamps = set()
        for col in timestamp_columns:
            valid_timestamps.update(map_df[col].astype(str).tolist())
        self.valid_timestamps = valid_timestamps
        self.stats['total_map_entries'] = len(map_df)
        logging.info(f"提取到 {len(valid_timestamps)} 个有效时间戳")
        return map_df

    def load_testsplit_data(self):
        """加载testsplit.csv文件"""
        if not self.testsplit_file.exists():
            logging.warning(f"testsplit.csv 文件不存在: {self.testsplit_file}")
            return None
        testsplit_df = pd.read_csv(self.testsplit_file)
        logging.info(f"成功加载 testsplit.csv，共 {len(testsplit_df)} 条记录")
        self.stats['total_testsplit_entries'] = len(testsplit_df)
        return testsplit_df

    def get_image_files(self, camera_dir):
        if not camera_dir.exists():
            logging.warning(f"相机目录不存在: {camera_dir}")
            return []
        image_files = []
        for ext in ['*.png', '*.jpg', '*.jpeg']:
            image_files.extend(camera_dir.glob(ext))
        return image_files

    def extract_timestamp_from_filename(self, filename):
        name_without_ext = Path(filename).stem
        # 文件名下划线转冒号，和map.csv一致
        return name_without_ext.replace('_', ':')

    def clean_testsplit_data(self, testsplit_df, dry_run=True):
        if testsplit_df is None:
            return None
        if 'TimeStamp' not in testsplit_df.columns:
            logging.warning("testsplit.csv 中没有 TimeStamp 列")
            return testsplit_df
        # 将 testsplit.csv 的时间戳全部转成冒号格式再比对
        ts_colon = testsplit_df['TimeStamp'].astype(str).apply(lambda x: x.replace('_', ':'))
        valid_mask = ts_colon.isin(self.valid_timestamps)
        invalid_count = (~valid_mask).sum()
        if invalid_count > 0:
            logging.info(f"发现 {invalid_count} 条无效数据行")
            if not dry_run:
                valid_df = testsplit_df[valid_mask].copy()
                valid_df.to_csv(self.testsplit_file, index=False)
                logging.info(f"已删除 {invalid_count} 条无效数据行")
            else:
                logging.info(f"试运行：将删除 {invalid_count} 条无效数据行")
            self.stats['deleted_testsplit_entries'] = invalid_count
        else:
            logging.info("testsplit.csv 中所有数据都是有效的")
        return testsplit_df[valid_mask] if not dry_run else testsplit_df

    def clean_camera_images(self, camera_dir, camera_name, dry_run=True):
        if not camera_dir.exists():
            logging.warning(f"相机目录不存在: {camera_dir}")
            return
        image_files = self.get_image_files(camera_dir)
        self.stats[f'total_{camera_name.lower()}_images'] = len(image_files)
        deleted_count = 0
        for img_file in image_files:
            timestamp = self.extract_timestamp_from_filename(img_file.name)
            if timestamp not in self.valid_timestamps:
                if not dry_run:
                    img_file.unlink()
                    logging.info(f"已删除无效图片: {img_file}")
                else:
                    logging.info(f"试运行：将删除无效图片: {img_file}")
                deleted_count += 1
        self.stats[f'deleted_{camera_name.lower()}_images'] = deleted_count
        logging.info(f"{camera_name} 目录处理完成: 删除 {deleted_count} 个文件")

    def print_statistics(self):
        logging.info("=" * 50)
        logging.info("数据清理统计信息:")
        logging.info(f"map.csv 总条目数: {self.stats['total_map_entries']}")
        logging.info(f"testsplit.csv 总条目数: {self.stats['total_testsplit_entries']}")
        logging.info(f"Camera1 总图片数: {self.stats['total_camera1_images']}")
        logging.info(f"Camera2 总图片数: {self.stats['total_camera2_images']}")
        logging.info(f"删除的 testsplit 条目数: {self.stats['deleted_testsplit_entries']}")
        logging.info(f"删除的 Camera1 图片数: {self.stats['deleted_camera1_images']}")
        logging.info(f"删除的 Camera2 图片数: {self.stats['deleted_camera2_images']}")
        logging.info("=" * 50)

    def run_cleanup(self, dry_run=True):
        logging.info("开始数据清理...")
        try:
            map_df = self.load_map_data()
            testsplit_df = self.load_testsplit_data()
            self.clean_testsplit_data(testsplit_df, dry_run)
            self.clean_camera_images(self.camera1_dir, "Camera1", dry_run)
            self.clean_camera_images(self.camera2_dir, "Camera2", dry_run)
            self.print_statistics()
            if dry_run:
                logging.info("试运行完成，未实际删除任何文件")
            else:
                logging.info("数据清理完成")
        except Exception as e:
            logging.error(f"数据清理过程中出错: {e}")
            raise


def main():
    parser = argparse.ArgumentParser(description="根据map.csv清理数据")
    parser.add_argument("--base-path", type=str, default="project/T/alldata",
                        help="数据根目录路径")
    parser.add_argument("--dry-run", action="store_true",
                        help="试运行模式，只显示将要删除的文件，不实际删除")
    args = parser.parse_args()
    cleaner = DataCleaner(args.base_path)
    cleaner.run_cleanup(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
