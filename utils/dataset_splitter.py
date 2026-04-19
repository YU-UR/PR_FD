#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集划分脚本
功能：将包含sequence_id的CSV文件按样本体（相同sequence_id）进行训练集、验证集、测试集划分
要求：同一样本体内的数据行不会被分割到不同的数据集中
"""

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
import shutil


class DatasetSplitter:
    def __init__(self, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, random_state=42):
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_state = random_state
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("比例总和必须为1.0")
    
    def split_dataset(self, file_path, output_dir=None, random_state=None):
        # 加载数据
        df = pd.read_csv(file_path)
        if 'sequence_id' not in df.columns:
            raise ValueError("数据文件必须包含'sequence_id'列")
        
        # 获取唯一sequence_id
        sequences = sorted(df['sequence_id'].unique())
        print(f"发现 {len(sequences)} 个唯一的sequence_id")
        
        # 划分sequence_id
        if random_state is None:
            random_state = self.random_state
        train_val_sequences, test_sequences = train_test_split(
            sequences, test_size=self.test_ratio, random_state=random_state
        )
        
        val_ratio_adjusted = self.val_ratio / (self.train_ratio + self.val_ratio)
        train_sequences, val_sequences = train_test_split(
            train_val_sequences, test_size=val_ratio_adjusted, random_state=random_state
        )
        
        # 根据sequence_id筛选数据
        train_df = df[df['sequence_id'].isin(train_sequences)]
        val_df = df[df['sequence_id'].isin(val_sequences)]
        test_df = df[df['sequence_id'].isin(test_sequences)]
        
        # 输出分布信息，格式化为中文
        # print(f"发现 {len(sequences)} 个唯一的sequence_id")
        print(f"训练集: {len(train_sequences)} 个样本体, {len(train_df)} 行数据")
        print(f"验证集: {len(val_sequences)} 个样本体, {len(val_df)} 行数据")
        print(f"测试集: {len(test_sequences)} 个样本体, {len(test_df)} 行数据")
        
        # 保存文件和图片
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            split_map = {
                'train': train_df,
                'val': val_df,
                'test': test_df
            }
            for split_name, split_df in split_map.items():
                split_dir = os.path.join(output_dir, split_name)
                os.makedirs(split_dir, exist_ok=True)
                # 保存csv
                split_df.to_csv(os.path.join(split_dir, f'{split_name}.csv'), index=False)
                # 创建图片子目录
                cam1_dir = os.path.join(split_dir, 'camera1')
                cam2_dir = os.path.join(split_dir, 'camera2')
                os.makedirs(cam1_dir, exist_ok=True)
                os.makedirs(cam2_dir, exist_ok=True)
                # 复制图片
                for ts in split_df['TimeStamp']:
                    # csv时间格式转图片名
                    img_name = ts.replace(':', '_') + '.png'
                    src1 = os.path.join('project/T/alldata/images/Camera1', img_name)
                    src2 = os.path.join('project/T/alldata/images/Camera2', img_name)
                    dst1 = os.path.join(cam1_dir, img_name)
                    dst2 = os.path.join(cam2_dir, img_name)
                    # 只复制存在的图片
                    if os.path.exists(src1):
                        shutil.copy2(src1, dst1)
                    else:
                        print(f"警告: Camera1图片不存在: {src1}")
                    if os.path.exists(src2):
                        shutil.copy2(src2, dst2)
                    else:
                        print(f"警告: Camera2图片不存在: {src2}")
                print(f"{split_name}图片已复制到: {cam1_dir}, {cam2_dir}")
            print(f"所有文件已保存到: {output_dir}")
        
        return {'train': train_df, 'val': val_df, 'test': test_df}


if __name__ == "__main__":
    # 使用示例
    splitter = DatasetSplitter(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, random_state=42)
    results = splitter.split_dataset(
        file_path="./project/T/alldata/testsplit.csv",
        output_dir="./project/T/split_results"
    ) 