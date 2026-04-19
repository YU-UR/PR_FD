# 数据处理工具

本目录包含用于处理双视角相机图像和传感器数据的工具脚本。

## 文件说明

- `split_dataset.py`: 数据集划分工具，将数据集划分为训练集、测试集和验证集
- `downsampling.py`: 下采样工具，用于平衡不同类别的样本数量
- `__init__.py`: Python 包定义文件

## 数据集划分工具 (split_dataset.py)

将双视角相机图像和传感器数据划分为训练集、测试集和验证集。

### 使用方法

```bash
python -m project.data_processing.split_dataset [参数]
```

### 参数说明

- `--source`: 原始数据集目录，默认为 "../mnt/alldata"
- `--target`: 划分后数据集目录，默认为 "../splitdata"
- `--train`: 训练集比例，默认为 0.7
- `--test`: 测试集比例，默认为 0.2
- `--val`: 验证集比例，默认为 0.1
- `--seed`: 随机数种子，默认为 42
- `--downsample`: 是否使用下采样平衡数据，默认为 False

### 示例

```bash
# 默认参数
python -m project.data_processing.split_dataset

# 自定义参数
python -m project.data_processing.split_dataset --source /path/to/data --target /path/to/output --train 0.8 --test 0.15 --val 0.05 --seed 123

# 使用下采样
python -m project.data_processing.split_dataset --downsample
```

## 下采样工具 (downsampling.py)

对数据集进行下采样处理，使不同类别的样本数量平衡，同时保持时间顺序和数据对齐。

### 特点

- 根据标签进行平衡下采样
- 保持时间序列顺序
- 确保图像与传感器数据对齐
- 使用时间戳映射文件确保数据一致性

### 单独使用

```bash
python -m project.data_processing.downsampling
```

### 在 split_dataset.py 中使用

只需添加 `--downsample` 参数即可在数据集划分过程中使用下采样功能。

## 输入数据要求

- 传感器数据文件: `sensors_cleaned_labeled.csv`
- 时间戳映射文件: `new_timemapping_labeled.csv`
- 图像目录结构: 需要包含 camera1 和 camera2 子目录，或者通过文件名区分相机视角

## 注意事项

1. 时间戳格式转换: 图像文件名中的下划线会被转换为冒号以匹配传感器数据中的时间戳格式
2. 数据对齐: 下采样过程会保持图像和传感器数据的对齐
3. 平衡策略: 下采样会将所有类别的样本数量减少到最少类别的数量，以保持平衡 