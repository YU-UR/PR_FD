# 数据清理脚本使用说明

## 功能概述

这个脚本实现了以下三个主要功能：

1. **删除数据行和图像文件**：根据 `delete.csv` 中的 `TimeStamp` 列，删除 `sensors_cleaned_labeled.csv` 和 `new_timemapping_labeled.csv` 中相同时间戳的数据行，同时删除 `Camera1` 和 `Camera2` 文件夹中对应的图像文件。

2. **修改标签**：根据 `change_l.csv` 中的 `TimeStamp` 列，修改 `sensors_cleaned_labeled.csv` 和 `new_timemapping_labeled.csv` 中相同时间戳数据行的标签（0变1，1变0）。

## 文件结构要求

脚本期望以下文件结构：

```
project/T/alldata/
├── delete.csv                    # 包含需要删除的时间戳
├── change_l.csv                  # 包含需要修改标签的时间戳
├── sensors_cleaned_labeled.csv   # 传感器数据文件
├── new_timemapping_labeled.csv   # 时间映射数据文件
└── images/
    ├── Camera1/                  # Camera1图像文件夹
    └── Camera2/                  # Camera2图像文件夹
```

## 使用方法

### 方法1：直接运行脚本

```bash
cd project/utils
python data_cleanup_script.py
```

### 方法2：在其他脚本中导入使用

```python
from data_cleanup_script import DataCleanupScript

# 创建脚本实例
cleanup_script = DataCleanupScript()

# 执行清理流程
cleanup_script.run()
```

### 方法3：自定义路径

```python
from data_cleanup_script import DataCleanupScript

# 使用自定义路径
cleanup_script = DataCleanupScript(base_path="your/custom/path")

# 执行清理流程
cleanup_script.run()
```

## 输入文件格式

### delete.csv
```csv
TimeStamp,label
2018-07-04T12:04:17.738369,0
2018-07-04T12:04:17.790509,0
...
```

### change_l.csv
```csv
TimeStamp,label
2018-07-04T12:04:21.588300,1
2018-07-04T12:04:21.671522,1
...
```

## 输出

脚本会：

1. 从 `sensors_cleaned_labeled.csv` 和 `new_timemapping_labeled.csv` 中删除指定时间戳的数据行
2. 删除 `Camera1` 和 `Camera2` 文件夹中对应的图像文件（文件名格式：`2018-07-04T12_04_17.738369.png`）
3. 修改指定时间戳的标签值（0↔1）

## 日志输出

脚本会输出详细的执行日志，包括：
- 文件验证结果
- 加载的时间戳数量
- 删除的数据行数量
- 删除的图像文件数量
- 修改的标签数量

## 错误处理

脚本包含完整的错误处理机制：
- 文件不存在时会抛出异常
- 文件读写错误会被捕获并记录
- 图像文件删除失败不会影响其他操作

## 注意事项

1. **备份重要数据**：运行脚本前请备份原始数据文件
2. **文件权限**：确保脚本有读取和写入相关文件的权限
3. **图像文件命名**：图像文件名必须与时间戳格式匹配（冒号替换为下划线，点替换为下划线）
4. **CSV格式**：确保CSV文件格式正确，列名匹配

## 依赖库

- pandas
- pathlib
- logging
- os
- shutil

安装依赖：
```bash
pip install pandas
``` 