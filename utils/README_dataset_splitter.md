# 数据集划分脚本使用说明

## 功能描述

`dataset_splitter.py` 脚本用于将包含 `sequence_id` 的CSV文件按样本体进行训练集、验证集、测试集划分。该脚本确保同一样本体内的数据行不会被分割到不同的数据集中。

## 核心特性

- **保持样本体完整性**：相同 `sequence_id` 的数据行始终被分配到同一个数据集
- **可配置比例**：支持自定义训练集、验证集、测试集的占比
- **随机划分**：使用随机种子确保结果可重现
- **数据验证**：自动检查划分结果的完整性

## 使用方法

### 基本用法

```python
from dataset_splitter import DatasetSplitter

# 创建划分器，设置比例
splitter = DatasetSplitter(
    train_ratio=0.7,  # 训练集占比
    val_ratio=0.15,   # 验证集占比
    test_ratio=0.15   # 测试集占比
)

# 执行划分
results = splitter.split_dataset(
    file_path="project/T/datas.csv",  # 输入文件路径
    output_dir="project/split_results",  # 输出目录（可选）
    random_state=42  # 随机种子
)
```

### 命令行使用

```bash
# 基本使用
python dataset_splitter.py project/T/datas.csv --output_dir project/split_results

# 自定义比例
python dataset_splitter.py project/T/datas.csv \
    --train_ratio 0.8 \
    --val_ratio 0.1 \
    --test_ratio 0.1 \
    --output_dir project/split_results
```

## 输入数据格式

输入CSV文件必须包含 `sequence_id` 列，例如：

```csv
sequence_id,a,b
1,2,3
1,3,4
1,4,5
2,6,7
2,7,8
3,9,10
```

## 输出结果

脚本会生成以下文件（如果指定了输出目录）：

- `train.csv` - 训练集数据
- `val.csv` - 验证集数据  
- `test.csv` - 测试集数据

## 参数说明

### DatasetSplitter 类参数

- `train_ratio` (float): 训练集占比，默认 0.7
- `val_ratio` (float): 验证集占比，默认 0.15
- `test_ratio` (float): 测试集占比，默认 0.15

**注意**：三个比例的总和必须等于 1.0

### split_dataset 方法参数

- `file_path` (str): 输入CSV文件路径
- `output_dir` (str, 可选): 输出目录路径，如果不指定则不保存文件
- `random_state` (int): 随机种子，默认 42

## 示例

### 示例1：基本划分

```python
from dataset_splitter import DatasetSplitter

splitter = DatasetSplitter()
results = splitter.split_dataset("project/T/datas.csv")
```

### 示例2：自定义比例

```python
splitter = DatasetSplitter(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1)
results = splitter.split_dataset(
    file_path="project/T/datas.csv",
    output_dir="project/custom_split"
)
```

### 示例3：获取划分结果

```python
results = splitter.split_dataset("project/T/datas.csv")

# 访问各个数据集
train_data = results['train']
val_data = results['val'] 
test_data = results['test']

print(f"训练集大小: {len(train_data)}")
print(f"验证集大小: {len(val_data)}")
print(f"测试集大小: {len(test_data)}")
```

## 注意事项

1. **数据完整性**：确保输入文件包含 `sequence_id` 列
2. **比例设置**：train_ratio + val_ratio + test_ratio 必须等于 1.0
3. **随机性**：使用相同的 random_state 可以得到相同的划分结果
4. **样本体保护**：相同 sequence_id 的数据行永远不会被分割到不同数据集

## 依赖库

- pandas
- numpy  
- scikit-learn
- os (标准库) 