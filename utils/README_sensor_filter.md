# 传感器数据滤波处理脚本

本目录包含用于对传感器数据进行Butterworth低通滤波处理的脚本。

## 文件说明

### 1. `sensor_filter.py` - 完整版滤波脚本
- 包含完整的`SensorFilter`类
- 提供可视化功能（对比图和频率响应图）
- 支持自定义滤波器参数
- 包含详细的数据分析和可视化

### 2. `simple_sensor_filter.py` - 简化版滤波脚本
- 提供简单的函数式接口
- 专注于核心滤波功能
- 轻量级，易于使用

## 功能特性

### 核心功能
- **保持关键列不变**: `TimeStamp`, `sequence_id`, `label` 三列保持不变
- **Butterworth低通滤波**: 对传感器数据列应用低通滤波器去除高频噪声
- **零相位滤波**: 使用`filtfilt`函数避免相位失真
- **自动文件管理**: 自动生成输出文件名

### 滤波器参数
- **截止频率**: 5Hz（可调整）
- **采样频率**: 50Hz（可调整）
- **滤波器阶数**: 4阶（可调整）

## 使用方法

### 方法1: 使用简化版脚本
```python
from project.utils.simple_sensor_filter import filter_sensor_data

# 基本使用
output_file = filter_sensor_data("project/testdata/val/sensors/sensors.csv")

# 自定义参数
output_file = filter_sensor_data(
    input_file="project/testdata/val/sensors/sensors.csv",
    cutoff_freq=3.0,      # 截止频率3Hz
    sampling_freq=50.0,   # 采样频率50Hz
    order=6               # 6阶滤波器
)
```

### 方法2: 使用完整版脚本
```python
from project.utils.sensor_filter import SensorFilter

# 创建滤波器实例
filter_processor = SensorFilter(cutoff_freq=5.0, sampling_freq=50.0, order=4)

# 执行滤波处理
output_file = filter_processor.filter_sensor_data("project/testdata/val/sensors/sensors.csv")

# 分析频率响应
filter_processor.analyze_frequency_response("frequency_response.png")
```

### 方法3: 直接运行脚本
```bash
# 运行简化版脚本
python project/utils/simple_sensor_filter.py

# 运行完整版脚本
python project/utils/sensor_filter.py
```

## 输出文件

### 滤波后的数据文件
- 文件名格式: `原文件名_filtered.csv`
- 位置: 与输入文件相同目录
- 格式: CSV格式，保持原有列结构

### 可视化文件（仅完整版）
- `filter_frequency_response.png`: 滤波器频率响应图
- `{列名}_comparison.png`: 各传感器数据的对比图

## 参数说明

### cutoff_freq (截止频率)
- **默认值**: 5.0 Hz
- **作用**: 去除高于此频率的噪声
- **建议范围**: 2-10 Hz（根据实际数据特性调整）

### sampling_freq (采样频率)
- **默认值**: 50.0 Hz
- **作用**: 数据采集的采样频率
- **注意**: 需要根据实际数据采集频率调整

### order (滤波器阶数)
- **默认值**: 4
- **作用**: 控制滤波器的陡峭程度
- **建议范围**: 2-8（阶数越高，滤波效果越强，但计算量也越大）

## 数据列说明

### 保持不变的列
- `TimeStamp`: 时间戳
- `sequence_id`: 序列ID
- `label`: 标签

### 需要滤波的列
所有传感器数据列，包括：
- `Ankle_Accelerometer_x/y/z`: 脚踝加速度计数据
- `Ankle_AngularVelocity_x/y/z`: 脚踝角速度数据
- `RightPocket_Accelerometer_x/y/z`: 右口袋加速度计数据
- `RightPocket_AngularVelocity_x/y/z`: 右口袋角速度数据
- `Belt_Accelerometer_x/y/z`: 腰带加速度计数据
- `Belt_AngularVelocity_x/y/z`: 腰带角速度数据
- `Neck_Accelerometer_x/y/z`: 颈部加速度计数据
- `Neck_AngularVelocity_x/y/z`: 颈部角速度数据
- `Wrist_Accelerometer_x/y/z`: 手腕加速度计数据
- `Wrist_AngularVelocity_x/y/z`: 手腕角速度数据

## 注意事项

1. **数据完整性**: 确保输入CSV文件包含所有必需的列
2. **数据质量**: 滤波前检查数据是否有缺失值或异常值
3. **参数调整**: 根据实际数据特性调整滤波器参数
4. **内存使用**: 大文件处理时注意内存使用情况
5. **备份**: 建议在处理前备份原始数据

## 依赖库

```python
pandas>=1.3.0
numpy>=1.21.0
scipy>=1.7.0
matplotlib>=3.4.0  # 仅完整版需要
```

## 故障排除

### 常见问题

1. **文件不存在错误**
   - 检查输入文件路径是否正确
   - 确保文件格式为CSV

2. **内存不足**
   - 考虑分批处理大文件
   - 减少滤波器阶数

3. **滤波效果不理想**
   - 调整截止频率
   - 检查采样频率设置
   - 增加滤波器阶数

4. **可视化问题**
   - 确保matplotlib正确安装
   - 检查显示环境设置 