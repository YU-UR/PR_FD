import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from scipy import signal
import matplotlib.pyplot as plt
import os

class SensorProcessor:
    """传感器数据处理类
    
    该类负责处理传感器数据，包括：
    1. 噪声滤除（Butterworth滤波）
    2. 精确跌倒事件检测
    3. 基于加速度突变和峰值的跌倒时刻定位
    """
    
    def __init__(self, 
                sampling_rate: int = 100,  # 采样率（Hz）
                lowpass_cutoff: float = 20.0,  # 低通滤波截止频率（Hz）
                butterworth_order: int = 4,  # Butterworth滤波器阶数
                diff_threshold: float = 1.0,  # 一阶差分阈值（g/s）
                impact_threshold: float = 1.5,  # 撞击加速度阈值（g）
                window_size: int = 5  # 滑动窗口大小（帧）
                ):
        """初始化传感器处理器
        
        Args:
            sampling_rate (int): 采样率（Hz）.
            lowpass_cutoff (float): 低通滤波截止频率（Hz）.
            butterworth_order (int): Butterworth滤波器阶数.
            diff_threshold (float): 一阶差分阈值（g/s）, 用于检测加速度的显著变化.
            impact_threshold (float): 撞击加速度阈值（g）, 用于识别潜在的撞击峰值.
            window_size (int): 滑动窗口大小（帧数）, 用于在变化点附近寻找峰值.
        """
        self.sampling_rate = sampling_rate
        self.lowpass_cutoff = lowpass_cutoff
        self.butterworth_order = butterworth_order
        self.diff_threshold = diff_threshold
        self.impact_threshold = impact_threshold
        self.window_size = window_size
        
        # 设计Butterworth低通滤波器
        # nyquist_freq = 0.5 * sampling_rate
        # normalized_cutoff = lowpass_cutoff / nyquist_freq
        self.b, self.a = signal.butter(
            self.butterworth_order, 
            self.lowpass_cutoff / (self.sampling_rate / 2), 
            btype='low'
        )
    
    def apply_butterworth_filter(self, data: np.ndarray) -> np.ndarray:
        """应用Butterworth低通滤波器去除高频噪声
        
        Args:
            data (np.ndarray): 输入数据，形状为(n_samples, n_features) 或 (n_samples,).
            
        Returns:
            np.ndarray: 滤波后的数据，形状与输入相同.
        """
        if data.ndim == 1: # 如果是一维数据，先 reshape 成二维
            data_reshaped = data.reshape(-1, 1)
            filtered_data_reshaped = np.zeros_like(data_reshaped)
            filtered_data_reshaped[:, 0] = signal.filtfilt(self.b, self.a, data_reshaped[:, 0])
            return filtered_data_reshaped.flatten() # 返回一维数据
        else: # 如果是二维数据
            filtered_data = np.zeros_like(data)
            for i in range(data.shape[1]): #对每个特征（列）应用滤波器
                filtered_data[:, i] = signal.filtfilt(self.b, self.a, data[:, i])
            return filtered_data
    
    def detect_fall_impact(self, 
                          belt_acc: np.ndarray, 
                          timestamps: Optional[np.ndarray] = None) -> Dict:
        """精确检测跌倒冲击时刻
        
        使用腰部加速度计数据，通过计算合加速度、一阶差分和峰值检测，
        找出可能的跌倒冲击点。
        
        Args:
            belt_acc (np.ndarray): 已滤波的腰部加速度计数据，形状为(n_samples, 3)，对应x、y、z轴.
            timestamps (Optional[np.ndarray]): 时间戳数据，如果提供则在结果中包含时间戳信息.
            
        Returns:
            Dict: 检测结果字典，包含:
                - 'impact_detected' (bool): 是否检测到冲击.
                - 'impact_indices' (List[int]): 冲击点在原始数据中的索引列表.
                - 'impact_values' (List[float]): 冲击点对应的合加速度值列表.
                - 'impact_timestamps' (List[any]): 冲击点对应的时间戳列表 (如果提供了时间戳).
                - 'acc_magnitude' (np.ndarray): 合加速度序列.
                - 'acc_magnitude_diff' (np.ndarray): 合加速度的一阶差分序列.
        """
        # 输入的belt_acc已经是滤波后的数据，直接计算合加速度（向量模）
        acc_magnitude = np.sqrt(np.sum(belt_acc ** 2, axis=1))
        
        # 将合加速度值四舍五入到小数点后三位
        acc_magnitude = np.round(acc_magnitude, 3)
        
        # 计算一阶差分（变化率），单位 g/s
        acc_magnitude_diff = np.diff(acc_magnitude) * self.sampling_rate
        acc_magnitude_diff = np.append(acc_magnitude_diff, 0)  # 补齐长度，使与acc_magnitude长度一致
        
        # 将一阶差分值四舍五入到小数点后三位
        acc_magnitude_diff = np.round(acc_magnitude_diff, 3)
        
        # 查找突变段（变化率绝对值超过阈值的位置）
        change_points = np.where(np.abs(acc_magnitude_diff) > self.diff_threshold)[0]
        
        # 如果没有找到显著变化点，返回空结果
        if len(change_points) == 0:
            return {
                'impact_detected': False,
                'impact_indices': [],
                'impact_values': [],
                'impact_timestamps': [],
                'acc_magnitude': acc_magnitude,
                'acc_magnitude_diff': acc_magnitude_diff
            }
        
        # 在连续的变化点序列中查找分段 (突变段)
        segments = []
        current_segment = [change_points[0]]
        
        for i in range(1, len(change_points)):
            # 如果相邻变化点之间的间隔小于等于窗口大小，则认为它们属于同一段
            if change_points[i] - change_points[i-1] <= self.window_size:
                current_segment.append(change_points[i])
            else: # 否则，当前段结束，开始新段
                segments.append(current_segment)
                current_segment = [change_points[i]]
        
        if current_segment: # 添加最后一个段
            segments.append(current_segment)
        
        # 在每个突变段内寻找加速度峰值
        impact_indices = []
        impact_values = []
        
        for segment in segments:
            # 扩展搜索窗口以包含整个冲击过程
            start_idx = max(0, segment[0] - self.window_size) 
            end_idx = min(len(acc_magnitude), segment[-1] + self.window_size + 1)
            
            window_data = acc_magnitude[start_idx:end_idx]
            
            # 在窗口数据中查找超过撞击阈值的局部峰值
            # height参数指定峰值的最小高度
            peaks, properties = signal.find_peaks(window_data, height=self.impact_threshold)
            
            if len(peaks) > 0:
                # 将局部峰值索引转换为全局索引
                global_peak_indices = peaks + start_idx
                
                for peak_idx in global_peak_indices:
                    impact_indices.append(peak_idx)
                    # 将冲击点对应的值保留三位小数
                    impact_values.append(round(acc_magnitude[peak_idx], 3))
        
        # 去重并排序冲击点 (可能由于窗口重叠导致重复)
        if impact_indices:
            sorted_unique_indices = sorted(list(set(impact_indices)))
            
            # 创建一个字典来存储索引到值的映射，以便在去重后查找
            index_to_value_map = {idx: acc_magnitude[idx] for idx in impact_indices}
            
            final_impact_indices = []
            final_impact_values = []
            
            # 确保只添加唯一的索引及其对应的值
            temp_indices = sorted(list(set(impact_indices)))
            processed_indices = set()

            for idx in impact_indices: # 保持原始检测顺序和对应关系
                if idx not in processed_indices:
                    final_impact_indices.append(idx)
                    final_impact_values.append(index_to_value_map[idx])
                    processed_indices.add(idx)
            
            # 按索引排序最终结果
            sorted_pairs = sorted(zip(final_impact_indices, final_impact_values))
            if sorted_pairs:
                impact_indices, impact_values = zip(*sorted_pairs)
                impact_indices = list(impact_indices)
                impact_values = list(impact_values)
            else: # 如果排序后为空（例如，所有检测到的点都被某种逻辑移除了）
                impact_indices = []
                impact_values = []

        impact_timestamps = []
        if timestamps is not None and len(impact_indices) > 0:
            impact_timestamps = [timestamps[idx] for idx in impact_indices]
        
        return {
            'impact_detected': len(impact_indices) > 0,
            'impact_indices': impact_indices,
            'impact_values': impact_values,
            'impact_timestamps': impact_timestamps,
            'acc_magnitude': acc_magnitude,
            'acc_magnitude_diff': acc_magnitude_diff
        }
    
    def process_sensor_data(self, 
                           sensor_df: pd.DataFrame, 
                           belt_acc_columns: Optional[List[str]] = None) -> Dict:
        """处理传感器数据，包括滤波和跌倒事件检测
        
        Args:
            sensor_df (pd.DataFrame): 传感器数据DataFrame，应包含时间戳和加速度数据列.
            belt_acc_columns (Optional[List[str]]): 
                腰部加速度计的列名列表 [x_col, y_col, z_col].
                如果不提供，则会自动尝试寻找 'Belt_Accelerometer_x', 
                'Belt_Accelerometer_y', 'Belt_Accelerometer_z'.
            
        Returns:
            Dict: 处理结果字典，包含:
                - 'filtered_data' (Dict[str, np.ndarray]): 包含所有数值列滤波后数据的字典.
                - 'filtered_df' (pd.DataFrame): 包含所有滤波后数据的DataFrame.
                - 'impact_detection' (Dict): 来自 detect_fall_impact 方法的跌倒冲击检测结果.
        """
        print("\n======= 传感器数据处理开始 =======")
        
        # 确定不需要滤波的列（时间戳、标签等非传感器数据列）
        non_sensor_columns = ['TimeStamp', 'TimeStamps', 'Subject', 'Activity', 'Trial', 'label', 
                              'Camera1Image', 'Camera2Image']
        
        # 提取时间戳
        timestamp_col = None
        if 'TimeStamp' in sensor_df.columns:
            timestamp_col = 'TimeStamp'
        elif 'TimeStamps' in sensor_df.columns:
            timestamp_col = 'TimeStamps'
        
        if timestamp_col:
            timestamps = sensor_df[timestamp_col].values
            print(f"找到时间戳列: {timestamp_col}, 包含 {len(timestamps)} 个数据点")
        else:
            timestamps = None
            print("未找到时间戳列，将使用索引作为时间参考")
        
        # ==================== 第1步：预处理所有传感器数据 ====================
        print("\n步骤1: 对所有传感器数据应用Butterworth滤波器...")
        
        # 创建一个新的DataFrame用于存储滤波后的数据
        filtered_df = pd.DataFrame()
        
        # 首先复制所有非传感器数据列（时间戳、标签等）
        for col in sensor_df.columns:
            if col in non_sensor_columns:
                filtered_df[col] = sensor_df[col]
                print(f"  - 直接保留非传感器列: {col}")
        
        # 计数用于进度展示
        total_sensor_columns = len(sensor_df.columns) - sum(1 for col in sensor_df.columns if col in non_sensor_columns)
        processed_columns = 0
        
        # 然后处理所有传感器数据列
        filtered_data_dict = {}  # 也保存一个字典用于其他用途
        
        for col in sensor_df.columns:
            if col not in non_sensor_columns:
                try:
                    # 尝试将列转换为数值类型
                    numeric_data = pd.to_numeric(sensor_df[col], errors='coerce')
                    
                    # 检查是否有非数值数据被强制转换为NaN
                    if numeric_data.isna().any():
                        print(f"  - 警告: 列 {col} 包含非数值数据，已转换为NaN")
                    
                    # 保存原始的NaN位置，以便在滤波后恢复
                    nan_mask = numeric_data.isna()
                    
                    # 对非NaN数据进行滤波
                    if not nan_mask.all():  # 确保至少有一些非NaN数据
                        # 提取非NaN值进行滤波
                        valid_data = numeric_data.dropna().values
                        
                        # 应用滤波器
                        filtered_values = self.apply_butterworth_filter(valid_data)
                        
                        # 将滤波后的值四舍五入到小数点后三位
                        filtered_values = np.round(filtered_values, 3)
                        
                        # 创建一个与原始数据同长度的数组，先全部填充NaN
                        result = np.full(len(numeric_data), np.nan)
                        
                        # 将滤波后的值放回非NaN位置
                        result[~nan_mask] = filtered_values
                        
                        # 保存到DataFrame和字典
                        filtered_df[col] = result
                        filtered_data_dict[col] = filtered_values
                        
                        processed_columns += 1
                        if processed_columns % 10 == 0 or processed_columns == total_sensor_columns:
                            print(f"  - 已滤波 {processed_columns}/{total_sensor_columns} 列传感器数据")
                    else:
                        # 如果列全是NaN，直接保留
                        filtered_df[col] = numeric_data
                        filtered_data_dict[col] = np.array([])
                        print(f"  - 列 {col} 全是NaN值，跳过滤波")
                except Exception as e:
                    print(f"  - 错误: 处理列 {col} 时出错: {e}")
                    # 如果出错，使用原始数据
                    filtered_df[col] = sensor_df[col]
                    filtered_data_dict[col] = sensor_df[col].values
        
        print(f"滤波完成，共处理 {processed_columns} 列传感器数据")
        
        # ==================== 第2步：自动查找加速度列 ====================
        print("\n步骤2: 确定加速度数据列...")
        
        # 自动寻找腰部加速度计列名
        if belt_acc_columns is None:
            belt_acc_columns = []
            default_cols = ['Belt_Accelerometer_x', 'Belt_Accelerometer_y', 'Belt_Accelerometer_z']
            for col_name in default_cols:
                if col_name in filtered_df.columns:
                    belt_acc_columns.append(col_name)
        
        if len(belt_acc_columns) != 3:
            raise ValueError(
                f"未能找到足够的腰部加速度计数据列. "
                f"期望3列，实际找到 {len(belt_acc_columns)} 列: {belt_acc_columns}. "
                f"请确保DataFrame中包含 'Belt_Accelerometer_x/y/z' 列，或通过 belt_acc_columns 参数指定它们。"
            )
        
        print(f"使用加速度列: {belt_acc_columns}")
        
        # ==================== 第3步：使用滤波后的数据进行跌倒检测 ====================
        print("\n步骤3: 使用滤波后的加速度数据进行跌倒检测...")
        
        # 提取滤波后的加速度数据
        filtered_belt_acc = filtered_df[belt_acc_columns].values
        
        # 使用滤波后的数据检测跌倒事件
        impact_results = self.detect_fall_impact(filtered_belt_acc, timestamps)
        
        if impact_results['impact_detected']:
            print(f"检测到 {len(impact_results['impact_indices'])} 个潜在的跌倒冲击点")
        else:
            print("未检测到显著的跌倒冲击点")
        
        # 组织处理结果
        result = {
            'filtered_data': filtered_data_dict,     # 包含所有数值列滤波结果的字典
            'filtered_df': filtered_df,              # 滤波后的完整DataFrame
            'impact_detection': impact_results       # 跌倒检测结果
        }
        
        print("======= 传感器数据处理完成 =======\n")
        return result
    
    def visualize_detection(self, 
                           processing_result: Dict, 
                           save_path: Optional[str] = None) -> None:
        """可视化跌倒检测结果
        
        Args:
            processing_result (Dict): process_sensor_data 方法的输出结果.
            save_path (Optional[str]): 如果提供，则将图表保存到指定路径，否则显示图表.
        """
        impact_results = processing_result['impact_detection']
        
        if 'acc_magnitude' not in impact_results or 'acc_magnitude_diff' not in impact_results:
            print("错误: processing_result 中缺少必要的键 ('acc_magnitude' 或 'acc_magnitude_diff')。无法进行可视化。")
            return

        plt.figure(figsize=(15, 10)) # 增加图像高度以便容纳标题和标签
        
        # 子图1: 滤波后的合加速度 及 检测到的冲击点
        plt.subplot(2, 1, 1)
        plt.plot(impact_results['acc_magnitude'], label='Filtered Resultant Acceleration (g)') # 滤波后的合加速度 (g)
        
        if impact_results['impact_detected']:
            plt.scatter(impact_results['impact_indices'], 
                       impact_results['impact_values'], 
                       color='red', marker='x', s=100, label='Detected Impact Points', zorder=5) # 检测到的冲击点
        
        plt.grid(True)
        plt.legend()
        plt.title('Belt Resultant Acceleration and Detected Impact Points') # 腰部合加速度 和 检测到的冲击点
        plt.ylabel('Acceleration (g)') # 加速度 (g)
        
        # # 子图2: 合加速度的一阶差分 及 突变阈值
        # plt.subplot(2, 1, 2)
        # plt.plot(impact_results['acc_magnitude_diff'], label='1st Derivative of Resultant Acceleration (g/s)') # 合加速度的一阶差分 (g/s)
        # plt.axhline(y=self.diff_threshold, color='r', linestyle='--', label=f'Change Threshold ({self.diff_threshold} g/s)') # 突变阈值
        # plt.axhline(y=-self.diff_threshold, color='r', linestyle='--')
        #
        # if impact_results['impact_detected']:
        #     # 在差分图上也标记冲击点，值为对应索引处的差分值
        #     diff_values_at_impact = [impact_results['acc_magnitude_diff'][idx] for idx in impact_results['impact_indices']]
        #     plt.scatter(impact_results['impact_indices'],
        #                diff_values_at_impact,
        #                color='red', marker='x', s=100, label='Impact Point Derivative Values', zorder=5) # 冲击点对应的差分值
        #
        # plt.grid(True)
        # plt.legend()
        # plt.title('1st Derivative of Resultant Acceleration and Change Threshold') # 合加速度的一阶差分 和 突变阈值
        # plt.xlabel('Time (samples)') # 时间 (采样点)
        # plt.ylabel('Rate of Change (g/s)') # 变化率 (g/s)
        #
        # plt.tight_layout() # 自动调整子图参数以适应图形区域
        # -----增强版图2---------
        # 生成时间轴（单位：秒）
        time_axis = np.arange(len(impact_results['acc_magnitude_diff'])) / self.sampling_rate

        # plt.figure(figsize=(12, 6))

        # 子图2: 合加速度的一阶差分 和 突变阈值
        plt.subplot(2, 1, 2)
        plt.plot(time_axis, impact_results['acc_magnitude_diff'],
                 label='1st Derivative of Resultant Acceleration (g/s)')

        # 突变阈值线
        plt.axhline(y=self.diff_threshold, color='red', linestyle='--', linewidth=1.5,
                    label=f'+ Change Threshold ({self.diff_threshold} g/s)')
        plt.axhline(y=-self.diff_threshold, color='red', linestyle='--', linewidth=1.5,
                    label=f'- Change Threshold (-{self.diff_threshold} g/s)')

        # 冲击点标记
        if impact_results['impact_detected']:
            diff_values_at_impact = [impact_results['acc_magnitude_diff'][idx] for idx in
                                     impact_results['impact_indices']]
            impact_times = [idx / self.sampling_rate for idx in impact_results['impact_indices']]
            plt.scatter(impact_times, diff_values_at_impact, color='red', marker='x', s=100,
                        label='Impact Points')

            # 高亮冲击窗口（±window_size/2）
            for idx in impact_results['impact_indices']:
                start = max(0, idx - self.window_size // 2)
                end = min(len(time_axis), idx + self.window_size // 2)
                plt.axvspan(time_axis[start], time_axis[end], color='DarkOrange', alpha=0.15)

        # 美化
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(loc='upper right', fontsize=9)
        plt.title('1st Derivative of Resultant Acceleration with Thresholds and Impact Points', fontsize=14)
        plt.xlabel('Time (s)', fontsize=12)
        plt.ylabel('Rate of Change (g/s)', fontsize=12)
        plt.tight_layout()
        # plt.show()

        if save_path:
            plt.savefig(save_path)
            print(f"可视化结果已保存到: {save_path}")
            plt.close() # 保存后关闭图像，避免在Jupyter等环境中重复显示
        else:
            plt.show()


if __name__ == "__main__":
    # 创建处理器实例
    processor = SensorProcessor(
        sampling_rate=100,      # 假设采样率为100Hz
        lowpass_cutoff=20.0,    # 低通滤波截止频率20Hz,15-20
        butterworth_order=4,    # 4阶Butterworth滤波器,3-4
        diff_threshold=1.0,     # 加速度变化率阈值1.0 g/s (需要根据实际数据调整0.6-1)
        impact_threshold=1.5,   # 撞击峰值阈值1.5g (需要根据实际数据调整1.5-2)
        window_size=5          # 窗口大小10个采样点 (0.1秒),3-7
    )
    
    # 定义数据文件路径和输出目录
    # 确保这个路径是正确的，并且 merge_tool.py 已经生成了 sensors.csv
    data_file = "./project/T/alldata/sensors.csv"
    output_dir = "./project/T/alldata/analysis_accelerometer" # 为基于加速度的分析创建新目录
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    if os.path.exists(data_file):
        print(f"正在处理传感器数据文件: {data_file}")
        
        try:
            sensor_df = pd.read_csv(data_file)
            print(f"成功加载 {len(sensor_df)} 行数据。")
            
            # 指定加速度计列名 (如果您的列名不同，请在此处修改)
            accelerometer_columns = ['Belt_Accelerometer_x', 'Belt_Accelerometer_y', 'Belt_Accelerometer_z']
            
            # 检查指定的列是否存在
            missing_cols = [col for col in accelerometer_columns if col not in sensor_df.columns]
            if missing_cols:
                print(f"警告: 以下指定的加速度列在文件中不存在: {missing_cols}")
                print(f"可用列: {sensor_df.columns.tolist()}")
                # 此处可以选择退出或尝试使用其他列
            else:
                print(f"使用加速度列: {accelerometer_columns}")
            
                # 调用核心处理函数
                print("开始传感器数据处理流程...")
                processing_result = processor.process_sensor_data(sensor_df, belt_acc_columns=accelerometer_columns)
                print("传感器数据处理完成。")
            
                # 从结果中获取冲击检测信息
                impact_results = processing_result['impact_detection']
                
                if impact_results['impact_detected']:
                    impact_count = len(impact_results['impact_indices'])
                    print(f"检测到 {impact_count} 个潜在的跌倒冲击点。")
                    
                    # 构建包含跌倒事件信息的DataFrame
                    fall_events_list = []
                    for i, frame_idx in enumerate(impact_results['impact_indices']):
                        event_info = {
                            'EventID': i + 1,
                            'FrameIndex': frame_idx,
                            'ImpactValue_g': impact_results['impact_values'][i] 
                        }
                        if impact_results['impact_timestamps']: # 检查是否有时间戳
                             event_info['Timestamp'] = impact_results['impact_timestamps'][i]
                        
                        # 尝试添加标签信息
                        if 'label' in sensor_df.columns and frame_idx < len(sensor_df):
                            event_info['LabelAtImpact'] = sensor_df.iloc[frame_idx]['label']
                        
                        fall_events_list.append(event_info)
                    
                    events_df = pd.DataFrame(fall_events_list)
                    events_csv_path = os.path.join(output_dir, "detected_fall_events_accelerometer.csv")
                    events_df.to_csv(events_csv_path, index=False)
                    print(f"检测到的跌倒事件已保存到: {events_csv_path}")
                    
                    if not events_df.empty:
                        print("\n前5个检测到的跌倒事件:")
                        print(events_df.head().to_string())
                    
                    # 可视化结果
                    visualization_path = os.path.join(output_dir, "fall_detection_accelerometer_overview.png")
                    processor.visualize_detection(processing_result, save_path=visualization_path)
                else:
                    print("未检测到显著的跌倒冲击点。")
                    # 即使未检测到冲击，也可以选择保存基础的加速度图
                    # processor.visualize_detection(processing_result, save_path=os.path.join(output_dir, "accelerometer_no_impact.png"))
                    
                # 可以选择保存滤波后的数据为新的CSV文件
                filtered_df_path = os.path.join(output_dir, "filtered_sensors.csv")
                
                # 对滤波后DataFrame中的所有数值列进行四舍五入，保留3位小数
                for col in processing_result['filtered_df'].columns:
                    if col not in ['TimeStamp', 'TimeStamps', 'Subject', 'Activity', 'Trial', 'label', 'Camera1Image', 'Camera2Image']:
                        # 只对数值列进行四舍五入
                        if processing_result['filtered_df'][col].dtype in [np.float64, np.float32]:
                            processing_result['filtered_df'][col] = processing_result['filtered_df'][col].round(3)
                
                # 保存到CSV文件
                processing_result['filtered_df'].to_csv(filtered_df_path, index=False)
                print(f"滤波后的传感器数据已保存到: {filtered_df_path}")

        except FileNotFoundError:
            print(f"错误: 数据文件 {data_file} 未找到。")
        except pd.errors.EmptyDataError:
            print(f"错误: 数据文件 {data_file} 为空。")
        except ValueError as ve:
            print(f"数据处理时发生值错误: {ve}")
        except Exception as e:
            print(f"处理数据时发生预料之外的错误: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"数据文件不存在: {data_file}")
        print("请确保已运行 `merge_tool.py` 脚本来生成合并的传感器数据 `sensors.csv`，并放置在 `mnt/alldata/` 目录下。")