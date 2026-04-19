import os
import pandas as pd
import shutil
from datetime import datetime

"""
 1. 按时间戳顺序遍历冲击点，寻找临界点
 2. 根据临界点时间戳，删除对应的传感器数据和图像
 3. 删除冲击后的数据集、修改标签（0-正常，1-即将跌倒）
"""
def process_fall_events():
    """
    根据detected_fall_events_accelerometer.csv文件处理跌倒冲击点数据
    按时间戳顺序遍历冲击点，连续相同标签时只保留第一个作为临界点
    标签变化时也保留作为临界点
    输出一个impacted_point.csv文件记录临界点详情
    """
    # 设置文件路径
    fall_events_path = "./project/T/alldata/analysis_accelerometer/detected_fall_events_accelerometer.csv"
    # 如果上面的路径不存在，尝试使用相对路径
    if not os.path.exists(fall_events_path):
        fall_events_path = "project/T/alldata/analysis_accelerometer/detected_fall_events_accelerometer.csv"

    output_path = os.path.join(os.path.dirname(fall_events_path), 'impacted_point.csv')

    # 检查文件是否存在
    if not os.path.exists(fall_events_path):
        corrected_fall_events_path = fall_events_path.replace('\\', '/')
        print(f"错误: 文件不存在 {corrected_fall_events_path}")
        return

    # 读取检测到的跌倒事件数据
    try:
        fall_events_df = pd.read_csv(fall_events_path)
        print(f"成功读取跌倒事件文件，共 {len(fall_events_df)} 条记录")
    except Exception as e:
        print(f"读取跌倒事件文件失败: {e}")
        return

    # 获取列名
    timestamp_col = fall_events_df.columns[3]  # 第4列是时间戳
    label_column = fall_events_df.columns[4]  # 第5列是标签

    # 按时间戳排序
    fall_events_df = fall_events_df.sort_values(by=timestamp_col).reset_index(drop=True)

    # 存储临界点
    critical_points_list = []
    previous_label = None

    # 遍历所有事件
    for _, row in fall_events_df.iterrows():
        current_label = row[label_column]

        # 如果标签变化或者是第一个事件，则保留
        if previous_label is None or current_label != previous_label:
            critical_points_list.append(row.to_dict())
            previous_label = current_label

    # 创建临界点DataFrame
    critical_points = pd.DataFrame(critical_points_list)

    # 输出到CSV文件
    critical_points.to_csv(output_path, index=False)
    c_output_path = output_path.replace('\\', '/')
    print(f"已将 {len(critical_points)} 个临界点保存到 {c_output_path}")
    # print(f"已将 {len(critical_points)} 个临界点保存到 {output_path}") 输出时可能最后一个出现反斜杠

    # 验证保存的临界点
    saved_points = pd.read_csv(output_path)
    print(f"\n保存的临界点列表 (共 {len(saved_points)} 个):")
    for i, row in saved_points.iterrows():
        print(f"{i + 1}. EventID={row['EventID']}, 标签={row[label_column]}, 时间戳={row[timestamp_col]}")

    return critical_points


def delete_post_critical_data():
    """
    根据临界点时间戳，删除对应的传感器数据和图像。
    删除规则：按时间戳顺序删除在临界时间之后、与该时间有相同年月日时分的数据。
    保留临界点本身的数据。
    保持原始timestamp_mapping.csv不变，将更新后的对应关系存储在new_timemapping.csv中。
    """
    # 设置文件路径
    base_path = "./project/T/alldata"
    # 如果上面的路径不存在，尝试使用相对路径
    if not os.path.exists(base_path):
        base_path = "project/T/alldata"

    critical_points_path = os.path.join(base_path, "analysis_accelerometer/impacted_point.csv")
    sensors_path = os.path.join(base_path, "sensors.csv")
    mapping_path = os.path.join(base_path, "alignment/timestamp_mapping.csv")
    camera1_dir = os.path.join(base_path, "images/Camera1")
    camera2_dir = os.path.join(base_path, "images/Camera2")

    # 检查文件是否存在
    if not os.path.exists(critical_points_path):
        corrected_critical_points_path = critical_points_path.replace('\\', '/')
        print(f"错误: 临界点文件不存在 {corrected_critical_points_path}")
        return

    if not os.path.exists(sensors_path):
        corrected_sensors_path = sensors_path.replace('\\', '/')
        print(f"错误: 传感器数据文件不存在 {corrected_sensors_path}")
        return

    if not os.path.exists(mapping_path):
        corrected_mapping_path = mapping_path.replace('\\', '/')
        print(f"错误: 时间戳映射文件不存在 {corrected_mapping_path}")
        return

    # 检查图像目录是否存在
    if not os.path.exists(camera1_dir):
        corrected_camera1_dir = camera1_dir.replace('\\', '/')
        print(f"错误: Camera1图像目录不存在 {corrected_camera1_dir}")
        return

    if not os.path.exists(camera2_dir):
        corrected_camera2_dir = camera2_dir.replace('\\', '/')
        print(f"错误: Camera2图像目录不存在 {corrected_camera2_dir}")
        return

    # 读取临界点数据
    try:
        critical_points_df = pd.read_csv(critical_points_path)
        print(f"成功读取临界点文件，共 {len(critical_points_df)} 条记录")
    except Exception as e:
        print(f"读取临界点文件失败: {e}")
        return

    # 读取传感器数据
    try:
        sensors_df = pd.read_csv(sensors_path)
        print(f"成功读取传感器数据文件，共 {len(sensors_df)} 条记录")

        # 检查sensors.csv的时间戳列名
        if 'TimeStamp' in sensors_df.columns:
            sensors_timestamp_col = 'TimeStamp'
        elif 'SensorTimestamp' in sensors_df.columns:
            sensors_timestamp_col = 'SensorTimestamp'
        else:
            # 尝试找到可能的时间戳列
            for col in sensors_df.columns:
                if 'time' in col.lower() or 'stamp' in col.lower():
                    sensors_timestamp_col = col
                    break
            else:
                print("错误: 在传感器数据中找不到时间戳列")
                return

        print(f"传感器数据时间戳列名: {sensors_timestamp_col}")
    except Exception as e:
        print(f"读取传感器数据文件失败: {e}")
        return

    # 读取时间戳映射数据
    try:
        mapping_df = pd.read_csv(mapping_path)
        print(f"成功读取时间戳映射文件，共 {len(mapping_df)} 条记录")

        # 检查mapping.csv的时间戳列名
        if 'SensorTimestamp' in mapping_df.columns:
            mapping_timestamp_col = 'SensorTimestamp'
        else:
            # 尝试找到可能的时间戳列
            for col in mapping_df.columns:
                if 'time' in col.lower() or 'stamp' in col.lower():
                    mapping_timestamp_col = col
                    break
            else:
                print("错误: 在时间戳映射数据中找不到时间戳列")
                return

        print(f"映射数据时间戳列名: {mapping_timestamp_col}")

        # 创建一个副本用于更新
        updated_mapping_df = mapping_df.copy()
    except Exception as e:
        print(f"读取时间戳映射文件失败: {e}")
        return

    # 获取临界点时间戳列名
    timestamp_col = None
    for col in critical_points_df.columns:
        if 'time' in col.lower() or 'stamp' in col.lower():
            timestamp_col = col
            break

    if timestamp_col is None:
        print("错误: 在临界点数据中找不到时间戳列")
        return

    print(f"临界点时间戳列名: {timestamp_col}")

    # 将临界点按时间戳排序
    critical_points_df = critical_points_df.sort_values(by=timestamp_col).reset_index(drop=True)

    # 跟踪删除的记录数
    deleted_sensor_records = 0
    deleted_camera1_images = 0
    deleted_camera2_images = 0
    deleted_mapping_records = 0

    # 创建保留的临界点时间戳集合
    critical_timestamps = set(critical_points_df[timestamp_col].tolist())

    # 辅助函数：截取时间戳到分钟级别（第二个冒号之前）
    def get_minute_prefix(timestamp_str):
        # 找到第二个冒号的位置
        first_colon = timestamp_str.find(':')
        if first_colon != -1:
            second_colon = timestamp_str.find(':', first_colon + 1)
            if second_colon != -1:
                return timestamp_str[:second_colon]
        # 如果找不到两个冒号，返回原始字符串
        return timestamp_str

    # 遍历临界点
    for _, critical_point in critical_points_df.iterrows():
        critical_timestamp_str = critical_point[timestamp_col]

        try:
            # 直接截取时间戳到分钟级别（第二个冒号之前）
            critical_minute_prefix = get_minute_prefix(critical_timestamp_str)

            print(f"\n处理临界点: {critical_timestamp_str}")
            print(f"使用时间前缀: {critical_minute_prefix}")

            # 找出同一分钟内的传感器数据
            minute_sensors = sensors_df[sensors_df[sensors_timestamp_col].str.startswith(critical_minute_prefix)]

            # 只删除严格大于临界点时间戳的记录（保留临界点）
            sensors_to_delete = minute_sensors[
                (minute_sensors[sensors_timestamp_col] > critical_timestamp_str) &
                (~minute_sensors[sensors_timestamp_col].isin(critical_timestamps))
                ]

            deleted_sensor_records += len(sensors_to_delete)

            # 更新传感器数据框，移除已删除的记录
            sensors_df = sensors_df[~sensors_df[sensors_timestamp_col].isin(sensors_to_delete[sensors_timestamp_col])]

            # 找出要删除的图像文件（同样保留临界点对应的图像）
            minute_images = mapping_df[mapping_df[mapping_timestamp_col].str.startswith(critical_minute_prefix)]
            images_to_delete = minute_images[
                (minute_images[mapping_timestamp_col] > critical_timestamp_str) &
                (~minute_images[mapping_timestamp_col].isin(critical_timestamps))
                ]

            # 从更新后的映射数据框中移除这些记录
            updated_mapping_df = updated_mapping_df[
                ~updated_mapping_df[mapping_timestamp_col].isin(images_to_delete[mapping_timestamp_col])]
            deleted_mapping_records += len(images_to_delete)

            # 删除Camera1图像
            for _, row in images_to_delete.iterrows():
                camera1_image = row['Camera1Image']
                camera1_path = os.path.join(camera1_dir, camera1_image)
                if os.path.exists(camera1_path):
                    os.remove(camera1_path)
                    deleted_camera1_images += 1

                # 删除Camera2图像
                camera2_image = row['Camera2Image']
                camera2_path = os.path.join(camera2_dir, camera2_image)
                if os.path.exists(camera2_path):
                    os.remove(camera2_path)
                    deleted_camera2_images += 1

            print(
                f"已删除 {len(sensors_to_delete)} 条传感器记录和 {len(images_to_delete)} 对图像，保留临界点 {critical_timestamp_str}")

        except Exception as e:
            print(f"处理临界点时出错 {critical_timestamp_str}: {e}")
            continue

    # 保存更新后的传感器数据
    output_sensors_path = sensors_path.replace('.csv', '_cleaned.csv')
    sensors_df.to_csv(output_sensors_path, index=False)

    # 保存更新后的时间戳映射数据，放在与sensors.csv同一目录下
    output_mapping_path = os.path.join(os.path.dirname(sensors_path), 'new_timemapping.csv')
    updated_mapping_df.to_csv(output_mapping_path, index=False)
    corrected_output_sensors_path = output_sensors_path.replace('\\', '/')
    corrected_output_mapping_path = output_mapping_path.replace('\\', '/')
    print(f"\n处理完成!")
    print(f"共删除 {deleted_sensor_records} 条传感器记录")
    print(f"共删除 {deleted_camera1_images} 张Camera1图像")
    print(f"共删除 {deleted_camera2_images} 张Camera2图像")
    print(f"共删除 {deleted_mapping_records} 条时间戳映射记录")
    print(f"共保留 {len(critical_timestamps)} 个临界点数据")
    print(f"更新后的传感器数据已保存到 {corrected_output_sensors_path}")
    print(f"更新后的时间戳映射已保存到 {corrected_output_mapping_path}")


def update_labels():
    """
    修改标签功能：同步修改sensors_cleaned.csv和new_timemapping.csv两个文件的标签列。
    修改规则：
    1. 根据之前保留的临界点，按时间戳顺序依次将临界点及其临界点之前的20条的记录标签修改为1（表示即将跌倒）
    2. 修改完成之后，将其余非1的标签都改为0（表示正常）
    """
    # 设置文件路径
    base_path = "./project/T/alldata"
    # 如果上面的路径不存在，尝试使用相对路径
    if not os.path.exists(base_path):
        base_path = "project/T/alldata"
    
    critical_points_path = os.path.join(base_path, "analysis_accelerometer/impacted_point.csv")
    sensors_path = os.path.join(base_path, "sensors_cleaned.csv")
    mapping_path = os.path.join(base_path, "new_timemapping.csv")
    
    # 检查文件是否存在
    if not os.path.exists(critical_points_path):
        corrected_critical_points_path = critical_points_path.replace('\\', '/')
        print(f"错误: 临界点文件不存在 {corrected_critical_points_path}")
        return
    
    if not os.path.exists(sensors_path):
        corrected_sensors_path = sensors_path.replace('\\', '/')
        print(f"错误: 清理后的传感器数据文件不存在 {corrected_sensors_path}")
        return
    
    if not os.path.exists(mapping_path):
        corrected_mapping_path = mapping_path.replace('\\', '/')
        print(f"错误: 新的时间戳映射文件不存在 {corrected_mapping_path}")
        return
    
    # 读取临界点数据
    try:
        critical_points_df = pd.read_csv(critical_points_path)
        print(f"成功读取临界点文件，共 {len(critical_points_df)} 条记录")
    except Exception as e:
        print(f"读取临界点文件失败: {e}")
        return
    
    # 读取传感器数据
    try:
        sensors_df = pd.read_csv(sensors_path)
        print(f"成功读取传感器数据文件，共 {len(sensors_df)} 条记录")
        
        # 检查sensors_cleaned.csv的时间戳和标签列名
        if 'TimeStamp' in sensors_df.columns:
            sensors_timestamp_col = 'TimeStamp'
        elif 'SensorTimestamp' in sensors_df.columns:
            sensors_timestamp_col = 'SensorTimestamp'
        else:
            # 尝试找到可能的时间戳列
            for col in sensors_df.columns:
                if 'time' in col.lower() or 'stamp' in col.lower():
                    sensors_timestamp_col = col
                    break
            else:
                print("错误: 在传感器数据中找不到时间戳列")
                return
        
        # 检查标签列
        if 'Label' in sensors_df.columns:
            sensors_label_col = 'Label'
        else:
            # 尝试找到可能的标签列
            for col in sensors_df.columns:
                if 'label' in col.lower() or 'class' in col.lower() or 'tag' in col.lower():
                    sensors_label_col = col
                    break
            else:
                print("错误: 在传感器数据中找不到标签列")
                return
        
        print(f"传感器数据时间戳列名: {sensors_timestamp_col}, 标签列名: {sensors_label_col}")
    except Exception as e:
        print(f"读取传感器数据文件失败: {e}")
        return
    
    # 读取时间戳映射数据
    try:
        mapping_df = pd.read_csv(mapping_path)
        print(f"成功读取时间戳映射文件，共 {len(mapping_df)} 条记录")
        
        # 检查new_timemapping.csv的时间戳和标签列名
        if 'SensorTimestamp' in mapping_df.columns:
            mapping_timestamp_col = 'SensorTimestamp'
        else:
            # 尝试找到可能的时间戳列
            for col in mapping_df.columns:
                if 'time' in col.lower() or 'stamp' in col.lower():
                    mapping_timestamp_col = col
                    break
            else:
                print("错误: 在时间戳映射数据中找不到时间戳列")
                return
        
        # 检查标签列
        if 'Label' in mapping_df.columns:
            mapping_label_col = 'Label'
        else:
            # 尝试找到可能的标签列
            for col in mapping_df.columns:
                if 'label' in col.lower() or 'class' in col.lower() or 'tag' in col.lower():
                    mapping_label_col = col
                    break
            else:
                print("错误: 在时间戳映射数据中找不到标签列")
                return
        
        print(f"映射数据时间戳列名: {mapping_timestamp_col}, 标签列名: {mapping_label_col}")
    except Exception as e:
        print(f"读取时间戳映射文件失败: {e}")
        return
    
    # 获取临界点时间戳列名
    timestamp_col = None
    for col in critical_points_df.columns:
        if 'time' in col.lower() or 'stamp' in col.lower():
            timestamp_col = col
            break
    
    if timestamp_col is None:
        print("错误: 在临界点数据中找不到时间戳列")
        return
    
    print(f"临界点时间戳列名: {timestamp_col}")
    
    # 将临界点按时间戳排序
    critical_points_df = critical_points_df.sort_values(by=timestamp_col).reset_index(drop=True)
    
    # 将传感器数据和映射数据按时间戳排序
    sensors_df = sensors_df.sort_values(by=sensors_timestamp_col).reset_index(drop=True)
    mapping_df = mapping_df.sort_values(by=mapping_timestamp_col).reset_index(drop=True)
    
    # 首先将所有标签设置为0（正常）
    sensors_df[sensors_label_col] = 0
    mapping_df[mapping_label_col] = 0
    
    # 跟踪更新的记录数
    updated_sensor_records = 0
    updated_mapping_records = 0
    
    # 遍历临界点
    for _, critical_point in critical_points_df.iterrows():
        critical_timestamp_str = critical_point[timestamp_col]
        
        try:
            print(f"\n处理临界点标签: {critical_timestamp_str}")
            
            # 找到临界点在传感器数据中的位置
            critical_sensor_idx = sensors_df[sensors_df[sensors_timestamp_col] == critical_timestamp_str].index
            if len(critical_sensor_idx) > 0:
                critical_sensor_idx = critical_sensor_idx[0]
                # 获取临界点及其之前的20条记录的索引
                start_idx = max(0, critical_sensor_idx - 20)
                # 将这些记录的标签设置为1（即将跌倒）
                sensors_df.loc[start_idx:critical_sensor_idx, sensors_label_col] = 1
                updated_sensor_records += (critical_sensor_idx - start_idx + 1)
                print(f"已更新传感器数据中的 {critical_sensor_idx - start_idx + 1} 条记录，从索引 {start_idx} 到 {critical_sensor_idx}")
            else:
                print(f"警告: 在传感器数据中找不到临界点 {critical_timestamp_str}")
            
            # 找到临界点在映射数据中的位置
            critical_mapping_idx = mapping_df[mapping_df[mapping_timestamp_col] == critical_timestamp_str].index
            if len(critical_mapping_idx) > 0:
                critical_mapping_idx = critical_mapping_idx[0]
                # 获取临界点及其之前的20条记录的索引
                start_idx = max(0, critical_mapping_idx - 20)
                # 将这些记录的标签设置为1（即将跌倒）
                mapping_df.loc[start_idx:critical_mapping_idx, mapping_label_col] = 1
                updated_mapping_records += (critical_mapping_idx - start_idx + 1)
                print(f"已更新映射数据中的 {critical_mapping_idx - start_idx + 1} 条记录，从索引 {start_idx} 到 {critical_mapping_idx}")
            else:
                print(f"警告: 在映射数据中找不到临界点 {critical_timestamp_str}")
            
        except Exception as e:
            print(f"处理临界点标签时出错 {critical_timestamp_str}: {e}")
            continue
    
    # 统计标签为1的记录数
    sensors_fall_count = sensors_df[sensors_df[sensors_label_col] == 1].shape[0]
    mapping_fall_count = mapping_df[mapping_df[mapping_label_col] == 1].shape[0]
    
    # 保存更新后的数据
    sensors_output_path = sensors_path.replace('.csv', '_labeled.csv')
    mapping_output_path = mapping_path.replace('.csv', '_labeled.csv')
    
    sensors_df.to_csv(sensors_output_path, index=False)
    mapping_df.to_csv(mapping_output_path, index=False)
    
    corrected_sensors_output_path = sensors_output_path.replace('\\', '/')
    corrected_mapping_output_path = mapping_output_path.replace('\\', '/')
    
    print(f"\n标签更新完成!")
    print(f"传感器数据: 共 {len(sensors_df)} 条记录，其中 {sensors_fall_count} 条标记为即将跌倒(1)，{len(sensors_df) - sensors_fall_count} 条标记为正常(0)")
    print(f"映射数据: 共 {len(mapping_df)} 条记录，其中 {mapping_fall_count} 条标记为即将跌倒(1)，{len(mapping_df) - mapping_fall_count} 条标记为正常(0)")
    print(f"已保存标记后的传感器数据到 {corrected_sensors_output_path}")
    print(f"已保存标记后的时间戳映射到 {corrected_mapping_output_path}")


if __name__ == "__main__":
    print("开始处理跌倒事件数据...")
    critical_points = process_fall_events()

    if critical_points is not None:
        print("\n开始删除临界点之后的数据...")
        delete_post_critical_data()

        print("\n开始更新数据标签...")
        update_labels()

    print("所有处理完成!")
