import os
import shutil
import pandas as pd
import glob
from datetime import datetime
import re


def create_directories():
    """创建必要的目录结构"""
    # 创建主输出目录
    os.makedirs('../mnt/alldata/images/Camera1', exist_ok=True)
    os.makedirs('../mnt/alldata/images/Camera2', exist_ok=True)
    print("已创建目录结构")


def extract_timestamp_from_filename(filename):
    """从文件名中提取时间戳"""
    # 文件名格式: 2018-07-04T12_04_17.738369.png
    match = re.search(r'(\d{4}-\d{2}-\d{2}T\d{2}_\d{2}_\d{2}\.\d+)', filename)
    if match:
        timestamp_str = match.group(1)
        # 将下划线替换为冒号，以符合标准时间格式
        timestamp_str = timestamp_str.replace('_', ':')
        try:
            # 解析时间戳
            timestamp = datetime.strptime(timestamp_str, '%Y-%m-%dT%H:%M:%S.%f')
            return timestamp
        except ValueError:
            print(f"无法解析时间戳: {timestamp_str}")
    return None


def merge_images():
    """合并Camera1和Camera2文件夹中的图像"""
    # 处理Camera1
    process_camera_images('Camera1')
    # 处理Camera2
    process_camera_images('Camera2')


def process_camera_images(camera_folder):
    """处理指定相机文件夹中的图像"""
    source_base = f'../../org/unpackclean/images/{camera_folder}'
    target_dir = f'../mnt/alldata/images/{camera_folder}'

    # 确保目标目录存在
    os.makedirs(target_dir, exist_ok=True)

    # 获取所有子文件夹
    subfolders = [f.path for f in os.scandir(source_base) if f.is_dir()]

    # 遍历每个子文件夹
    total_images = 0
    for subfolder in subfolders:
        # 获取子文件夹中的所有图像文件
        image_files = glob.glob(os.path.join(subfolder, '*.png')) + \
                      glob.glob(os.path.join(subfolder, '*.jpg'))

        # 复制每个图像文件到目标目录
        for image_file in image_files:
            # 获取文件名
            filename = os.path.basename(image_file)
            # 复制文件
            shutil.copy2(image_file, os.path.join(target_dir, filename))
            total_images += 1

    print(f"已合并 {total_images} 个图像到 {target_dir}")


def merge_sensor_data():
    """合并传感器数据CSV文件"""
    source_dir = '../../org/unpackclean/sensors'
    target_file = '../mnt/alldata/sensors.csv'

    # 获取所有CSV文件
    csv_files = glob.glob(os.path.join(source_dir, '*.csv'))

    if not csv_files:
        print(f"警告: 在 {source_dir} 中未找到CSV文件")
        return

    # 创建一个空列表存储所有DataFrame
    dfs = []

    # 读取每个CSV文件并添加到列表中
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            dfs.append(df)
            print(f"已读取 {csv_file}")
        except Exception as e:
            print(f"读取 {csv_file} 时出错: {str(e)}")

    if not dfs:
        print("没有成功读取任何CSV文件")
        return

    # 合并所有DataFrame
    merged_df = pd.concat(dfs, ignore_index=True)

    # 按时间戳排序
    if 'TimeStamp' in merged_df.columns:
        merged_df.sort_values('TimeStamp', inplace=True)
        print("已按时间戳排序")

    # 保存合并后的数据
    merged_df.to_csv(target_file, index=False)
    print(f"已将 {len(csv_files)} 个CSV文件合并为 {target_file}")


def sort_images_by_timestamp():
    """按时间戳对图像文件进行排序"""
    for camera in ['Camera1', 'Camera2']:
        image_dir = f'../mnt/alldata/images/{camera}'
        image_files = glob.glob(os.path.join(image_dir, '*.png')) + \
                      glob.glob(os.path.join(image_dir, '*.jpg'))

        if not image_files:
            print(f"警告: 在 {image_dir} 中未找到图像文件")
            continue

        print(f"开始对 {camera} 中的 {len(image_files)} 个图像按时间戳排序...")

        # 创建时间戳-文件名映射
        file_timestamps = []
        for image_file in image_files:
            filename = os.path.basename(image_file)
            timestamp = extract_timestamp_from_filename(filename)
            if timestamp:
                file_timestamps.append((timestamp, filename))
            else:
                print(f"警告: 无法从 {filename} 提取时间戳")

        # 按时间戳排序
        file_timestamps.sort(key=lambda x: x[0])

        # 创建一个临时目录
        temp_dir = f'{image_dir}_temp'
        os.makedirs(temp_dir, exist_ok=True)

        # 按排序后的顺序复制到临时目录
        for i, (_, filename) in enumerate(file_timestamps):
            source_path = os.path.join(image_dir, filename)
            shutil.copy2(source_path, os.path.join(temp_dir, filename))

        # 清空原目录
        for file in image_files:
            os.remove(file)

        # 将排序后的文件从临时目录复制回原目录
        temp_files = glob.glob(os.path.join(temp_dir, '*.png')) + \
                     glob.glob(os.path.join(temp_dir, '*.jpg'))

        for temp_file in temp_files:
            filename = os.path.basename(temp_file)
            shutil.copy2(temp_file, os.path.join(image_dir, filename))

        # 删除临时目录
        shutil.rmtree(temp_dir)

        print(f"已完成 {camera} 中的 {len(file_timestamps)} 个图像按时间戳排序")


def align_data():
    """将传感器数据与图像数据按时间戳对齐，并生成对应关系"""
    # 读取传感器数据
    sensor_file = '../mnt/alldata/sensors.csv'
    if not os.path.exists(sensor_file):
        print(f"警告: 传感器数据文件 {sensor_file} 不存在")
        return

    # 创建对应关系目录
    os.makedirs('../mnt/alldata/alignment', exist_ok=True)

    try:
        # 读取传感器数据
        sensor_df = pd.read_csv(sensor_file)
        if 'TimeStamp' not in sensor_df.columns:
            print("警告: 传感器数据中没有TimeStamp列")
            return

        # 确保传感器数据按时间戳排序
        sensor_df.sort_values('TimeStamp', inplace=True)

        # 检查是否有label列
        has_label = 'label' in sensor_df.columns
        if not has_label:
            print("警告: 传感器数据中没有label列")

        # 获取Camera1和Camera2的图像时间戳
        camera_timestamps = {}
        image_files = {}

        for camera in ['Camera1', 'Camera2']:
            image_dir = f'../mnt/alldata/images/{camera}'
            image_files[camera] = glob.glob(os.path.join(image_dir, '*.png')) + \
                                  glob.glob(os.path.join(image_dir, '*.jpg'))

            if not image_files[camera]:
                print(f"警告: 在 {image_dir} 中未找到图像文件")
                continue

            # 提取图像时间戳
            camera_timestamps[camera] = []
            for image_file in image_files[camera]:
                filename = os.path.basename(image_file)
                timestamp = extract_timestamp_from_filename(filename)
                if timestamp:
                    camera_timestamps[camera].append((timestamp, filename))

            # 按时间戳排序
            camera_timestamps[camera].sort(key=lambda x: x[0])

            print(f"{camera} 中有 {len(camera_timestamps[camera])} 个图像文件")

        # 创建对应关系文件
        alignment_file = '../mnt/alldata/alignment/timestamp_mapping.csv'
        with open(alignment_file, 'w') as f:
            # 添加表头，包括标签列
            f.write("SensorTimestamp,Camera1Image,Camera2Image,Label\n")

            # 为每个传感器时间戳找到最接近的图像时间戳
            for index, row in sensor_df.iterrows():
                try:
                    sensor_ts = row['TimeStamp']

                    # 获取标签（如果存在）
                    label = str(row['label']) if has_label else "N/A"

                    # 将传感器时间戳转换为datetime对象
                    sensor_datetime = pd.to_datetime(sensor_ts)

                    # 找到最接近的Camera1图像
                    camera1_image = ""
                    if 'Camera1' in camera_timestamps and camera_timestamps['Camera1']:
                        closest_idx = min(range(len(camera_timestamps['Camera1'])),
                                          key=lambda i: abs(camera_timestamps['Camera1'][i][0] - sensor_datetime))
                        camera1_image = camera_timestamps['Camera1'][closest_idx][1]

                    # 找到最接近的Camera2图像
                    camera2_image = ""
                    if 'Camera2' in camera_timestamps and camera_timestamps['Camera2']:
                        closest_idx = min(range(len(camera_timestamps['Camera2'])),
                                          key=lambda i: abs(camera_timestamps['Camera2'][i][0] - sensor_datetime))
                        camera2_image = camera_timestamps['Camera2'][closest_idx][1]

                    # 写入对应关系，包含标签
                    f.write(f"{sensor_ts},{camera1_image},{camera2_image},{label}\n")
                except Exception as e:
                    print(f"处理时间戳 {sensor_ts} 时出错: {str(e)}")

        print(f"已创建时间戳对应关系文件: {alignment_file}，包含标签信息")
        print(f"传感器数据: {len(sensor_df)} 行")

        # 再次保存排序后的传感器数据
        sensor_df.to_csv(sensor_file, index=False)

    except Exception as e:
        print(f"数据对齐过程中出错: {str(e)}")


def main():
    """主函数"""
    print("开始处理数据...")

    # 创建目录结构
    create_directories()

    # 合并图像
    merge_images()

    # 合并传感器数据
    merge_sensor_data()

    # 对图像按时间戳排序
    sort_images_by_timestamp()

    # 对齐数据
    align_data()

    print("数据处理完成!")


if __name__ == "__main__":
    main()
