import os
import argparse
import numpy as np
import pandas as pd
from project.utils.inference import run_inference_on_sequence
import cv2

def parse_args():
    parser = argparse.ArgumentParser(description='连续帧双视角+传感器推理')
    parser.add_argument('--model_path', type=str, required=True, help='模型权重路径')
    parser.add_argument('--camera1_dir', type=str, required=True, help='Camera1图片文件夹')
    parser.add_argument('--camera2_dir', type=str, required=True, help='Camera2图片文件夹')
    parser.add_argument('--sensor_csv', type=str, required=True, help='传感器csv路径')
    parser.add_argument('--basis_path', type=str, required=True, help='basis_matrix.npy路径')
    parser.add_argument('--mean_path', type=str, required=True, help='mean_skeleton.npy路径')
    parser.add_argument('--out_dir', type=str, default='infer_vis', help='可视化输出文件夹')
    parser.add_argument('--window_size', type=int, default=30, help='滑动窗口大小')
    parser.add_argument('--stride', type=int, default=15, help='滑动步长')
    return parser.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    # 1. 读取图片文件名（取交集，按时间戳排序）
    files1 = set(os.listdir(args.camera1_dir))
    files2 = set(os.listdir(args.camera2_dir))
    common_files = sorted(list(files1 & files2))
    img1_paths = [os.path.join(args.camera1_dir, f) for f in common_files]
    img2_paths = [os.path.join(args.camera2_dir, f) for f in common_files]
    # 2. 读取传感器csv，按时间戳对齐
    sensor_df = pd.read_csv(args.sensor_csv)
    sensor_df['TimeStamp'] = sensor_df['TimeStamp'].astype(str)
    # 只保留需要的传感器特征
    SENSOR_NAMES = ['Ankle', 'RightPocket', 'Belt', 'Neck', 'Wrist']
    SENSOR_FEATURES = [
        'AngularVelocity_x', 'AngularVelocity_y', 'AngularVelocity_z',
        'Accelerometer_x', 'Accelerometer_y', 'Accelerometer_z'
    ]
    sensor_feats = []
    for name in SENSOR_NAMES:
        for feat in SENSOR_FEATURES:
            sensor_feats.append(f'{name}_{feat}')
    # 3. 对齐图片和传感器（按时间戳）
    timestamps = [f.replace('.png', '').replace('_', ':') for f in common_files]
    sensor_df = sensor_df[sensor_df['TimeStamp'].isin(timestamps)]
    sensor_df = sensor_df.set_index('TimeStamp').loc[timestamps].reset_index()  # 保证顺序一致
    sensors_seq = sensor_df[sensor_feats].values.reshape(-1, 5, 6)
    # 4. 批量推理
    preds, probs, vis_kps = run_inference_on_sequence(
        args.model_path, img1_paths, img2_paths, sensors_seq,
        args.basis_path, args.mean_path,
        window_size=args.window_size, stride=args.stride
    )
    # 5. 实时输出与可视化
    for i, f in enumerate(common_files):
        status = '正常' if preds[i] == 0 else '即将跌倒'
        print(f'帧 {i+1}/{len(common_files)} {f}: 状态={status}, 概率={probs[i]}')
        # 可视化骨骼点
        img1 = cv2.imread(img1_paths[i])
        img2 = cv2.imread(img2_paths[i])
        vis_img = np.concatenate([img1, img2], axis=1)
        # 绘制骨骼点
        for (x, y, z) in vis_kps[i]:
            x, y = int(x), int(y)
            cv2.circle(vis_img, (x, y), 3, (0, 255, 0) if preds[i]==0 else (0,0,255), -1)
        # 左上角显示状态
        cv2.putText(vis_img, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0) if preds[i]==0 else (0,0,255), 2)
        out_path = os.path.join(args.out_dir, f'{i:04d}_{status}.png')
        cv2.imwrite(out_path, vis_img)
    print(f'可视化结果已保存到 {args.out_dir}')

if __name__ == '__main__':
    main() 