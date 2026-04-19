import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

SENSOR_NAMES = ['Ankle', 'RightPocket', 'Belt', 'Neck', 'Wrist']
SENSOR_FEATURES = [
    'AngularVelocity_x', 'AngularVelocity_y', 'AngularVelocity_z',
    'Accelerometer_x', 'Accelerometer_y', 'Accelerometer_z'
]


# ========加滑窗，加样本标注：每个动作样本为一个单独段落，对每段独立滑窗，不允许窗口跨段========
class FallDataset(Dataset):
    def __init__(self, skeleton_csv, sensor_csv, window_size=30, stride=15, label_threshold=0.5):
        self.label_threshold = label_threshold
        self.window_size = window_size
        self.stride = stride

        skel_df = pd.read_csv(skeleton_csv)
        sensor_df = pd.read_csv(sensor_csv)

        skel_df['TimeStamp'] = skel_df['TimeStamp'].astype(str)
        sensor_df['TimeStamp'] = sensor_df['TimeStamp'].astype(str)

        # 合并数据
        merged = pd.merge(skel_df, sensor_df, on='TimeStamp', suffixes=('_skel', '_sensor'))
        merged['sequence_id'] = merged['sequence_id_skel'].astype(str)  # 确保 sequence_id 是字符串类型
        # print(merged.columns)

        # 确保存在 'sequence_id' 字段
        if 'sequence_id' not in merged.columns:
            raise ValueError("数据缺少 'sequence_id' 字段，请确保预处理时保留了该字段")

        self.clips = []
        self.labels = []

        # 遍历每个序列段
        for seq_id in merged['sequence_id'].unique():
            segment = merged[merged['sequence_id'] == seq_id]
            segment = segment.sort_values(by='TimeStamp').reset_index(drop=True)

            keypoints = segment[
                [col for col in skel_df.columns if col not in ['TimeStamp', 'sequence_id']]].values.astype('float32')
            keypoints = keypoints.reshape(-1, 33, 3)

            sensor_feats = []
            for name in SENSOR_NAMES:
                for feat in SENSOR_FEATURES:
                    sensor_feats.append(f'{name}_{feat}')
            sensors = segment[sensor_feats].values.astype('float32').reshape(-1, 5, 6)

            labels = segment['label'].values.astype('int64')

            total_frames = len(labels)
            if total_frames < self.window_size:
                print(f"⚠️ 序列 {seq_id} 的帧数太少（{total_frames}），不足以生成一个 {self.window_size}-帧的窗口。")
                continue

            # ===================窗口到末尾不足时，用最后一帧补充==================
            for start in range(0, total_frames, self.stride):
                end = start + self.window_size

                if end <= total_frames:
                    kp_window = keypoints[start:end]
                    sensor_window = sensors[start:end]
                    label_window = labels[start:end]
                else:
                    available_len = total_frames - start
                    if available_len <= 0:
                        break  # 避免空窗口
                    # Repeat padding
                    last_kp = keypoints[-1:]
                    last_sensor = sensors[-1:]
                    last_label = labels[-1:]

                    pad_len = end - total_frames

                    kp_window = np.concatenate([keypoints[start:], np.repeat(last_kp, pad_len, axis=0)], axis=0)
                    sensor_window = np.concatenate([sensors[start:], np.repeat(last_sensor, pad_len, axis=0)], axis=0)
                    label_window = np.concatenate([labels[start:], np.repeat(last_label, pad_len)], axis=0)

                # 标签生成（基于跌倒占比）
                fall_ratio = np.mean(label_window)
                clip_label = 1 if fall_ratio >= self.label_threshold else 0

                self.clips.append((kp_window, sensor_window))
                self.labels.append(clip_label)

    # ==================窗口到末尾不足时，直接丢弃（还可以设置验证阶段补齐，训练舍弃）==================
    #         for start in range(0, total_frames - self.window_size + 1, self.stride):
    #             end = start + self.window_size
    #             self.clips.append((
    #                 keypoints[start:end],  # (T, 33, 3)
    #                 sensors[start:end]     # (T, 5, 6)
    #             ))
    #             # self.labels.append(labels[end - 1])  # 用最后一帧的标签作为窗口标签
    #             # /////////
    #             # window_labels = labels[start:end]
    #             # label = 1 if np.sum(self.window_labels) > (wself.indow_size // 2) else 0  # 多数投票
    #             # self.labels.append(label)
    # #           # /////////
    #             window_labels = labels[start:end]
    #             fall_ratio = np.mean(window_labels)
    #             self.labels.append(1 if fall_ratio >= self.label_threshold else 0)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        keypoints_clip, sensors_clip = self.clips[idx]
        return (
            torch.tensor(keypoints_clip),  # (T, 33, 3)
            torch.tensor(sensors_clip),  # (T, 5, 6)
            torch.tensor(self.labels[idx])  # scalar
        )

# ====加滑窗====
# class FallDataset(Dataset):
#     def __init__(self, skeleton_csv, sensor_csv, window_size=30, stride=15):
#         skel_df = pd.read_csv(skeleton_csv)
#         sensor_df = pd.read_csv(sensor_csv)
#
#         skel_df['TimeStamp'] = skel_df['TimeStamp'].astype(str)
#         sensor_df['TimeStamp'] = sensor_df['TimeStamp'].astype(str)
#         merged = pd.merge(skel_df, sensor_df, on='TimeStamp')
#
#         keypoints = merged[[col for col in skel_df.columns if col != 'TimeStamp']].values.astype(np.float32)
#         keypoints = keypoints.reshape(-1, 33, 3)
#
#         sensor_feats = []
#         for name in SENSOR_NAMES:
#             for feat in SENSOR_FEATURES:
#                 sensor_feats.append(f'{name}_{feat}')
#         sensors = merged[sensor_feats].values.astype(np.float32).reshape(-1, 5, 6)
#
#         labels = merged['label'].values.astype(np.int64)
#
#         self.clips = []
#         self.labels = []
#
#         total_frames = len(labels)
#         if total_frames < window_size:
#             print(f"⚠️ 数据帧数太少（{total_frames}帧），不足以生成一个 {window_size}-帧的序列窗口。")
#
#         for start in range(0, total_frames - window_size + 1, stride):
#             end = start + window_size
#             self.clips.append((
#                 keypoints[start:end],  # (window_size, 33, 3)
#                 sensors[start:end]     # (window_size, 5, 6)
#             ))
#             self.labels.append(labels[end - 1])  # 用末帧的 label
#
#     def __len__(self):
#         return len(self.labels)
#
#     def __getitem__(self, idx):
#         keypoints_clip, sensors_clip = self.clips[idx]
#         return (
#             torch.tensor(keypoints_clip),  # (T, 33, 3)
#             torch.tensor(sensors_clip),   # (T, 5, 6)
#             torch.tensor(self.labels[idx])  # scalar
#         )


# ======无滑窗====
# class FallDataset(Dataset):
#     def __init__(self, skeleton_csv, sensor_csv):
#         skel_df = pd.read_csv(skeleton_csv)
#         sensor_df = pd.read_csv(sensor_csv)
#         skel_df['TimeStamp'] = skel_df['TimeStamp'].astype(str)
#         sensor_df['TimeStamp'] = sensor_df['TimeStamp'].astype(str)
#         merged = pd.merge(skel_df, sensor_df, on='TimeStamp')
#         keypoints = merged[[col for col in skel_df.columns if col != 'TimeStamp']].values.astype(np.float32)
#         keypoints = keypoints.reshape(-1, 33, 3)
#         sensor_feats = []
#         for name in SENSOR_NAMES:
#             for feat in SENSOR_FEATURES:
#                 sensor_feats.append(f'{name}_{feat}')
#         sensors = merged[sensor_feats].values.astype(np.float32).reshape(-1, 5, 6)
#         labels = merged['label'].values.astype(np.int64)
#         self.keypoints = keypoints
#         self.sensors = sensors
#         self.labels = labels
#     def __len__(self):
#         return len(self.labels)
#     def __getitem__(self, idx):
#         return self.keypoints[idx], self.sensors[idx], self.labels[idx]
