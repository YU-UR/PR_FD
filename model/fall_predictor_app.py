import torch
import torch.nn as nn
from project.model.dual_crossmodal_attention import prepare_stgcn_input, sliding_window


class FallPredictor(nn.Module):
    def __init__(self, attention, stgcn, window_size=2, stride=1):
        super().__init__()
        self.attention = attention
        self.stgcn = stgcn
        self.window_size = window_size
        self.stride = stride

    def forward(self, skeleton_data, sensor_data):
        # 输入：skeleton_data: (B, T, 33, 3)
        #      sensor_data:   (B, T, 5, 6)
        # 融合特征
        fused, reversed_fused = self.attention(skeleton_data, sensor_data)

        stgcn_input = prepare_stgcn_input(
            fused,
            reversed_fused,
            skeleton_data,
            sensor_data,
            skeleton_proj=self.attention.skeleton_proj,
            sensor_proj=self.attention.sensor_proj
        )

        # ST-GCN 输入：(B, C, V, T)
        stgcn_input = stgcn_input.permute(0, 3, 2, 1)  # 原为 (B, T, V, C)

        out = self.stgcn(stgcn_input)  # 假设输出为  (B, C, T')
        # print(out.shape)
        # out = out.mean(dim=2)  # -> (B, C) 全局平均池化
        return out












# class FallPredictor(nn.Module):
#     def __init__(self, attention, stgcn, window_size=30, stride=15):
#         super().__init__()
#         self.attention = attention
#         self.stgcn = stgcn
#         self.window_size = window_size
#         self.stride = stride
#
#     def forward(self, skeleton_data, sensor_data):
#         # skeleton_data: (B, T, 33, 3) or (B, 33, 3) -> 统一为 (B, T, 33, 3)
#         if skeleton_data.ndim == 3:
#             skeleton_data = skeleton_data.unsqueeze(1)
#         if sensor_data.ndim == 3:
#             sensor_data = sensor_data.unsqueeze(1)
#         B, T, _, _ = skeleton_data.shape
#         # 滑动窗口
#         skeleton_windows = sliding_window(skeleton_data, self.window_size, self.stride)
#         sensor_windows = sliding_window(sensor_data, self.window_size, self.stride)
#         fused, reversed_fused = self.attention(skeleton_windows, sensor_windows)
#         stgcn_input = prepare_stgcn_input(
#             fused,
#             reversed_fused,
#             skeleton_windows,
#             sensor_windows,
#             skeleton_proj=self.attention.skeleton_proj,
#             sensor_proj=self.attention.sensor_proj
#         )
#         stgcn_input = stgcn_input.permute(0, 3, 2, 1)
#         out = self.stgcn(stgcn_input)
#         # 平均融合所有窗口输出
#         num_windows = (T - self.window_size) // self.stride + 1
#         out = out.view(B, num_windows, -1).mean(dim=1)
#         return out