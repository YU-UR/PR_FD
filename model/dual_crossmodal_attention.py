import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


def sliding_window(tensor: torch.Tensor, window_size: int, stride: int) -> torch.Tensor:
    """
    对输入时间序列张量进行滑动窗口切分。

    Args:
        tensor: 输入张量，形状为 (B, T, ...)
        window_size: 滑动窗口长度
        stride: 滑动窗口步长

    Returns:
        拼接后的滑动窗口结果，形状为 (B * num_windows, window_size, ...)
    """
    B, T = tensor.shape[:2]
    if T < window_size:
        raise ValueError(f"输入时间序列长度 T={T} 小于窗口长度 window_size={window_size}，无法切分滑动窗口。")
    num_windows = (T - window_size) // stride + 1
    windows = []

    for i in range(0, T - window_size + 1, stride):
        win = tensor[:, i:i + window_size]
        windows.append(win)

    return torch.cat(windows, dim=0)


class MultiModalAttention(nn.Module):
    """
    多模态注意力模块：用于骨骼关键点与传感器特征的双向融合。

    Args:
        feature_dim: 融合特征维度
        num_heads: 多头注意力头数
        dropout: Dropout比率
    """

    def __init__(self, feature_dim: int = 64, num_heads: int = 4, dropout: float = 0.1):
        super(MultiModalAttention, self).__init__()

        self.feature_dim = feature_dim
        self.num_heads = num_heads

        # 投影层：骨骼关键点 (3维) → 特征空间
        self.skeleton_proj = nn.Linear(3, feature_dim)

        # 投影层：传感器数据 (6维) → 特征空间
        self.sensor_proj = nn.Linear(6, feature_dim)

        # 正向：关键点为Query，传感器为Key/Value
        self.multihead_attn = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=num_heads, dropout=dropout, batch_first=True)

        # 反向：传感器为Query，关键点为Key/Value
        self.reverse_attn = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=num_heads, dropout=dropout, batch_first=True)

        # 正向注意力后续处理
        # 对每一个样本的所有特征维度进行归一化（不同特征维度的分布可能不一致，有些大、有些小，训练时梯度更新会受到影响。）
        self.layer_norm1 = nn.LayerNorm(feature_dim)
        self.layer_norm2 = nn.LayerNorm(feature_dim)

        self.ffn = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 4, feature_dim),
            nn.Dropout(dropout)
        )

        # 反向注意力后续处理
        self.rev_layer_norm1 = nn.LayerNorm(feature_dim)
        self.rev_layer_norm2 = nn.LayerNorm(feature_dim)

        self.rev_ffn = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 4, feature_dim),
            nn.Dropout(dropout)
        )

    def extract_single_modal_features(self,
                                      skeleton_features: torch.Tensor,
                                      sensor_features: torch.Tensor):
        """
        仅用于分析/可视化：
        返回三类特征（已经投影到 feature_dim）：
          - skel_proj:  (B, T, 33, D)
          - sens_proj:  (B, T, 5, D)
          - fused_5pts: (B, T, 5, D)  # 注意：这是选取的5个绑定关节的融合特征

        不影响原有 forward，用于后续 t-SNE 和对比分析。
        """
        # 投影到特征空间
        skel_proj = self.skeleton_proj(skeleton_features)   # (B, T, 33, D)
        sens_proj = self.sensor_proj(sensor_features)       # (B, T, 5, D)

        # 选关键点，重复 forward 的逻辑，保证一致
        left_ankle = skeleton_features[:, :, 27, :]
        right_pocket = skeleton_features[:, :, 24, :]
        belt = (skeleton_features[:, :, 23, :] + skeleton_features[:, :, 24, :]) / 2
        neck = (skeleton_features[:, :, 11, :] + skeleton_features[:, :, 12, :]) / 2
        left_wrist = skeleton_features[:, :, 15, :]

        selected_joints = torch.stack(
            [left_ankle, right_pocket, belt, neck, left_wrist], dim=2
        )  # (B, T, 5, 3)
        proj_skeleton = self.skeleton_proj(selected_joints)  # (B, T, 5, D)
        proj_sensor = self.sensor_proj(sensor_features)      # (B, T, 5, D)

        # 这里复用 attention 逻辑，得到 5 个绑定点的融合特征 fused_5pts
        B, T, _, _ = skeleton_features.shape
        fused_list = []
        for t in range(T):
            skel_t = proj_skeleton[:, t]  # (B, 5, D)
            sens_t = proj_sensor[:, t]    # (B, 5, D)

            query = skel_t.reshape(B * 5, 1, self.feature_dim)
            key = sens_t.reshape(B * 5, 1, self.feature_dim)
            value = sens_t.reshape(B * 5, 1, self.feature_dim)

            attn_output, _ = self.multihead_attn(query, key, value)
            attn_output = self.layer_norm1(attn_output + query)
            ffn_output = self.layer_norm2(self.ffn(attn_output) + attn_output)
            fused_t = ffn_output.reshape(B, 5, self.feature_dim)
            fused_list.append(fused_t)

        fused_5pts = torch.stack(fused_list, dim=1)  # (B, T, 5, D)

        return skel_proj, sens_proj, fused_5pts

    def forward(self, skeleton_features: torch.Tensor, sensor_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播：执行正向和反向多模态注意力融合。

        Args:
            skeleton_features: 骨骼关键点坐标 (B, T, 33, 3)
            sensor_features: 传感器数据 (B, T, 5, 6)

        Returns:
            fused_features: 正向融合特征 (B, T, 5, D)
            reversed_fused_features: 反向融合特征 (B, T, 5, D)
        """
        B, T, _, _ = skeleton_features.shape

        # 选取5个绑定关键点
        left_ankle = skeleton_features[:, :, 27, :]
        right_pocket = skeleton_features[:, :, 24, :]
        belt = (skeleton_features[:, :, 23, :] + skeleton_features[:, :, 24, :]) / 2
        neck = (skeleton_features[:, :, 11, :] + skeleton_features[:, :, 12, :]) / 2
        left_wrist = skeleton_features[:, :, 15, :]

        selected_joints = torch.stack([left_ankle, right_pocket, belt, neck, left_wrist], dim=2)  # (B, T, 5, 3)

        proj_skeleton = self.skeleton_proj(selected_joints)  # (B, T, 5, D)
        proj_sensor = self.sensor_proj(sensor_features)      # (B, T, 5, D)

        fused = []
        reversed_fused = []

        for t in range(T):
            skel_t = proj_skeleton[:, t]  # (B, 5, D)
            sens_t = proj_sensor[:, t]    # (B, 5, D)

            # 正向注意力
            query = skel_t.reshape(B * 5, 1, self.feature_dim)
            key = sens_t.reshape(B * 5, 1, self.feature_dim)
            value = sens_t.reshape(B * 5, 1, self.feature_dim)

            attn_output, _ = self.multihead_attn(query, key, value)
            attn_output = self.layer_norm1(attn_output + query)
            ffn_output = self.layer_norm2(self.ffn(attn_output) + attn_output)

            fused_t = ffn_output.reshape(B, 5, self.feature_dim)
            fused.append(fused_t)

            # 反向注意力
            rev_query = sens_t.reshape(B * 5, 1, self.feature_dim)
            rev_key = skel_t.reshape(B * 5, 1, self.feature_dim)
            rev_value = skel_t.reshape(B * 5, 1, self.feature_dim)

            rev_output, _ = self.reverse_attn(rev_query, rev_key, rev_value)
            rev_output = self.rev_layer_norm1(rev_output + rev_query)
            rev_ffn_output = self.rev_layer_norm2(self.rev_ffn(rev_output) + rev_output)

            reversed_fused_t = rev_ffn_output.reshape(B, 5, self.feature_dim)
            reversed_fused.append(reversed_fused_t)

        fused_features = torch.stack(fused, dim=1)                 # (B, T, 5, D)
        reversed_fused_features = torch.stack(reversed_fused, dim=1)  # (B, T, 5, D)

        return fused_features, reversed_fused_features


def prepare_stgcn_input(fused_features: torch.Tensor,
                        reversed_fused_features: torch.Tensor,
                        skeleton_features: torch.Tensor,
                        sensor_features: torch.Tensor,
                        skeleton_proj: nn.Linear,
                        sensor_proj: nn.Linear) -> torch.Tensor:
    """
    构建 ST-GCN 输入：融合骨骼关键点特征和传感器特征。

    Args:
        fused_features: 正向融合特征 (B, T, 5, D)
        reversed_fused_features: 反向融合特征 (B, T, 5, D)
        skeleton_features: 原始骨骼关键点 (B, T, 33, 3)
        sensor_features: 原始传感器数据 (B, T, 5, 6)
        skeleton_proj/sensor_proj: 投影层，将原始特征映射到D维

    Returns:
        stgcn_input: 拼接后的 ST-GCN 输入 (B, T, 38, D)
    """

    B, T, _, _ = skeleton_features.shape
    D = fused_features.shape[-1]

    projected_skeleton = skeleton_proj(skeleton_features)  # (B, T, 33, D)
    full_skeleton = projected_skeleton.clone()

    joint_indices = [27, 24, 23, 11, 15]
    for i, j in enumerate(joint_indices):
        full_skeleton[:, :, j, :] = fused_features[:, :, i, :]

    projected_sensors = sensor_proj(sensor_features)  # (B, T, 5, D)
    enriched_sensors = projected_sensors + reversed_fused_features  # (B, T, 5, D)

    stgcn_input = torch.cat([full_skeleton, enriched_sensors], dim=2)  # (B, T, 38, D)
    
    return stgcn_input

