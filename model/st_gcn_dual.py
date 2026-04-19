import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

from project.model.dual_crossmodal_attention import MultiModalAttention, sliding_window, prepare_stgcn_input

'''
1，统一融合打分，为分别模态的特征打分
'''


# ------------------ 构建静态邻接边 ------------------
def build_edge_index(num_joints=33, num_sensors=5):
    """
    构建静态邻接边索引，包含人体骨架关节点和传感器节点。

    输出：
        edge_index: torch.LongTensor, 形状 [2, num_edges]
    """
    edges = []

    # 骨骼连接定义（对称）
    skeleton_edges = [
        (0, 1), (1, 2), (2, 3), (3, 7),
        (0, 4), (4, 5), (5, 6), (6, 8),
        (9, 10), (11, 12),
        (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
        (25, 27), (27, 29), (29, 31),
        (26, 28), (28, 30), (30, 32),
        (27, 31), (28, 32),
        (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
        (12, 14), (14, 16), (16, 18), (16, 20), (16, 22)
    ]

    for i, j in skeleton_edges:
        edges.append((i, j))
        edges.append((j, i))

    # 传感器与骨骼节点连接
    sensor_base = num_joints
    sensor_to_joint = {0: 27, 1: 24, 2: 23, 3: 11, 4: 15}

    for s_idx, j_idx in sensor_to_joint.items():
        sensor_node = sensor_base + s_idx
        edges.append((sensor_node, j_idx))
        edges.append((j_idx, sensor_node))

    # 自连接
    total_nodes = num_joints + num_sensors
    for i in range(total_nodes):
        edges.append((i, i))

    edge_index = torch.tensor(edges, dtype=torch.long).t()
    return edge_index


# ------------------ 动态图卷积 ------------------
class DynamicGraphConv(nn.Module):
    """
    动态图卷积层：计算基于特征的动态邻接矩阵并聚合邻居特征。

    输入： x (B, C_in, N, T)
    输出： (B, C_out, N, T)
    """

    def __init__(self, in_channels, out_channels, num_nodes=38, edge_index=None):
        super(DynamicGraphConv, self).__init__()

        self.proj = nn.Linear(in_channels, out_channels)  # 可学习的W
        self.attn_vector = nn.Parameter(torch.randn(out_channels * 2))  # 可学习的a

        self.register_buffer('mask', torch.zeros(num_nodes, num_nodes))
        if edge_index is not None:
            src, dst = edge_index
            self.mask[src, dst] = 1

        self.scale = out_channels ** 0.5  # 缩放因子τ

    def forward(self, x):
        B, C, N, T = x.shape
        x_out = torch.zeros(B, self.proj.out_features, N, T, device=x.device)

        # (B, T, N, C)
        h = self.proj(x.permute(0, 3, 2, 1))

        for t in range(T):
            h_t = h[:, t]  # (B, N, C_out)

            # 构造拼接特征 (B, N, N, 2C)
            h_i = h_t.unsqueeze(2).expand(-1, -1, N, -1)
            h_j = h_t.unsqueeze(1).expand(-1, N, -1, -1)
            h_pair = torch.cat([h_i, h_j], dim=-1)

            # 注意力分数 (B, N, N)
            e = torch.einsum('bijh,h->bij', h_pair, self.attn_vector)
            e = F.leaky_relu(e, negative_slope=0.2)

            # 掩码无效边
            mask = self.mask.unsqueeze(0).to(x.device)
            e = e.masked_fill(mask == 0, float('-inf'))

            alpha = F.softmax(e / self.scale, dim=-1)

            # 邻居聚合 (B, N, C_out)
            agg = torch.bmm(alpha, h_t)

            x_out[:, :, :, t] = agg.permute(0, 2, 1)

        return x_out


# ------------------ 时间卷积 ------------------
class TemporalConv(nn.Module):
    """
    时间卷积模块：对时间维度提取特征。

    输入输出： (B, C, N, T) → (B, C, N, T)
    """

    def __init__(self, channels, kernel_size=9):
        super(TemporalConv, self).__init__()
        pad = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(channels, channels, (kernel_size, 1), padding=(pad, 0))
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        return self.bn(self.conv(x))


# ------------------ ST-GCN Block ------------------
class STGCNBlock(nn.Module):
    """
    ST-GCN基础块：动态图卷积 + 时间卷积 + 残差。

    输入： (B, C_in, N, T)
    输出： (B, C_out, N, T)
    """

    def __init__(self, in_channels, out_channels, num_nodes=38, edge_index=None, dropout=0.1):
        super(STGCNBlock, self).__init__()

        self.gcn = DynamicGraphConv(in_channels, out_channels, num_nodes=num_nodes, edge_index=edge_index)
        self.bn = nn.BatchNorm2d(out_channels)
        self.tcn = TemporalConv(out_channels)

        self.residual = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        res = self.residual(x)
        x = self.gcn(x)
        x = self.bn(x)
        x = self.tcn(x)
        x = x + res
        x = self.relu(x)
        x = self.dropout(x)
        return x


# ------------------ ST-GCN 网络 ------------------
class STGCN(nn.Module):
    """
    多层堆叠ST-GCN网络。

    输入： (B, C_in, N, T)
    输出： (B, num_classes)
    """

    def __init__(self, in_channels, hidden_channels: List[int], num_classes, num_nodes=38, edge_index=None):
        super(STGCN, self).__init__()

        layers = []
        channels = in_channels

        for hc in hidden_channels:
            layers.append(STGCNBlock(channels, hc, num_nodes=num_nodes, edge_index=edge_index))
            channels = hc

        self.blocks = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))  # x: (B, C, 1, 1)二维自适应平均池化，对最后两个维度 (N, T) 做全局平均
        self.fc = nn.Linear(channels, num_classes)

    def forward(self, x):
        x = self.blocks(x)  # (B, C, N, T)->(2, 64, 5, 10)->(2, 128, 5, 10)...
        x = self.pool(x)  # (2, 128, 1, 1)
        x = x.view(x.size(0), -1)  # -> (B, C)->(2, 128)
        x = self.fc(x)  # -> (B, num_classes)->(2, 2)
        return x

# # ------------------ 跌倒检测模型 ------------------
# class FallPredictor(nn.Module):
#     """
#     跌倒检测器：多模态融合 + ST-GCN。

#     输入：
#         skeleton_data: (B, T, 33, 3)
#         sensor_data: (B, T, 5, 6)

#     输出：
#         logits: (B, num_classes)
#     """

#     def __init__(self, feature_dim=64, num_classes=2, hidden_channels=[64, 128, 256], window_size=30, stride=15):
#         super(FallPredictor, self).__init__()

#         self.window_size = window_size
#         self.stride = stride

#         # 多模态注意力模块，包含两个投影层
#         self.attention = MultiModalAttention(feature_dim=feature_dim)

#         # 图结构定义
#         edge_index = build_edge_index(num_joints=33, num_sensors=5)

#         # ST-GCN 网络
#         self.stgcn = STGCN(
#             in_channels=feature_dim,
#             hidden_channels=hidden_channels,
#             num_classes=num_classes,
#             num_nodes=38,
#             edge_index=edge_index
#         )

#     def forward(self, skeleton_data, sensor_data):
#         """
#         参数:
#             skeleton_data: (B, T, 33, 3)
#             sensor_data:   (B, T, 5, 6)
#         返回:
#             logits: (B, num_classes)
#         """
#         B, T, _, _ = skeleton_data.shape

#         # 滑动窗口分段
#         skeleton_windows = sliding_window(skeleton_data, self.window_size, self.stride)  # (B*num_win, W, 33, 3)
#         sensor_windows = sliding_window(sensor_data, self.window_size, self.stride)      # (B*num_win, W, 5, 6)

#         # 多模态融合
#         fused, reversed_fused = self.attention(skeleton_windows, sensor_windows)  # (B*num_win, W, 33/5, D)

#         # 构建 ST-GCN 输入: (B*num_win, T, 38, D)
#         stgcn_input = prepare_stgcn_input(
#             fused,
#             reversed_fused,
#             skeleton_windows,
#             sensor_windows,
#             skeleton_proj=self.attention.skeleton_proj,
#             sensor_proj=self.attention.sensor_proj
#         )

#         # 调整为 ST-GCN 输入格式: (B*num_win, D, N, T)
#         stgcn_input = stgcn_input.permute(0, 3, 2, 1)

#         # ST-GCN 前向传播
#         out = self.stgcn(stgcn_input)  # (B*num_win, num_classes)

#         # 平均融合所有窗口输出: (B, num_classes)
#         num_windows = (T - self.window_size) // self.stride + 1
#         out = out.view(B, num_windows, -1).mean(dim=1)

#         return out


# # ------------------ 主函数测试 ------------------

# if __name__ == "__main__":
#     # 创建随机骨骼和传感器数据
#     batch_size = 2
#     seq_len = 60

#     skeleton_data = torch.randn(batch_size, seq_len, 33, 3)
#     sensor_data = torch.randn(batch_size, seq_len, 5, 6)

#     model = FallPredictor(feature_dim=64, num_classes=2)

#     with torch.no_grad():  # 关闭梯度计算，不做反向传播
#         outputs = model(skeleton_data, sensor_data)
#         print("模型输出 logits:", outputs)
#         print("输出形状:", outputs.shape)  # 应该是 (batch_size, num_classes)

#         # 预测类别,softmax
# predicted_classes = outputs.argmax(dim=1)
# print(predicted_classes)  # tensor([0, 1]) 表示第一个是非跌倒，第二个是跌倒
# probs = torch.softmax(outputs, dim=1)
# print(probs)  # 每一行加起来等于1，代表属于各类别的概率
