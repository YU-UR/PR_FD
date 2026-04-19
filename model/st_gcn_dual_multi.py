import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

from project.model.dual_crossmodal_attention import MultiModalAttention, sliding_window, prepare_stgcn_input
'''
2，分别模态打分，为骨架-骨架，传感器-传感器，跨模态分别打分
eij=a1^T [Wh_i(skel) || Wh_j(skel)]+a2^T [Wh_i(skel) || Wh_j(sens)]+a3^T [Wh_i(sens) || Wh_j(sens)]
g1+g2+g3=1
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


class DynamicGraphConv(nn.Module):
    """
    多模态融合打分的动态图卷积。
    输入： x (B, C_in, N, T)
    输出： (B, C_out, N, T)
    """
    def __init__(self, in_channels, out_channels, num_nodes=38, edge_index=None, num_joints=33):
        super(DynamicGraphConv, self).__init__()

        self.proj = nn.Linear(in_channels, out_channels)  # 节点特征映射
        # 分别的打分向量
        self.attn_skel = nn.Parameter(torch.randn(out_channels * 2))   # 骨架-骨架
        self.attn_sens = nn.Parameter(torch.randn(out_channels * 2))   # 传感器-传感器
        self.attn_cross = nn.Parameter(torch.randn(out_channels * 2))  # 跨模态

        # 门控系数（可学习标量，归一化后决定融合比例）
        self.gating = nn.Parameter(torch.ones(3))

        self.register_buffer('mask', torch.zeros(num_nodes, num_nodes))
        if edge_index is not None:
            src, dst = edge_index
            self.mask[src, dst] = 1

        self.scale = out_channels ** 0.5
        self.num_joints = num_joints
        self.num_sensors = num_nodes - num_joints

    def forward(self, x):
        B, C, N, T = x.shape
        x_out = torch.zeros(B, self.proj.out_features, N, T, device=x.device)

        # (B, T, N, C_out)
        h = self.proj(x.permute(0, 3, 2, 1))

        # 归一化门控
        g = F.softmax(self.gating, dim=0)  # [g_skel, g_cross, g_sens]

        for t in range(T):
            h_t = h[:, t]  # (B, N, C_out)

            # i, j 扩展 (B, N, N, C_out)
            h_i = h_t.unsqueeze(2).expand(-1, -1, N, -1)
            h_j = h_t.unsqueeze(1).expand(-1, N, -1, -1)
            h_pair = torch.cat([h_i, h_j], dim=-1)

            # 各类注意力打分
            e_skel = torch.einsum('bijh,h->bij', h_pair, self.attn_skel)
            e_sens = torch.einsum('bijh,h->bij', h_pair, self.attn_sens)
            e_cross = torch.einsum('bijh,h->bij', h_pair, self.attn_cross)

            # 构造 mask：区分骨架-骨架、传感器-传感器、跨模态
            node_idx = torch.arange(N, device=x.device)
            skel_mask = (node_idx[None,:] < self.num_joints) & (node_idx[:,None] < self.num_joints)
            sens_mask = (node_idx[None,:] >= self.num_joints) & (node_idx[:,None] >= self.num_joints)
            cross_mask = ~(skel_mask | sens_mask)

            # 初始化 e
            e = torch.zeros_like(e_skel)
            e = e + g[0] * e_skel * skel_mask.float()   # 骨架-骨架
            e = e + g[1] * e_cross * cross_mask.float() # 跨模态
            e = e + g[2] * e_sens * sens_mask.float()   # 传感器-传感器

            # 非线性激活
            e = F.leaky_relu(e, negative_slope=0.2)

            # 掩码无效边
            mask = self.mask.unsqueeze(0).to(x.device)
            e = e.masked_fill(mask == 0, float('-inf'))

            # softmax 注意力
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
        x = self.pool(x)   # (2, 128, 1, 1)
        x = x.view(x.size(0), -1)  # -> (B, C)->(2, 128)
        # x = self.global_dropout(x)  # MODIFICATION: 在进入 fc 之前做 dropout
        x = self.fc(x)             # -> (B, num_classes)->(2, 2)
        return x

