import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
'''
4.相较于st_gcn_dynamic.py仅在最后一层关闭跨模态注意力，不够灵活,
此脚本，增强的多模态ST-GCN网络，支持灵活的分层跨模态注意力配置。

# 使用不同的跨模态策略
model_adaptive = EnhancedSTGCN(
    in_channels=D,
    hidden_channels=[64, 128, 128, 256],
    num_classes=num_classes,
    cross_modal_config='adaptive'  # 渐进式减少
)

# 自定义每层配置
custom_config = [
    {'use_cross_modal': True, 'num_heads': 8, 'reduction_factor': 1.0},   # 第1层：完整
    {'use_cross_modal': True, 'num_heads': 4, 'reduction_factor': 0.75},  # 第2层：减少
    {'use_cross_modal': True, 'num_heads': 2, 'reduction_factor': 0.5},   # 第3层：进一步减少
    {'use_cross_modal': False}                                            # 第4层：关闭
]

model_custom = EnhancedSTGCN(
    in_channels=D,
    hidden_channels=[64, 128, 128, 256],
    num_classes=num_classes,
    cross_modal_config=custom_config
)
'''


# ------------------ 构建静态邻接边和绑定关系 ------------------
def build_edge_index_and_binding(num_joints=33, num_sensors=5):
    """
    构建静态邻接边索引和绑定关系矩阵。

    返回：
        edge_index: torch.LongTensor, 形状 [2, num_edges]
        binding_matrix: torch.FloatTensor, 形状 [num_joints, num_sensors]
        skeleton_adj: torch.FloatTensor, 形状 [num_joints, num_joints]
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

    # 构建骨架邻接矩阵
    skeleton_adj = torch.zeros(num_joints, num_joints)
    for i, j in skeleton_edges:
        skeleton_adj[i, j] = 1
        skeleton_adj[j, i] = 1
        edges.append((i, j))
        edges.append((j, i))

    # 添加自连接
    for i in range(num_joints):
        skeleton_adj[i, i] = 1

    # 传感器与骨骼节点绑定关系
    sensor_base = num_joints
    sensor_to_joint = {0: 27, 1: 24, 2: 23, 3: 11, 4: 15}

    # 构建绑定矩阵
    binding_matrix = torch.zeros(num_joints, num_sensors)
    epsilon = 0.01
    binding_matrix.fill_(epsilon)  # 非绑定关系的小值

    for s_idx, j_idx in sensor_to_joint.items():
        binding_matrix[j_idx, s_idx] = 1.0  # 绑定关系
        sensor_node = sensor_base + s_idx
        edges.append((sensor_node, j_idx))
        edges.append((j_idx, sensor_node))

    # 传感器间的连接（可选：全连接或k近邻）
    for i in range(num_sensors):
        for j in range(num_sensors):
            if i != j:
                edges.append((sensor_base + i, sensor_base + j))

    # 自连接
    total_nodes = num_joints + num_sensors
    for i in range(total_nodes):
        edges.append((i, i))

    edge_index = torch.tensor(edges, dtype=torch.long).t()
    return edge_index, binding_matrix, skeleton_adj


# ------------------ 跨模态注意力模块 ------------------
class CrossModalAttention(nn.Module):
    """
    跨模态注意力机制，计算关键点和传感器之间的交互。
    """

    def __init__(self, d_model, num_heads=4):
        super(CrossModalAttention, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads

        # K->S attention
        self.W_q_ks = nn.Linear(d_model, d_model)
        self.W_k_ks = nn.Linear(d_model, d_model)
        self.W_v_ks = nn.Linear(d_model, d_model)

        # S->K attention
        self.W_q_sk = nn.Linear(d_model, d_model)
        self.W_k_sk = nn.Linear(d_model, d_model)
        self.W_v_sk = nn.Linear(d_model, d_model)

        self.scale = d_model ** 0.5

    def forward(self, h_keypoints, h_sensors):
        """
        h_keypoints: (B, T, 33, D)
        h_sensors: (B, T, 5, D)
        """
        B, T, N_k, D = h_keypoints.shape
        _, _, N_s, _ = h_sensors.shape

        # Reshape for batch processing
        h_k = h_keypoints.reshape(B * T, N_k, D)
        h_s = h_sensors.reshape(B * T, N_s, D)

        # K->S attention
        Q_ks = self.W_q_ks(h_k)  # (B*T, 33, D)
        K_ks = self.W_k_ks(h_s)  # (B*T, 5, D)
        V_ks = self.W_v_ks(h_s)  # (B*T, 5, D)

        attn_ks = torch.bmm(Q_ks, K_ks.transpose(1, 2)) / self.scale  # (B*T, 33, 5)
        attn_ks = F.softmax(attn_ks, dim=-1)
        out_ks = torch.bmm(attn_ks, V_ks)  # (B*T, 33, D)

        # S->K attention
        Q_sk = self.W_q_sk(h_s)  # (B*T, 5, D)
        K_sk = self.W_k_sk(h_k)  # (B*T, 33, D)
        V_sk = self.W_v_sk(h_k)  # (B*T, 33, D)

        attn_sk = torch.bmm(Q_sk, K_sk.transpose(1, 2)) / self.scale  # (B*T, 5, 33)
        attn_sk = F.softmax(attn_sk, dim=-1)
        out_sk = torch.bmm(attn_sk, V_sk)  # (B*T, 5, D)

        # Reshape back
        out_ks = out_ks.reshape(B, T, N_k, D)
        out_sk = out_sk.reshape(B, T, N_s, D)

        return out_ks, out_sk


# ------------------ 动态多模态图卷积 ------------------
class DynamicMultiModalGraphConv(nn.Module):
    """
    动态多模态图卷积层：区分关键点和传感器，计算动态邻接矩阵。
    """

    def __init__(self, in_channels, out_channels, num_joints=33, num_sensors=5,
                 edge_index=None, binding_matrix=None, skeleton_adj=None):
        super(DynamicMultiModalGraphConv, self).__init__()

        self.num_joints = num_joints
        self.num_sensors = num_sensors
        self.num_nodes = num_joints + num_sensors

        # 特征投影
        self.proj = nn.Linear(in_channels, out_channels)

        # 关键点间连接权重计算
        self.W_kk = nn.Linear(2 * out_channels, 1)

        # 跨模态连接权重计算
        self.W_k2s = nn.Linear(out_channels, out_channels)
        self.W_s2k = nn.Linear(out_channels, out_channels)

        # 传感器间连接权重计算
        self.W_ss = nn.Linear(3 * out_channels, 64)
        self.w_ss = nn.Linear(64, 1)

        # 先验权重系数
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(1.0))

        # 注册先验矩阵
        if skeleton_adj is not None:
            self.register_buffer('skeleton_adj', skeleton_adj)
        else:
            self.register_buffer('skeleton_adj', torch.zeros(num_joints, num_joints))

        if binding_matrix is not None:
            self.register_buffer('binding_matrix', binding_matrix)
        else:
            self.register_buffer('binding_matrix', torch.ones(num_joints, num_sensors) * 0.01)

        # 邻接掩码
        self.register_buffer('mask', torch.zeros(self.num_nodes, self.num_nodes))
        if edge_index is not None:
            src, dst = edge_index
            self.mask[src, dst] = 1

        self.scale = out_channels ** 0.5

        # 时空门控
        self.temporal_gate = nn.GRU(out_channels, out_channels // 2, batch_first=True)
        self.gate_mlp = nn.Sequential(
            nn.Linear(out_channels+out_channels//2, 128),
            nn.ReLU(),
            nn.Linear(128, self.num_nodes * self.num_nodes),
            nn.Sigmoid()
        )

        # 可学习的残差邻接矩阵
        self.A_learned = nn.Parameter(torch.randn(self.num_nodes, self.num_nodes) * 0.01)

    def compute_kk_edges(self, h_keypoints):
        """计算关键点间的边权重"""
        B, N, D = h_keypoints.shape

        # 构造配对特征
        h_i = h_keypoints.unsqueeze(2).expand(-1, -1, N, -1)
        h_j = h_keypoints.unsqueeze(1).expand(-1, N, -1, -1)
        h_pair = torch.cat([h_i, h_j], dim=-1)  # (B, N, N, 2D)

        # 计算边权重
        e = self.W_kk(h_pair).squeeze(-1)  # (B, N, N)
        e = e + self.alpha * self.skeleton_adj.unsqueeze(0)

        return torch.sigmoid(e)

    def compute_ks_edges(self, h_keypoints, h_sensors):
        """计算关键点到传感器的边权重"""
        B = h_keypoints.shape[0]

        # Query-Key attention
        Q = self.W_k2s(h_keypoints)  # (B, 33, D)
        K = self.W_s2k(h_sensors)  # (B, 5, D)

        scores = torch.bmm(Q, K.transpose(1, 2)) / self.scale  # (B, 33, 5)
        scores = scores + self.beta * self.binding_matrix.unsqueeze(0)

        return F.softmax(scores, dim=-1)

    def compute_ss_edges(self, h_sensors):
        """计算传感器间的边权重"""
        B, N, D = h_sensors.shape

        h_i = h_sensors.unsqueeze(2).expand(-1, -1, N, -1)
        h_j = h_sensors.unsqueeze(1).expand(-1, N, -1, -1)
        h_diff = torch.abs(h_i - h_j)
        h_pair = torch.cat([h_i, h_j, h_diff], dim=-1)  # (B, N, N, 3D)

        e = self.W_ss(h_pair)
        e = torch.tanh(e)
        e = self.w_ss(e).squeeze(-1)

        return F.relu(e)

    def build_dynamic_adj(self, h, prev_h=None):
        """构建完整的动态邻接矩阵"""
        B = h.shape[0]

        # 分离关键点和传感器特征
        h_keypoints = h[:, :self.num_joints]  # (B, 33, D)
        h_sensors = h[:, self.num_joints:]  # (B, 5, D)

        # 初始化邻接矩阵
        A = torch.zeros(B, self.num_nodes, self.num_nodes, device=h.device)

        # 计算各部分边权重
        A_kk = self.compute_kk_edges(h_keypoints)
        A_ks = self.compute_ks_edges(h_keypoints, h_sensors)
        A_sk = A_ks.transpose(1, 2)
        A_ss = self.compute_ss_edges(h_sensors)

        # 组装完整邻接矩阵
        A[:, :self.num_joints, :self.num_joints] = A_kk
        A[:, :self.num_joints, self.num_joints:] = A_ks
        A[:, self.num_joints:, :self.num_joints] = A_sk
        A[:, self.num_joints:, self.num_joints:] = A_ss

        # 时空门控调制
        if prev_h is not None:
            # 计算时序特征
            h_avg = h.mean(dim=1)  # (B, D)
            prev_h_avg = prev_h.mean(dim=1)  # (B, D)
            h_temporal = torch.cat([h_avg, prev_h_avg], dim=-1)  # (B, 2D)

            # 通过GRU处理
            h_gru, _ = self.temporal_gate(h_avg.unsqueeze(1))  # (B, 1, D/2)
            h_gru = h_gru.squeeze(1)  # (B, D/2)

            # 生成门控矩阵
            gate = self.gate_mlp(torch.cat([h_avg, h_gru], dim=-1))  # (B, N*N)
            gate = gate.view(B, self.num_nodes, self.num_nodes)

            # 应用门控
            A = A * gate

        # 添加可学习的残差连接
        A = A + self.A_learned.unsqueeze(0)

        # 应用掩码
        mask = self.mask.unsqueeze(0)
        A = A.masked_fill(mask == 0, 0)

        # 归一化
        A = F.softmax(A, dim=-1)

        return A

    def forward(self, x, x_prev=None):
        """
        x: (B, C_in, N, T)
        x_prev: Optional[(B, C_in, N)] 前一时刻的特征
        """
        B, C, N, T = x.shape
        x_out = torch.zeros(B, self.proj.out_features, N, T, device=x.device)

        # 投影特征
        h = self.proj(x.permute(0, 3, 2, 1))  # (B, T, N, C_out)

        for t in range(T):
            h_t = h[:, t]  # (B, N, C_out)

            # 获取前一时刻特征（如果有）
            if t > 0:
                prev_h_t = h[:, t - 1]
            elif x_prev is not None:
                prev_h_t = self.proj(x_prev.permute(0, 2, 1))  # (B, N, C_out)
            else:
                prev_h_t = None

            # 构建动态邻接矩阵
            A_t = self.build_dynamic_adj(h_t, prev_h_t)

            # 图卷积聚合
            h_agg = torch.bmm(A_t, h_t)  # (B, N, C_out)

            x_out[:, :, :, t] = h_agg.permute(0, 2, 1)

        return x_out


# ------------------ 增强的ST-GCN Block ------------------
# class EnhancedSTGCNBlock(nn.Module):
#     """
#     增强的ST-GCN块：动态多模态图卷积 + 跨模态注意力 + 时间卷积。
#     """
#
#     def __init__(self, in_channels, out_channels, num_joints=33, num_sensors=5,
#                  edge_index=None, binding_matrix=None, skeleton_adj=None,
#                  dropout=0.1, use_cross_modal=True):
#         super(EnhancedSTGCNBlock, self).__init__()
#
#         self.num_joints = num_joints
#         self.num_sensors = num_sensors
#         self.use_cross_modal = use_cross_modal
#
#         # 动态多模态图卷积
#         self.gcn = DynamicMultiModalGraphConv(
#             in_channels, out_channels,
#             num_joints=num_joints,
#             num_sensors=num_sensors,
#             edge_index=edge_index,
#             binding_matrix=binding_matrix,
#             skeleton_adj=skeleton_adj
#         )
#
#         self.bn1 = nn.BatchNorm2d(out_channels)
#
#         # 跨模态注意力
#         if use_cross_modal:
#             self.cross_modal = CrossModalAttention(out_channels)
#             self.gamma = nn.Parameter(torch.tensor(0.1))
#
#         # 时间卷积
#         self.tcn = TemporalConv(out_channels)
#         self.bn2 = nn.BatchNorm2d(out_channels)
#
#         # 残差连接
#         self.residual = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
#
#         self.relu = nn.ReLU()
#         self.dropout = nn.Dropout(dropout)
#
#     def forward(self, x):
#         """
#         x: (B, C, N, T)
#         """
#         res = self.residual(x)
#
#         # 动态图卷积
#         x = self.gcn(x)
#         x = self.bn1(x)
#
#         # 跨模态注意力（可选）
#         if self.use_cross_modal:
#             B, C, N, T = x.shape
#             x_perm = x.permute(0, 3, 2, 1)  # (B, T, N, C)
#
#             # 分离关键点和传感器
#             x_keypoints = x_perm[:, :, :self.num_joints]  # (B, T, 33, C)
#             x_sensors = x_perm[:, :, self.num_joints:]  # (B, T, 5, C)
#
#             # 计算跨模态注意力
#             attn_ks, attn_sk = self.cross_modal(x_keypoints, x_sensors)
#
#             # 融合注意力结果
#             x_keypoints = x_keypoints + self.gamma * attn_ks
#             x_sensors = x_sensors + self.gamma * attn_sk
#
#             # 重新组合
#             x_combined = torch.cat([x_keypoints, x_sensors], dim=2)  # (B, T, N, C)
#             x = x_combined.permute(0, 3, 2, 1)  # (B, C, N, T)
#
#         # 时间卷积
#         x = self.tcn(x)
#         x = self.bn2(x)
#
#         # 残差连接
#         x = x + res
#         x = self.relu(x)
#         x = self.dropout(x)
#
#         return x

class EnhancedSTGCNBlock(nn.Module):
    """
    增强的ST-GCN块，支持灵活的跨模态配置。
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 num_joints=33,
                 num_sensors=5,
                 edge_index=None,
                 binding_matrix=None,
                 skeleton_adj=None,
                 dropout=0.1,
                 cross_modal_config=None):
        super(EnhancedSTGCNBlock, self).__init__()

        self.num_joints = num_joints
        self.num_sensors = num_sensors

        # 解析跨模态配置
        if cross_modal_config is None:
            cross_modal_config = {'use_cross_modal': True}

        self.use_cross_modal = cross_modal_config.get('use_cross_modal', True)
        self.reduction_factor = cross_modal_config.get('reduction_factor', 1.0)

        # 动态多模态图卷积
        self.gcn = DynamicMultiModalGraphConv(
            in_channels, out_channels,
            num_joints=num_joints,
            num_sensors=num_sensors,
            edge_index=edge_index,
            binding_matrix=binding_matrix,
            skeleton_adj=skeleton_adj
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        # 跨模态注意力（根据配置创建）
        if self.use_cross_modal:
            num_heads = cross_modal_config.get('num_heads', 4)
            self.cross_modal = AdaptiveCrossModalAttention(
                out_channels,
                num_heads=num_heads,
                reduction_factor=self.reduction_factor
            )
            self.gamma = nn.Parameter(torch.tensor(0.1 * self.reduction_factor))

        # 时间卷积
        self.tcn = TemporalConv(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 残差连接
        self.residual = nn.Conv2d(in_channels, out_channels, 1) \
            if in_channels != out_channels else nn.Identity()

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        res = self.residual(x)

        # 动态图卷积
        x = self.gcn(x)
        x = self.bn1(x)

        # 跨模态注意力（可选且可调节）
        if self.use_cross_modal:
            x = self._apply_cross_modal_attention(x)

        # 时间卷积
        x = self.tcn(x)
        x = self.bn2(x)

        # 残差连接
        x = x + res
        x = self.relu(x)
        x = self.dropout(x)

        return x

    def _apply_cross_modal_attention(self, x):
        """应用跨模态注意力"""
        B, C, N, T = x.shape
        x_perm = x.permute(0, 3, 2, 1)  # (B, T, N, C)

        # 分离关键点和传感器
        x_keypoints = x_perm[:, :, :self.num_joints]
        x_sensors = x_perm[:, :, self.num_joints:]

        # 计算跨模态注意力
        attn_ks, attn_sk = self.cross_modal(x_keypoints, x_sensors)

        # 根据reduction_factor调节融合强度
        x_keypoints = x_keypoints + self.gamma * attn_ks
        x_sensors = x_sensors + self.gamma * attn_sk

        # 重新组合
        x_combined = torch.cat([x_keypoints, x_sensors], dim=2)
        return x_combined.permute(0, 3, 2, 1)


class AdaptiveCrossModalAttention(nn.Module):
    """
    自适应跨模态注意力模块，支持动态调节。
    """

    def __init__(self, d_model, num_heads=4, reduction_factor=1.0):
        super(AdaptiveCrossModalAttention, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.reduction_factor = reduction_factor

        # 根据reduction_factor调整内部维度
        hidden_dim = int(d_model * reduction_factor)

        # K->S attention
        self.W_q_ks = nn.Linear(d_model, hidden_dim)
        self.W_k_ks = nn.Linear(d_model, hidden_dim)
        self.W_v_ks = nn.Linear(d_model, hidden_dim)
        self.W_o_ks = nn.Linear(hidden_dim, d_model)

        # S->K attention
        self.W_q_sk = nn.Linear(d_model, hidden_dim)
        self.W_k_sk = nn.Linear(d_model, hidden_dim)
        self.W_v_sk = nn.Linear(d_model, hidden_dim)
        self.W_o_sk = nn.Linear(hidden_dim, d_model)

        self.scale = hidden_dim ** 0.5

        # 可学习的门控机制
        self.gate_ks = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        self.gate_sk = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )

    def forward(self, h_keypoints, h_sensors):
        """
        支持门控的跨模态注意力计算。
        """
        B, T, N_k, D = h_keypoints.shape
        _, _, N_s, _ = h_sensors.shape

        # Reshape for batch processing
        h_k = h_keypoints.reshape(B * T, N_k, D)
        h_s = h_sensors.reshape(B * T, N_s, D)

        # K->S attention
        Q_ks = self.W_q_ks(h_k)
        K_ks = self.W_k_ks(h_s)
        V_ks = self.W_v_ks(h_s)

        attn_ks = torch.bmm(Q_ks, K_ks.transpose(1, 2)) / self.scale
        attn_ks = F.softmax(attn_ks, dim=-1)
        out_ks = torch.bmm(attn_ks, V_ks)
        out_ks = self.W_o_ks(out_ks)

        # 应用门控
        h_k_avg = h_k.mean(dim=1, keepdim=True).expand_as(h_k)
        gate_input_ks = torch.cat([h_k, h_k_avg], dim=-1)
        gate_ks = self.gate_ks(gate_input_ks)
        out_ks = out_ks * gate_ks

        # S->K attention (类似处理)
        Q_sk = self.W_q_sk(h_s)
        K_sk = self.W_k_sk(h_k)
        V_sk = self.W_v_sk(h_k)

        attn_sk = torch.bmm(Q_sk, K_sk.transpose(1, 2)) / self.scale
        attn_sk = F.softmax(attn_sk, dim=-1)
        out_sk = torch.bmm(attn_sk, V_sk)
        out_sk = self.W_o_sk(out_sk)

        # 应用门控
        h_s_avg = h_s.mean(dim=1, keepdim=True).expand_as(h_s)
        gate_input_sk = torch.cat([h_s, h_s_avg], dim=-1)
        gate_sk = self.gate_sk(gate_input_sk)
        out_sk = out_sk * gate_sk

        # Reshape back
        out_ks = out_ks.reshape(B, T, N_k, D)
        out_sk = out_sk.reshape(B, T, N_s, D)

        return out_ks, out_sk


# ------------------ 时间卷积（保持不变） ------------------
class TemporalConv(nn.Module):
    """
    时间卷积模块：对时间维度提取特征。
    """

    def __init__(self, channels, kernel_size=9):
        super(TemporalConv, self).__init__()
        pad = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(channels, channels, (kernel_size, 1), padding=(pad, 0))
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        return self.bn(self.conv(x))


class EnhancedSTGCN(nn.Module):
    """
    增强的多模态ST-GCN网络，支持灵活的分层跨模态注意力配置。
    """

    def __init__(self,
                 in_channels,
                 hidden_channels: List[int],
                 num_classes,
                 num_joints=33,
                 num_sensors=5,
                 cross_modal_config='adaptive'):  # 新增配置参数
        super(EnhancedSTGCN, self).__init__()

        # 构建边索引和绑定关系
        edge_index, binding_matrix, skeleton_adj = build_edge_index_and_binding(
            num_joints, num_sensors
        )

        # 定义跨模态注意力策略
        self.cross_modal_strategy = self._get_cross_modal_strategy(
            len(hidden_channels),
            cross_modal_config
        )

        layers = []
        channels = in_channels

        for i, hc in enumerate(hidden_channels):
            # 根据策略决定当前层的跨模态配置
            cm_config = self.cross_modal_strategy[i]

            layers.append(
                EnhancedSTGCNBlock(
                    channels, hc,
                    num_joints=num_joints,
                    num_sensors=num_sensors,
                    edge_index=edge_index,
                    binding_matrix=binding_matrix,
                    skeleton_adj=skeleton_adj,
                    cross_modal_config=cm_config  # 传递详细配置
                )
            )
            channels = hc

        self.blocks = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(channels, num_classes)

    def _get_cross_modal_strategy(self, num_layers, config):
        """
        根据配置生成每层的跨模态注意力策略。

        config可以是：
        - 'full': 所有层都使用完整跨模态注意力
        - 'none': 不使用跨模态注意力
        - 'early': 仅前半层使用
        - 'adaptive': 渐进式减少
        - List[dict]: 每层的具体配置
        """
        if isinstance(config, list):
            return config

        strategies = []

        if config == 'full':
            for i in range(num_layers):
                strategies.append({
                    'use_cross_modal': True,
                    'num_heads': 4,
                    'reduction_factor': 1.0
                })

        elif config == 'none':
            for i in range(num_layers):
                strategies.append({'use_cross_modal': False})

        elif config == 'early':
            mid_point = num_layers // 2
            for i in range(num_layers):
                strategies.append({
                    'use_cross_modal': i < mid_point,
                    'num_heads': 4 if i < mid_point else 0,
                    'reduction_factor': 1.0
                })

        elif config == 'adaptive':
            # 渐进式减少跨模态交互
            for i in range(num_layers):
                if i < num_layers // 3:  # 前1/3层：完整跨模态
                    strategies.append({
                        'use_cross_modal': True,
                        'num_heads': 4,
                        'reduction_factor': 1.0
                    })
                elif i < 2 * num_layers // 3:  # 中间1/3层：减少的跨模态
                    strategies.append({
                        'use_cross_modal': True,
                        'num_heads': 2,
                        'reduction_factor': 0.5
                    })
                else:  # 后1/3层：关闭跨模态
                    strategies.append({
                        'use_cross_modal': False
                    })

        return strategies

    def forward(self, x):
        """
        x: (B, C_in, N, T) where N = num_joints + num_sensors = 38
        """
        x = self.blocks(x)  # (B, C, N, T)
        x = self.pool(x)  # (B, C, 1, 1)
        x = x.view(x.size(0), -1)  # (B, C)
        x = self.fc(x)  # (B, num_classes)
        return x
# ------------------ 增强的ST-GCN网络 ------------------
# class EnhancedSTGCN(nn.Module):
#     """
#     增强的多模态ST-GCN网络。
#     """
#
#     def __init__(self, in_channels, hidden_channels: List[int], num_classes,
#                  num_joints=33, num_sensors=5, use_cross_modal=True):
#         super(EnhancedSTGCN, self).__init__()
#
#         # 构建边索引和绑定关系
#         edge_index, binding_matrix, skeleton_adj = build_edge_index_and_binding(num_joints, num_sensors)
#
#         layers = []
#         channels = in_channels
#
#         for i, hc in enumerate(hidden_channels):
#             # 前几层使用跨模态注意力，后面层可选择性使用
#             use_cm = use_cross_modal if i < len(hidden_channels) - 1 else False
#
#             layers.append(
#                 EnhancedSTGCNBlock(
#                     channels, hc,
#                     num_joints=num_joints,
#                     num_sensors=num_sensors,
#                     edge_index=edge_index,
#                     binding_matrix=binding_matrix,
#                     skeleton_adj=skeleton_adj,
#                     use_cross_modal=use_cm
#                 )
#             )
#             channels = hc
#
#         self.blocks = nn.Sequential(*layers)
#         self.pool = nn.AdaptiveAvgPool2d((1, 1))
#         self.fc = nn.Linear(channels, num_classes)
#
#     def forward(self, x):
#         """
#         x: (B, C_in, N, T) where N = num_joints + num_sensors = 38
#         """
#         x = self.blocks(x)  # (B, C, N, T)
#         x = self.pool(x)  # (B, C, 1, 1)
#         x = x.view(x.size(0), -1)  # (B, C)
#         x = self.fc(x)  # (B, num_classes)
#         return x