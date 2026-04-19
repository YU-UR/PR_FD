import torch
import torch.nn as nn
from project.model.dual_crossmodal_attention import prepare_stgcn_input, sliding_window
from project.model.st_gcn_dual_multi_new import STGCN, build_edge_index

class FallPredictor(nn.Module):
    def __init__(self, attention, stgcn, modality='both'):
        super().__init__()
        self.attention = attention
        self.stgcn = stgcn
        self.modality = modality  # 'both', 'skeleton', 'sensor'
        
        # 为单一模态添加投影层和不同的图结构
        if modality == 'skeleton':
            self.skeleton_proj_single = nn.Linear(3, 64)
            # 创建骨架专用的图结构（只有33个节点）
            from project.model.st_gcn_dual_multi_new import build_skeleton_edge_index
            self.skeleton_edge_index = build_skeleton_edge_index()
            # 创建骨架专用的ST-GCN
            self.stgcn_skeleton = STGCN(
                in_channels=64,
                hidden_channels=[64, 64, 128, 128, 256, 256],
                num_classes=2,
                num_nodes=33,  # 只有骨架节点
                edge_index=self.skeleton_edge_index
            )
            
        elif modality == 'sensor':
            self.sensor_proj_single = nn.Linear(6, 64)
            # 创建传感器专用的图结构（只有5个节点）
            from project.model.st_gcn_dual_multi_new import build_sensor_edge_index
            self.sensor_edge_index = build_sensor_edge_index()
            # 创建传感器专用的ST-GCN
            self.stgcn_sensor = STGCN(
                in_channels=64,
                hidden_channels=[64, 64, 128, 128, 256, 256],
                num_classes=2,
                num_nodes=5,  # 只有传感器节点
                edge_index=self.sensor_edge_index
            )

    def forward(self, skeleton_data, sensor_data):
        if self.modality == 'skeleton':
            # 仅骨架输入: (B, T, 33, 3) -> (B, 64, 33, T)
            B, T, V, C = skeleton_data.shape
            # 先投影到特征空间
            skeleton_projected = self.skeleton_proj_single(skeleton_data)  # (B, T, 33, 64)
            stgcn_input = skeleton_projected.permute(0, 3, 2, 1)  # (B, 64, 33, T)
            # 使用骨架专用的ST-GCN
            out = self.stgcn_skeleton(stgcn_input)
            
        elif self.modality == 'sensor':
            # 仅传感器输入: (B, T, 5, 6) -> (B, 64, 5, T)
            B, T, V, C = sensor_data.shape
            # 先投影到特征空间
            sensor_projected = self.sensor_proj_single(sensor_data)  # (B, T, 5, 64)
            stgcn_input = sensor_projected.permute(0, 3, 2, 1)  # (B, 64, 5, T)
            # 使用传感器专用的ST-GCN
            out = self.stgcn_sensor(stgcn_input)
            
        elif self.modality == 'both':
            # 双模态融合（使用原始的38节点ST-GCN）
            fused, reversed_fused = self.attention(skeleton_data, sensor_data)
            stgcn_input = prepare_stgcn_input(
                fused,
                reversed_fused,
                skeleton_data,
                sensor_data,
                skeleton_proj=self.attention.skeleton_proj,
                sensor_proj=self.attention.sensor_proj
            )
            stgcn_input = stgcn_input.permute(0, 3, 2, 1)  # (B, 64, 38, T)
            out = self.stgcn(stgcn_input)
        else:
            raise ValueError(f"Invalid modality: {self.modality} or missing data")

        return out