# project/analysis/analyze_model.py

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import pyplot
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader

# 导入你的模块
from project.model.dual_crossmodal_attention import MultiModalAttention, prepare_stgcn_input
from project.model.st_gcn_dual_multi_new import STGCN, build_edge_index
from project.model.fall_predictor import FallPredictor
from project.utils.data_loader import FallDataset


def load_model_and_modify(config):
    """
    加载训练好的模型，并修改其组件以支持中间特征/注意力输出
    """
    device = config['device']
    model_path = config['model_path']

    # 构建模型结构
    feature_dim = 64
    attention = MultiModalAttention(feature_dim=feature_dim)
    edge_index = build_edge_index(num_joints=33, num_sensors=5)
    stgcn = STGCN(
        in_channels=feature_dim,
        hidden_channels=[64, 64, 64, 128, 128, 128, 256, 256, 256],
        num_classes=2,
        num_nodes=38,
        edge_index=edge_index
    )
    model = FallPredictor(attention, stgcn).to(device)

    # 加载权重
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # 修改 DynamicGraphConv 支持返回注意力
    for block in model.stgcn.blocks:
        gcn = block.gcn
        # 动态添加 forward 方法（或打补丁）
        original_forward = gcn.forward

        def new_forward(x, return_attention=False):
            B, C, N, T = x.shape
            x_out = torch.zeros(B, gcn.proj.out_features, N, T, device=x.device)
            h = gcn.proj(x.permute(0, 3, 2, 1))  # (B, T, N, C')

            g = F.softmax(gcn.gating, dim=0)
            attentions = []

            for t in range(T):
                h_t = h[:, t]  # (B, N, C')
                h_i = h_t.unsqueeze(2).expand(-1, -1, N, -1)
                h_j = h_t.unsqueeze(1).expand(-1, N, -1, -1)
                h_pair = torch.cat([h_i, h_j], dim=-1)

                e_skel = torch.einsum('bijh,h->bij', h_pair, gcn.attn_skel)
                e_sens = torch.einsum('bijh,h->bij', h_pair, gcn.attn_sens)
                e_cross = torch.einsum('bijh,h->bij', h_pair, gcn.attn_cross)

                node_idx = torch.arange(N, device=x.device)
                skel_mask = (node_idx[None, :] < gcn.num_joints) & (node_idx[:, None] < gcn.num_joints)
                sens_mask = (node_idx[None, :] >= gcn.num_joints) & (node_idx[:, None] >= gcn.num_joints)
                cross_mask = ~(skel_mask | sens_mask)

                e = torch.zeros_like(e_skel)
                e += g[0] * e_skel * skel_mask.float()
                e += g[1] * e_cross * cross_mask.float()
                e += g[2] * e_sens * sens_mask.float()

                e = F.leaky_relu(e, negative_slope=0.2)
                mask = gcn.mask.unsqueeze(0).to(x.device)
                e = e.masked_fill(mask == 0, float('-inf'))
                alpha = F.softmax(e / gcn.scale, dim=-1)

                if return_attention:
                    # 记录平均注意力（对所有 batch 和 head 平均），形状 (N, N)
                    attentions.append(alpha.mean(dim=0).detach().cpu().numpy())  # (N, N)

                alpha = gcn.attn_dropout(alpha)
                agg = torch.bmm(alpha, h_t)
                x_out[:, :, :, t] = agg.permute(0, 2, 1)

            if return_attention:
                return x_out, np.stack(attentions, axis=2)  # (N, N, T)
            return x_out

        gcn.forward = new_forward  # 替换 forward 方法

    return model


def extract_features_and_attention(config):
    model = config['model']
    dataloader = config['dataloader']
    device = config['device']
    num_samples = config.get('num_samples', None)

    pooled_features = []
    attention_maps = []  # 存储 (N, T) 的节点自注意力强度
    sample_labels = []

    with torch.no_grad():
        for idx, (skeleton, sensor, label) in enumerate(dataloader):
            if num_samples and idx >= num_samples:
                break

            skeleton, sensor = skeleton.to(device), sensor.to(device)

            # Step 1: 多模态融合
            fused, reversed_fused = model.attention(skeleton, sensor)

            # Step 2: 构造 ST-GCN 输入
            stgcn_input = prepare_stgcn_input(
                fused=fused,
                reversed_fused=reversed_fused,
                skeleton_features=skeleton,
                sensor_features=sensor,
                skeleton_proj=model.attention.skeleton_proj,
                sensor_proj=model.attention.sensor_proj
            )
            stgcn_input = stgcn_input.permute(0, 3, 2, 1)  # (B, C, V, T)

            # Step 3: 提取特征（使用 ST-GCN 的最后一层前的输出）
            x = stgcn_input
            for i, block in enumerate(model.stgcn.blocks):
                if i == len(model.stgcn.blocks) - 1:
                    # 在最后 block 前保存池化特征
                    pooled = model.stgcn.pool(x)
                    feat_vec = pooled.view(pooled.size(0), -1).cpu().numpy()  # (B, C)
                    pooled_features.append(feat_vec)
                # 正常前向
                x = block(x)

            # Step 4: 重新运行第一个 GCN 块以获取注意力
            first_block_gcn = model.stgcn.blocks[0].gcn
            _, attn_weights = first_block_gcn(stgcn_input, return_attention=True)
            # attn_weights: (N, N, T) → 取每个节点的自注意力 (i,i,t)
            self_attn = np.diagonal(attn_weights, axis1=0, axis2=1)  # (T, N) → 转置为 (N, T)
            self_attn = self_attn.T  # (N, T)
            attention_maps.append(self_attn)

            # 保存标签
            sample_labels.append(label.numpy())

    return {
        'pooled_features': np.concatenate(pooled_features, axis=0),
        'attention_maps': np.stack(attention_maps, axis=0),  # (Num_Samples, N, T)
        'labels': np.concatenate(sample_labels, axis=0)
    }


def plot_tsne(features, labels, save_path):
    """
    使用 t-SNE 可视化特征空间
    """
    tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)
    embedded = tsne.fit_transform(features)  # (N, 2)

    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        x=embedded[:, 0],
        y=embedded[:, 1],
        hue=['Fall' if lb == 1 else 'Normal' for lb in labels],
        palette={'Normal': 'blue', 'Fall': 'red'},
        alpha=0.7,
        s=60
    )
    plt.title("t-SNE: Multi-modal Feature Embedding Space")
    plt.xlabel("t-SNE Dimension 1")
    pyplot.ylabel("t-SNE Dimension 2")
    plt.legend(title="Activity Type")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✅ t-SNE 图像已保存至: {save_path}")


def plot_attention_heatmap(attn_maps, labels, node_names, save_path):
    """
    绘制注意力热图（选择某一类样本）
    """
    # 选一个典型的 fall 和 normal 样本
    fall_indices = np.where(labels == 1)[0]
    normal_indices = np.where(labels == 0)[0]

    plt.figure(figsize=(14, 6))

    for i, (idx_set, title, color) in enumerate([
        (normal_indices, "Normal Activity (Self-Attention)", "Blues"),
        (fall_indices, "Fall Event (Self-Attention)", "Reds")
    ]):
        if len(idx_set) == 0:
            continue
        idx = idx_set[0]  # 第一个样本
        data = attn_maps[idx]  # (N, T)

        ax = plt.subplot(1, 2, i + 1)
        sns.heatmap(
            data,
            ax=ax,
            cmap=color,
            cbar=True,
            xticklabels=np.arange(data.shape[1]),
            yticklabels=node_names
        )
        ax.set_title(title)
        ax.set_xlabel("Time Step")
        ax.set_ylabel("Node")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✅ 注意力热图已保存至: {save_path}")


def main():
    # 配置
    config = {
        'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        'model_path': 'project/result_dualMul/train_new2_3/prefall_model_best.pth',
        'val_csv_skel': 'up/val/fused_skeleton.csv',
        'val_csv_sens': 'up/val/sensors.csv',
        'window_size': 8,
        'stride': 4,
        'label_threshold': 0.75,
        'batch_size': 16,
        'num_samples': 20,  # 用于可视化的样本数
        'output_dir': 'project/analysis/results'
    }

    os.makedirs(config['output_dir'], exist_ok=True)

    # 创建 dataset 和 dataloader
    dataset = FallDataset(
        skeleton_csv=config['val_csv_skel'],
        sensor_csv=config['val_csv_sens'],
        window_size=config['window_size'],
        stride=config['stride'],
        label_threshold=config['label_threshold']
    )
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)  # 一次一个样本

    # 加载并修改模型
    print("🔧 正在加载并修改模型以支持中间输出...")
    model = load_model_and_modify(config)
    config['model'] = model
    config['dataloader'] = dataloader

    # 提取特征与注意力
    print("🔍 正在提取特征和注意力权重...")
    results = extract_features_and_attention(config)

    # 保存原始数据（可选）
    np.savez(
        os.path.join(config['output_dir'], 'analysis_data.npz'),
        pooled_features=results['pooled_features'],
        attention_maps=results['attention_maps'],
        labels=results['labels']
    )

    # 绘图
    print("🎨 正在生成可视化图像...")

    plot_tsne(
        features=results['pooled_features'],
        labels=results['labels'],
        save_path=os.path.join(config['output_dir'], 'tsne_multimodal.png')
    )

    # 构造节点名（前33是骨骼，后5是传感器）
    node_names = [f"J{i}" for i in range(33)] + ['S-Ankle', 'S-Pocket', 'S-Belt', 'S-Neck', 'S-Wrist']

    plot_attention_heatmap(
        attn_maps=results['attention_maps'],
        labels=results['labels'],
        node_names=node_names,
        save_path=os.path.join(config['output_dir'], 'attention_heatmap.png')
    )

    print("🎉 所有可视化已完成！结果保存在:", config['output_dir'])


if __name__ == "__main__":
    main()