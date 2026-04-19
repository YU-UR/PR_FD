import torch
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns

from torch.utils.data import DataLoader
from project.utils.data_loader import FallDataset
from project.model.fall_predictor import FallPredictor
from project.model.st_gcn_dual_multi_new import STGCN, build_edge_index
from project.model.dual_crossmodal_attention import MultiModalAttention

device = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------
# 加载模型
# --------------------------
def load_model(model_path):
    feature_dim = 64
    attn = MultiModalAttention(feature_dim=feature_dim)
    edge_index = build_edge_index(num_joints=33, num_sensors=5)
    stgcn = STGCN(
        in_channels=feature_dim,
        hidden_channels=[64, 64, 128, 128, 256, 256],
        num_classes=2,
        num_nodes=38,
        edge_index=edge_index
    )
    model = FallPredictor(attn, stgcn).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


# --------------------------
# Hook，用来获取倒数第二层特征
# --------------------------
extracted_features = []


def hook_fn(module, input, output):
    # output: (B, C, N, T)
    pooled = torch.mean(output, dim=[2, 3])  # (B, C)
    extracted_features.append(pooled.detach().cpu().numpy())


# --------------------------
# 主可视化逻辑
# --------------------------
def main():
    model_path = "project/result_dualMul/train_new2_1/prefall_model_best.pth"
    val_dataset = FallDataset(
        skeleton_csv="project/up/val/fused_skeleton.csv",
        sensor_csv="project/up/val/sensors.csv",
        window_size=8, stride=4, label_threshold=0.75
    )
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    model = load_model(model_path)

    # 注册 hook：取最后一个 ST-GCN block 的输出
    last_block = model.stgcn.blocks[-1]
    hook = last_block.register_forward_hook(hook_fn)

    all_labels = []

    with torch.no_grad():
        for skel, sens, lbl in val_loader:
            skel, sens = skel.to(device), sens.to(device)
            model(skel, sens)  # 正常 forward
            all_labels.extend(lbl.numpy())

    hook.remove()

    features = np.concatenate(extracted_features, axis=0)  # (N, C)
    labels = np.array(all_labels)

    # t-SNE
    X_tsne = TSNE(n_components=2, init='pca').fit_transform(features)

    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        x=X_tsne[:, 0],
        y=X_tsne[:, 1],
        hue=["Fall" if y == 1 else "Normal" for y in labels],
        palette={'Normal': 'blue', 'Fall': 'red'},
        alpha=0.7
    )
    plt.title("t-SNE Feature Space (Fused Multi-Modal Features)")
    plt.savefig("project/analysis/tsne_features.png", dpi=300)
    plt.close()

    print("✓ t-SNE 图已保存到：project/analysis/tsne_features.png")


if __name__ == "__main__":
    main()
