import torch
import matplotlib.pyplot as plt
import seaborn as sns
from project.model.fall_predictor import FallPredictor
from project.model.dual_crossmodal_attention import MultiModalAttention, prepare_stgcn_input
from project.model.st_gcn_dual_multi_new import STGCN, build_edge_index
from project.utils.data_loader import FallDataset

device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(path):
    feature_dim = 64
    attn = MultiModalAttention(feature_dim)
    edge_index = build_edge_index()
    stgcn = STGCN(feature_dim,
                  [64, 64, 128, 128, 256, 256],
                  2, 38, edge_index)
    model = FallPredictor(attn, stgcn).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def main():
    model = load_model("project/result_dualMul/train_new2_1/prefall_model_best.pth")

    dataset = FallDataset(
        "project/up/val/fused_skeleton.csv",
        "project/up/val/sensors.csv",
        window_size=8,
        stride=4,
        label_threshold=0.75
    )

    skel, sens, _ = dataset[0]
    skel, sens = skel.unsqueeze(0).to(device), sens.unsqueeze(0).to(device)

    fused, rev = model.attention(skel, sens)
    stgcn_input = prepare_stgcn_input(
        fused, rev, skel, sens,
        model.attention.skeleton_proj,
        model.attention.sensor_proj
    ).permute(0, 3, 2, 1)

    gcn = model.stgcn.blocks[0].gcn
    _, attn_dict, _ = gcn(stgcn_input, return_attention=True)

    # attn_dict["cross"]: (T, num_joints, num_sensors)
    cross = attn_dict["cross"].numpy()
    avg_cross = cross.mean(axis=0)  # 平均所有时间步

    sensor_labels = [f"S{i}" for i in range(avg_cross.shape[1])]
    joint_labels = [f"J{i}" for i in range(avg_cross.shape[0])]

    plt.figure(figsize=(10, 8))
    sns.heatmap(avg_cross, xticklabels=sensor_labels, yticklabels=joint_labels,
                cmap="YlOrRd", annot=False)
    plt.title("Skeleton → Sensor Cross-Modal Attention")
    plt.xlabel("Sensor Node")
    plt.ylabel("Skeleton Joint")
    plt.tight_layout()
    plt.savefig("project/analysis/cross_attention_heatmap.png", dpi=300)
    plt.close()

    print("✓ 跨模态注意力热图已保存：project/analysis/cross_attention_heatmap.png")


if __name__ == "__main__":
    main()
