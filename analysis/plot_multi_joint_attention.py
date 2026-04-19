import torch
import matplotlib.pyplot as plt
from project.model.fall_predictor import FallPredictor
from project.model.dual_crossmodal_attention import MultiModalAttention, prepare_stgcn_input
from project.model.st_gcn_dual_multi_new import STGCN, build_edge_index
from project.utils.data_loader import FallDataset

device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model_path):
    feature_dim = 64
    attn = MultiModalAttention(feature_dim)
    edge_index = build_edge_index()
    stgcn = STGCN(feature_dim,
                  [64, 64, 128, 128, 256, 256],
                  2, 38, edge_index)
    model = FallPredictor(attn, stgcn).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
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
    full_attn = attn_dict["full"]  # (T, N, N)

    joint_ids = [0, 4, 8, 10, 11, 12, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32]
    T = full_attn.size(0)

    fig, axes = plt.subplots(4, 4, figsize=(16, 12), sharex=True, sharey=True)
    axes = axes.flatten()

    for ax, joint in zip(axes, joint_ids):
        curve = full_attn[:, joint, joint].numpy()
        ax.plot(range(T), curve, color="#1f77b4")
        ax.set_title(f"Joint {joint}")
        ax.grid(alpha=0.3)

    for ax in axes:
        ax.set_xlabel("Time step")
        ax.set_ylabel("Attention weight")

    plt.suptitle("Temporal Attention Curves (16 Joints)")
    plt.tight_layout()
    plt.savefig("project/analysis/multi_joint_attention.png", dpi=300)
    plt.close()
    print("✓ 多关节注意力曲线已保存：project/analysis/multi_joint_attention.png")


if __name__ == "__main__":
    main()
