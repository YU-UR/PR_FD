import torch
import numpy as np
import matplotlib.pyplot as plt

from project.utils.data_loader import FallDataset
from project.model.fall_predictor import FallPredictor
from project.model.dual_crossmodal_attention import MultiModalAttention, prepare_stgcn_input
from project.model.st_gcn_dual_multi_new import STGCN, build_edge_index

device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(path):
    att = MultiModalAttention(feature_dim=64)
    edge_index = build_edge_index()
    stgcn = STGCN(64,
                  [64, 64, 128, 128, 256, 256],
                  2, 38, edge_index)
    model = FallPredictor(att, stgcn).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def main():
    model = load_model("project/result_dualMul/train_new2_1/prefall_model_best.pth")

    dataset = FallDataset(
        "project/up/val/fused_skeleton.csv",
        "project/up/val/sensors.csv",
        window_size=8, stride=4, label_threshold=0.75
    )

    skel, sens, label = dataset[0]  # 取第一个样本
    skel, sens = skel.unsqueeze(0).to(device), sens.unsqueeze(0).to(device)

    # --- 获取 fusion 后的输入 ---
    fused, rev = model.attention(skel, sens)
    stgcn_input = prepare_stgcn_input(fused, rev, skel, sens,
                                      model.attention.skeleton_proj,
                                      model.attention.sensor_proj)
    stgcn_input = stgcn_input.permute(0, 3, 2, 1)  # (B, C, N, T)

    # --- 获取 attention ---
    gcn = model.stgcn.blocks[0].gcn
    out, att = gcn(stgcn_input, return_attention=True)  # (T, N, N)

    # 可视化：取节点 27 的自注意力随时间变化
    joint = 27
    att_curve = att[:, joint, joint]  # (T,)

    plt.plot(att_curve)
    plt.title(f"Temporal Attention Curve (Joint {joint})")
    plt.xlabel("Time step")
    plt.ylabel("Attention weight")
    plt.grid(True)
    plt.savefig("project/analysis/temporal_attention.png", dpi=300)

    print("✓ 注意力热图已保存 project/analysis/temporal_attention.png")


if __name__ == "__main__":
    main()
