import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import seaborn as sns

from project.model.dual_crossmodal_attention import MultiModalAttention, prepare_stgcn_input
from project.model.st_gcn_dual_multi_new import STGCN, build_edge_index
from project.model.fall_predictor import FallPredictor
from project.utils.data_loader import FallDataset

device = "cuda" if torch.cuda.is_available() else "cpu"

SAVE_DIR = os.path.join(os.path.dirname(__file__), "../analysis/compare")
os.makedirs(SAVE_DIR, exist_ok=True)


def load_model():
    feature_dim, num_classes = 64, 2
    attention = MultiModalAttention(feature_dim=feature_dim)
    edge_index = build_edge_index(num_joints=33, num_sensors=5)
    stgcn = STGCN(in_channels=feature_dim,
                  hidden_channels=[64,64,128,128,256,256],
                  num_classes=num_classes,
                  num_nodes=38,
                  edge_index=edge_index)
    model = FallPredictor(attention, stgcn).to(device)

    ckpt = os.path.join(os.path.dirname(__file__),
                        "../result_dualMul/train_new2_1/prefall_model_best.pth")
    ckpt = os.path.abspath(ckpt)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def get_val_batch(window_size=8, stride=4, label_threshold=0.75, max_samples=256):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    val_dir = os.path.abspath(os.path.join(script_dir, "../up/val"))
    from project.utils.sequence_id_tool import add_sequence_id
    from project.train_new2 import ensure_skeleton_csv, get_sensor_csv, check_sequence_id_column

    skeleton_csv = ensure_skeleton_csv(val_dir)
    sensor_csv = get_sensor_csv(val_dir)
    if not check_sequence_id_column(skeleton_csv):
        add_sequence_id(skeleton_csv)
    if not check_sequence_id_column(sensor_csv):
        add_sequence_id(sensor_csv)

    dataset = FallDataset(skeleton_csv, sensor_csv,
                          window_size=window_size,
                          stride=stride,
                          label_threshold=label_threshold)
    # 取前 max_samples 个样本做可视化
    idx = min(max_samples, len(dataset))
    keypoints, sensors, labels = [], [], []
    for i in range(idx):
        k, s, y = dataset[i]
        keypoints.append(k)
        sensors.append(s)
        labels.append(y)
    keypoints = torch.stack(keypoints, dim=0).to(device)  # (B, T, 33, 3)
    sensors = torch.stack(sensors, dim=0).to(device)      # (B, T, 5, 6)
    labels = torch.tensor(labels)
    return keypoints, sensors, labels


# ================= 1. 三个 t-SNE =================

def tsne_three_modalities(model):
    attention = model.attention
    keypoints, sensors, labels = get_val_batch()

    # 1) 提取单模态 + 融合特征
    with torch.no_grad():
        skel_proj, sens_proj, fused_5pts = attention.extract_single_modal_features(
            keypoints, sensors
        )   # skel_proj: (B,T,33,D), sens_proj: (B,T,5,D), fused_5pts: (B,T,5,D)

    # 为了得到样本级特征，做时空平均池化
    # Skeleton only: 对 33 关节、T 时间做平均
    B, T, J, D = skel_proj.shape
    skel_feat = skel_proj.mean(dim=(1, 2))     # (B, D)

    # Sensor only: 对 5 传感器、T 时间做平均
    sens_feat = sens_proj.mean(dim=(1, 2))     # (B, D)

    # Fused: 对 5 个融合点、T 时间做平均
    fused_feat = fused_5pts.mean(dim=(1, 2))   # (B, D)

    labels_np = labels.numpy()

    def run_tsne_and_plot(feat, title, fname):
        feat_np = feat.detach().cpu().numpy()
        tsne = TSNE(n_components=2, perplexity=30, learning_rate=200,
                    n_iter=1000, random_state=42)
        emb = tsne.fit_transform(feat_np)

        plt.figure(figsize=(10, 8))
        fall_idx = labels_np == 1
        normal_idx = labels_np == 0
        plt.scatter(emb[normal_idx, 0], emb[normal_idx, 1],
                    c="blue", s=15, label="Normal", alpha=0.7)
        plt.scatter(emb[fall_idx, 0], emb[fall_idx, 1],
                    c="red", s=15, label="Fall", alpha=0.7)
        # X_tsne = TSNE(n_components=2, init='pca').fit_transform(feat_np)
        # plt.figure(figsize=(10, 8))
        # sns.scatterplot(
        #     x=emb[:, 0],
        #     y=emb[:, 1],
        #     label=["Fall" if y == 1 else "Normal" for y in labels],
        #     palette={'Normal': 'blue', 'Fall': 'red'},
        #     alpha=0.7
        # )

        plt.legend(loc="lower left")
        plt.title(title)
        # plt.xticks([])  # 隐藏轴刻度
        # plt.yticks([])
        plt.tight_layout()
        plt.savefig(os.path.join(SAVE_DIR, fname), dpi=300)
        plt.close()

    run_tsne_and_plot(skel_feat, "t-SNE Feature Space  (Skeleton only)", "tsne_skeleton.png")
    run_tsne_and_plot(sens_feat, "t-SNE Feature Space (Sensor only)", "tsne_sensor.png")
    # run_tsne_and_plot(fused_feat, "t-SNE (Fused)", "tsne_fused.png")

    print("✓ 单模态 t-SNE 已保存到:", SAVE_DIR)


# ========== 2. 指定关节在三种设定下的注意力曲线对比 ==========

def joint_attention_curves(model, joint_id=27):
    """
    三种设定：
      1) skeleton only: 传感器输入置零
      2) sensor only:   骨架输入置零（只保留形状）
      3) fused:         正常输入
    注意：这里只看 ST-GCN 第一层的 attention。
    """
    attention = model.attention
    gcn_block0 = model.stgcn.blocks[0].gcn  # DynamicGraphConv
    keypoints, sensors, _ = get_val_batch(max_samples=1)  # 取一个样本看曲线
    keypoints = keypoints.to(device)
    sensors = sensors.to(device)

    T = keypoints.shape[1]

    def run_setting(skel_in, sens_in):
        with torch.no_grad():
            # 先跑融合模块
            fused, rev = attention(skel_in, sens_in)
            stgcn_input = prepare_stgcn_input(
                fused, rev, skel_in, sens_in,
                attention.skeleton_proj, attention.sensor_proj
            )   # (B,T,38,D)
            x = stgcn_input.permute(0, 3, 2, 1)  # -> (B,C,N,T)
            # 只过第一层 gcn，并要 attention
            _, attn_dict, _ = gcn_block0(x, return_attention=True)
            full_attn = attn_dict["full"]  # (T, N, N) 已经是 batch 平均
            # 取指定关节的自注意力：对角线元素
            curve = full_attn[:, joint_id, joint_id].numpy()  # (T,)
            return curve

    # 1) Skeleton only: 传感器清零
    sensors_zero = torch.zeros_like(sensors)
    curve_skel = run_setting(keypoints, sensors_zero)

    # 2) Sensor only: 骨架清零（只保留传感器）
    keypoints_zero = torch.zeros_like(keypoints)
    curve_sens = run_setting(keypoints_zero, sensors)

    # 3) Fused: 正常
    curve_fused = run_setting(keypoints, sensors)

    time_steps = np.arange(T)

    plt.figure(figsize=(7, 4))
    plt.plot(time_steps, curve_skel, "-o", label="Skeleton only")
    plt.plot(time_steps, curve_sens, "-o", label="Sensor only")
    plt.plot(time_steps, curve_fused, "-o", label="Fused (skeleton+sensor)")
    plt.xlabel("Time step")
    plt.ylabel("Attention weight")
    plt.title(f"Joint {joint_id} Temporal Attention (3 settings)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"joint{joint_id}_attention_3settings.png"),
                dpi=300)
    plt.close()

    print(f"✓ 关节 {joint_id} 的三种设定注意力曲线已保存到:", SAVE_DIR)


def main():
    model = load_model()
    tsne_three_modalities(model)
    # 例如：左脚踝 27；你也可以换 23/24/11 等关节
    joint_attention_curves(model, joint_id=27)


if __name__ == "__main__":
    main()