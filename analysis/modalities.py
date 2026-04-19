import torch
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
from project.model.fall_predictor_new import FallPredictor
from project.model.dual_crossmodal_attention import MultiModalAttention
from project.model.st_gcn_dual_multi_new import STGCN, build_edge_index
from project.model.dual_crossmodal_attention import prepare_stgcn_input # 确保导入这个
from project.utils.data_loader import FallDataset
import os
import matplotlib

matplotlib.use('Agg')  # 无界面模式

"""
python -m project.train_new2 --modality both | skeleton | sensor
python project/analysis/modalities.py
"""

def load_model(model_path, modality='both'):
    feature_dim = 64
    attention = MultiModalAttention(feature_dim=feature_dim)

    if modality == 'both':
        edge_index = build_edge_index()
        stgcn = STGCN(feature_dim,
                      [64, 64, 128, 128, 256, 256],
                      2, 38, edge_index)
    else:
        # 对于单一模态，传入None，FallPredictor会创建专用的
        stgcn = None

    model = FallPredictor(attention, stgcn, modality=modality).to('cuda')

    if os.path.exists(model_path):
        # weights_only=True 消除安全警告
        state_dict = torch.load(model_path, map_location='cuda', weights_only=True)
        
        new_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith('module.'):
                new_key = key[7:]
            else:
                new_key = key
            new_state_dict[new_key] = value

        model.load_state_dict(new_state_dict, strict=False)
    else:
        print(f"Warning: Model path not found: {model_path}")
        
    model.eval()
    return model


def extract_features(model, dataset):
    features = []
    labels = []
    with torch.no_grad():
        for i in range(len(dataset)):
            skel, sens, lbl = dataset[i]

            if skel is not None:
                skel = skel.unsqueeze(0).to('cuda').float()
            if sens is not None:
                sens = sens.unsqueeze(0).to('cuda').float()

            if model.modality == 'both':
                logits = model(skel, sens)
            elif model.modality == 'skeleton':
                logits = model(skel, None)
            else:  # sensor
                logits = model(None, sens)

            features.append(logits.squeeze(0).cpu().numpy())
            
            # 确保标签是整数
            if isinstance(lbl, torch.Tensor):
                labels.append(lbl.item())
            else:
                labels.append(lbl)

    return np.array(features), np.array(labels)


def plot_tsne(features, labels, title, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    tsne = TSNE(n_components=2, random_state=42)
    X_tsne = tsne.fit_transform(features)

    plt.figure(figsize=(8, 6))
    
    # 1. 自定义标签名称
    label_map = {0: "Normal", 1: "Fall"}
    plot_labels = [label_map[l] for l in labels]
    
    # 2. 自定义颜色映射
    custom_palette = {"Normal": "blue", "Fall": "red"}

    sns.scatterplot(
        x=X_tsne[:, 0], y=X_tsne[:, 1],
        hue=plot_labels,
        palette=custom_palette,
        # style=plot_labels, # 可选：让形状也不同
        alpha=0.7
    )
    
    plt.title(title)
    # 3. 移除横纵坐标标题
    plt.xlabel('')
    plt.ylabel('')
    
    # 4. 图例放到左下角
    plt.legend(loc='lower left', title=None)
    
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_joint_attention(dataset, joint_id=27, output_path='attention_comparison.png'):
    """
    绘制关节注意力曲线对比图。
    注意：此函数内部加载模型，不需要从外部传入 model 参数。
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 取一个样本并加 batch 维度
    skel, sens, _ = dataset[0]
    if skel is not None:
        skel = skel.unsqueeze(0).to('cuda').float()   # (1, T, 33, 3)
    if sens is not None:
        sens = sens.unsqueeze(0).to('cuda').float()   # (1, T, 5, 6)

    plt.figure(figsize=(8, 4))  # 横向窄一点

    def get_curve_for_model(model, modality):
        model.eval()
        try:
            with torch.no_grad():
                if modality == 'both':
                    # 构建 ST-GCN 输入
                    fused, reversed_fused = model.attention(skel, sens)
                    stgcn_input = prepare_stgcn_input(
                        fused, reversed_fused, skel, sens,
                        model.attention.skeleton_proj, model.attention.sensor_proj
                    )                               # (1, T, 38, D)
                    stgcn_input = stgcn_input.permute(0, 3, 2, 1)  # (1, C, 38, T)
                    gcn = model.stgcn.blocks[0].gcn
                    
                    # 调用 forward 并解包
                    ret = gcn(stgcn_input, return_attention=True)
                    if isinstance(ret, tuple) and len(ret) >= 2:
                        attn_dict = ret[1]
                    else:
                        return None
                        
                    if isinstance(attn_dict, dict) and "full" in attn_dict:
                        full_attn = attn_dict["full"]   # (T, N, N) 或 (B, T, N, N)
                    else:
                        full_attn = attn_dict

                    # 处理 batch 维度
                    if full_attn.dim() == 4:
                         full_attn = full_attn[0] # (T, N, N)

                    # 38 节点中第 joint_id 的自注意力
                    curve = full_attn[:, joint_id, joint_id].cpu().numpy()  # (T,)
                    return curve

                elif modality == 'skeleton':
                    if skel is None: return None
                    # 只用骨架：33 个节点
                    proj = model.skeleton_proj_single(skel)          # (1, T, 33, 64)
                    stgcn_input = proj.permute(0, 3, 2, 1)           # (1, 64, 33, T)
                    gcn = model.stgcn_skeleton.blocks[0].gcn
                    
                    ret = gcn(stgcn_input, return_attention=True)
                    if isinstance(ret, tuple) and len(ret) >= 2:
                        attn_dict = ret[1]
                    else:
                        return None
                        
                    if isinstance(attn_dict, dict) and "full" in attn_dict:
                        full_attn = attn_dict["full"]
                    else:
                        full_attn = attn_dict
                        
                    if full_attn.dim() == 4: full_attn = full_attn[0]
                    
                    curve = full_attn[:, joint_id, joint_id].cpu().numpy()
                    return curve

                else:  # sensor
                    if sens is None: return None
                    # 只用传感器：5 个节点，joint_id 要映射到对应的传感器节点
                    joint_to_sensor = {27: 0, 24: 1, 23: 2, 11: 3, 15: 4}
                    if joint_id not in joint_to_sensor:
                        return None
                    sensor_idx = joint_to_sensor[joint_id]

                    proj = model.sensor_proj_single(sens)            # (1, T, 5, 64)
                    stgcn_input = proj.permute(0, 3, 2, 1)           # (1, 64, 5, T)
                    gcn = model.stgcn_sensor.blocks[0].gcn
                    
                    ret = gcn(stgcn_input, return_attention=True)
                    if isinstance(ret, tuple) and len(ret) >= 2:
                        attn_dict = ret[1]
                    else:
                        return None
                    
                    if isinstance(attn_dict, dict) and "full" in attn_dict:
                        full_attn = attn_dict["full"]
                    else:
                        full_attn = attn_dict
                        
                    if full_attn.dim() == 4: full_attn = full_attn[0]
                    
                    curve = full_attn[:, sensor_idx, sensor_idx].cpu().numpy()
                    return curve
        except Exception as e:
            print(f"Error extracting curve for {modality}: {e}")
            import traceback
            traceback.print_exc()
            return None

    print("Processing Fused Model...")
    path_both = "project/result_dualMul/train_new2_1/prefall_model_best.pth"
    if os.path.exists(path_both):
        model_both = load_model(path_both, modality='both')
        curve_both = get_curve_for_model(model_both, 'both')
        if curve_both is not None:
            plt.plot(curve_both, label='Fused', linewidth=2)

    print("Processing Skeleton Model...")
    path_skel = "project/result_modalities/train_skeleton/prefall_skeleton_best.pth"
    if os.path.exists(path_skel):
        model_skel = load_model(path_skel, modality='skeleton')
        curve_skel = get_curve_for_model(model_skel, 'skeleton')
        if curve_skel is not None:
            plt.plot(curve_skel, label='Skeleton', linestyle='--')

    print("Processing Sensor Model...")
    path_sens = "project/result_modalities/train_sensor/prefall_sensor_best.pth"
    if os.path.exists(path_sens):
        model_sens = load_model(path_sens, modality='sensor')
        curve_sens = get_curve_for_model(model_sens, 'sensor')
        if curve_sens is not None:
            plt.plot(curve_sens, label='Sensor', linestyle=':')

    # 1) 图例放到左下角
    plt.legend(loc='lower left')

    # 2) 不显示横纵坐标名称
    plt.xlabel("")
    plt.ylabel("")

    # 保留标题
    plt.title(f"Joint {joint_id} Attention Curve")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()



def main():
    os.makedirs("project/analysis/madalities", exist_ok=True)

    print("Loading Dataset...")
    dataset = FallDataset(
        "project/up/val/fused_skeleton.csv",
        "project/up/val/sensors.csv",
        window_size=8,
        stride=4,
        label_threshold=0.75
    )

    # # Fused
    # print("Generating t-SNE for Fused Model...")
    # path_both = "project/result_dualMul/train_new2_1/prefall_model_best.pth"
    # if os.path.exists(path_both):
    #     model_both = load_model(path_both, modality='both')
    #     features_both, labels_both = extract_features(model_both, dataset)
    #     plot_tsne(features_both, labels_both, "t-SNE Feature Space(Fused Model)", "project/analysis/madalities/fused_tsne.png")
    
    # # Skeleton
    # print("Generating t-SNE for Skeleton Model...")
    # path_skel = "project/result_modalities/train_skeleton/prefall_skeleton_best.pth"
    # if os.path.exists(path_skel):
    #     model_skel = load_model(path_skel, modality='skeleton')
    #     features_skel, labels_skel = extract_features(model_skel, dataset)
    #     plot_tsne(features_skel, labels_skel, "t-SNE Feature Space(Skeleton Only)", "project/analysis/madalities/skel_tsne.png")

    # # Sensor
    # print("Generating t-SNE for Sensor Model...")
    # path_sens = "project/result_modalities/train_sensor/prefall_sensor_best.pth"
    # if os.path.exists(path_sens):
    #     model_sens = load_model(path_sens, modality='sensor')
    #     features_sens, labels_sens = extract_features(model_sens, dataset)
    #     plot_tsne(features_sens, labels_sens, "t-SNE Feature Space(Sensor Only)", "project/analysis/madalities/sens_tsne.png")

    
    # Attention
    print("Generating Attention Comparison...")
    plot_joint_attention(dataset, joint_id=27,
                         output_path="project/analysis/madalities/joint_attention_comparison.png")
    
    print("Done.")

if __name__ == "__main__":
    main()