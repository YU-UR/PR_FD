# ============================================================
# run_evaluation.py
#
# 功能:
#   - 读取 BlazePose 与 Label Studio 的关键点文件
#   - 计算单视角 PCK（表 3.3）
#   - 计算融合前后 MPE 与改善率（表 3.4）
#
# 依赖:
#   - evaluation.py
#
# ============================================================

import os
import json
import numpy as np

from evaluation import (
    evaluate_pck_dataset,
    blazepose_to_pixel,
    labelstudio_to_pixel,
    compute_torso_length,
    normalized_keypoint_error,
    evaluate_group_errors,
    improvement_rate
)

# ============================================================
# 一、实验参数设置
# ============================================================

# 图像尺寸
IMG_WIDTH = 640
IMG_HEIGHT = 480

# PCK 阈值（对应表 3.3）
PCK_THRESHOLDS = [0.10, 0.15, 0.20, 0.25]

# 数据根目录
DATA_ROOT = "../experiment"

# 子目录
BP_FRONT_DIR = os.path.join(DATA_ROOT, "blazepose/front")
BP_SIDE_DIR = os.path.join(DATA_ROOT, "blazepose/side")

LS_FRONT_DIR = os.path.join(DATA_ROOT, "labelstudio/front")
LS_SIDE_DIR = os.path.join(DATA_ROOT, "labelstudio/side")

# （可选）融合结果目录
BP_FUSED_DIR = os.path.join(DATA_ROOT, "blazepose/fused")


# ============================================================
# 二、工具函数
# ============================================================

def load_keypoints_from_folder(folder_path):
    """
    读取文件夹中所有 json 关键点文件
    每个文件格式:
    {
        "keypoints": [[x, y], ...]  # 33 x 2
    }
    """
    keypoints_list = []

    files = sorted(os.listdir(folder_path))
    for fname in files:
        if not fname.endswith(".json"):
            continue
        full_path = os.path.join(folder_path, fname)
        with open(full_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            keypoints = np.array(data["keypoints"], dtype=np.float32)
            assert keypoints.shape == (33, 2), f"{fname} keypoints shape error"
            keypoints_list.append(keypoints)

    return keypoints_list


def compute_norm_error_list(bp_list, ls_list):
    """
    对多帧数据计算归一化关键点误差
    返回 shape: (num_frames, 33)
    """
    all_errors = []

    for bp_2d, ls_2d in zip(bp_list, ls_list):
        pred_pixel = blazepose_to_pixel(bp_2d, IMG_WIDTH, IMG_HEIGHT)
        gt_pixel = labelstudio_to_pixel(ls_2d, IMG_WIDTH, IMG_HEIGHT)

        d_torso = compute_torso_length(gt_pixel)
        norm_err = normalized_keypoint_error(pred_pixel, gt_pixel, d_torso)

        all_errors.append(norm_err)

    return np.vstack(all_errors)


# ============================================================
# 三、表 3.3：单视角 PCK 评估
# ============================================================

def evaluate_single_view_pck():
    print("\n========== Table 3.3: Single-view PCK Evaluation ==========\n")

    # 加载数据
    bp_front = load_keypoints_from_folder(BP_FRONT_DIR)
    ls_front = load_keypoints_from_folder(LS_FRONT_DIR)

    bp_side = load_keypoints_from_folder(BP_SIDE_DIR)
    ls_side = load_keypoints_from_folder(LS_SIDE_DIR)

    # 前视角
    front_pck = evaluate_pck_dataset(
        bp_front, ls_front,
        IMG_WIDTH, IMG_HEIGHT,
        PCK_THRESHOLDS
    )

    # 侧视角
    side_pck = evaluate_pck_dataset(
        bp_side, ls_side,
        IMG_WIDTH, IMG_HEIGHT,
        PCK_THRESHOLDS
    )

    # 整体
    bp_all = bp_front + bp_side
    ls_all = ls_front + ls_side

    overall_pck = evaluate_pck_dataset(
        bp_all, ls_all,
        IMG_WIDTH, IMG_HEIGHT,
        PCK_THRESHOLDS
    )

    # 打印结果（可直接填表）
    print("Threshold | Front View | Side View | Overall")
    for alpha in PCK_THRESHOLDS:
        key = f"PCK@{alpha:.2f}"
        print(
            f"{alpha:>9.2f} | "
            f"{front_pck[key]:>10.1f} | "
            f"{side_pck[key]:>9.1f} | "
            f"{overall_pck[key]:>7.1f}"
        )


# ============================================================
# 四、表 3.4：融合前后误差与改善率
# ============================================================

def evaluate_fusion_error():
    print("\n========== Table 3.4: Fusion Error Analysis ==========\n")

    # 加载单视角数据
    bp_front = load_keypoints_from_folder(BP_FRONT_DIR)
    ls_front = load_keypoints_from_folder(LS_FRONT_DIR)

    bp_side = load_keypoints_from_folder(BP_SIDE_DIR)
    ls_side = load_keypoints_from_folder(LS_SIDE_DIR)

    # 加载融合结果（如果没有，可先注释此部分）
    bp_fused = load_keypoints_from_folder(BP_FUSED_DIR)

    # 计算归一化误差
    front_err = compute_norm_error_list(bp_front, ls_front)
    side_err = compute_norm_error_list(bp_side, ls_side)
    fused_err = compute_norm_error_list(bp_fused, ls_front)

    # 帧级 → 关键点平均
    front_mean = front_err.mean(axis=0)
    side_mean = side_err.mean(axis=0)
    fused_mean = fused_err.mean(axis=0)

    # 关节分组误差
    front_group = evaluate_group_errors(front_mean)
    side_group = evaluate_group_errors(side_mean)
    fused_group = evaluate_group_errors(fused_mean)

    print("Joint Type | Front | Side | Fused | Improvement (%)")

    for joint in front_group.keys():
        before = (front_group[joint] + side_group[joint]) / 2.0
        after = fused_group[joint]
        rate = improvement_rate(before, after)

        print(
            f"{joint:<10} | "
            f"{front_group[joint]:.3f} | "
            f"{side_group[joint]:.3f} | "
            f"{after:.3f} | "
            f"{rate:>6.1f}"
        )


# ============================================================
# 五、主入口
# ============================================================

if __name__ == "__main__":
    evaluate_single_view_pck()

    # 若尚未生成融合结果，可先注释下一行
    # evaluate_fusion_error()
