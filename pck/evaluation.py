# ============================================================
# evaluation.py
#
# 功能:
#   - BlazePose 2D 关键点 与 Label Studio 人工标注结果对比
#   - 在像素坐标系下计算归一化误差
#   - 基于躯干长度的 PCK 与 MPE 评估
#
# 评估设定（与论文 3.4.3 完全一致）:
#   1. 坐标单位: pixel
#   2. 使用 2D keypoints (x, y)，不评估 z
#   3. 33 个关键点语义一一对应
#   4. 归一化尺度: 躯干长度 d_torso
#
# Author: (Your Name)
# ============================================================

import numpy as np
from typing import List, Dict


# ============================================================
# 一、关键点索引定义（BlazePose / Label Studio 统一）
# ============================================================

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24


# 关节分组（用于表 3.4）
JOINT_GROUPS = {
    "head": [0, 1, 2, 3, 4],                 # 鼻、眼、耳
    "torso": [11, 12, 23, 24],               # 肩 + 髋
    "upper_limb": [13, 14, 15, 16, 17, 18],  # 肘、腕
    "lower_limb": [25, 26, 27, 28, 29, 30],  # 膝、踝
}


# ============================================================
# 二、坐标转换函数
# ============================================================

def blazepose_to_pixel(bp_2d: np.ndarray, width: int, height: int) -> np.ndarray:
    """
    将 BlazePose 输出的 2D 归一化坐标转换为像素坐标

    Parameters
    ----------
    bp_2d : ndarray, shape (33, 2)
        BlazePose 输出的 [x_norm, y_norm]，范围 [0, 1]
    width : int
        图像宽度（pixel）
    height : int
        图像高度（pixel）

    Returns
    -------
    ndarray, shape (33, 2)
        像素坐标 [x_pixel, y_pixel]
    """
    bp_pixel = np.zeros_like(bp_2d, dtype=np.float32)
    bp_pixel[:, 0] = bp_2d[:, 0] * width
    bp_pixel[:, 1] = bp_2d[:, 1] * height
    return bp_pixel


def labelstudio_to_pixel(ls_2d: np.ndarray, width: int, height: int) -> np.ndarray:
    """
    将 Label Studio 标注的百分比坐标转换为像素坐标

    Parameters
    ----------
    ls_2d : ndarray, shape (33, 2)
        Label Studio 输出的 [x_percent, y_percent]，范围 [0, 100]
    width : int
        图像宽度（pixel）
    height : int
        图像高度（pixel）

    Returns
    -------
    ndarray, shape (33, 2)
        像素坐标 [x_pixel, y_pixel]
    """
    ls_pixel = np.zeros_like(ls_2d, dtype=np.float32)
    ls_pixel[:, 0] = ls_2d[:, 0] * width
    ls_pixel[:, 1] = ls_2d[:, 1] * height
    return ls_pixel


# ============================================================
# 三、躯干长度计算（归一化尺度 d_torso）
# ============================================================

def compute_torso_length(gt_pixel: np.ndarray) -> float:
    """
    计算躯干长度 d_torso
    定义为: 肩部中点 与 髋部中点 的欧氏距离

    Parameters
    ----------
    gt_pixel : ndarray, shape (33, 2)
        人工标注的像素坐标（伪真值）

    Returns
    -------
    float
        躯干长度 d_torso（pixel）
    """
    mid_shoulder = (gt_pixel[LEFT_SHOULDER] + gt_pixel[RIGHT_SHOULDER]) / 2.0
    mid_hip = (gt_pixel[LEFT_HIP] + gt_pixel[RIGHT_HIP]) / 2.0
    return np.linalg.norm(mid_shoulder - mid_hip)


# ============================================================
# 四、归一化关键点误差（式 3.13）
# ============================================================

def normalized_keypoint_error(
    pred_pixel: np.ndarray,
    gt_pixel: np.ndarray,
    d_torso: float
) -> np.ndarray:
    """
    计算每个关键点的归一化定位误差 d_i

    d_i = ||P_i^pred - P_i^gt||_2 / d_torso

    Parameters
    ----------
    pred_pixel : ndarray, shape (33, 2)
        模型预测像素坐标
    gt_pixel : ndarray, shape (33, 2)
        人工标注像素坐标
    d_torso : float
        躯干长度

    Returns
    -------
    ndarray, shape (33,)
        每个关键点的归一化误差
    """
    dist = np.linalg.norm(pred_pixel - gt_pixel, axis=1)
    return dist / d_torso


# ============================================================
# 五、PCK 计算（式 3.14）
# ============================================================

def compute_pck(norm_errors: np.ndarray, alpha: float) -> float:
    """
    计算 PCK@alpha

    Parameters
    ----------
    norm_errors : ndarray, shape (N,)
        所有关键点的归一化误差
    alpha : float
        PCK 阈值

    Returns
    -------
    float
        PCK 值（0~1）
    """
    return np.mean(norm_errors < alpha)


def evaluate_pck_dataset(
    bp_list: List[np.ndarray],
    ls_list: List[np.ndarray],
    width: int,
    height: int,
    alpha_list: List[float]
) -> Dict[str, float]:
    """
    对多帧数据进行 PCK 评估（单视角）

    Parameters
    ----------
    bp_list : list of ndarray
        BlazePose 输出列表，每帧 shape (33,2)
    ls_list : list of ndarray
        Label Studio 标注列表，每帧 shape (33,2)
    width, height : int
        图像尺寸
    alpha_list : list of float
        PCK 阈值列表

    Returns
    -------
    dict
        PCK@alpha -> 百分比结果
    """
    all_errors = []

    for bp_2d, ls_2d in zip(bp_list, ls_list):
        pred_pixel = blazepose_to_pixel(bp_2d, width, height)
        gt_pixel = labelstudio_to_pixel(ls_2d, width, height)

        d_torso = compute_torso_length(gt_pixel)
        errors = normalized_keypoint_error(pred_pixel, gt_pixel, d_torso)
        all_errors.append(errors)

    all_errors = np.concatenate(all_errors)

    results = {}
    for alpha in alpha_list:
        results[f"PCK@{alpha:.2f}"] = compute_pck(all_errors, alpha) * 100.0

    return results


# ============================================================
# 六、MPE 与融合误差分析（表 3.4）
# ============================================================

def compute_mpe(norm_errors: np.ndarray) -> float:
    """
    Mean Position Error (MPE)

    Parameters
    ----------
    norm_errors : ndarray

    Returns
    -------
    float
        平均归一化误差
    """
    return float(np.mean(norm_errors))


def group_mpe(norm_errors: np.ndarray, indices: List[int]) -> float:
    """
    计算指定关节组的 MPE
    """
    return float(np.mean(norm_errors[indices]))


def evaluate_group_errors(norm_errors: np.ndarray) -> Dict[str, float]:
    """
    计算各关节组的归一化误差
    """
    return {
        name: group_mpe(norm_errors, idx)
        for name, idx in JOINT_GROUPS.items()
    }


def improvement_rate(before: float, after: float) -> float:
    """
    改善率计算
    """
    return (before - after) / before * 100.0


# ============================================================
# 七、示例主函数（可选）
# ============================================================

if __name__ == "__main__":
    print("Evaluation module loaded successfully.")
    print("This file is intended to be imported and used in experiments.")
