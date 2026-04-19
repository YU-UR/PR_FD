import os
import cv2
import numpy as np
import pandas as pd
from project.utils.pose_dual_view import extract_pose_keypoints

# BlazePose 33 keypoints names (官方顺序)
BLAZEPOSE_KEYPOINTS = [
    'nose', 'left_eye_inner', 'left_eye', 'left_eye_outer', 'right_eye_inner', 'right_eye', 'right_eye_outer',
    'left_ear', 'right_ear', 'mouth_left', 'mouth_right',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist',
    'left_pinky', 'right_pinky', 'left_index', 'right_index', 'left_thumb', 'right_thumb',
    'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle',
    'left_heel', 'right_heel', 'left_foot_index', 'right_foot_index'
]

# columns for CSV (time + x,y,z for each keypoint)
COLUMNS = ["TimeStamp"]
for name in BLAZEPOSE_KEYPOINTS:
    COLUMNS += [f"{name}_x", f"{name}_y", f"{name}_z"]


def extract_and_fuse_keypoints(img1, img2, B, X_bar,
                               last_valid_kp1=None, last_valid_kp2=None,
                               max_diff=0.15, min_visibility=0.6):
    """
    输入：两张视角图片（BGR或RGB均可，extract_pose_keypoints 应处理），
          B: basis matrix (shape (99, K))
          X_bar: mean skeleton (shape (99,))
    返回：
      fused_keypoints: np.ndarray (33,3)
      new_last_valid_kp1, new_last_valid_kp2: 用于帧间平滑的最新有效关键点（可能为 None）
    说明：函数不依赖全局文件或 sys.argv，安全可被 import。
    """
    def landmark_distance(p1, p2):
        if p1 is None or p2 is None:
            return np.inf * np.ones(33)
        return np.linalg.norm(p1[:, :3] - p2[:, :3], axis=1)

    def refine_keypoints(current, previous):
        if previous is None:
            return current
        if current is None:
            return previous.copy()
        refined = current.copy()
        diff = landmark_distance(current, previous)
        for i in range(33):
            if current[i, 3] < min_visibility or diff[i] > max_diff:
                refined[i] = previous[i]
        return refined

    # extract_pose_keypoints 返回 ((vis_img1, vis_img2),(kp1, kp2))
    (img1_landmark, img2_landmark), (kp1, kp2) = extract_pose_keypoints(img1, img2)

    kp1 = refine_keypoints(kp1, last_valid_kp1)
    kp2 = refine_keypoints(kp2, last_valid_kp2)

    new_last_valid_kp1 = kp1 if kp1 is not None else last_valid_kp1
    new_last_valid_kp2 = kp2 if kp2 is not None else last_valid_kp2

    # 融合到子空间系数 alpha
    if kp1 is not None and kp2 is not None:
        X_F = kp1[:, :3].reshape(-1)
        X_S = kp2[:, :3].reshape(-1)
        alpha_F = B.T @ (X_F - X_bar)
        alpha_S = B.T @ (X_S - X_bar)
        alpha = (alpha_F + alpha_S) / 2
    elif kp1 is not None:
        X_F = kp1[:, :3].reshape(-1)
        alpha = B.T @ (X_F - X_bar)
    elif kp2 is not None:
        X_S = kp2[:, :3].reshape(-1)
        alpha = B.T @ (X_S - X_bar)
    else:
        alpha = np.zeros(B.shape[1])

    X_fused = np.round(X_bar + B @ alpha, 6)
    fused_keypoints = X_fused.reshape(33, 3)
    return fused_keypoints, new_last_valid_kp1, new_last_valid_kp2


def process_sequence(data_dir, basis_path, mean_path, output_csv=True):
    """
    处理一个包含 camera1/ 和 camera2/ 的目录，返回 DataFrame（每行：timestamp + 99坐标）
    这个函数主要用于命令行批处理或调试。
    """
    cam1_dir = os.path.join(data_dir, "camera1")
    cam2_dir = os.path.join(data_dir, "camera2")
    out_img_dir = os.path.join(data_dir, "output_images")
    os.makedirs(out_img_dir, exist_ok=True)

    B = np.load(basis_path)
    X_bar = np.load(mean_path)

    files1 = set(os.listdir(cam1_dir))
    files2 = set(os.listdir(cam2_dir))
    common_files = sorted(list(files1 & files2))

    last_valid_kp1, last_valid_kp2 = None, None
    results = []

    for fname in common_files:
        img1 = cv2.imread(os.path.join(cam1_dir, fname))
        img2 = cv2.imread(os.path.join(cam2_dir, fname))
        if img1 is None or img2 is None:
            print(f"跳过无法读取的图片: {fname}")
            continue

        fused_kp, last_valid_kp1, last_valid_kp2 = extract_and_fuse_keypoints(
            img1, img2, B, X_bar, last_valid_kp1, last_valid_kp2
        )

        timestamp = fname.replace("_", ":").replace(".png", "")
        results.append(np.concatenate([[timestamp], fused_kp.reshape(-1)]))

    df = pd.DataFrame(results, columns=COLUMNS)
    if output_csv:
        out_csv = os.path.join(data_dir, "fused_skeleton.csv")
        df.to_csv(out_csv, index=False)
        print(f"已输出融合骨架到: {out_csv}")
    return df


if __name__ == "__main__":
    # 命令行入口，仅在直接运行时使用
    import sys
    if len(sys.argv) < 2:
        raise ValueError("请提供数据目录作为参数，如：python skeleton_generator_ed.py ../testdata/train")
    data_dir = os.path.abspath(sys.argv[1])
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    basis_path = os.path.join(project_root, "subspace_output", "basis_matrix.npy")
    mean_path = os.path.join(project_root, "subspace_output", "mean_skeleton.npy")
    process_sequence(data_dir, basis_path, mean_path, output_csv=True)
