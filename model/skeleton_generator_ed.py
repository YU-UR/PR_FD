import os
import cv2
import numpy as np
import pandas as pd
# import matplotlib.pyplot as plt
from project.utils.pose_dual_view import extract_pose_keypoints

# GPU配置
# def setup_gpu():
#     """设置GPU加速"""
#     # 设置MediaPipe使用GPU
#     os.environ['MEDIAPIPE_USE_GPU'] = '1'
#
#     # 检查CUDA是否可用
#     try:
#         import torch
#         if torch.cuda.is_available():
#             print(f"CUDA可用，GPU设备: {torch.cuda.get_device_name(0)}")
#             print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
#         else:
#             print("CUDA不可用，将使用CPU")
#     except ImportError:
#         print("PyTorch未安装，无法检测CUDA")
#
#     # 检查OpenCV GPU支持
#     try:
#         gpu_count = cv2.cuda.getCudaEnabledDeviceCount()
#         if gpu_count > 0:
#             print(f"OpenCV GPU支持: {gpu_count} 个GPU设备")
#         else:
#             print("OpenCV GPU支持不可用")
#     except:
#         print("OpenCV GPU支持不可用")

# 在脚本开始时调用GPU设置
# setup_gpu()

# Euclidean Distance
# 路径配置，硬编码
# # ==================单独验证=========================================
# CAM1_DIR = os.path.join(os.path.dirname(__file__), '../testdata/val/camera1')
# CAM2_DIR = os.path.join(os.path.dirname(__file__), '../testdata/val/camera2')
# BASIS_PATH = os.path.join(os.path.dirname(__file__), '../subspace_output/basis_matrix.npy')
# MEAN_PATH = os.path.join(os.path.dirname(__file__), '../subspace_output/mean_skeleton.npy')
# OUT_CSV = os.path.join(os.path.dirname(__file__), '../testdata/val/fused_skeleton.csv')
# OUT_IMG_DIR = os.path.join(os.path.dirname(__file__), '../testdata/val/output_images')
# # ===========================================================


# =======================可训练时，调用=========================================
import sys

# 获取传入的数据目录（如 ../testdata/train）
if len(sys.argv) < 2:
    raise ValueError("请提供数据目录作为参数，如：python skeleton_generator_ed.py ../testdata/train")
DATA_DIR = os.path.abspath(sys.argv[1])

# 数据目录中的双视角图像路径
CAM1_DIR = os.path.join(DATA_DIR, 'camera1')
CAM2_DIR = os.path.join(DATA_DIR, 'camera2')

# print(f"DATA_DIR: {DATA_DIR}")
# print(f"CAM1_DIR: {CAM1_DIR}")
# print(f"CAM2_DIR: {CAM2_DIR}")
# 输出文件路径
OUT_CSV = os.path.join(DATA_DIR, 'fused_skeleton.csv')
OUT_IMG_DIR = os.path.join(DATA_DIR, 'output_images')

# 获取项目根目录（假设当前文件是 project/model/skeleton_generator_ed.py）
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# 静态资源路径（basis矩阵与均值骨架）
BASIS_PATH = os.path.join(PROJECT_ROOT, 'subspace_output', 'basis_matrix.npy')
MEAN_PATH = os.path.join(PROJECT_ROOT, 'subspace_output', 'mean_skeleton.npy')
# ==============================================================


# 读取基矩阵和均值骨架
B = np.load(BASIS_PATH)  # (99, K)
X_bar = np.load(MEAN_PATH)  # (99,)

# 获取camera1和camera2下的所有图片名（取交集，按时间排序）
files1 = set(os.listdir(CAM1_DIR))
files2 = set(os.listdir(CAM2_DIR))
common_files = sorted(list(files1 & files2))

results = []
os.makedirs(OUT_IMG_DIR, exist_ok=True)

# BlazePose 33个关键点名称（官方顺序）
BLAZEPOSE_KEYPOINTS = [
    'nose', 'left_eye_inner', 'left_eye', 'left_eye_outer', 'right_eye_inner', 'right_eye', 'right_eye_outer',
    'left_ear', 'right_ear', 'mouth_left', 'mouth_right',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist',
    'left_pinky', 'right_pinky', 'left_index', 'right_index', 'left_thumb', 'right_thumb',
    'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle',
    'left_heel', 'right_heel', 'left_foot_index', 'right_foot_index']

# 生成列名（只输出x,y,z）
columns = ['TimeStamp']  # 添加时间戳列
for name in BLAZEPOSE_KEYPOINTS:
    columns += [f'{name}_x', f'{name}_y', f'{name}_z']

all_visibilities = []
all_differences = []


# 新增帧间差值判断（欧氏距离）
def landmark_distance(p1, p2):
    if p1 is None or p2 is None:
        return np.inf * np.ones(33)
    return np.linalg.norm(p1[:, :3] - p2[:, :3], axis=1)


# 增加最大变化阈值（如0.15）用于剔除突变;如有误替可增加到0.2；在0.15左侧较多表示：大多数关键点在相邻帧之间变化非常平稳
def refine_keypoints(current, previous, max_diff=0.15, min_visibility=0.6):
    if previous is None:
        return current
    if current is None:
        return previous.copy()

    refined = current.copy()
    diff = landmark_distance(current, previous)
    vis = current[:, 3]
    all_differences.extend(diff)
    all_visibilities.extend(vis)

    for i in range(33):
        if current[i, 3] < min_visibility or diff[i] > max_diff:  # 0.8-1.0较多表示绝大多数关键点都被高置信度准确检测。
            refined[i] = previous[i]
    return refined


last_valid_kp1, last_valid_kp2 = None, None

# 阈值设置（置信度，欧氏距离）
MIN_VISIBILITY = 0.6
MAX_DIFF = 0.15


# 新增：封装为函数，便于推理时直接调用

def extract_and_fuse_keypoints(img1, img2, B, X_bar, last_valid_kp1=None, last_valid_kp2=None,
                               max_diff=0.15, min_visibility=0.6):
    """
    输入两张图片，返回融合后的33x3关键点（np.ndarray），以及最新的last_valid_kp1/kp2
    """

    def landmark_distance(p1, p2):
        if p1 is None or p2 is None:
            return np.inf * np.ones(33)
        return np.linalg.norm(p1[:, :3] - p2[:, :3], axis=1)

    def refine_keypoints(current, previous, max_diff=0.15, min_visibility=0.6):
        if previous is None:
            return current
        if current is None:
            return previous.copy()
        refined = current.copy()
        diff = landmark_distance(current, previous)
        vis = current[:, 3]
        for i in range(33):
            if current[i, 3] < min_visibility or diff[i] > max_diff:
                refined[i] = previous[i]
        return refined

    (img1_landmark, img2_landmark), (kp1, kp2) = extract_pose_keypoints(img1, img2)
    kp1 = refine_keypoints(kp1, last_valid_kp1, max_diff=max_diff, min_visibility=min_visibility)
    kp2 = refine_keypoints(kp2, last_valid_kp2, max_diff=max_diff, min_visibility=min_visibility)
    # 更新有效关键点记录
    new_last_valid_kp1 = last_valid_kp1
    new_last_valid_kp2 = last_valid_kp2
    if kp1 is not None:
        new_last_valid_kp1 = kp1
    if kp2 is not None:
        new_last_valid_kp2 = kp2
    # 融合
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


for fname in common_files:
    img1_path = os.path.join(CAM1_DIR, fname)
    img2_path = os.path.join(CAM2_DIR, fname)
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    if img1 is None or img2 is None:
        print(f"跳过无法读取的图片: {fname}")
        continue

    # 提取双视角关键点
    (img1_landmark, img2_landmark), (kp1, kp2) = extract_pose_keypoints(img1, img2)

    # 关键点帧间鲁棒补全
    kp1 = refine_keypoints(kp1, last_valid_kp1, max_diff=MAX_DIFF, min_visibility=MIN_VISIBILITY)
    kp2 = refine_keypoints(kp2, last_valid_kp2, max_diff=MAX_DIFF, min_visibility=MIN_VISIBILITY)

    # 更新有效关键点记录
    if kp1 is not None:
        last_valid_kp1 = kp1
    if kp2 is not None:
        last_valid_kp2 = kp2

    # 保存双视角带关键点拼接图像
    vis_img = np.concatenate([img1_landmark, img2_landmark], axis=1)
    out_img_path = os.path.join(OUT_IMG_DIR, f"{os.path.splitext(fname)[0]}_dual_view.png")
    vis_img_bgr = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(out_img_path, vis_img_bgr)

    # 处理关键点检测结果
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

    # 重建骨架
    X_fused = np.round(X_bar + B @ alpha, 6)
    # 从文件名中提取时间戳（将下划线替换为冒号）
    timestamp = fname.replace('_', ':').replace('.png', '')
    results.append(np.concatenate([[timestamp], X_fused]))


# 写入csv
results = np.array(results)  # shape: (N, 100) - 99个关键点坐标 + 1个时间戳
df = pd.DataFrame(results, columns=columns)
df.to_csv(OUT_CSV, index=False, header=True)
print(f"已输出融合骨架到: {OUT_CSV}")

# if __name__ == "__main__":
#     import sys
#     if len(sys.argv) < 2:
#         raise ValueError("请提供数据目录作为参数，如：python skeleton_generator_ed.py ../testdata/train")
#     # 运行脚本的主逻辑

# # 生成统计图，帮助选择合理阈值
# plt.figure(figsize=(12, 5))
# plt.subplot(1, 2, 1)
# plt.hist(all_visibilities, bins=30, color='blue', alpha=0.7)
# plt.axvline(x=MIN_VISIBILITY, color='red', linestyle='--', label=f'Current Threshold = {MIN_VISIBILITY}')
# plt.title('Visibility Distribution')
# plt.xlabel('Visibility Score')
# plt.ylabel('Count')
# plt.legend()

# plt.subplot(1, 2, 2)
# plt.hist(all_differences, bins=30, color='green', alpha=0.7)
# plt.axvline(x=MAX_DIFF, color='red', linestyle='--', label=f'Current Threshold = {MAX_DIFF}')
# plt.title('Per-point Frame-to-Frame Distance')
# plt.xlabel('Euclidean Distance')
# plt.ylabel('Count')
# plt.legend()

# plt.tight_layout()
# plt.savefig(os.path.join(OUT_IMG_DIR, 'threshold_stats.png'))
# print("可视化统计图已保存：threshold_stats.png")
