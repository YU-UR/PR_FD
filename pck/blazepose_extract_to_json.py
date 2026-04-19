# ============================================================
# blazepose_extract_to_json.py
#
# 功能:
#   - 批量读取双视角图像
#   - 使用 MediaPipe BlazePose 提取 33 个 2D 关键点
#   - 输出为论文实验所需 JSON 格式
#
# 输出格式:
#   experiment/
#     └── blazepose/
#         ├── front/
#         │     ├── frame_xxx.json
#         └── side/
#               ├── frame_xxx.json
#
# JSON 内容:
# {
#   "image_id": "frame_001.jpg",
#   "keypoints": [[x_norm, y_norm], ...]  # 33 x 2
# }
#
# ============================================================

import os
import cv2
import json
import numpy as np
import mediapipe as mp
import sys


# ============================================================
# 一、参数设置
# ============================================================

if len(sys.argv) < 2:
    raise ValueError("用法: python blazepose_extract_to_json.py <DATA_DIR>")

DATA_DIR = os.path.abspath(sys.argv[1])



CAM1_DIR = os.path.join(DATA_DIR, "camera1")  # 前视角
CAM2_DIR = os.path.join(DATA_DIR, "camera2")  # 侧视角

OUT_FRONT_DIR = os.path.join(DATA_DIR, "blazepose", "front")
OUT_SIDE_DIR = os.path.join(DATA_DIR, "blazepose", "side")

os.makedirs(OUT_FRONT_DIR, exist_ok=True)
os.makedirs(OUT_SIDE_DIR, exist_ok=True)


# ============================================================
# 二、BlazePose 初始化
# ============================================================

mp_pose = mp.solutions.pose


pose = mp_pose.Pose(
    static_image_mode=True,
    model_complexity=1,
    enable_segmentation=False,
    smooth_landmarks=True,
    min_detection_confidence=0.3
)


# ============================================================
# 三、单张图像关键点提取
# ============================================================

def extract_2d_keypoints(image_bgr):
    """
    提取 BlazePose 33 个 2D 归一化关键点

    返回:
        ndarray (33, 2)  -> [x_norm, y_norm]
        若检测失败，返回 None
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    if not results.pose_landmarks:
        return None

    keypoints = np.zeros((33, 2), dtype=np.float32)
    for i, lm in enumerate(results.pose_landmarks.landmark):
        keypoints[i, 0] = round(lm.x, 6)
        keypoints[i, 1] = round(lm.y, 6)

    return keypoints


# ============================================================
# 四、批量处理函数
# ============================================================

def process_view(image_dir, output_dir, view_name):
    """
    批量处理单个视角
    """
    image_files = sorted(os.listdir(image_dir))

    print(f"\nProcessing {view_name} view: {len(image_files)} images")

    for fname in image_files:
        if not fname.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        img_path = os.path.join(image_dir, fname)
        image = cv2.imread(img_path)

        if image is None:
            print(f"[Warning] Failed to read image: {fname}")
            continue

        keypoints = extract_2d_keypoints(image)

        if keypoints is None:
            print(f"[Warning] No pose detected in: {fname}")
            continue

        json_data = {
            "image_id": fname,
            "keypoints": keypoints.tolist()
        }

        out_name = os.path.splitext(fname)[0] + ".json"
        out_path = os.path.join(output_dir, out_name)

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(json_data, f, indent=2)

    print(f"Saved results to: {output_dir}")


# ============================================================
# 五、主流程
# ============================================================

def main():
    process_view(CAM1_DIR, OUT_FRONT_DIR, "Front")
    process_view(CAM2_DIR, OUT_SIDE_DIR, "Side")
    pose.close()
    print("\nBlazePose keypoint extraction finished.")


if __name__ == "__main__":
    main()
