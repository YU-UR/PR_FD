import json
import os
from pathlib import Path

# ==========================
# 配置
# ==========================

INPUT_JSON = "project-1-at-2026-02-19-08-15-dd958eb3.json"
OUTPUT_DIR = "standard_json"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# BlazePose 33 点标准顺序
BLAZEPOSE_KEYPOINT_ORDER = [
    "nose",
    "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear",
    "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_pinky", "right_pinky",
    "left_index", "right_index",
    "left_thumb", "right_thumb",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_heel", "right_heel",
    "left_foot_index", "right_foot_index"
]


def extract_image_name(img_path):
    """
    /data/upload/1/20c55b7f-2018-07-04T12_04_20.904974.png
    -> 2018-07-04T12_04_20.904974.png
    """
    return img_path.split("-")[-1]


def normalize_label(label):
    """
    Label Studio 标签名 → BlazePose 标准名
    """
    return (
        label.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
    )


# ==========================
# 主流程
# ==========================

with open(INPUT_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

for item in data:
    image_id = extract_image_name(item["img"])

    # 初始化 33x2 数组
    keypoints = [[0.0, 0.0] for _ in range(33)]

    # 建立 label → (x,y) 映射
    label_to_point = {}

    for kp in item["kp-1"]:
        label = normalize_label(kp["keypointlabels"][0])

        # Label Studio 百分比 → 归一化
        x = kp["x"] / 100.0
        y = kp["y"] / 100.0

        label_to_point[label] = [x, y]

    # 按 BlazePose 顺序填充
    for i, name in enumerate(BLAZEPOSE_KEYPOINT_ORDER):
        if name in label_to_point:
            keypoints[i] = label_to_point[name]
        else:
            # 未标注点，保持 (0,0)
            keypoints[i] = [0.0, 0.0]

    output = {
        "image_id": image_id,
        "keypoints": keypoints
    }

    out_path = Path(OUTPUT_DIR) / image_id.replace(".png", ".json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"Saved: {out_path}")
