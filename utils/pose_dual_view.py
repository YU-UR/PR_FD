#!/usr/bin/env python
# -*- coding: utf-8 -*-

import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
import argparse

import pandas as pd
from matplotlib import font_manager
import os
from mpl_toolkits.mplot3d import Axes3D  # 导入3D绘图模块

# 尝试设置中文字体
try:
    # 对于Windows系统
    if os.name == 'nt':
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun', 'Arial Unicode MS', 'sans-serif']
    # 对于Linux/macOS系统
    else:
        plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Hiragino Sans GB', 'Microsoft YaHei', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
except:
    # 如果设置失败，不要报错，程序会继续使用默认字体
    pass


def extract_pose_keypoints(image1, image2=None):
    """
    从图像中提取BlazePose关键点

    参数:
        image1: 第一个输入图像数据（BGR格式）
        image2: 第二个输入图像数据（BGR格式），可选

    返回:
        如果只输入一个图像：
            image_with_landmarks: 带有关键点和连线的图像
            landmarks_array: 关键点坐标数组 (33个关键点，每个点有x,y,z,visibility)
        如果输入两个图像：
            (image1_with_landmarks, image2_with_landmarks): 两个带有关键点和连线的图像
            (landmarks1_array, landmarks2_array): 两个关键点坐标数组
    """
    # 初始化MediaPipe Pose模型
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    def process_single_image(image):
        if image is None:
            raise ValueError("输入图像为空")

        # 图像预处理
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w, _ = image.shape

        # 使用BlazePose模型进行姿态估计 - 启用GPU加速
        with mp_pose.Pose(static_image_mode=True,
                          model_complexity=1,
                          enable_segmentation=False,
                          smooth_landmarks=True,
                          min_detection_confidence=0.3,
                          ) as pose:
            results = pose.process(image_rgb)

        # 创建一个图像副本用于可视化
        image_with_landmarks = image.copy()

        # 如果检测到关键点，则绘制关键点和连线
        landmarks_array = None
        if results.pose_landmarks:
            # 转换关键点为NumPy数组 (格式: 33 关键点, 每个点包含 x, y, z, visibility)
            landmarks_array = np.zeros((33, 4), dtype=np.float32)
            for idx, landmark in enumerate(results.pose_landmarks.landmark):
                landmarks_array[idx, 0] = round(landmark.x, 6)
                landmarks_array[idx, 1] = round(landmark.y, 6)
                landmarks_array[idx, 2] = round(landmark.z, 6)
                landmarks_array[idx, 3] = round(landmark.visibility, 6)

            # 在图像上绘制关键点和连线
            mp_drawing.draw_landmarks(
                image_with_landmarks,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())

        # 转换回RGB格式用于显示
        image_with_landmarks_rgb = cv2.cvtColor(image_with_landmarks, cv2.COLOR_BGR2RGB)

        return image_with_landmarks_rgb, landmarks_array

    # 处理第一个图像
    image1_with_landmarks, landmarks1 = process_single_image(image1)

    # 如果提供了第二个图像，则处理它
    if image2 is not None:
        image2_with_landmarks, landmarks2 = process_single_image(image2)
        return (image1_with_landmarks, image2_with_landmarks), (landmarks1, landmarks2)

    return image1_with_landmarks, landmarks1


def visualize_dual_view_poses(image1, image2, output_prefix="blazepose"):
    """
    可视化双视角的姿态关键点
    
    参数:
        image1: 第一个视角的图像数据（BGR格式）
        image2: 第二个视角的图像数据（BGR格式）
        output_prefix: 输出文件的前缀名
    """
    # 处理两张图像
    (image1_with_landmarks, image2_with_landmarks), (landmarks1, landmarks2) = extract_pose_keypoints(image1, image2)

    # 创建一个图形来显示两个视角的图像
    plt.figure(figsize=(15, 7))

    # 显示第一个视角
    plt.subplot(1, 2, 1)
    plt.imshow(image1_with_landmarks)
    plt.title("View 1 - BlazePose Keypoints")
    plt.axis('off')

    # 显示第二个视角
    plt.subplot(1, 2, 2)
    plt.imshow(image2_with_landmarks)
    plt.title("View 2 - BlazePose Keypoints")
    plt.axis('off')

    # 保存图像结果
    result_image_path = f"{output_prefix}_dual_view_result.png"
    plt.savefig(result_image_path, dpi=300, bbox_inches='tight')
    print(f"结果图像已保存到: {result_image_path}")

    # 显示图像
    plt.tight_layout()
    # plt.show()

    # 输出关键点信息
    if landmarks1 is not None and landmarks2 is not None:
        print(f"视角1检测到的关键点数量: {landmarks1.shape[0]}")
        print(f"视角2检测到的关键点数量: {landmarks2.shape[0]}")
    else:
        if landmarks1 is None:
            print("视角1未检测到关键点")
        if landmarks2 is None:
            print("视角2未检测到关键点")

    return landmarks1, landmarks2, result_image_path


def visualize_3d_keypoints(landmarks1, landmarks2, output_prefix="blazepose"):
    """
    将两个视角的关键点在3D空间中可视化
    
    参数:
        landmarks1: 第一个视角的关键点数组
        landmarks2: 第二个视角的关键点数组
        output_prefix: 输出文件的前缀名
    """
    if landmarks1 is None or landmarks2 is None:
        print("无法可视化3D关键点：缺少关键点数据")
        return

    # 创建一个3D图形
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制第一个视角的关键点
    x1 = landmarks1[:, 0]
    y1 = landmarks1[:, 1]
    z1 = landmarks1[:, 2]
    ax.scatter(x1, y1, z1, c='r', marker='o', label='View 1')

    # 绘制第二个视角的关键点
    x2 = landmarks2[:, 0]
    y2 = landmarks2[:, 1]
    z2 = landmarks2[:, 2]
    ax.scatter(x2, y2, z2, c='b', marker='^', label='View 2')

    # 绘制连线
    for i in range(len(x1)):
        ax.plot([x1[i], x2[i]], [y1[i], y2[i]], [z1[i], z2[i]], 'g--', alpha=0.3)

    # 设置坐标轴标签
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('3D Pose Keypoints Comparison')

    # 添加图例
    # ax.legend()

    # 保存3D图像
    result_3d_path = f"{output_prefix}_3d_keypoints.png"
    plt.savefig(result_3d_path, dpi=300, bbox_inches='tight')
    print(f"3D关键点可视化已保存到: {result_3d_path}")

    # 显示图像
    plt.tight_layout()
    # plt.show()


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='双视角BlazePose关键点提取')
    parser.add_argument('--image1', type=str, default="../../1.png",
                        help='第一个视角的图像路径 (默认: 1.png)')
    parser.add_argument('--image2', type=str, default="../../2.png",
                        help='第二个视角的图像路径 (默认: 2.png)')
    parser.add_argument('--output', type=str, default="blazepose",
                        help='输出文件前缀 (默认: blazepose)')
    parser.add_argument('--save-csv', type=bool, default=True,
                        help='是否保存关键点到CSV文件 (默认: False)')
    parser.add_argument('--show-3d', type=bool, default=True,
                        help='是否显示3D关键点可视化 (默认: False)')
    return parser.parse_args()


if __name__ == "__main__":
    # 解析命令行参数
    args = parse_arguments()

    # 读取图像
    image1 = cv2.imread(args.image1)
    image2 = cv2.imread(args.image2)

    if image1 is None:
        raise ValueError(f"无法读取图像: {args.image1}")
    if image2 is None:
        raise ValueError(f"无法读取图像: {args.image2}")

    # 提取和可视化关键点
    landmarks1, landmarks2, result_image_path = visualize_dual_view_poses(
        image1, image2, args.output)

    # 将关键点保存到CSV文件（如果需要）
    if args.save_csv and landmarks1 is not None and landmarks2 is not None:
        csv_file1 = f"{args.output}_landmarks_view1.csv"
        csv_file2 = f"{args.output}_landmarks_view2.csv"

        np.savetxt(csv_file1, landmarks1, delimiter=',', fmt=['%.6f', '%.6f', '%.6f', '%.6f'],
                   header="x,y,z,visibility", comments='')
        np.savetxt(csv_file2, landmarks2, delimiter=',', fmt=['%.6f', '%.6f', '%.6f', '%.6f'],
                   header="x,y,z,visibility", comments='')

        print(f"关键点已保存到CSV文件: {csv_file1} 和 {csv_file2}")

    # 添加3D可视化
    if args.show_3d and landmarks1 is not None and landmarks2 is not None:
        try:
            print("正在生成3D可视化...")
            visualize_3d_keypoints(landmarks1, landmarks2, args.output)
        except Exception as e:
            print(f"3D可视化生成失败: {e}")
            import traceback

            traceback.print_exc()
