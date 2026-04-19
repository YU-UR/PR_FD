import os
import numpy as np
import zipfile
import json
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib
from PIL import Image

matplotlib.rcParams['font.sans-serif'] = ['Arial']  # 使用Arial字体
matplotlib.rcParams['axes.unicode_minus'] = False  # 正确显示负号
from typing import Tuple, List, Dict
import argparse
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots


class SubspaceBuilder:
    """形状子空间构建类
    
    该类实现了离线构建形状子空间的功能，包括：
    1. 加载骨骼数据
    2. 构建形状子空间
    3. 保存子空间结果
    4. 生成评价指标和可视化图示
    """

    # 人体骨骼连接定义（适用于33个关节点的骨架）
    # SKELETON_CONNECTIONS = [
    #     (0, 1), (1, 2), (2, 3), (3, 4),  # 头部和脖子
    #     (0, 5), (5, 6), (6, 7),          # 左臂
    #     (0, 8), (8, 9), (9, 10),         # 右臂
    #     (0, 11), (11, 12), (12, 13),     # 躯干
    #     (13, 14), (14, 15), (15, 16),    # 左腿
    #     (13, 17), (17, 18), (18, 19),    # 右腿
    #     (20, 21), (21, 22),              # 左手
    #     (23, 24), (24, 25),              # 右手
    #     (26, 27), (27, 28),              # 左脚
    #     (29, 30), (30, 31),              # 右脚
    #     (32, 0)                          # 鼻子到颈部
    # ]
    SKELETON_CONNECTIONS = [
        # 躯干与头部
        (0, 1), (1, 2), (2, 3), (3, 7),  # 鼻→眼→耳→肩
        (0, 4), (4, 5), (5, 6), (6, 8),  # 另一侧

        # 手臂
        (11, 13), (13, 15),  # 左肩→肘→腕
        (12, 14), (14, 16),  # 右肩→肘→腕
        (11, 12),  # 左右肩连接

        # 腿部
        (23, 25), (25, 27),  # 左臀→膝→踝
        (24, 26), (26, 28),  # 右臀→膝→踝
        (23, 24),  # 左右臀连接

        # 脚部
        (27, 29), (29, 31),  # 左脚
        (28, 30), (30, 32),  # 右脚

        # 身体中轴线
        (11, 23), (12, 24),  # 肩→臀（脊柱）
        (9, 10),  # 左右眼
    ]

    def __init__(self, skeleton_data_path: str, output_path: str, num_components: int = None,
                 variance_threshold: float = 0.98):
        """初始化子空间构建器
        
        Args:
            skeleton_data_path: 骨骼数据路径
            output_path: 输出路径
            num_components: SVD保留的主成分数量，若为None则自动选择
            variance_threshold: 累计解释方差阈值，用于自动选择K
        """
        self.skeleton_data_path = skeleton_data_path
        self.output_path = output_path
        self.num_components = num_components
        self.variance_threshold = variance_threshold
        self.basis_matrix = None  # 基矩阵
        self.mean_skeleton = None  # 平均骨架
        self.singular_values = None  # 奇异值
        self.auto_selected_k = None  # 自动选择的K值

        # 确保输出目录存在
        os.makedirs(output_path, exist_ok=True)

    def load_skeleton_data(self) -> np.ndarray:
        """从ZIP文件中加载骨骼数据
        
        Returns:
            包含所有骨骼样本的numpy数组，形状为(样本数, 关节点数 * 3)
        """
        all_skeletons = []

        # 遍历所有ZIP文件
        for filename in os.listdir(self.skeleton_data_path):
            if filename.endswith('.zip'):
                file_path = os.path.join(self.skeleton_data_path, filename)

                # 创建临时目录用于解压
                temp_dir = os.path.join(self.output_path, 'temp')
                os.makedirs(temp_dir, exist_ok=True)

                # 解压文件
                with zipfile.ZipFile(file_path, 'r') as zip_ref:
                    zip_ref.extractall(temp_dir)

                # 读取解压后的关节点数据（CSV格式）
                for joint_file in os.listdir(temp_dir):
                    if joint_file.endswith('.csv'):
                        try:
                            # 使用numpy加载CSV文件，跳过表头行，并忽略最后一列(LABEL)
                            data = np.genfromtxt(
                                os.path.join(temp_dir, joint_file),
                                delimiter=',',
                                skip_header=1,
                                usecols=range(99)  # 每个关节有x,y,z三个坐标，共33个关节，所以取前99列
                            )

                            # 只取第一行作为样本（如果有多行）
                            if data.ndim > 1:
                                all_skeletons.extend(data)
                            else:
                                all_skeletons.append(data)

                            print(
                                f"Already loaded {joint_file}, data shape: {data.shape if data.ndim > 1 else (1, len(data))}")
                        except Exception as e:
                            print(f"Error reading {joint_file}: {e}")

                # 清理临时目录
                import shutil
                shutil.rmtree(temp_dir)

        result = np.array(all_skeletons)
        print(f"Total loaded {len(result)} skeleton samples, each with dimension: {result.shape[1]}")
        return result

    def build_shape_subspace(self) -> Tuple[np.ndarray, np.ndarray]:
        """离线构建形状子空间
        
        加载3D骨骼样本，计算平均骨架，然后进行SVD分解得到基矩阵
        
        Returns:
            基矩阵和平均骨架的元组
        """
        print("Building shape subspace...")

        # 加载骨骼数据
        skeletons = self.load_skeleton_data()
        print(f"Loaded {len(skeletons)} skeleton samples")

        # 计算平均骨架
        self.mean_skeleton = np.mean(skeletons, axis=0)

        # 去中心化
        centered_skeletons = skeletons - self.mean_skeleton

        # 使用SVD奇异值分解
        U, S, Vt = np.linalg.svd(centered_skeletons, full_matrices=False)

        # 保存奇异值
        self.singular_values = S

        # 计算解释方差比和累积解释方差
        explained_variance = (S ** 2) / (len(skeletons) - 1)
        total_variance = np.sum(explained_variance)
        explained_variance_ratio = explained_variance / total_variance
        cumulative_variance = np.cumsum(explained_variance_ratio)

        # 自动选择K
        if self.num_components is None:
            for k, var in enumerate(cumulative_variance):
                if var >= self.variance_threshold:
                    self.auto_selected_k = k + 1  # 索引从0开始，所以加1
                    break

            if self.auto_selected_k is None:
                # 如果找不到满足阈值的K，就使用所有主成分
                self.auto_selected_k = len(cumulative_variance)

            self.num_components = self.auto_selected_k
            print(
                f"Auto selected K = {self.num_components}, cumulative explained ratio = {cumulative_variance[self.num_components - 1] * 100:.2f}%")

            # 输出K.txt文件
            with open(os.path.join(self.output_path, 'K.txt'), 'w') as f:
                f.write(
                    f"K = {self.num_components}, cumulative explained ratio = {cumulative_variance[self.num_components - 1] * 100:.2f}%")

        # 选择前K个主成分作为基矩阵
        self.basis_matrix = Vt[:self.num_components].T

        # 保存基矩阵和平均骨架
        np.save(os.path.join(self.output_path, 'basis_matrix.npy'), self.basis_matrix)
        np.save(os.path.join(self.output_path, 'mean_skeleton.npy'), self.mean_skeleton)
        np.save(os.path.join(self.output_path, 'singular_values.npy'), self.singular_values)
        np.save(os.path.join(self.output_path, 'explained_variance_ratio.npy'), explained_variance_ratio)

        print(
            f"Top {self.num_components} principal components explained variance ratio: {cumulative_variance[self.num_components - 1]:.4f}")

        return self.basis_matrix, self.mean_skeleton

    def generate_metrics(self) -> Dict:
        """生成子空间构建的评价指标
        
        Returns:
            包含各种指标的字典
        """
        if self.singular_values is None:
            if os.path.exists(os.path.join(self.output_path, 'singular_values.npy')):
                self.singular_values = np.load(os.path.join(self.output_path, 'singular_values.npy'))

                # 加载或计算解释方差比
                if os.path.exists(os.path.join(self.output_path, 'explained_variance_ratio.npy')):
                    explained_variance_ratio = np.load(os.path.join(self.output_path, 'explained_variance_ratio.npy'))
                else:
                    explained_variance = (self.singular_values ** 2) / (len(self.singular_values) - 1)
                    total_variance = np.sum(explained_variance)
                    explained_variance_ratio = explained_variance / total_variance
            else:
                print("Singular values not found, please build the subspace first")
                return {}
        else:
            # 计算解释方差比
            explained_variance = (self.singular_values ** 2) / (len(self.singular_values) - 1)
            total_variance = np.sum(explained_variance)
            explained_variance_ratio = explained_variance / total_variance

        # 检查并设置num_components
        if self.num_components is None:
            # 尝试从K.txt文件读取
            k_file_path = os.path.join(self.output_path, 'K.txt')
            if os.path.exists(k_file_path):
                with open(k_file_path, 'r') as f:
                    k_text = f.read()
                    # 从文本中提取K值
                    try:
                        k_value = int(k_text.split('=')[1].split(',')[0].strip())
                        self.num_components = k_value
                        print(f"Loaded K = {self.num_components} from K.txt")
                    except:
                        # 如果解析失败，使用默认值
                        self.num_components = min(20, len(explained_variance_ratio))
                        print(f"Failed to parse K from K.txt, using default: {self.num_components}")
            else:
                # 如果没有K.txt文件，使用默认值
                self.num_components = min(20, len(explained_variance_ratio))
                print(f"K.txt not found, using default K = {self.num_components}")

        # 计算累积解释方差
        cumulative_variance = np.cumsum(explained_variance_ratio[:self.num_components])

        # 计算信息损失
        information_loss = 1 - cumulative_variance[-1]

        # 生成指标字典
        metrics = {
            'num_components': self.num_components,
            'explained_variance_ratio': explained_variance_ratio[:self.num_components].tolist(),
            'cumulative_variance': cumulative_variance.tolist(),
            'total_explained_variance': cumulative_variance[-1],
            'information_loss': information_loss
        }

        # 保存指标
        with open(os.path.join(self.output_path, 'subspace_metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=4)

        return metrics

    def visualize_results(self):
        """生成子空间构建结果的可视化图表"""
        if self.singular_values is None:
            if os.path.exists(os.path.join(self.output_path, 'singular_values.npy')):
                self.singular_values = np.load(os.path.join(self.output_path, 'singular_values.npy'))

                # 加载或计算解释方差比
                if os.path.exists(os.path.join(self.output_path, 'explained_variance_ratio.npy')):
                    explained_variance_ratio = np.load(os.path.join(self.output_path, 'explained_variance_ratio.npy'))
                else:
                    explained_variance = (self.singular_values ** 2) / (len(self.singular_values) - 1)
                    total_variance = np.sum(explained_variance)
                    explained_variance_ratio = explained_variance / total_variance
            else:
                print("Singular values not found, please build the subspace first")
                return
        else:
            # 计算解释方差比
            explained_variance = (self.singular_values ** 2) / (len(self.singular_values) - 1)
            total_variance = np.sum(explained_variance)
            explained_variance_ratio = explained_variance / total_variance

        # 检查并设置num_components
        if self.num_components is None:
            # 尝试从K.txt文件读取
            k_file_path = os.path.join(self.output_path, 'K.txt')
            if os.path.exists(k_file_path):
                with open(k_file_path, 'r') as f:
                    k_text = f.read()
                    # 从文本中提取K值
                    try:
                        k_value = int(k_text.split('=')[1].split(',')[0].strip())
                        self.num_components = k_value
                        print(f"Loaded K = {self.num_components} from K.txt")
                    except:
                        # 如果解析失败，使用默认值
                        self.num_components = min(20, len(explained_variance_ratio))
                        print(f"Failed to parse K from K.txt, using default: {self.num_components}")
            else:
                # 如果没有K.txt文件，使用默认值
                self.num_components = min(20, len(explained_variance_ratio))
                print(f"K.txt not found, using default K = {self.num_components}")

        # 计算累积解释方差
        cumulative_variance = np.cumsum(explained_variance_ratio[:self.num_components])

        # 创建图像
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # 绘制解释方差比
        ax1.bar(range(1, self.num_components + 1), explained_variance_ratio[:self.num_components])
        ax1.set_title('Principal Component Explained Variance Ratio')
        ax1.set_xlabel('Principal Component')
        ax1.set_ylabel('Explained Variance Ratio')
        ax1.grid(True)

        # 绘制累积解释方差
        ax2.plot(range(1, self.num_components + 1), cumulative_variance, 'o-')
        ax2.set_title('Cumulative Explained Variance')
        ax2.set_xlabel('Number of Principal Components')
        ax2.set_ylabel('Cumulative Explained Variance Ratio')
        ax2.grid(True)

        # 添加98%线
        ax2.axhline(y=0.98, color='r', linestyle='-', label='98% Threshold')

        # 找到累积解释方差达到98%的主成分数量
        for i, var in enumerate(cumulative_variance):
            if var >= 0.98:
                ax2.axvline(x=i + 1, color='g', linestyle='--',
                            label=f'PCs needed for 98%: {i + 1}')
                break

        ax2.legend()

        # 保存图像
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_path, 'subspace_visualization.png'))
        plt.close()

    def visualize_pc_contribution_2d(self, num_pcs: int = 5, show_axes=('X', 'Y')):
        """生成主成分对关节点影响的2D热力图
        
        Args:
            num_pcs: 要可视化的主成分数量，最多显示6个
            show_axes: 要显示的平面，比如 ('X','Y') 或 ('X','Z')
        """
        if self.basis_matrix is None:
            if os.path.exists(os.path.join(self.output_path, 'basis_matrix.npy')):
                self.basis_matrix = np.load(os.path.join(self.output_path, 'basis_matrix.npy'))
            else:
                print("Basis matrix not found, please build the subspace first")
                return

        if self.mean_skeleton is None:
            if os.path.exists(os.path.join(self.output_path, 'mean_skeleton.npy')):
                self.mean_skeleton = np.load(os.path.join(self.output_path, 'mean_skeleton.npy'))
            else:
                print("Mean skeleton not found, please build the subspace first")
                return
                
        # 检查并设置num_components（如果为None）
        if self.num_components is None:
            # 从basis_matrix推断num_components
            self.num_components = self.basis_matrix.shape[1]
            print(f"Setting num_components = {self.num_components} based on basis matrix")

        # 限制最多显示6个主成分（3行2列）
        num_pcs = min(6, num_pcs, self.basis_matrix.shape[1])

        # 假设每个关节点有x,y,z三个坐标
        num_joints = self.basis_matrix.shape[0] // 3

        # 重塑平均骨架为3D形式
        mean_skeleton_3d = self.mean_skeleton.reshape(num_joints, 3)
        
        # 坐标轴索引映射
        axis_map = {'X': 0, 'Y': 1, 'Z': 2}
        idx1, idx2 = axis_map[show_axes[0]], axis_map[show_axes[1]]
        
        # 提取用于绘图的坐标 - 注意这里交换x和y，实现旋转90度
        # 原来的x坐标现在作为y坐标，原来的y坐标现在作为x坐标
        y = mean_skeleton_3d[:, idx1]  # 原来的x现在是y
        x = mean_skeleton_3d[:, idx2]  # 原来的y现在是x
        
        # 固定布局为3行2列
        rows, cols = 3, 2
        
        # 对整个图形应用旋转，将高宽交换，并增加大小
        fig = plt.figure(figsize=(16, 24))  # 使用更大的图形尺寸
        
        # 创建GridSpec对象，为上方留出空间放置colorbar
        gs = plt.GridSpec(rows + 1, cols, height_ratios=[1] + [10] * rows)
        
        # 计算所有主成分的权重，用于统一colorbar的范围
        all_weights = []
        for i in range(num_pcs):
            pc_weights = self.basis_matrix[:, i]
            pc_weights_3d = pc_weights.reshape(num_joints, 3)
            joint_weights = np.sqrt(np.sum(pc_weights_3d ** 2, axis=1))
            all_weights.append(joint_weights)
        
        all_weights = np.concatenate(all_weights)
        vmin, vmax = all_weights.min(), all_weights.max()
        
        # 添加共享的colorbar在顶部
        cbar_ax = fig.add_subplot(gs[0, :])  # 使用第一行作为colorbar
        
        # 创建一个临时的散点图用于colorbar
        temp_sc = plt.scatter([], [], c=[], cmap='Reds', vmin=vmin, vmax=vmax)
        cbar = fig.colorbar(temp_sc, cax=cbar_ax, orientation='horizontal')
        cbar.set_label('Principal Component Influence', fontsize=16)
        cbar.ax.tick_params(labelsize=14)
        
        # 存储所有散点图对象
        scatter_plots = []
        
        # 创建主成分索引映射，实现从左到右，从下到上的排列
        pc_positions = []
        for row in range(rows-1, -1, -1):  # 从下到上
            for col in range(cols):  # 从左到右
                pc_positions.append((row, col))
        
        # 遍历每个主成分
        for i in range(num_pcs):
            # 获取位置索引
            row_idx, col_idx = pc_positions[i]
            
            ax = fig.add_subplot(gs[row_idx + 1, col_idx])  # +1因为第一行用于colorbar
            
            # 获取当前主成分的权重
            pc_weights = self.basis_matrix[:, i]
            pc_weights_3d = pc_weights.reshape(num_joints, 3)
            
            # 计算每个关节点的权重大小（欧氏距离）
            joint_weights = np.sqrt(np.sum(pc_weights_3d ** 2, axis=1))
            
            # 绘制散点图，颜色表示影响强度，使用统一的颜色范围
            sc = ax.scatter(x, y, c=joint_weights, cmap='Reds', s=150, edgecolors='black',
                           vmin=vmin, vmax=vmax)
            scatter_plots.append(sc)
            
            # 添加骨骼连接线 - 注意交换x和y坐标
            for conn in self.SKELETON_CONNECTIONS:
                if conn[0] < num_joints and conn[1] < num_joints:  # 确保关节点索引有效
                    ax.plot([x[conn[0]], x[conn[1]]], [y[conn[0]], y[conn[1]]], 'gray', linewidth=2)
            
            # 设置标题和标签 - 注意交换x和y标签
            ax.set_title(f'Principal Component {i + 1} Joint Contribution', fontsize=18, pad=15)
            ax.set_xlabel(f'{show_axes[1]} Axis', fontsize=14)
            ax.set_ylabel(f'{show_axes[0]} Axis', fontsize=14)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
            
            # 增加刻度标签字体大小
            ax.tick_params(axis='both', which='major', labelsize=12)
        
        # 处理未使用的子图位置
        for i in range(num_pcs, rows * cols):
            row_idx, col_idx = pc_positions[i]
            ax = fig.add_subplot(gs[row_idx + 1, col_idx])
            ax.axis('off')
        
        # 增加一个总标题
        fig.suptitle(f'Principal Component Contributions ({show_axes[0]}-{show_axes[1]} Plane)', 
                    fontsize=24, y=0.98)
        
        plt.tight_layout(rect=[0, 0, 1, 0.95])  # 为总标题留出空间
        
        # 保存图像，先保存为临时文件
        temp_file_path = os.path.join(self.output_path, 'temp_pc_contribution.png')
        plt.savefig(temp_file_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # 使用PIL库读取图像并旋转90度
        img = Image.open(temp_file_path)
        img_rotated = img.transpose(Image.ROTATE_270)  # 旋转270度（右转90度）
        
        # 保存旋转后的图像
        output_file_path = os.path.join(self.output_path, f'pc_contribution_2d_{show_axes[0]}{show_axes[1]}_rotated.png')
        img_rotated.save(output_file_path)
        
        # 删除临时文件
        os.remove(temp_file_path)
        
        print(f"2D PC contribution heatmaps (rotated) saved to {self.output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='子空间构建工具')
    parser.add_argument('--skeleton_data_path', type=str, default="../../org/data/3d_skeleton",
                        help='骨骼数据路径，相对于脚本文件所在目录')
    parser.add_argument('--output_path', type=str, default="../subspace_output",
                        help='输出路径，相对于脚本文件所在目录')
    parser.add_argument('--num_components', type=int, default=None,
                        help='保留的主成分数量，若不指定则自动选择')
    parser.add_argument('--variance_threshold', type=float, default=0.98,
                        help='累计解释方差阈值，用于自动选择K')
    parser.add_argument('--no-visualize-only', dest='visualize_only', action='store_false',
                        help='重新构建子空间而不仅生成可视化结果')
    parser.add_argument('--show-axes', type=str, default='XY', choices=['XY', 'XZ', 'YZ'],
                        help='2D可视化时显示的平面，如XY, XZ或YZ')
    parser.add_argument('--num-pcs', type=int, default=6,
                        help='可视化的主成分数量')
    parser.set_defaults(visualize_only=True)

    args = parser.parse_args()

    # 创建子空间构建器
    builder = SubspaceBuilder(
        skeleton_data_path=args.skeleton_data_path,
        output_path=args.output_path,
        num_components=args.num_components,
        variance_threshold=args.variance_threshold
    )

    if not args.visualize_only:
        # 构建子空间
        builder.build_shape_subspace()

    # 生成指标
    metrics = builder.generate_metrics()
    print("Subspace construction metrics:")
    for key, value in metrics.items():
        if isinstance(value, list):
            print(f"{key}: [array length {len(value)}]")
        else:
            print(f"{key}: {value}")

    # 生成可视化结果
    builder.visualize_results()
    
    # 解析show-axes参数
    axes = tuple(args.show_axes)
    
    # 生成2D主成分贡献热力图
    builder.visualize_pc_contribution_2d(num_pcs=args.num_pcs, show_axes=axes)

    print(f"Visualization results saved to: {args.output_path}")
