

<think>

用户想要我更详细地解释每个公式和符号的含义。我需要系统地整理并解释清楚每个组成部分。

</think>

## 动态多模态图构建公式详解

### 1. **基础符号定义**

**输入数据维度：**
- \(B\): 批次大小
- \(T\): 时间步长度
- \(D\): 特征维度（映射后的统一维度）
- \(N_{K} = 33\): 关键点数量
- \(N_{S} = 5\): 传感器数量
- \(N = N_{K} + N_{S} = 38\): 总节点数

**输入特征表示：**
- \(\mathbf{X}_t \in \mathbb{R}^{B \times 38 \times D}\): 时刻\(t\)的所有节点特征
- \(\mathbf{h}_i^K \in \mathbb{R}^{D}\): 第\(i\)个关键点的特征向量
- \(\mathbf{h}_j^S \in \mathbb{R}^{D}\): 第\(j\)个传感器的特征向量

### 2. **邻接矩阵分块结构**

$$
\mathbf{A}_t = \begin{bmatrix}
\mathbf{A}_{KK}^t & \mathbf{A}_{KS}^t \\
\mathbf{A}_{SK}^t & \mathbf{A}_{SS}^t
\end{bmatrix} \in \mathbb{R}^{38 \times 38}
$$

**各子矩阵含义：**
- \(\mathbf{A}_{KK}^t \in \mathbb{R}^{33 \times 33}\): 关键点到关键点的边权重矩阵
- \(\mathbf{A}_{KS}^t \in \mathbb{R}^{33 \times 5}\): 关键点到传感器的边权重矩阵
- \(\mathbf{A}_{SK}^t \in \mathbb{R}^{5 \times 33}\): 传感器到关键点的边权重矩阵
- \(\mathbf{A}_{SS}^t \in \mathbb{R}^{5 \times 5}\): 传感器到传感器的边权重矩阵

### 3. **关键点间连接权重计算**

$$
\mathbf{A}_{KK}^t(i,j) = \sigma\left(\mathbf{W}_1^T[\mathbf{h}_i^K \| \mathbf{h}_j^K] + \alpha \cdot \mathbf{S}_{ij}^{prior}\right)
$$

**符号解释：**
- \(\mathbf{A}_{KK}^t(i,j)\): 关键点\(i\)到关键点\(j\)的边权重
- \(\sigma(\cdot)\): Sigmoid激活函数，将输出限制在\([0,1]\)
- \(\mathbf{W}_1 \in \mathbb{R}^{2D \times 1}\): 可学习的权重参数
- \([\mathbf{h}_i^K \| \mathbf{h}_j^K] \in \mathbb{R}^{2D}\): 两个关键点特征的拼接
- \(\alpha \in \mathbb{R}\): 先验知识的权重系数（可学习标量）
- \(\mathbf{S}_{ij}^{prior} \in \{0,1\}\): 先验骨架连接矩阵（人体骨架结构）

### 4. **跨模态连接权重计算**

$$
\mathbf{A}_{KS}^t(i,j) = \text{softmax}_j\left(\frac{(\mathbf{W}_2 \mathbf{h}_i^K)^T (\mathbf{W}_3 \mathbf{h}_j^S)}{\sqrt{D}} + \beta \cdot \mathbf{M}_{ij}\right)
$$

**符号解释：**
- \(\mathbf{A}_{KS}^t(i,j)\): 关键点\(i\)到传感器\(j\)的边权重
- \(\text{softmax}_j\): 对\(j\)维度（传感器维度）进行softmax归一化
- \(\mathbf{W}_2, \mathbf{W}_3 \in \mathbb{R}^{D \times D}\): 投影矩阵（类似Query和Key）
- \(\sqrt{D}\): 缩放因子，防止点积过大
- \(\beta \in \mathbb{R}\): 绑定关系的重要性权重（可学习）
- \(\mathbf{M}_{ij}\): 绑定关系矩阵

**绑定关系矩阵定义：**
$$
\mathbf{M}_{ij} = \begin{cases}
1, & \text{如果关键点} i \text{是5个绑定点之一且与传感器} j \text{对应} \\
\epsilon, & \text{否则（}\epsilon \text{是小常数，如}0.01\text{）}
\end{cases}
$$

### 5. **时空动态调制机制**

$$
\mathbf{A}_t^{final} = \mathbf{A}_t^{base} \odot \mathbf{G}_t + \mathbf{A}_t^{learned}
$$

**符号解释：**
- \(\mathbf{A}_t^{final}\): 最终的动态邻接矩阵
- \(\mathbf{A}_t^{base}\): 基础邻接矩阵（由上述方法计算得到）
- \(\odot\): Hadamard积（逐元素相乘）
- \(\mathbf{G}_t \in \mathbb{R}^{38 \times 38}\): 时空门控矩阵
- \(\mathbf{A}_t^{learned} \in \mathbb{R}^{38 \times 38}\): 完全可学习的残差邻接矩阵

**时空门控计算：**
$$
\mathbf{G}_t = \sigma\left(\text{MLP}\left(\text{AvgPool}(\mathbf{X}_t) \| \text{AvgPool}(\mathbf{X}_{t-1})\right)\right)
$$

- \(\text{AvgPool}(\mathbf{X}_t) \in \mathbb{R}^{D}\): 对所有节点特征求平均
- \(\|\): 特征拼接操作
- \(\text{MLP}\): 多层感知机，输入\(2D\)维，输出\(38 \times 38\)维

### 6. **多尺度图卷积操作**

$$
\mathbf{H}_t^{(l+1)} = \sum_{k=0}^{K} \mathbf{A}_t^k \mathbf{H}_t^{(l)} \mathbf{W}_k^{(l)} + \gamma \cdot \text{CrossModal}(\mathbf{H}_t^{(l)})
$$

**符号解释：**
- \(\mathbf{H}_t^{(l)} \in \mathbb{R}^{B \times 38 \times D}\): 第\(l\)层的节点特征
- \(K\): 切比雪夫多项式的阶数（通常取2或3）
- \(\mathbf{A}_t^k\): 邻接矩阵的\(k\)次幂
- \(\mathbf{W}_k^{(l)} \in \mathbb{R}^{D \times D}\): 第\(k\)阶的权重矩阵
- \(\gamma \in \mathbb{R}\): 跨模态注意力的权重系数

### 7. **跨模态注意力机制**

$$
\text{CrossModal}(\mathbf{H}) = \text{Concat}\left[\text{Attn}_{K \rightarrow S}(\mathbf{H}), \text{Attn}_{S \rightarrow K}(\mathbf{H})\right]
$$

**具体计算：**
$$
\text{Attn}_{K \rightarrow S}(\mathbf{H}) = \text{softmax}\left(\frac{\mathbf{Q}_K \mathbf{K}_S^T}{\sqrt{D}}\right) \mathbf{V}_S
$$

其中：
- \(\mathbf{Q}_K = \mathbf{H}_{[1:33,:]} \mathbf{W}_Q^{KS}\): 关键点作为Query
- \(\mathbf{K}_S = \mathbf{H}_{[34:38,:]} \mathbf{W}_K^{KS}\): 传感器作为Key
- \(\mathbf{V}_S = \mathbf{H}_{[34:38,:]} \mathbf{W}_V^{KS}\): 传感器作为Value
- \(\mathbf{W}_Q^{KS}, \mathbf{W}_K^{KS}, \mathbf{W}_V^{KS} \in \mathbb{R}^{D \times D}\): 投影矩阵

### 8. **特征相似度驱动的图结构**

$$
\mathbf{A}_{sim}^t(i,j) = \exp\left(-\frac{\|\mathbf{f}_i^t - \mathbf{f}_j^t\|^2}{2\tau^2}\right) \cdot \mathbb{1}_{(i,j) \in \mathcal{N}}
$$

**符号解释：**
- \(\mathbf{f}_i^t \in \mathbb{R}^{D}\): 节点\(i\)在时刻\(t\)的特征
- \(\|\cdot\|^2\): L2范数的平方（欧氏距离）
- \(\tau\): 温度参数，控制相似度的敏感程度
- \(\mathbb{1}_{(i,j) \in \mathcal{N}}\): 指示函数，限制只在邻域内计算
- \(\mathcal{N}\): 预定义的邻域集合（如k近邻或距离阈值内）

### 9. **最终动态邻接矩阵融合**

$$
\mathbf{A}^{dynamic}_t = \lambda_1 \mathbf{A}^{prior} + \lambda_2 \mathbf{A}^{learned}_t + \lambda_3 \mathbf{A}_{sim}^t
$$

**权重系数：**
- \(\lambda_1, \lambda_2, \lambda_3 \in [0,1]\): 平衡系数，满足\(\lambda_1 + \lambda_2 + \lambda_3 = 1\)
- \(\mathbf{A}^{prior}\): 先验结构（骨架连接+传感器绑定）
- \(\mathbf{A}^{learned}_t\): 数据驱动学习的动态结构
- \(\mathbf{A}_{sim}^t\): 特征相似性驱动的自适应结构

### 10. **传感器间连接权重**

$$
\mathbf{A}_{SS}^t(i,j) = \text{ReLU}\left(\mathbf{w}_s^T \text{tanh}(\mathbf{W}_s[\mathbf{h}_i^S \| \mathbf{h}_j^S \| |\mathbf{h}_i^S - \mathbf{h}_j^S|])\right)
$$

**符号解释：**
- \(|\mathbf{h}_i^S - \mathbf{h}_j^S|\): 特征差异的绝对值（逐元素）
- \(\mathbf{W}_s \in \mathbb{R}^{3D \times D_{hidden}}\): 隐层投影矩阵
- \(\mathbf{w}_s \in \mathbb{R}^{D_{hidden}}\): 输出投影向量
- \(\text{ReLU}\): 确保边权重非负

这种详细的公式设计确保了：
1. **多模态融合**：通过不同的权重计算方式处理异质节点
2. **动态适应**：根据时序特征动态调整图结构
3. **先验知识利用**：保留人体骨架和传感器绑定的结构信息
4. **端到端学习**：所有参数可通过梯度反向传播优化