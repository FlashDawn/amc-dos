# AMC-DOS模型数学公式

## 1. 模型基本结构

AMC-DOS（Awareness-Motivation-Capability Data-Oriented System）模型是一个基于差序格局网络的数据要素流通网络扩散模型。

### 1.1 网络表示

设网络 $G = (V, E)$ 包含 $N$ 个节点，邻接矩阵为 $\mathbf{W} \in \mathbb{R}^{N \times N}$，归一化后的权重矩阵为：

$$\mathbf{W}_{ij} = \frac{W_{ij}}{\sum_{j=1}^{N} W_{ij} + \epsilon}$$

其中 $\epsilon = 10^{-9}$ 用于数值稳定性。

网络分为5层：$L_1$（中心层）、$L_2$（第二层）、$L_3$（第三层）、$L_4$（第四层）、$L_5$（第五层）。

---

## 2. 状态变量定义

对于每个节点 $i \in \{1, 2, \ldots, N\}$，在时刻 $t$ 定义以下状态变量：

### 2.1 基础状态变量

- **察觉水平**：$A_i(t) \in [0, 1]$
- **动机水平**：$M_i(t) \in [0, 1]$
- **综合能力**：$C_i(t) \in [0, 1]$

### 2.2 三维能力变量（数据要素特色）

- **数据积累能力**：$C_{data,i}(t) \in [0, 1]$
- **算法能力**：$C_{algo,i}(t) \in [0, 1]$
- **算力支撑**：$C_{comp,i}(t) \in [0, 1]$

### 2.3 数据要素特有变量

- **数据价值识别**：$R_{data,i} \in [0, 1]$（基于数据相关性，初始化后固定）
- **数据产品价值识别**：$P_{val,i} \in [0, 1]$（初始化后固定）

### 2.4 机制状态变量

- **学习完毕状态**：$S_{learned,i}(t) \in \{0, 1\}$
- **发信状态**：$S_{signal,i}(t) \in \{0, 1\}$

### 2.5 节点属性变量

- **外部刺激**：$I_i \in [0, 1]$（基于差序格局分层，初始化后固定）
- **节点权重**：$\omega_i \in [0, 0.3]$（用于能力更新，初始化后固定）

---

## 3. 初始化公式

### 3.1 基于差序格局的分层初始化

对于节点 $i$ 属于第 $l$ 层 $L_l$（$l \in \{1, 2, 3, 4, 5\}$）：

#### Layer 1（中心层）

$$A_i(0) \sim \mathcal{N}(0.9, 0.05^2), \quad \text{clip to } [0.8, 1.0]$$
$$M_i(0) \sim \mathcal{N}(0.9, 0.05^2), \quad \text{clip to } [0.8, 1.0]$$
$$C_{data,i}(0) \sim \mathcal{N}(0.9, 0.05^2), \quad \text{clip to } [0.8, 1.0]$$
$$C_{algo,i}(0) \sim \mathcal{N}(0.9, 0.05^2), \quad \text{clip to } [0.8, 1.0]$$
$$C_{comp,i}(0) \sim \mathcal{N}(0.9, 0.05^2), \quad \text{clip to } [0.8, 1.0]$$

#### Layer 2

$$A_i(0) \sim \mathcal{N}(0.7, 0.05^2), \quad \text{clip to } [0.6, 0.8]$$
$$M_i(0) \sim \mathcal{N}(0.7, 0.05^2), \quad \text{clip to } [0.6, 0.8]$$
$$C_{data,i}(0) \sim \mathcal{N}(0.7, 0.05^2), \quad \text{clip to } [0.6, 0.8]$$
$$C_{algo,i}(0) \sim \mathcal{N}(0.7, 0.05^2), \quad \text{clip to } [0.6, 0.8]$$
$$C_{comp,i}(0) \sim \mathcal{N}(0.7, 0.05^2), \quad \text{clip to } [0.6, 0.8]$$

#### Layer 3

$$A_i(0) \sim \mathcal{N}(0.5, 0.05^2), \quad \text{clip to } [0.4, 0.6]$$
$$M_i(0) \sim \mathcal{N}(0.5, 0.05^2), \quad \text{clip to } [0.4, 0.6]$$
$$C_{data,i}(0) \sim \mathcal{U}(0, 1) / 2$$
$$C_{algo,i}(0) \sim \mathcal{U}(0, 1) / 2$$
$$C_{comp,i}(0) \sim \mathcal{U}(0, 1) / 2$$

#### Layer 4

$$A_i(0) \sim \mathcal{N}(0.3, 0.05^2), \quad \text{clip to } [0.2, 0.4]$$
$$M_i(0) \sim \mathcal{N}(0.3, 0.05^2), \quad \text{clip to } [0.2, 0.4]$$
$$C_{data,i}(0) \sim \mathcal{U}(0, 1) / 3$$
$$C_{algo,i}(0) \sim \mathcal{U}(0, 1) / 3$$
$$C_{comp,i}(0) \sim \mathcal{U}(0, 1) / 3$$

#### Layer 5

$$A_i(0) \sim \mathcal{N}(0.1, 0.05^2), \quad \text{clip to } [0.0, 0.2]$$
$$M_i(0) \sim \mathcal{N}(0.1, 0.05^2), \quad \text{clip to } [0.0, 0.2]$$
$$C_{data,i}(0) \sim \mathcal{U}(0, 1) / 4$$
$$C_{algo,i}(0) \sim \mathcal{U}(0, 1) / 4$$
$$C_{comp,i}(0) \sim \mathcal{U}(0, 1) / 4$$

### 3.2 综合能力初始化

$$C_i(0) = \frac{C_{data,i}(0) + C_{algo,i}(0) + C_{comp,i}(0)}{3}$$

### 3.3 数据要素变量初始化

$$R_{data,i} \sim \mathcal{U}(r_l^{\min}, r_l^{\max})$$
$$P_{val,i} \sim \mathcal{U}(p_l^{\min}, p_l^{\max})$$

其中 $(r_l^{\min}, r_l^{\max})$ 和 $(p_l^{\min}, p_l^{\max})$ 依赖于层 $l$。

### 3.4 外部刺激初始化

$$I_i = \xi_i \cdot I_{base}$$

其中 $\xi_i$ 基于分层正态分布，$I_{base}$ 为基础外部刺激参数。

### 3.5 节点权重初始化

$$\omega_i \sim \mathcal{N}(\mu_l, 0.05^2), \quad \text{clip to } [0, 0.3]$$

其中 $\mu_l$ 依赖于层 $l$。

---

## 4. 状态更新公式

### 4.1 察觉层（A）更新

察觉层更新包含**数据价值识别**和**数据产品价值识别**两部分：

#### 4.1.1 察觉因子计算

$$f_{aware,i} = \frac{R_{data,i} \cdot d_{base} + P_{val,i}}{2}$$

其中 $d_{base}$ 为数据价值识别基础值。

#### 4.1.2 察觉增量

$$\Delta A_i(t) = \alpha_A \cdot I_i + \beta_A \cdot \left(\sum_{j=1}^{N} W_{ij} A_j(t) - A_i(t)\right) + \gamma_A \cdot M_i(t) \cdot (1 - A_i(t)) \cdot f_{aware,i}$$

#### 4.1.3 察觉更新（仅未学习节点）

$$A_i(t+1) = \begin{cases}
A_i(t) + \Delta A_i(t) \cdot \Delta t & \text{if } S_{learned,i}(t) = 0 \\
A_i(t) & \text{if } S_{learned,i}(t) = 1
\end{cases}$$

$$A_i(t+1) = \text{clip}(A_i(t+1), 0, 1)$$

---

### 4.2 动机层（M）更新

#### 4.2.1 邻居发信比例

$$r_i(t) = 1 + \frac{1}{|\mathcal{N}_i|} \sum_{j \in \mathcal{N}_i} S_{signal,j}(t)$$

其中 $\mathcal{N}_i = \{j : W_{ij} > 0\}$ 为节点 $i$ 的邻居集合，$|\mathcal{N}_i|$ 为邻居数量。

#### 4.2.2 未学习节点的动机更新

如果 $S_{learned,i}(t) = 0$：

$$\Delta M_i^{(neighbor)}(t) = \frac{\sum_{j \in \mathcal{N}_i^{signal}} W_{ij} M_j(t)}{\sum_{j \in \mathcal{N}_i^{signal}} W_{ij}} - M_i(t)$$

其中 $\mathcal{N}_i^{signal} = \{j \in \mathcal{N}_i : S_{signal,j}(t) = 1\}$ 为发信邻居集合。

$$M_i(t+1) = \eta_i \cdot M_i(t) + \Delta M_i^{(neighbor)}(t) \cdot I_i + r_i(t) \cdot I_i$$

如果无发信邻居：

$$M_i(t+1) = \eta_i \cdot M_i(t) + r_i(t) \cdot I_i$$

#### 4.2.3 已学习节点的动机更新

如果 $S_{learned,i}(t) = 1$：

$$\Delta M_i^{(learned)}(t) = r_i(t) \cdot \left(\frac{t+1}{t}\right)$$

$$M_i(t+1) = \eta_i \cdot M_i(t) + \Delta M_i^{(learned)}(t) \cdot I_i$$

#### 4.2.4 动机约束

$$M_i(t+1) = \text{clip}(M_i(t+1), 0, 1)$$

---

### 4.3 能力层（C）更新（能力差学习机制）

#### 4.3.1 三维能力学习增量（仅未学习节点）

如果 $S_{learned,i}(t) = 0$ 且有发信邻居：

**数据积累能力学习**：
$$C_{data,i}^{(learn)}(t) = \sum_{j \in \mathcal{N}_i^{signal}} \mathbb{1}\{C_{data,j}(t) > C_{data,i}(t)\} \cdot W_{ij} \cdot (C_{data,j}(t) - C_{data,i}(t))$$

$$W_{data,i}^{(sum)} = \sum_{j \in \mathcal{N}_i^{signal}} \mathbb{1}\{C_{data,j}(t) > C_{data,i}(t)\} \cdot W_{ij}$$

如果 $W_{data,i}^{(sum)} > 0$：
$$\Delta C_{data,i}(t) = \left(\frac{C_{data,i}^{(learn)}(t)}{W_{data,i}^{(sum)}} - C_{data,i}(t)\right) \cdot I_i$$
$$C_{data,i}(t+1) = (\eta_i + \omega_i) \cdot C_{data,i}(t) + \Delta C_{data,i}(t)$$

否则：
$$C_{data,i}(t+1) = (\eta_i + \omega_i) \cdot C_{data,i}(t)$$

**算法能力学习**（类似）：
$$C_{algo,i}^{(learn)}(t) = \sum_{j \in \mathcal{N}_i^{signal}} \mathbb{1}\{C_{algo,j}(t) > C_{algo,i}(t)\} \cdot W_{ij} \cdot (C_{algo,j}(t) - C_{algo,i}(t))$$

$$W_{algo,i}^{(sum)} = \sum_{j \in \mathcal{N}_i^{signal}} \mathbb{1}\{C_{algo,j}(t) > C_{algo,i}(t)\} \cdot W_{ij}$$

如果 $W_{algo,i}^{(sum)} > 0$：
$$\Delta C_{algo,i}(t) = \left(\frac{C_{algo,i}^{(learn)}(t)}{W_{algo,i}^{(sum)}} - C_{algo,i}(t)\right) \cdot I_i$$
$$C_{algo,i}(t+1) = (\eta_i + \omega_i) \cdot C_{algo,i}(t) + \Delta C_{algo,i}(t)$$

否则：
$$C_{algo,i}(t+1) = (\eta_i + \omega_i) \cdot C_{algo,i}(t)$$

**算力支撑学习**（类似）：
$$C_{comp,i}^{(learn)}(t) = \sum_{j \in \mathcal{N}_i^{signal}} \mathbb{1}\{C_{comp,j}(t) > C_{comp,i}(t)\} \cdot W_{ij} \cdot (C_{comp,j}(t) - C_{comp,i}(t))$$

$$W_{comp,i}^{(sum)} = \sum_{j \in \mathcal{N}_i^{signal}} \mathbb{1}\{C_{comp,j}(t) > C_{comp,i}(t)\} \cdot W_{ij}$$

如果 $W_{comp,i}^{(sum)} > 0$：
$$\Delta C_{comp,i}(t) = \left(\frac{C_{comp,i}^{(learn)}(t)}{W_{comp,i}^{(sum)}} - C_{comp,i}(t)\right) \cdot I_i$$
$$C_{comp,i}(t+1) = (\eta_i + \omega_i) \cdot C_{comp,i}(t) + \Delta C_{comp,i}(t)$$

否则：
$$C_{comp,i}(t+1) = (\eta_i + \omega_i) \cdot C_{comp,i}(t)$$

#### 4.3.2 已学习节点的能力保持

如果 $S_{learned,i}(t) = 1$：

$$C_{data,i}(t+1) = (\eta_i + \omega_i) \cdot C_{data,i}(t)$$
$$C_{algo,i}(t+1) = (\eta_i + \omega_i) \cdot C_{algo,i}(t)$$
$$C_{comp,i}(t+1) = (\eta_i + \omega_i) \cdot C_{comp,i}(t)$$

#### 4.3.3 能力约束

$$C_{data,i}(t+1) = \text{clip}(C_{data,i}(t+1), 0, 1)$$
$$C_{algo,i}(t+1) = \text{clip}(C_{algo,i}(t+1), 0, 1)$$
$$C_{comp,i}(t+1) = \text{clip}(C_{comp,i}(t+1), 0, 1)$$

#### 4.3.4 综合能力融合

$$C_i(t+1) = 0.4 \cdot C_{data,i}(t+1) + 0.4 \cdot C_{algo,i}(t+1) + 0.2 \cdot C_{comp,i}(t+1)$$

---

## 5. 机制状态更新

### 5.1 学习完毕状态更新

$$S_{learned,i}(t+1) = \begin{cases}
1 & \text{if } A_i(t+1) \geq \theta_A \text{ and } M_i(t+1) \geq \theta_M \text{ and } C_i(t+1) \geq \theta_C \\
0 & \text{otherwise}
\end{cases}$$

其中 $\theta_A, \theta_M, \theta_C$ 分别为察觉、动机、能力的阈值。

### 5.2 发信状态更新

$$S_{signal,i}(t+1) = \begin{cases}
1 & \text{if } A_i(t+1) \geq \theta_A \text{ and } M_i(t+1) \cdot r_i(t) \cdot \frac{t}{t+1} \geq 0.5 \cdot \theta_M \\
0 & \text{otherwise}
\end{cases}$$

---

## 6. 参数说明

### 6.1 基础参数

- $\alpha_A = 0.3, \beta_A = 0.3, \gamma_A = 0.3$
- $\alpha_M = 0.3, \beta_M = 0.3, \gamma_M = 0.3$
- $\alpha_C = 0.3, \beta_C = 0.3$

### 6.2 阈值参数

- $\theta_A$：察觉阈值（默认 0.8）
- $\theta_M$：动机阈值（默认 0.8）
- $\theta_C$：能力阈值（默认 0.6）

### 6.3 差序格局参数

- $\eta_i$：节点 $i$ 的留存率（默认 0.95，基于差序格局分层）
- $\omega_i$：节点 $i$ 的权重（基于差序格局分层，限制在 [0, 0.3]）

### 6.4 网络重连参数（对比实验专用）

- $k_{\text{max}}$：同层重连阶段单节点允许新增的最大边数（默认 3）
- $\rho$：能力倍率阈值，任意一维能力达到 $\rho$ 倍即可触发重连（默认 2）

### 6.5 时间参数

- $\Delta t$：时间步长（默认 1.0）

### 6.6 数据要素参数

- $d_{base}$：数据价值识别基础值（默认 0.5）
- $I_{base}$：基础外部刺激（默认 0.3）

---

## 7. 模型特色

### 7.1 数据要素特色

1. **三维能力分解**：将能力分解为数据积累、算法能力、算力支撑三个维度
2. **数据价值识别**：引入数据价值识别和数据产品价值识别
3. **能力差学习**：只有当邻居能力更强时才进行学习

### 7.2 差序格局特色

1. **分层初始化**：基于差序格局网络的分层初始化
2. **差异化参数**：不同层级的节点具有不同的初始值和参数
3. **层次性传播**：技术从高层级向低层级传播

### 7.3 机制特色

1. **A-M-C动力闭环**：察觉、动机、能力相互影响形成闭环
2. **发信机制**：只有满足条件的节点才能发信影响邻居
3. **学习机制**：只有满足条件的节点才能完成学习

---

## 8. 模型总结

AMC-DOS模型通过以下机制实现数据要素技术的网络扩散：

1. **逐次更新**：按照 A → M → C 的顺序逐次更新
2. **能力差学习**：优先从能力更强的邻居学习
3. **机制控制**：通过发信机制和学习机制控制扩散过程
4. **差序格局**：基于网络层级结构实现差异化传播

模型的数学表示完整地反映了这些特点，为数据要素技术的网络扩散提供了定量分析工具。

