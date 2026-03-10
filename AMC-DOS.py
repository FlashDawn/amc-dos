# AMC-DOS: 数据要素流通网络扩散模型
# 基于差序格局网络结构，针对数据要素技术扩散的改进版AMC-r模型

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import random

plt.rc('font', family='SimHei')

class AMCr_DOS_Model:
    def __init__(self, 
                 N,               # 节点数量
                 W,               # 网络邻接矩阵 (N x N)
                 layers,           # 分层节点列表
                 # 基础参数
                 alpha_A=0.3, beta_A=0.2, gamma_A=0.2,
                 alpha_M=0.3, beta_M=0.2, gamma_M=0.1,
                 alpha_C=0.3, beta_C=0.2,
                 # 阈值参数
                 theta_A=0.8, theta_M=0.8,theta_C=0.6,
                 # 时间参数
                 dt=1.0,
                 # 数据要素特有参数
                 alpha_C_data=0.3, beta_C_data=0.2,  # 数据积累参数
                 alpha_C_algo=0.3, beta_C_algo=0.2,  # 算法能力参数
                 alpha_C_comp=0.3, beta_C_comp=0.2,  # 算力支撑参数
                 # 差序格局参数
                 et_i=0.9,  # 留存率
                 # 外部刺激参数
                 external_stimulus_base=0.3,  # 基础外部刺激
                 # 数据要素参数
                 data_value_base=0.5,  # 数据价值识别基础值
                 product_value_range=(0.3, 0.9),  # 数据产品价值识别范围
                 data_correlation_range=(0.5, 1.0),  # 数据相关性范围
                 seed=42):
        """
        改进版 AMC-r 模型 - 数据要素流通版本 (AMC-DOS)
        针对数据要素技术扩散，包含：
        - 察觉层 A：分为数据价值识别 + 数据产品价值识别
        - 动机层 M：强调数据相关性影响
        - 能力层 C：细分为数据积累、算法能力、算力支撑
        
        采用差序格局分层初始化，便于调参
        """
        if seed is not None:
            np.random.seed(seed)

        self.N = N
        self.layers = layers
        self.W = W / (W.sum(axis=1, keepdims=True) + 1e-9)  # 归一化权重矩阵
        self.dt = dt

        # 阈值参数
        self.theta_A = theta_A
        self.theta_M = theta_M
        self.theta_C = theta_C

        # 基础参数组
        self.alpha_A, self.beta_A, self.gamma_A = alpha_A, beta_A, gamma_A
        self.alpha_M, self.beta_M, self.gamma_M = alpha_M, beta_M, gamma_M
        self.alpha_C, self.beta_C = alpha_C, beta_C
        
        # 数据要素能力参数组
        self.alpha_C_data, self.beta_C_data = alpha_C_data, beta_C_data
        self.alpha_C_algo, self.beta_C_algo = alpha_C_algo, beta_C_algo
        self.alpha_C_comp, self.beta_C_comp = alpha_C_comp, beta_C_comp
        
        # 差序格局参数
        self.et_i = et_i
        
        # 数据要素参数
        self.data_value_base = data_value_base
        self.product_value_range = product_value_range
        self.data_correlation_range = data_correlation_range

        # 初始化状态变量（基于差序格局分层）
        self._initialize_states()
        
        # 初始化外部刺激（基于差序格局分层）
        self._initialize_external_stimulus(external_stimulus_base)

    def _initialize_states(self):
        """基于差序格局分层初始化状态变量"""
        # 初始化基础状态变量
        self.A = np.zeros((self.N, 1))  # 察觉
        self.M = np.zeros((self.N, 1))  # 动机
        
        # 初始化能力层三维变量
        self.C_data = np.zeros((self.N, 1))     # 数据积累
        self.C_algo = np.zeros((self.N, 1))     # 算法能力
        self.C_comp = np.zeros((self.N, 1))     # 算力支撑
        
        # 基于差序格局分层初始化
        layer_names = ['Layer1', 'Layer2', 'Layer3', 'Layer4', 'Layer5']
        
        for layer_idx, layer_nodes in enumerate(self.layers):
            if layer_idx == 0:  # Layer1 - 中心层，保持当前C能力值初始化
                # 察觉和动机：高初始值
                self.A[layer_nodes] = generate_normal_weights_08_1(len(layer_nodes)).reshape(-1, 1)
                self.M[layer_nodes] = generate_normal_weights_08_1(len(layer_nodes)).reshape(-1, 1)
                
                # 能力：保持当前高初始值
                self.C_data[layer_nodes] = generate_normal_weights_08_1(len(layer_nodes)).reshape(-1, 1)
                self.C_algo[layer_nodes] = generate_normal_weights_08_1(len(layer_nodes)).reshape(-1, 1)
                self.C_comp[layer_nodes] = generate_normal_weights_08_1(len(layer_nodes)).reshape(-1, 1)
                
            elif layer_idx == 1:  # Layer2 - 保持当前C能力值初始化
                self.A[layer_nodes] = generate_normal_weights_06_08(len(layer_nodes)).reshape(-1, 1)
                self.M[layer_nodes] = generate_normal_weights_06_08(len(layer_nodes)).reshape(-1, 1)
                self.C_data[layer_nodes] = generate_normal_weights_06_08(len(layer_nodes)).reshape(-1, 1)
                self.C_algo[layer_nodes] = generate_normal_weights_06_08(len(layer_nodes)).reshape(-1, 1)
                self.C_comp[layer_nodes] = generate_normal_weights_06_08(len(layer_nodes)).reshape(-1, 1)
                
            elif layer_idx == 2:  # Layer3 - 先调整后加合
                self.A[layer_nodes] = generate_normal_weights_04_06(len(layer_nodes)).reshape(-1, 1)
                self.M[layer_nodes] = generate_normal_weights_04_06(len(layer_nodes)).reshape(-1, 1)
                # C能力：0-1随机分配，然后先除2
                self.C_data[layer_nodes] = np.random.uniform(0, 1, len(layer_nodes)).reshape(-1, 1) / 2.0
                self.C_algo[layer_nodes] = np.random.uniform(0, 1, len(layer_nodes)).reshape(-1, 1) / 2.0
                self.C_comp[layer_nodes] = np.random.uniform(0, 1, len(layer_nodes)).reshape(-1, 1) / 2.0
                
            elif layer_idx == 3:  # Layer4 - 先调整后加合
                self.A[layer_nodes] = generate_normal_weights_02_04(len(layer_nodes)).reshape(-1, 1)
                self.M[layer_nodes] = generate_normal_weights_02_04(len(layer_nodes)).reshape(-1, 1)
                # C能力：0-1随机分配，然后先除3
                self.C_data[layer_nodes] = np.random.uniform(0, 1, len(layer_nodes)).reshape(-1, 1) / 3.0
                self.C_algo[layer_nodes] = np.random.uniform(0, 1, len(layer_nodes)).reshape(-1, 1) / 3.0
                self.C_comp[layer_nodes] = np.random.uniform(0, 1, len(layer_nodes)).reshape(-1, 1) / 3.0
                
            else:  # Layer5 - 先调整后加合
                self.A[layer_nodes] = generate_normal_weights_0_02(len(layer_nodes)).reshape(-1, 1)
                self.M[layer_nodes] = generate_normal_weights_0_02(len(layer_nodes)).reshape(-1, 1)
                # C能力：0-1随机分配，然后先除4
                self.C_data[layer_nodes] = np.random.uniform(0, 1, len(layer_nodes)).reshape(-1, 1) / 4.0
                self.C_algo[layer_nodes] = np.random.uniform(0, 1, len(layer_nodes)).reshape(-1, 1) / 4.0
                self.C_comp[layer_nodes] = np.random.uniform(0, 1, len(layer_nodes)).reshape(-1, 1) / 4.0
        
        # 计算综合能力 - 统一计算方式
        self.C = np.zeros((self.N, 1))
        for layer_idx, layer_nodes in enumerate(self.layers):
            # 所有层都使用相同的计算方式：直接平均
            self.C[layer_nodes] = (self.C_data[layer_nodes] + self.C_algo[layer_nodes] + self.C_comp[layer_nodes]) / 3.0
        
        # 初始化数据要素特有变量
        self._initialize_data_elements()
        
        # 初始化发信机制和学习机制状态
        self.S_learned = np.zeros((self.N, 1))  # 学习完毕状态
        self.S_signal = np.zeros((self.N, 1))   # 发信状态
        
        # 初始化节点权重（用于能力更新）
        self.node_weights = np.ones((self.N, 1))  # 默认权重为1
        
        # 初始化分层节点权重（类似原始AMC-r）
        self._initialize_node_weights()
    
    def _initialize_data_elements(self):
        """初始化数据要素特有变量"""
        # 数据产品价值识别能力（按层级递减）
        self.P_val = np.zeros((self.N, 1))
        for layer_idx, layer_nodes in enumerate(self.layers):
            if layer_idx == 0:  # Layer1
                weights = np.random.uniform(0.8, 1.0, len(layer_nodes))
            elif layer_idx == 1:  # Layer2
                weights = np.random.uniform(0.6, 0.8, len(layer_nodes))
            elif layer_idx == 2:  # Layer3
                weights = np.random.uniform(0.4, 0.6, len(layer_nodes))
            elif layer_idx == 3:  # Layer4
                weights = np.random.uniform(0.2, 0.4, len(layer_nodes))
            else:  # Layer5
                weights = np.random.uniform(0.0, 0.2, len(layer_nodes))
            
            self.P_val[layer_nodes] = weights.reshape(-1, 1)
        
        # 数据相关性（按层级递减）
        self.R_data = np.zeros((self.N, 1))
        for layer_idx, layer_nodes in enumerate(self.layers):
            if layer_idx == 0:  # Layer1
                weights = np.random.uniform(0.9, 1.0, len(layer_nodes))
            elif layer_idx == 1:  # Layer2
                weights = np.random.uniform(0.7, 0.9, len(layer_nodes))
            elif layer_idx == 2:  # Layer3
                weights = np.random.uniform(0.5, 0.7, len(layer_nodes))
            elif layer_idx == 3:  # Layer4
                weights = np.random.uniform(0.3, 0.5, len(layer_nodes))
            else:  # Layer5
                weights = np.random.uniform(0.1, 0.3, len(layer_nodes))
            
            self.R_data[layer_nodes] = weights.reshape(-1, 1)
    
    def _initialize_external_stimulus(self, base_value):
        """基于差序格局分层初始化外部刺激（类似原始AMC-r的lmb）"""
        self.I = np.zeros((self.N, 1))
        
        for layer_idx, layer_nodes in enumerate(self.layers):
            if layer_idx == 0:  # Layer1 - 中心层，最高外部刺激
                weights = generate_normal_weights_06_08(len(layer_nodes))  # 0.6-0.8
            elif layer_idx == 1:  # Layer2
                weights = generate_normal_weights_04_06(len(layer_nodes))  # 0.4-0.6
            elif layer_idx == 2:  # Layer3
                weights = generate_normal_weights_02_04(len(layer_nodes))  # 0.2-0.4
            elif layer_idx == 3:  # Layer4
                weights = generate_normal_weights_0_02(len(layer_nodes))  # 0.0-0.2
            else:  # Layer5
                weights = generate_normal_weights_0_02(len(layer_nodes))  # 0.0-0.2
            
            self.I[layer_nodes] = (weights * base_value).reshape(-1, 1)

    def _initialize_node_weights(self):
        """初始化分层节点权重（类似原始AMC-r的G.nodes[i]['weight']）"""
        for layer_idx, layer_nodes in enumerate(self.layers):
            if layer_idx == 0:  # Layer1 - 中心层，最高权重
                weights = generate_normal_weights_08_1(len(layer_nodes))  # 0.8-1.0
            elif layer_idx == 1:  # Layer2
                weights = generate_normal_weights_06_08(len(layer_nodes))  # 0.6-0.8
            elif layer_idx == 2:  # Layer3
                weights = generate_normal_weights_04_06(len(layer_nodes))  # 0.4-0.6
            elif layer_idx == 3:  # Layer4
                weights = generate_normal_weights_02_04(len(layer_nodes))  # 0.2-0.4
            else:  # Layer5
                weights = generate_normal_weights_0_02(len(layer_nodes))  # 0.0-0.2
            
            # 确保节点权重不会导致数值爆炸：限制在合理范围内
            weights = np.clip(weights, 0.0, 0.3)  # 限制最大权重，防止et_i + weight > 1
            self.node_weights[layer_nodes] = weights.reshape(-1, 1)

    # ----------------------------------------------------------------
    def step(self, t=1):
        """单步更新所有智能体状态 - 恢复AMC-r逐次扩散机制"""
        N = self.N
        
        # 创建发信节点掩码和学习节点掩码
        signal_mask = (self.S_signal.flatten() == 1)
        learning_mask = (self.S_learned.flatten() == 0)
        learned_mask = (self.S_learned.flatten() == 1)
        
        # --- 逐次更新：A → M → C（恢复AMC-r机制）---
        
        # 1. 察觉层A更新（数据价值识别 + 数据产品价值识别）
        # 计算数据价值识别因子（基于数据相关性）
        data_value_recognition = self.R_data * self.data_value_base
        
        # 计算数据产品价值识别因子（基于P_val）
        product_value_recognition = self.P_val
        
        # 综合察觉因子
        awareness_factor = (data_value_recognition + product_value_recognition) / 2.0
        
        # 察觉增量：外部刺激 + 邻居影响 + 动机驱动（体现A-M-C动力闭环）
        delta_A = (self.alpha_A * self.I +
                   self.beta_A * (self.W @ self.A - self.A) +
                   self.gamma_A * self.M * (1 - self.A) * awareness_factor)
        
        # 只有未学习节点更新A
        learning_indices = np.where(learning_mask)[0]
        if len(learning_indices) > 0:
            self.A[learning_indices] += delta_A[learning_indices] * self.dt
        
        self.A = np.clip(self.A, 0, 1)
        
        # 2. 动机层M更新（所有节点都更新）
        for i in range(N):
            add_M = 0
            w_sum = 0
            
            if learning_mask[i]:  # 未学习节点
                # 计算发信邻居的影响
                neighbors = np.where((self.W[i] > 0) & signal_mask)[0]
                for neighbor in neighbors:
                    if self.S_signal[neighbor] == 1:  # 发信节点
                        w = self.W[i, neighbor]
                        add_M += self.M[neighbor] * w
                        w_sum += w
                
                if w_sum > 0:
                    # 原始AMC-r公式：add_M = (add_M / w_sum) - M_i[i]
                    add_M = (add_M / w_sum) - self.M[i]
                    # 原始AMC-r公式：M_i[i] = et_i * M_i[i] + add_M * lmb[i] + ave_neighbor_Sout(i, G, S_o)
                    ave_signal = self.ave_neighbor_signal(i)
                    self.M[i] = self.et_i * self.M[i] + add_M * self.I[i] + ave_signal * self.I[i]
                else:
                    # 无发信邻居时的处理
                    ave_signal = self.ave_neighbor_signal(i)
                    self.M[i] = self.et_i * self.M[i] + ave_signal * self.I[i]
            else:  # 已学习节点
                # 原始AMC-r公式：add_M = ave_neighbor_Sout(i, G, S_o) * (t + 1 / t)
                ave_signal = self.ave_neighbor_signal(i)
                add_M = ave_signal * (t + 1 / t)
                # 原始AMC-r公式：M_i[i] = et_i * M_i[i] + add_M * lmb[i]
                self.M[i] = self.et_i * self.M[i] + add_M * self.I[i]
        
        self.M = np.clip(self.M, 0, 1)
        
        # 3. 能力层C更新（先分别更新三维能力，再融合成总C能力）
        for i in range(N):
            node_weight = self.node_weights[i]
            
            if learning_mask[i]:  # 未学习节点
                # 计算发信邻居的影响
                neighbors = np.where((self.W[i] > 0) & signal_mask)[0]
                
                if len(neighbors) > 0:
                    # 分别计算三维能力的学习增量（能力差学习机制）
                    add_C_data = 0
                    add_C_algo = 0
                    add_C_comp = 0
                    w_sum_data = 0
                    w_sum_algo = 0
                    w_sum_comp = 0
                    
                    for neighbor in neighbors:
                        if self.S_signal[neighbor] == 1:  # 发信节点
                            w = self.W[i, neighbor]
                            
                            # 数据积累能力学习：只有当邻居能力更强时才学习
                            if self.C_data[neighbor] > self.C_data[i]:
                                add_C_data += (self.C_data[neighbor]-self.C_data[i]) * w
                                w_sum_data += w
                            
                            # 算法能力学习：只有当邻居能力更强时才学习
                            if self.C_algo[neighbor] > self.C_algo[i]:
                                add_C_algo += (self.C_algo[neighbor]-self.C_algo[i]) * w
                                w_sum_algo += w
                            
                            # 算力支撑学习：只有当邻居能力更强时才学习
                            if self.C_comp[neighbor] > self.C_comp[i]:
                                add_C_comp += (self.C_comp[neighbor]-self.C_comp[i]) * w
                                w_sum_comp += w
                    
                    # 分别更新三维能力（只有能力更强的邻居才参与学习）
                    if w_sum_data > 0:
                        # 数据积累能力学习增量
                        add_C_data = (add_C_data / w_sum_data - self.C_data[i]) * self.I[i]
                        self.C_data[i] = (self.et_i + node_weight) * self.C_data[i] + add_C_data
                    else:
                        # 无更强数据积累能力的邻居
                        self.C_data[i] = (self.et_i + node_weight) * self.C_data[i]
                    
                    if w_sum_algo > 0:
                        # 算法能力学习增量
                        add_C_algo = (add_C_algo / w_sum_algo - self.C_algo[i]) * self.I[i]
                        self.C_algo[i] = (self.et_i + node_weight) * self.C_algo[i] + add_C_algo
                    else:
                        # 无更强算法能力的邻居
                        self.C_algo[i] = (self.et_i + node_weight) * self.C_algo[i]
                    
                    if w_sum_comp > 0:
                        # 算力支撑学习增量
                        add_C_comp = (add_C_comp / w_sum_comp - self.C_comp[i]) * self.I[i]
                        self.C_comp[i] = (self.et_i + node_weight) * self.C_comp[i] + add_C_comp
                    else:
                        # 无更强算力支撑的邻居
                        self.C_comp[i] = (self.et_i + node_weight) * self.C_comp[i]
                else:
                    # 无邻居时的处理
                    self.C_data[i] = (self.et_i + node_weight) * self.C_data[i]
                    self.C_algo[i] = (self.et_i + node_weight) * self.C_algo[i]
                    self.C_comp[i] = (self.et_i + node_weight) * self.C_comp[i]
            else:  # 已学习节点
                # 已学习节点只进行能力保持，不进行学习
                self.C_data[i] = (self.et_i + node_weight) * self.C_data[i]
                self.C_algo[i] = (self.et_i + node_weight) * self.C_algo[i]
                self.C_comp[i] = (self.et_i + node_weight) * self.C_comp[i]
        
        # 确保三维能力在合理范围内
        self.C_data = np.clip(self.C_data, 0, 1)
        self.C_algo = np.clip(self.C_algo, 0, 1)
        self.C_comp = np.clip(self.C_comp, 0, 1)
        
        # 4. 融合三维能力成总C能力
        # 体现数据要素特色：三维能力的加权融合
        self.C = (self.C_data * 0.4 + self.C_algo * 0.4 + self.C_comp * 0.2)

    def ave_neighbor_signal(self, i):
        """计算邻居节点的发信比例 1+r"""
        neighbors = np.where(self.W[i] > 0)[0]
        if len(neighbors) == 0:
            return 1.0
        
        signal_sum = np.sum(self.S_signal[neighbors])
        return 1.0 + signal_sum / len(neighbors)

    def ave_neighbor_signal_vector(self, mask):
        """向量化计算邻居节点的发信比例"""
        result = np.ones(np.sum(mask))
        indices = np.where(mask)[0]
        
        for idx, i in enumerate(indices):
            neighbors = np.where(self.W[i] > 0)[0]
            if len(neighbors) > 0:
                signal_sum = np.sum(self.S_signal[neighbors])
                result[idx] = 1.0 + signal_sum / len(neighbors)
        
        return result

    def update_learned_status(self):
        """更新学习完毕状态 - 参照原始AMC-r的S_learn函数"""
        learned_count = 0
        for i in range(self.N):
            if self.S_learned[i] == 1:
                learned_count += 1
            elif (self.A[i] >= self.theta_A and 
                  self.M[i] >= self.theta_M and  # 动机阈值，使用默认值
                  self.C[i] >= self.theta_C and 
                  self.S_learned[i] == 0):
                self.S_learned[i] = 1
                learned_count += 1
            else:
                self.S_learned[i] = 0
        return learned_count

    def update_signal_status(self, t=1):
        """更新发信状态 - 参照原始AMC-r的S_out函数"""
        signal_count = 0
        for i in range(self.N):
            if self.S_signal[i] == 1:
                signal_count += 1
            elif (self.A[i] >= self.theta_A and 
                  self.M[i] * self.ave_neighbor_signal(i) * t / (t+1) >= (self.theta_M*0.5) and  # 动机阈值
                  self.S_signal[i] == 0):
                self.S_signal[i] = 1
                signal_count += 1
            else:
                self.S_signal[i] = 0
        return signal_count

    # ----------------------------------------------------------------
    def run(self, T=50):
        """运行T个时间步，返回演化轨迹 - 包含发信机制"""
        A_hist, M_hist, C_hist = [self.A.copy()], [self.M.copy()], [self.C.copy()]
        C_data_hist, C_algo_hist, C_comp_hist = [self.C_data.copy()], [self.C_algo.copy()], [self.C_comp.copy()]
        S_learned_hist, S_signal_hist = [self.S_learned.copy()], [self.S_signal.copy()]
        
        # 初始化发信状态
        learned_count = self.update_learned_status()
        signal_count = self.update_signal_status()
        
        for t in range(1, T + 1):
            # 更新状态
            self.step(t)
            
            # 更新发信机制
            learned_count = self.update_learned_status()
            signal_count = self.update_signal_status(t)
            
            # 记录历史
            A_hist.append(self.A.copy())
            M_hist.append(self.M.copy())
            C_hist.append(self.C.copy())
            C_data_hist.append(self.C_data.copy())
            C_algo_hist.append(self.C_algo.copy())
            C_comp_hist.append(self.C_comp.copy())
            S_learned_hist.append(self.S_learned.copy())
            S_signal_hist.append(self.S_signal.copy())
            
        return (np.array(A_hist), np.array(M_hist), np.array(C_hist),
                np.array(C_data_hist), np.array(C_algo_hist), np.array(C_comp_hist),
                np.array(S_learned_hist), np.array(S_signal_hist))

    # ----------------------------------------------------------------
    def adoption_rate(self):
        """返回当前已采纳比例 - 使用学习完毕状态"""
        return np.mean(self.S_learned)
    
    def learned_rate(self):
        """返回学习完毕比例"""
        return np.mean(self.S_learned)
    
    def signal_rate(self):
        """返回发信节点比例"""
        return np.mean(self.S_signal)


def create_differential_order_network(network_type="original"):
    """
    构建差序格局网络
    支持四种网络类型：
    1. original: 原版差序格局网络
    2. random_reconnect: 随机重连差序格局网络
    3. intra_layer_reconnect: 同层节点重连差序格局网络
    4. inter_layer_reconnect: 异层节点重连差序格局网络
    """
    # 初始化图
    G = nx.Graph()
    
    # 参数设置
    num_star_networks = 5  # 初始星状网络的数量
    branches_per_star = 4  # 每个星状网络的分支数
    base_distance = 4.5  # 基础距离，每层节点将按比例扩展
    
    # 连接概率设置
    random_edge_probability = 0.005  # 随机连边的概率
    p_intra = 0.005  # 同层节点间的连接概率
    p_inter = 0.005  # 不同层节点间的连接概率
    
    # 保存每层的节点
    layer1_nodes = []  # 第一层：初始中心节点
    layer2_nodes = []  # 第二层：第一层分支节点
    layer3_nodes = []  # 第三层：第二层分支节点
    layer4_nodes = []  # 第四层：第三层分支节点
    layer5_nodes = []  # 第五层：第四层分支节点
    
    positions = {}  # 节点布局坐标
    node_counter = 0  # 节点计数器，用于分配整数索引
    
    # 1. 构建初始星状网络及其分支
    for i in range(num_star_networks):
        center = node_counter  # 中心节点
        layer1_nodes.append(center)
        node_counter += 1
        angle = i * 2 * np.pi / num_star_networks
        positions[center] = (np.cos(angle), np.sin(angle))  # 按圆周排列
        G.add_node(center)
        
        for j in range(branches_per_star):
            branch = node_counter  # 分支节点
            node_counter += 1
            branch_angle = angle + j * (2 * np.pi / branches_per_star)
            positions[branch] = (
                positions[center][0] + base_distance * np.cos(branch_angle),
                positions[center][1] + base_distance * np.sin(branch_angle),
            )
            G.add_edge(center, branch)
            layer2_nodes.append(branch)
    
    # 2. 连接中心节点形成闭环
    for i in range(len(layer1_nodes)):
        G.add_edge(layer1_nodes[i], layer1_nodes[(i + 1) % len(layer1_nodes)])
    
    # 3. 以第一层分支节点为中心扩展第二层星状网络
    for branch_center in layer2_nodes:
        for k in range(branches_per_star):
            new_branch = node_counter
            node_counter += 1
            branch_angle = k * (2 * np.pi / branches_per_star)
            positions[new_branch] = (
                positions[branch_center][0] + base_distance * 1.5 * np.cos(branch_angle),
                positions[branch_center][1] + base_distance * 1.5 * np.sin(branch_angle),
            )
            G.add_edge(branch_center, new_branch)
            layer3_nodes.append(new_branch)
    
    # 4. 以第二层分支节点为中心扩展第三层星状网络
    for branch_center in layer3_nodes:
        for k in range(branches_per_star):
            new_branch = node_counter
            node_counter += 1
            branch_angle = k * (2 * np.pi / branches_per_star)
            positions[new_branch] = (
                positions[branch_center][0] + base_distance * 2.0 * np.cos(branch_angle),
                positions[branch_center][1] + base_distance * 2.0 * np.sin(branch_angle),
            )
            G.add_edge(branch_center, new_branch)
            layer4_nodes.append(new_branch)
    
    # 5. 以第三层分支节点为中心扩展第四层星状网络
    for branch_center in layer4_nodes:
        for k in range(branches_per_star):
            new_branch = node_counter
            node_counter += 1
            branch_angle = k * (2 * np.pi / branches_per_star)
            positions[new_branch] = (
                positions[branch_center][0] + base_distance * 2.5 * np.cos(branch_angle),
                positions[branch_center][1] + base_distance * 2.5 * np.sin(branch_angle),
            )
            G.add_edge(branch_center, new_branch)
            layer5_nodes.append(new_branch)
    
    # 6. 根据网络类型添加额外的连边
    all_layers = [layer1_nodes, layer2_nodes, layer3_nodes, layer4_nodes, layer5_nodes]
    
    if network_type == "random_reconnect":
        # 随机重连：在所有节点间随机添加连边
        all_nodes = list(G.nodes())
        for i in range(len(all_nodes)):
            for j in range(i + 1, len(all_nodes)):
                if not G.has_edge(all_nodes[i], all_nodes[j]):
                    if random.random() < random_edge_probability:
                        G.add_edge(all_nodes[i], all_nodes[j])
    
    elif network_type == "intra_layer_reconnect":
        # 同层重连：只在同层节点间添加连边
        for layer in all_layers:
            for i in range(len(layer)):
                for j in range(i + 1, len(layer)):
                    if random.random() < p_intra:
                        G.add_edge(layer[i], layer[j])
    
    elif network_type == "inter_layer_reconnect":
        # 异层重连：只在不同层节点间添加连边
        for i in range(len(all_layers)):
            for j in range(i + 1, len(all_layers)):
                layer_a = all_layers[i]
                layer_b = all_layers[j]
                for node_a in layer_a:
                    for node_b in layer_b:
                        if random.random() < p_inter:
                            G.add_edge(node_a, node_b)
    
    # original类型不添加额外连边，保持原始星状结构
    
    return G, [layer1_nodes, layer2_nodes, layer3_nodes, layer4_nodes, layer5_nodes], positions


def generate_normal_weights_08_1(size, mean=0.9, std=0.05):
    """生成0.8到1之间的正态分布数"""
    weights = np.random.normal(loc=mean, scale=std, size=size)
    weights = np.clip(weights, 0.8, 1)
    return weights


def generate_normal_weights_06_08(size, mean=0.7, std=0.05):
    """生成0.6到0.8之间的正态分布数"""
    weights = np.random.normal(loc=mean, scale=std, size=size)
    weights = np.clip(weights, 0.6, 0.8)
    return weights


def generate_normal_weights_04_06(size, mean=0.5, std=0.05):
    """生成0.4到0.6之间的正态分布数"""
    weights = np.random.normal(loc=mean, scale=std, size=size)
    weights = np.clip(weights, 0.4, 0.6)
    return weights


def generate_normal_weights_02_04(size, mean=0.3, std=0.05):
    """生成0.2到0.4之间的正态分布数"""
    weights = np.random.normal(loc=mean, scale=std, size=size)
    weights = np.clip(weights, 0.2, 0.4)
    return weights


def generate_normal_weights_0_02(size, mean=0.1, std=0.05):
    """生成0到0.2之间的正态分布数"""
    weights = np.random.normal(loc=mean, scale=std, size=size)
    weights = np.clip(weights, 0, 0.2)
    return weights


def initialize_dos_model(G, layers):
    """
    初始化AMC-DOS模型
    基于差序格局网络结构进行初始化
    """
    N = len(G.nodes())
    
    # 构建邻接矩阵
    W = nx.adjacency_matrix(G).toarray().astype(float)
    
    # 设置边权重（传播效率）
    edge_weights = np.random.uniform(0.1, 0.9, size=(N, N))
    edge_weights = edge_weights * W  # 只保留有连接的边
    W = edge_weights
    
    return W, layers


def visualize_network(G, layers, positions):
    """可视化差序格局网络"""
    plt.figure(figsize=(15, 15))
    
    layer_colors = ['red', 'blue', 'green', 'orange', 'purple']
    layer_sizes = [1000, 700, 500, 300, 200]
    
    for i, layer_nodes in enumerate(layers):
        nx.draw_networkx_nodes(G, positions, 
                              nodelist=layer_nodes,
                              node_color=layer_colors[i],
                              node_size=layer_sizes[i],
                              alpha=0.8)
    
    nx.draw_networkx_edges(G, positions, alpha=0.3, width=0.5)
    plt.title("差序格局网络结构 - 数据要素流通扩散模型", fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    plt.show()


def run_dos_simulation():
    """运行AMC-DOS模型仿真"""
    print("=== AMC-DOS 数据要素流通网络扩散模型 ===")
    
    # 1. 构建差序格局网络
    print("1. 构建差序格局网络...")
    G, layers, positions = create_differential_order_network("original")
    print(f"   网络节点数: {len(G.nodes())}")
    print(f"   网络边数: {len(G.edges())}")
    print(f"   平均最短路径: {nx.average_shortest_path_length(G):.3f}")
    
    # 2. 可视化网络
    visualize_network(G, layers, positions)
    
    # 3. 初始化模型
    print("2. 初始化AMC-DOS模型...")
    W, layers = initialize_dos_model(G, layers)
    
    # 创建模型实例 - 使用默认参数
    model = AMCr_DOS_Model(
        N=len(G.nodes()),
        W=W,
        layers=layers
    )
    
    # 4. 运行仿真
    print("3. 运行仿真...")
    T = 100
    A_hist, M_hist, C_hist, C_data_hist, C_algo_hist, C_comp_hist, S_learned_hist, S_signal_hist = model.run(T)
    
    # 5. 可视化结果
    print("4. 可视化结果...")
    plot_results(A_hist, M_hist, C_hist, C_data_hist, C_algo_hist, C_comp_hist, S_learned_hist, S_signal_hist, T, 
                 theta_A=model.theta_A, theta_M=model.theta_M, theta_C=model.theta_C)
    
    # 6. 分析结果
    print("5. 分析结果...")
    analyze_results(A_hist, M_hist, C_hist, S_learned_hist, S_signal_hist, layers, 
                   theta_A=model.theta_A, theta_M=model.theta_M, theta_C=model.theta_C)
    
    return model, A_hist, M_hist, C_hist


def plot_results(A_hist, M_hist, C_hist, C_data_hist, C_algo_hist, C_comp_hist, S_learned_hist, S_signal_hist, T, theta_A=0.8, theta_M=0.8, theta_C=0.8):
    """绘制仿真结果 - 包含发信机制，参考差序格局AMC.py的格式"""
    # 计算学习完毕节点数量
    learned_counts = np.sum(S_learned_hist, axis=1)
    signal_counts = np.sum(S_signal_hist, axis=1)
    
    
    # 绘制扩散曲线图 - 参考差序格局AMC.py的格式
    fig, ax1 = plt.subplots(figsize=(8, 6))
    
    # 左侧y轴：节点数量
    ax1.set_ylabel('Number of Adopters', rotation=90, fontsize=12)
    ax1.set_ylim(0, len(A_hist[0]))
    
    # 右侧y轴：百分比
    ax2 = ax1.twinx()
    ax2.set_ylabel('Proportion (%)', rotation=90, fontsize=12)
    ax2.set_ylim(0, 100)
    
    # 设置x轴
    time_steps = range(0, len(learned_counts) + 1, 10)
    ax1.set_xticks(time_steps)
    ax1.set_xlim(0, min(120, len(learned_counts)))
    ax1.set_xlabel('Time Step', fontsize=12)
    
    # 绘制AMC-DOS学习完毕节点
    amc_times = range(len(learned_counts))
    amc_markers = [i for i in amc_times if i % 10 == 0]
    ax1.plot(amc_times, learned_counts, 
             color='red', linestyle='-.', linewidth=2, marker='D', 
             markevery=amc_markers, markersize=8, label='AMC-DOS Learned')
    
    # 绘制AMC-DOS发信节点
    signal_times = range(len(signal_counts))
    signal_markers = [i for i in signal_times if i % 10 == 0]
    ax1.plot(signal_times, signal_counts, 
             color='blue', linestyle='--', linewidth=2, marker='o', 
             markevery=signal_markers, markersize=8, label='AMC-DOS Signal Source')
    
    
    # 绘制察觉层演化
    ax1.plot(amc_times, np.mean(A_hist, axis=1) * len(A_hist[0]), 
             color='green', linestyle=':', linewidth=2, marker='s', 
             markevery=amc_markers, markersize=8, label='Awareness Level')
    
    # 绘制动机层演化
    ax1.plot(amc_times, np.mean(M_hist, axis=1) * len(A_hist[0]), 
             color='orange', linestyle='-', linewidth=2, marker='^', 
             markevery=amc_markers, markersize=8, label='Motivation Level')
    
    # 绘制综合能力演化
    ax1.plot(amc_times, np.mean(C_hist, axis=1) * len(A_hist[0]), 
             color='purple', linestyle='-', linewidth=2, marker='*', 
             markevery=amc_markers, markersize=10, label='Capability Level')
    
    # 添加参考线
    ax1.axhline(y=len(A_hist[0]) * 0.25, color='gray', linestyle='--', alpha=0.7, linewidth=1)
    ax1.axhline(y=len(A_hist[0]) * 0.5, color='gray', linestyle='--', alpha=0.7, linewidth=1)
    ax1.axhline(y=len(A_hist[0]) * 0.75, color='gray', linestyle='--', alpha=0.7, linewidth=1)
    
    # 设置网格
    ax1.grid(True, alpha=0.3)
    
    # 设置图例在底部
    ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=6, fontsize=6)
    
    # 调整布局
    plt.tight_layout()
    plt.savefig('AMC-DOS-diffusion.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 绘制能力三维分解图
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    time_steps = range(T + 1)
    
    # 数据积累能力
    axes[0].plot(time_steps, np.mean(C_data_hist, axis=1), 'purple', linewidth=2, label='数据积累')
    axes[0].set_title('数据积累能力演化', fontsize=14)
    axes[0].set_xlabel('时间步')
    axes[0].set_ylabel('数据积累水平')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    
    # 算法能力
    axes[1].plot(time_steps, np.mean(C_algo_hist, axis=1), 'orange', linewidth=2, label='算法能力')
    axes[1].set_title('算法能力演化', fontsize=14)
    axes[1].set_xlabel('时间步')
    axes[1].set_ylabel('算法能力水平')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    
    # 算力支撑
    axes[2].plot(time_steps, np.mean(C_comp_hist, axis=1), 'brown', linewidth=2, label='算力支撑')
    axes[2].set_title('算力支撑演化', fontsize=14)
    axes[2].set_xlabel('时间步')
    axes[2].set_ylabel('算力支撑水平')
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig('AMC-DOS-capabilities.png', dpi=300, bbox_inches='tight')
    plt.show()


def analyze_results(A_hist, M_hist, C_hist, S_learned_hist, S_signal_hist, layers, theta_A=0.8, theta_M=0.8, theta_C=0.8):
    """分析仿真结果 - 包含发信机制分析和阈值对比"""
    print("\n=== 仿真结果分析 ===")
    
    # 最终状态分析
    final_A = A_hist[-1].flatten()
    final_M = M_hist[-1].flatten()
    final_C = C_hist[-1].flatten()
    final_learned = S_learned_hist[-1].flatten()
    final_signal = S_signal_hist[-1].flatten()
    
    print(f"最终平均察觉水平: {np.mean(final_A):.3f} ± {np.std(final_A):.3f}")
    print(f"最终平均动机水平: {np.mean(final_M):.3f} ± {np.std(final_M):.3f}")
    print(f"最终平均能力水平: {np.mean(final_C):.3f} ± {np.std(final_C):.3f}")
    print(f"最终学习完毕节点数: {np.sum(final_learned)} / {len(final_learned)} ({np.mean(final_learned)*100:.1f}%)")
    print(f"最终发信节点数: {np.sum(final_signal)} / {len(final_signal)} ({np.mean(final_signal)*100:.1f}%)")
    
    
    # 简化的层级分析
    print("\n按层级分析:")
    layer_names = ['中心层', '第二层', '第三层', '第四层', '第五层']
    
    for i, layer_nodes in enumerate(layers):
        layer_learned = final_learned[layer_nodes]
        layer_signal = final_signal[layer_nodes]
        
        print(f"{layer_names[i]} ({len(layer_nodes)}个节点):")
        print(f"  学习完毕: {np.sum(layer_learned)} / {len(layer_nodes)} ({np.mean(layer_learned)*100:.1f}%)")
        print(f"  发信状态: {np.sum(layer_signal)} / {len(layer_nodes)} ({np.mean(layer_signal)*100:.1f}%)")
    
    # 扩散速度分析
    learned_counts = np.sum(S_learned_hist, axis=1)
    signal_counts = np.sum(S_signal_hist, axis=1)
    
    print(f"\n扩散分析:")
    print(f"最终学习完毕率: {learned_counts[-1].item() / len(final_learned):.3f}")
    print(f"最终发信率: {signal_counts[-1].item() / len(final_signal):.3f}")
    
    # 找到扩散到50%的时刻
    target_rate = 0.5
    total_nodes = len(final_learned)
    
    for t, count in enumerate(learned_counts):
        if count.item() / total_nodes >= target_rate:
            print(f"达到{target_rate*100}%学习完毕率的时间: {t}步")
            break
    
    for t, count in enumerate(signal_counts):
        if count.item() / total_nodes >= target_rate:
            print(f"达到{target_rate*100}%发信率的时间: {t}步")
            break


def run_network_comparison():
    """运行四种网络类型的对比实验"""
    print("=== AMC-DOS 数据要素流通网络扩散模型 - 网络结构对比实验 ===")
    
    # 定义四种网络类型
    network_types = {
        "original": "原版差序格局网络",
        "random_reconnect": "随机重连差序格局网络", 
        "intra_layer_reconnect": "同层节点重连差序格局网络",
        "inter_layer_reconnect": "异层节点重连差序格局网络"
    }
    
    # 存储所有实验结果
    all_results = {}
    
    # 对每种网络类型进行实验
    for network_type, network_name in network_types.items():
        print(f"\n--- 实验 {network_type}: {network_name} ---")
        
        # 1. 构建网络
        print(f"1. 构建{network_name}...")
        G, layers, positions = create_differential_order_network(network_type)
        print(f"   网络节点数: {len(G.nodes())}")
        print(f"   网络边数: {len(G.edges())}")
        print(f"   平均最短路径: {nx.average_shortest_path_length(G):.3f}")
        
        # 2. 可视化网络
        visualize_network(G, layers, positions, network_name)
        
        # 3. 初始化模型
        print(f"2. 初始化AMC-DOS模型...")
        W, layers = initialize_dos_model(G, layers)
        
        # 创建模型实例
        model = AMCr_DOS_Model(
            N=len(G.nodes()),
            W=W,
            layers=layers
        )
        
        # 4. 运行仿真
        print(f"3. 运行仿真...")
        T = 100
        A_hist, M_hist, C_hist, C_data_hist, C_algo_hist, C_comp_hist, S_learned_hist, S_signal_hist = model.run(T)
        
        # 5. 存储结果
        all_results[network_type] = {
            'network_name': network_name,
            'model': model,
            'A_hist': A_hist,
            'M_hist': M_hist, 
            'C_hist': C_hist,
            'C_data_hist': C_data_hist,
            'C_algo_hist': C_algo_hist,
            'C_comp_hist': C_comp_hist,
            'S_learned_hist': S_learned_hist,
            'S_signal_hist': S_signal_hist,
            'layers': layers,
            'T': T
        }
        
        print(f"4. {network_name}仿真完成")
    
    # 6. 综合对比分析
    print("\n=== 综合对比分析 ===")
    plot_comparison_results(all_results)
    analyze_comparison_results(all_results)
    
    return all_results


def visualize_network(G, layers, positions, network_name="差序格局网络结构"):
    """可视化差序格局网络"""
    plt.figure(figsize=(15, 15))
    
    layer_colors = ['red', 'blue', 'green', 'orange', 'purple']
    layer_sizes = [1000, 700, 500, 300, 200]
    
    for i, layer_nodes in enumerate(layers):
        nx.draw_networkx_nodes(G, positions, 
                              nodelist=layer_nodes,
                              node_color=layer_colors[i],
                              node_size=layer_sizes[i],
                              alpha=0.8)
    
    nx.draw_networkx_edges(G, positions, alpha=0.3, width=0.5)
    plt.title(f"{network_name} - 数据要素流通扩散模型", fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f'AMC-DOS-{network_name}.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_comparison_results(all_results):
    """绘制四种网络类型的对比结果"""
    # 创建综合对比图
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 定义颜色和样式
    colors = ['red', 'blue', 'green', 'orange']
    linestyles = ['-', '--', '-.', ':']
    markers = ['D', 'o', 's', '^']
    
    network_types = list(all_results.keys())
    
    # 1. 学习完毕节点对比
    ax1 = axes[0, 0]
    for i, network_type in enumerate(network_types):
        result = all_results[network_type]
        learned_counts = np.sum(result['S_learned_hist'], axis=1)
        time_steps = range(len(learned_counts))
        markers_pos = [j for j in time_steps if j % 10 == 0]
        
        ax1.plot(time_steps, learned_counts, 
                color=colors[i], linestyle=linestyles[i], linewidth=2, 
                marker=markers[i], markevery=markers_pos, markersize=6,
                label=result['network_name'])
    
    ax1.set_title('学习完毕节点数量对比', fontsize=14)
    ax1.set_xlabel('时间步')
    ax1.set_ylabel('学习完毕节点数')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)
    
    # 2. 发信节点对比
    ax2 = axes[0, 1]
    for i, network_type in enumerate(network_types):
        result = all_results[network_type]
        signal_counts = np.sum(result['S_signal_hist'], axis=1)
        time_steps = range(len(signal_counts))
        markers_pos = [j for j in time_steps if j % 10 == 0]
        
        ax2.plot(time_steps, signal_counts, 
                color=colors[i], linestyle=linestyles[i], linewidth=2, 
                marker=markers[i], markevery=markers_pos, markersize=6,
                label=result['network_name'])
    
    ax2.set_title('发信节点数量对比', fontsize=14)
    ax2.set_xlabel('时间步')
    ax2.set_ylabel('发信节点数')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10)
    
    # 3. 平均能力水平对比
    ax3 = axes[1, 0]
    for i, network_type in enumerate(network_types):
        result = all_results[network_type]
        avg_capability = np.mean(result['C_hist'], axis=1)
        time_steps = range(len(avg_capability))
        markers_pos = [j for j in time_steps if j % 10 == 0]
        
        ax3.plot(time_steps, avg_capability, 
                color=colors[i], linestyle=linestyles[i], linewidth=2, 
                marker=markers[i], markevery=markers_pos, markersize=6,
                label=result['network_name'])
    
    ax3.set_title('平均能力水平对比', fontsize=14)
    ax3.set_xlabel('时间步')
    ax3.set_ylabel('平均能力水平')
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=10)
    
    # 4. 扩散速度对比（达到50%的时间）
    ax4 = axes[1, 1]
    diffusion_speeds = []
    network_names = []
    
    for network_type in network_types:
        result = all_results[network_type]
        learned_counts = np.sum(result['S_learned_hist'], axis=1)
        total_nodes = len(result['layers'][0]) + len(result['layers'][1]) + len(result['layers'][2]) + len(result['layers'][3]) + len(result['layers'][4])
        
        # 找到达到50%的时间
        target_rate = 0.5
        time_to_50 = None
        for t, count in enumerate(learned_counts):
            if count.item() / total_nodes >= target_rate:
                time_to_50 = t
                break
        
        if time_to_50 is not None:
            diffusion_speeds.append(time_to_50)
        else:
            diffusion_speeds.append(len(learned_counts))  # 如果没达到50%，用总时间
        
        network_names.append(result['network_name'])
    
    bars = ax4.bar(range(len(network_names)), diffusion_speeds, 
                   color=colors[:len(network_names)], alpha=0.7)
    ax4.set_title('达到50%学习完毕率的时间对比', fontsize=14)
    ax4.set_xlabel('网络类型')
    ax4.set_ylabel('时间步')
    ax4.set_xticks(range(len(network_names)))
    ax4.set_xticklabels(network_names, rotation=45, ha='right')
    ax4.grid(True, alpha=0.3)
    
    # 在柱状图上添加数值标签
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{int(height)}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('AMC-DOS-Network-Comparison.png', dpi=300, bbox_inches='tight')
    plt.show()


def analyze_comparison_results(all_results):
    """分析四种网络类型的对比结果"""
    print("\n=== 网络结构对比分析 ===")
    
    # 创建对比表格
    comparison_data = []
    
    for network_type, result in all_results.items():
        # 计算最终状态
        final_learned = np.sum(result['S_learned_hist'][-1])
        final_signal = np.sum(result['S_signal_hist'][-1])
        total_nodes = len(result['layers'][0]) + len(result['layers'][1]) + len(result['layers'][2]) + len(result['layers'][3]) + len(result['layers'][4])
        
        # 计算扩散速度
        learned_counts = np.sum(result['S_learned_hist'], axis=1)
        time_to_50 = None
        for t, count in enumerate(learned_counts):
            if count.item() / total_nodes >= 0.5:
                time_to_50 = t
                break
        
        if time_to_50 is None:
            time_to_50 = len(learned_counts)
        
        # 计算最终能力水平
        final_capability = np.mean(result['C_hist'][-1])
        
        comparison_data.append({
            '网络类型': result['network_name'],
            '总节点数': total_nodes,
            '最终学习完毕数': int(final_learned.item()),
            '最终学习完毕率(%)': f"{final_learned.item()/total_nodes*100:.1f}",
            '最终发信数': int(final_signal.item()),
            '最终发信率(%)': f"{final_signal.item()/total_nodes*100:.1f}",
            '达到50%时间': int(time_to_50),
            '最终平均能力': f"{final_capability:.3f}"
        })
    
    # 打印对比表格
    print("\n网络结构对比结果:")
    print("-" * 120)
    print(f"{'网络类型':<20} {'总节点数':<8} {'学习完毕数':<10} {'学习完毕率':<10} {'发信数':<8} {'发信率':<8} {'50%时间':<8} {'平均能力':<10}")
    print("-" * 120)
    
    for data in comparison_data:
        print(f"{data['网络类型']:<20} {data['总节点数']:<8} {data['最终学习完毕数']:<10} "
              f"{data['最终学习完毕率(%)']:<10} {data['最终发信数']:<8} {data['最终发信率(%)']:<8} "
              f"{data['达到50%时间']:<8} {data['最终平均能力']:<10}")
    
    print("-" * 120)
    
    # 分析结论
    print("\n=== 分析结论 ===")
    
    # 找出最佳性能
    best_learning_rate = max(comparison_data, key=lambda x: float(x['最终学习完毕率(%)']))
    fastest_diffusion = min(comparison_data, key=lambda x: x['达到50%时间'])
    highest_capability = max(comparison_data, key=lambda x: float(x['最终平均能力']))
    
    print(f"1. 学习完毕率最高: {best_learning_rate['网络类型']} ({best_learning_rate['最终学习完毕率(%)']}%)")
    print(f"2. 扩散速度最快: {fastest_diffusion['网络类型']} ({fastest_diffusion['达到50%时间']}步)")
    print(f"3. 能力水平最高: {highest_capability['网络类型']} ({highest_capability['最终平均能力']})")
    
    print("\n网络结构特征分析:")
    print("- 原版差序格局网络: 保持原始星状结构，扩散路径清晰")
    print("- 随机重连网络: 增加随机连接，可能加速扩散但降低层次性")
    print("- 同层重连网络: 增强同层协作，可能提高局部扩散效率")
    print("- 异层重连网络: 促进跨层交流，可能打破层次壁垒")


if __name__ == "__main__":
    # 运行AMC-DOS模型仿真
    model, A_hist, M_hist, C_hist = run_dos_simulation()
    
    # 运行网络结构对比实验
    print("\n" + "="*80)
    print("开始网络结构对比实验...")
    comparison_results = run_network_comparison()
