# AMC-DOS-C: 导师-学生重连网络对比实验
# 基于AMC-DOS模型，实现导师-学生重连机制并与baseline进行对比

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import random
from collections import defaultdict
import csv
import os
from datetime import datetime

plt.rc('font', family='SimHei')

# 从AMC-DOS.py复制的必要函数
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

def initialize_dos_model(G, layers):
    """
    初始化AMC-DOS模型
    基于差序格局网络结构进行初始化
    """
    N = len(G.nodes())
    
    # 构建邻接矩阵
    W = nx.adjacency_matrix(G).toarray().astype(float)
    
    # 设置边权重（传播效率）
    edge_weights = np.random.uniform(0.3, 0.9, size=(N, N))
    edge_weights = edge_weights * W  # 只保留有连接的边
    W = edge_weights
    
    return W, layers

# 简化的AMCr_DOS_Model类（只包含必要的方法）
class AMCr_DOS_Model:
    def __init__(self, N, W, layers, **kwargs):
        """
        简化的AMC-DOS模型初始化
        
        注意：此处的默认值仅作为后备值，实际实验参数来自全局配置 MODEL_PARAMS
        在 run_mentor_student_comparison() 中创建模型时会传入 MODEL_PARAMS 中的参数值
        """
        np.random.seed(42)
        
        self.N = N
        self.layers = layers
        self.W = W / (W.sum(axis=1, keepdims=True) + 1e-9)
        self.dt = kwargs.get('dt', 1.0)
        
        # 阈值参数（实际值来自 MODEL_PARAMS，此处为后备默认值）
        self.theta_A = kwargs.get('theta_A', 0.8)
        self.theta_M = kwargs.get('theta_M', 0.8)
        self.theta_C = kwargs.get('theta_C', 0.8)
        
        # 基础参数（beta_A, beta_C, gamma_A 的实际值来自 MODEL_PARAMS，此处为后备默认值）
        self.alpha_A = kwargs.get('alpha_A', 0.3)
        self.beta_A = kwargs.get('beta_A', 0.3)  # 实际值来自 MODEL_PARAMS
        self.gamma_A = kwargs.get('gamma_A', 0.3)  # 实际值来自 MODEL_PARAMS
        self.alpha_M = kwargs.get('alpha_M', 0.3)
        self.beta_M = kwargs.get('beta_M', 0.3)
        self.gamma_M = kwargs.get('gamma_M', 0.3)
        self.alpha_C = kwargs.get('alpha_C', 0.3)
        self.beta_C = kwargs.get('beta_C', 0.3)  # 实际值来自 MODEL_PARAMS
        
        # 数据要素能力参数（固定参数，不在 MODEL_PARAMS 中）
        self.alpha_C_data = kwargs.get('alpha_C_data', 0.3)
        self.beta_C_data = kwargs.get('beta_C_data', 0.3)
        self.alpha_C_algo = kwargs.get('alpha_C_algo', 0.3)
        self.beta_C_algo = kwargs.get('beta_C_algo', 0.3)
        self.alpha_C_comp = kwargs.get('alpha_C_comp', 0.3)
        self.beta_C_comp = kwargs.get('beta_C_comp', 0.3)
        
        # 差序格局参数（实际值来自 MODEL_PARAMS，此处为后备默认值）
        self.et_i = kwargs.get('et_i', 0.9)  # 实际值来自 MODEL_PARAMS
        
        # 数据要素参数（固定参数，不在 MODEL_PARAMS 中）
        self.data_value_base = kwargs.get('data_value_base', 0.5)
        self.product_value_range = kwargs.get('product_value_range', (0.3, 0.9))
        self.data_correlation_range = kwargs.get('data_correlation_range', (0.5, 1.0))
        self.data_value_range = kwargs.get('data_value_range', (0.3, 0.9))
        
        # 初始化状态变量
        self._initialize_states()
        # external_stimulus_base 的实际值来自 MODEL_PARAMS，此处为后备默认值
        self._initialize_external_stimulus(kwargs.get('external_stimulus_base', 0.3))
        self._initialize_node_weights()
        
        # 初始化发信机制和学习机制状态
        self.S_learned = np.zeros((self.N, 1))
        self.S_signal = np.zeros((self.N, 1))
    
    def _initialize_states(self):
        """基于差序格局分层初始化状态变量"""
        self.A = np.zeros((self.N, 1))
        self.M = np.zeros((self.N, 1))
        self.C_data = np.zeros((self.N, 1))
        self.C_algo = np.zeros((self.N, 1))
        self.C_comp = np.zeros((self.N, 1))
        
        for layer_idx, layer_nodes in enumerate(self.layers):
            if layer_idx == 0:  # Layer1
                self.A[layer_nodes] = generate_normal_weights_08_1(len(layer_nodes)).reshape(-1, 1)
                self.M[layer_nodes] = generate_normal_weights_08_1(len(layer_nodes)).reshape(-1, 1)
                self.C_data[layer_nodes] = generate_normal_weights_08_1(len(layer_nodes)).reshape(-1, 1)
                self.C_algo[layer_nodes] = generate_normal_weights_08_1(len(layer_nodes)).reshape(-1, 1)
                self.C_comp[layer_nodes] = generate_normal_weights_08_1(len(layer_nodes)).reshape(-1, 1)
            elif layer_idx == 1:  # Layer2
                self.A[layer_nodes] = generate_normal_weights_06_08(len(layer_nodes)).reshape(-1, 1)
                self.M[layer_nodes] = generate_normal_weights_06_08(len(layer_nodes)).reshape(-1, 1)
                self.C_data[layer_nodes] = generate_normal_weights_06_08(len(layer_nodes)).reshape(-1, 1)
                self.C_algo[layer_nodes] = generate_normal_weights_06_08(len(layer_nodes)).reshape(-1, 1)
                self.C_comp[layer_nodes] = generate_normal_weights_06_08(len(layer_nodes)).reshape(-1, 1)
            elif layer_idx == 2:  # Layer3
                self.A[layer_nodes] = generate_normal_weights_04_06(len(layer_nodes)).reshape(-1, 1)
                self.M[layer_nodes] = generate_normal_weights_04_06(len(layer_nodes)).reshape(-1, 1)
                self.C_data[layer_nodes] = np.random.uniform(0, 1, len(layer_nodes)).reshape(-1, 1) / 2.0
                self.C_algo[layer_nodes] = np.random.uniform(0, 1, len(layer_nodes)).reshape(-1, 1) / 2.0
                self.C_comp[layer_nodes] = np.random.uniform(0, 1, len(layer_nodes)).reshape(-1, 1) / 2.0
            elif layer_idx == 3:  # Layer4
                self.A[layer_nodes] = generate_normal_weights_02_04(len(layer_nodes)).reshape(-1, 1)
                self.M[layer_nodes] = generate_normal_weights_02_04(len(layer_nodes)).reshape(-1, 1)
                self.C_data[layer_nodes] = np.random.uniform(0, 1, len(layer_nodes)).reshape(-1, 1) / 3.0
                self.C_algo[layer_nodes] = np.random.uniform(0, 1, len(layer_nodes)).reshape(-1, 1) / 3.0
                self.C_comp[layer_nodes] = np.random.uniform(0, 1, len(layer_nodes)).reshape(-1, 1) / 3.0
            else:  # Layer5
                self.A[layer_nodes] = generate_normal_weights_0_02(len(layer_nodes)).reshape(-1, 1)
                self.M[layer_nodes] = generate_normal_weights_0_02(len(layer_nodes)).reshape(-1, 1)
                self.C_data[layer_nodes] = np.random.uniform(0, 1, len(layer_nodes)).reshape(-1, 1) / 4.0
                self.C_algo[layer_nodes] = np.random.uniform(0, 1, len(layer_nodes)).reshape(-1, 1) / 4.0
                self.C_comp[layer_nodes] = np.random.uniform(0, 1, len(layer_nodes)).reshape(-1, 1) / 4.0
        
        # 计算综合能力
        self.C = np.zeros((self.N, 1))
        for layer_idx, layer_nodes in enumerate(self.layers):
            self.C[layer_nodes] = (self.C_data[layer_nodes] + self.C_algo[layer_nodes] + self.C_comp[layer_nodes]) / 3.0
        
        # 初始化数据要素特有变量
        self._initialize_data_elements()
    
    def _initialize_data_elements(self):
        """初始化数据要素特有变量"""
        self.P_val = np.zeros((self.N, 1))
        self.R_data = np.zeros((self.N, 1))
        
        for layer_idx, layer_nodes in enumerate(self.layers):
            if layer_idx == 0:
                self.P_val[layer_nodes] = np.random.uniform(0.8, 1.0, len(layer_nodes)).reshape(-1, 1)
                self.R_data[layer_nodes] = np.random.uniform(0.9, 1.0, len(layer_nodes)).reshape(-1, 1)
            elif layer_idx == 1:
                self.P_val[layer_nodes] = np.random.uniform(0.6, 0.8, len(layer_nodes)).reshape(-1, 1)
                self.R_data[layer_nodes] = np.random.uniform(0.7, 0.9, len(layer_nodes)).reshape(-1, 1)
            elif layer_idx == 2:
                self.P_val[layer_nodes] = np.random.uniform(0.4, 0.6, len(layer_nodes)).reshape(-1, 1)
                self.R_data[layer_nodes] = np.random.uniform(0.5, 0.7, len(layer_nodes)).reshape(-1, 1)
            elif layer_idx == 3:
                self.P_val[layer_nodes] = np.random.uniform(0.2, 0.4, len(layer_nodes)).reshape(-1, 1)
                self.R_data[layer_nodes] = np.random.uniform(0.3, 0.5, len(layer_nodes)).reshape(-1, 1)
            else:
                self.P_val[layer_nodes] = np.random.uniform(0.0, 0.2, len(layer_nodes)).reshape(-1, 1)
                self.R_data[layer_nodes] = np.random.uniform(0.1, 0.3, len(layer_nodes)).reshape(-1, 1)
    
    def _initialize_external_stimulus(self, base_value):
        """基于差序格局分层初始化外部刺激"""
        self.I = np.zeros((self.N, 1))
        
        for layer_idx, layer_nodes in enumerate(self.layers):
            if layer_idx == 0:
                weights = generate_normal_weights_06_08(len(layer_nodes))
            elif layer_idx == 1:
                weights = generate_normal_weights_04_06(len(layer_nodes))
            elif layer_idx == 2:
                weights = generate_normal_weights_02_04(len(layer_nodes))
            else:
                weights = generate_normal_weights_0_02(len(layer_nodes))
            
            self.I[layer_nodes] = (weights * base_value).reshape(-1, 1)
    
    def _initialize_node_weights(self):
        """初始化分层节点权重"""
        self.node_weights = np.ones((self.N, 1))
        
        for layer_idx, layer_nodes in enumerate(self.layers):
            if layer_idx == 0:
                weights = generate_normal_weights_08_1(len(layer_nodes))
            elif layer_idx == 1:
                weights = generate_normal_weights_06_08(len(layer_nodes))
            elif layer_idx == 2:
                weights = generate_normal_weights_04_06(len(layer_nodes))
            elif layer_idx == 3:
                weights = generate_normal_weights_02_04(len(layer_nodes))
            else:
                weights = generate_normal_weights_0_02(len(layer_nodes))
            
            weights = np.clip(weights, 0.0, 0.3)
            self.node_weights[layer_nodes] = weights.reshape(-1, 1)
    
    def ave_neighbor_signal(self, i):
        """计算邻居节点的发信比例"""
        neighbors = np.where(self.W[i] > 0)[0]
        if len(neighbors) == 0:
            return 1.0
        signal_sum = np.sum(self.S_signal[neighbors])
        return 1.0 + signal_sum / len(neighbors)
    
    def update_learned_status(self):
        """更新学习完毕状态"""
        learned_count = 0
        for i in range(self.N):
            if self.S_learned[i] == 1:
                learned_count += 1
            elif (self.A[i] >= self.theta_A and 
                  self.M[i] >= self.theta_M and
                  self.C[i] >= self.theta_C and 
                  self.S_learned[i] == 0):
                self.S_learned[i] = 1
                learned_count += 1
            else:
                self.S_learned[i] = 0
        return learned_count
    
    def update_signal_status(self, t=1):
        """更新发信状态"""
        signal_count = 0
        for i in range(self.N):
            if self.S_signal[i] == 1:
                signal_count += 1
            elif (self.A[i] >= self.theta_A and 
                  self.M[i] * self.ave_neighbor_signal(i) * t / (t+1) >= (self.theta_M*0.5) and
                  self.S_signal[i] == 0):
                self.S_signal[i] = 1
                signal_count += 1
            else:
                self.S_signal[i] = 0
        return signal_count
    
    def step(self, t=1):
        """单步更新所有智能体状态"""
        N = self.N
        
        signal_mask = (self.S_signal.flatten() == 1)
        learning_mask = (self.S_learned.flatten() == 0)
        learned_mask = (self.S_learned.flatten() == 1)
        
        # 1. 察觉层A更新
        low, high = self.data_value_range
        data_value_factor = np.random.uniform(low, high, size=(self.N, 1))
        data_value_recognition = self.C * data_value_factor
        product_value_recognition = self.P_val
        awareness_factor = (data_value_recognition + product_value_recognition) / 2.0
        
        delta_A = (self.alpha_A * self.I +
                   self.beta_A * (self.W @ self.A - self.A) +
                   self.gamma_A * self.M * (1 - self.A) * awareness_factor)
        
        learning_indices = np.where(learning_mask)[0]
        if len(learning_indices) > 0:
            self.A[learning_indices] += delta_A[learning_indices] * self.dt
        
        self.A = np.clip(self.A, 0, 1)
        
        # 2. 动机层M更新
        for i in range(N):
            add_M = 0
            w_sum = 0
            
            if learning_mask[i]:
                neighbors = np.where((self.W[i] > 0) & signal_mask)[0]
                for neighbor in neighbors:
                    if self.S_signal[neighbor] == 1:
                        w = self.W[i, neighbor]
                        add_M += self.M[neighbor] * w
                        w_sum += w
                
                if w_sum > 0:
                    add_M = (add_M / w_sum) - self.M[i]
                    ave_signal = self.ave_neighbor_signal(i)
                    self.M[i] = self.et_i * self.M[i] + add_M * self.I[i] + ave_signal * self.I[i]
                else:
                    ave_signal = self.ave_neighbor_signal(i)
                    self.M[i] = self.et_i * self.M[i] + ave_signal * self.I[i]
            else:
                ave_signal = self.ave_neighbor_signal(i)
                add_M = ave_signal * (t + 1 / t)
                self.M[i] = self.et_i * self.M[i] + add_M * self.I[i]
        
        self.M = np.clip(self.M, 0, 1)
        
        # 3. 能力层C更新（能力差学习机制）
        for i in range(N):
            node_weight = self.node_weights[i]
            
            if learning_mask[i]:
                neighbors = np.where((self.W[i] > 0) & signal_mask)[0]
                
                if len(neighbors) > 0:
                    add_C_data = 0
                    add_C_algo = 0
                    add_C_comp = 0
                    w_sum_data = 0
                    w_sum_algo = 0
                    w_sum_comp = 0
                    
                    for neighbor in neighbors:
                        if self.S_signal[neighbor] == 1:
                            w = self.W[i, neighbor]
                            
                            # 能力差学习：只有当邻居能力更强时才学习
                            if self.C_data[neighbor] > self.C_data[i]:
                                add_C_data += (self.C_data[neighbor] - self.C_data[i]) * w
                                w_sum_data += w
                            
                            if self.C_algo[neighbor] > self.C_algo[i]:
                                add_C_algo += (self.C_algo[neighbor] - self.C_algo[i]) * w
                                w_sum_algo += w
                            
                            if self.C_comp[neighbor] > self.C_comp[i]:
                                add_C_comp += (self.C_comp[neighbor] - self.C_comp[i]) * w
                                w_sum_comp += w
                    
                    # 分别更新三维能力
                    if w_sum_data > 0:
                        add_C_data = (add_C_data / w_sum_data) * self.I[i]
                        self.C_data[i] = (self.et_i + node_weight) * self.C_data[i] + add_C_data
                    else:
                        self.C_data[i] = (self.et_i + node_weight) * self.C_data[i]
                    
                    if w_sum_algo > 0:
                        add_C_algo = (add_C_algo / w_sum_algo) * self.I[i]
                        self.C_algo[i] = (self.et_i + node_weight) * self.C_algo[i] + add_C_algo
                    else:
                        self.C_algo[i] = (self.et_i + node_weight) * self.C_algo[i]
                    
                    if w_sum_comp > 0:
                        add_C_comp = (add_C_comp / w_sum_comp) * self.I[i]
                        self.C_comp[i] = (self.et_i + node_weight) * self.C_comp[i] + add_C_comp
                    else:
                        self.C_comp[i] = (self.et_i + node_weight) * self.C_comp[i]
                else:
                    self.C_data[i] = (self.et_i + node_weight) * self.C_data[i]
                    self.C_algo[i] = (self.et_i + node_weight) * self.C_algo[i]
                    self.C_comp[i] = (self.et_i + node_weight) * self.C_comp[i]
            else:
                self.C_data[i] = (self.et_i + node_weight) * self.C_data[i]
                self.C_algo[i] = (self.et_i + node_weight) * self.C_algo[i]
                self.C_comp[i] = (self.et_i + node_weight) * self.C_comp[i]
        
        # 确保三维能力在合理范围内
        self.C_data = np.clip(self.C_data, 0, 1)
        self.C_algo = np.clip(self.C_algo, 0, 1)
        self.C_comp = np.clip(self.C_comp, 0, 1)
        
        # 融合三维能力成总C能力
        self.C = (self.C_data * 0.4 + self.C_algo * 0.4 + self.C_comp * 0.2)
    
    def run(self, T=50):
        """运行T个时间步，返回演化轨迹"""
        A_hist, M_hist, C_hist = [self.A.copy()], [self.M.copy()], [self.C.copy()]
        C_data_hist, C_algo_hist, C_comp_hist = [self.C_data.copy()], [self.C_algo.copy()], [self.C_comp.copy()]
        S_learned_hist, S_signal_hist = [self.S_learned.copy()], [self.S_signal.copy()]
        
        learned_count = self.update_learned_status()
        signal_count = self.update_signal_status()
        
        for t in range(1, T + 1):
            self.step(t)
            learned_count = self.update_learned_status()
            signal_count = self.update_signal_status(t)
            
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

# 额外重连机制的默认参数配置
# max_extra_edges_per_node: 同层/同类连边阶段，单个节点允许新增的最大边数
# threshold_high: 判定“能力差”时的倍率阈值，任一维能力达到该倍数即可触发连边
# ============================================================================
# 全局参数配置（唯一参数设置位置）
# ============================================================================
# 模型参数配置：用于放大不同网络结构的学习结果差异
# 注意：这是程序中唯一的参数配置位置，所有实验都使用这里的参数
# 如需修改参数，只需修改此处的 MODEL_PARAMS 字典
MODEL_PARAMS = {
    'beta_A': 0.6,  # 默认0.3，增大以增强网络结构影响（关键参数）
    'beta_C': 0.6,  # 默认0.3，增大以增强网络结构影响（关键参数）
    'theta_A': 0.85,  # 默认0.8，提高以让网络结构差异更明显
    'theta_M': 0.85,  # 默认0.8，提高以让网络结构差异更明显
    'theta_C': 0.85,  # 默认0.8，提高以让网络结构差异更明显
    'et_i': 0.9,  # 默认0.9，降低以让状态衰减更快，技术迭代折旧率
    'external_stimulus_base': 0.95,  # 默认0.3，降低以更依赖邻居传播
    'gamma_A': 0.6  # 默认0.3，增大以让A-M-C循环更明显
}

# 重连配置参数
RECONNECT_CONFIG = {
    "max_extra_edges_per_node": 4,
    "threshold_high": 1.5
}

def create_mentor_student_network(threshold_high=None):
    """
    构建导师-学生重连网络
    前三层节点为导师节点，后两层节点为学生节点
    重连机制：导师节点任意一维能力是学生节点的1.3倍以上时进行连边
    """
    # 首先构建原始差序格局网络
    G, layers, positions = create_differential_order_network("original")
    config = RECONNECT_CONFIG
    threshold_high = threshold_high if threshold_high is not None else config["threshold_high"]

    # 定义导师节点（前三层）和学生节点（后两层）
    mentor_nodes = []
    for i in range(3):  # 前三层
        mentor_nodes.extend(layers[i])
    
    student_nodes = []
    for i in range(3, 5):  # 后两层
        student_nodes.extend(layers[i])
    
    print(f"导师节点数量: {len(mentor_nodes)}")
    print(f"学生节点数量: {len(student_nodes)}")
    
    # 初始化AMC-DOS模型以获取能力值
    W, layers = initialize_dos_model(G, layers)
    model = AMCr_DOS_Model(N=len(G.nodes()), W=W, layers=layers)
    
    # 获取三维能力值
    C_data = model.C_data.flatten()
    C_algo = model.C_algo.flatten()
    C_comp = model.C_comp.flatten()
    
    # 记录重连的边
    new_edges = []
    mentor_connection_count = {node: 0 for node in mentor_nodes}
    student_connected = {node: False for node in student_nodes}
    
    # 为每个学生节点寻找合适的导师
    for student in student_nodes:
        if student_connected[student]:
            continue
            
        best_mentor = None
        best_improvement = 0
        
        # 遍历所有导师节点
        for mentor in mentor_nodes:
            if mentor_connection_count[mentor] >= 10:  # 导师最多5条额外边
                continue
                
            # 检查是否满足1.3倍能力差条件
            data_ratio = C_data[mentor] / (C_data[student] + 1e-9)
            algo_ratio = C_algo[mentor] / (C_algo[student] + 1e-9)
            comp_ratio = C_comp[mentor] / (C_comp[student] + 1e-9)

            # 任意一维能力达到1.3倍以上
            if data_ratio >= threshold_high or algo_ratio >= threshold_high or comp_ratio >= threshold_high:
                # 计算综合能力提升
                improvement = (data_ratio + algo_ratio + comp_ratio) / 3.0
                
                if improvement > best_improvement:
                    best_improvement = improvement
                    best_mentor = mentor
        
        # 如果找到合适的导师，建立连接
        if best_mentor is not None:
            new_edges.append((best_mentor, student))
            mentor_connection_count[best_mentor] += 1
            student_connected[student] = True
    
    # 添加新边到网络
    for mentor, student in new_edges:
        G.add_edge(mentor, student)
    
    print(f"新增导师-学生连边数量: {len(new_edges)}")
    print(f"网络总边数: {len(G.edges())}")
    
    return G, layers, positions, new_edges

def create_intra_layer_mentor_network(max_extra_edges=None, threshold_high=None):
    """
    构建同层内部导师重连网络
    前三层节点内部重连：任意一维能力达到阈值（>=threshold_high）时进行连边
    第四、五层节点内部重连：任意一维能力达到阈值时进行连边
    参数:
        max_extra_edges (int): 每个节点允许额外重连的最大边数
        threshold_high (float): 上限阈值，默认 1.3
    """
    # 使用默认配置
    config = RECONNECT_CONFIG
    max_extra_edges = max_extra_edges if max_extra_edges is not None else config["max_extra_edges_per_node"]
    threshold_high = threshold_high if threshold_high is not None else config["threshold_high"]
    epsilon = 1e-9
    
    # 首先构建原始差序格局网络
    G, layers, positions = create_differential_order_network("original")
    layer_index_map = {node: idx for idx, layer in enumerate(layers) for node in layer}
    
    # 初始化AMC-DOS模型以获取能力值
    W, layers = initialize_dos_model(G, layers)
    model = AMCr_DOS_Model(N=len(G.nodes()), W=W, layers=layers)
    
    # 获取三维能力值
    C_data = model.C_data.flatten()
    C_algo = model.C_algo.flatten()
    C_comp = model.C_comp.flatten()
    
    # 记录重连的边
    new_edges = []
    edge_keys = set()
    extra_edge_counts = defaultdict(int)
    
    def try_connect(node_i, node_j):
        edge_key = tuple(sorted((node_i, node_j)))
        if extra_edge_counts[node_i] >= max_extra_edges or extra_edge_counts[node_j] >= max_extra_edges:
            return False
        if G.has_edge(node_i, node_j) or edge_key in edge_keys:
            return False
        ratios = [
            C_data[node_i] / (C_data[node_j] + epsilon),
            C_algo[node_i] / (C_algo[node_j] + epsilon),
            C_comp[node_i] / (C_comp[node_j] + epsilon)
        ]
        if not any(r >= threshold_high for r in ratios):
            return False
        # 满足条件，记录边
        new_edges.append((node_i, node_j))
        edge_keys.add(edge_key)
        extra_edge_counts[node_i] += 1
        extra_edge_counts[node_j] += 1
        return True
    
    # 前三层节点内部重连
    mentor_layers = layers[:3]  # 前三层
    for layer in mentor_layers:
        layer_nodes = list(layer)
        for i in range(len(layer_nodes)):
            for j in range(i + 1, len(layer_nodes)):
                try_connect(layer_nodes[i], layer_nodes[j])
    
    # 第四、五层节点内部重连
    student_layers = layers[3:5]  # 后两层
    for layer in student_layers:
        layer_nodes = list(layer)
        for i in range(len(layer_nodes)):
            for j in range(i + 1, len(layer_nodes)):
                try_connect(layer_nodes[i], layer_nodes[j])
    
    # 添加新边到网络
    for edge in new_edges:
        G.add_edge(edge[0], edge[1])
    
    mentor_layer_edges = sum(
        1 for u, v in new_edges
        if layer_index_map[u] < 3 and layer_index_map[v] < 3
    )
    student_layer_edges = sum(
        1 for u, v in new_edges
        if layer_index_map[u] >= 3 and layer_index_map[v] >= 3
    )
    
    print(f"前三层内部重连边数: {mentor_layer_edges}")
    print(f"第四、五层内部重连边数: {student_layer_edges}")
    print(f"新增同层内部连边数量: {len(new_edges)}")
    print(f"网络总边数: {len(G.edges())}")
    
    return G, layers, positions, new_edges

def create_hybrid_mentor_network(max_extra_edges=None, threshold_high=None):
    """
    构建混合导师重连网络
    结合导师-学生重连和同层内部重连两种模式
    参数:
        max_extra_edges (int): 每个节点允许额外同层重连的最大边数
        threshold_high (float): 上限阈值，默认 1.3
    """
    config = RECONNECT_CONFIG
    max_extra_edges = max_extra_edges if max_extra_edges is not None else config["max_extra_edges_per_node"]
    threshold_high = threshold_high if threshold_high is not None else config["threshold_high"]
    epsilon = 1e-9
    
    # 首先构建原始差序格局网络
    G, layers, positions = create_differential_order_network("original")
    layer_index_map = {node: idx for idx, layer in enumerate(layers) for node in layer}
    
    # 定义导师节点（前三层）和学生节点（后两层）
    mentor_nodes = []
    for i in range(3):  # 前三层
        mentor_nodes.extend(layers[i])
    
    student_nodes = []
    for i in range(3, 5):  # 后两层
        student_nodes.extend(layers[i])
    
    # 初始化AMC-DOS模型以获取能力值
    W, layers = initialize_dos_model(G, layers)
    model = AMCr_DOS_Model(N=len(G.nodes()), W=W, layers=layers)
    
    # 获取三维能力值
    C_data = model.C_data.flatten()
    C_algo = model.C_algo.flatten()
    C_comp = model.C_comp.flatten()
    
    # 记录重连的边
    mentor_student_edges = []
    intra_layer_edges = []
    edge_keys = set()
    extra_edge_counts_same = defaultdict(int)
    mentor_connection_count = defaultdict(int)
    student_connected = defaultdict(bool)
    max_cross_edges_per_mentor = 10  # 固定的导师-学生连边上限，与独立机制保持一致
    
    def edge_exists(node_a, node_b):
        edge_key = tuple(sorted((node_a, node_b)))
        return G.has_edge(node_a, node_b) or edge_key in edge_keys
    
    def add_edge(node_a, node_b, collection, update_same_layer=False):
        edge_key = tuple(sorted((node_a, node_b)))
        collection.append((node_a, node_b))
        edge_keys.add(edge_key)
        if update_same_layer:
            extra_edge_counts_same[node_a] += 1
            extra_edge_counts_same[node_b] += 1
    
    def ratio_check(node_a, node_b):
        ratios = [
            C_data[node_a] / (C_data[node_b] + epsilon),
            C_algo[node_a] / (C_algo[node_b] + epsilon),
            C_comp[node_a] / (C_comp[node_b] + epsilon)
        ]
        return any(r >= threshold_high for r in ratios)
    
    # ===== 第一部分：导师-学生重连（不受同层最大连边数限制） =====
    for student in student_nodes:
        if student_connected[student]:
            continue
        best_mentor = None
        best_improvement = 0.0
        for mentor in mentor_nodes:
            if mentor_connection_count[mentor] >= max_cross_edges_per_mentor:
                continue
            if edge_exists(mentor, student):
                continue
            if not ratio_check(mentor, student):
                continue
            ratios = [
                C_data[mentor] / (C_data[student] + epsilon),
                C_algo[mentor] / (C_algo[student] + epsilon),
                C_comp[mentor] / (C_comp[student] + epsilon)
            ]
            improvement = sum(ratios) / 3.0
            if improvement > best_improvement:
                best_improvement = improvement
                best_mentor = mentor
        if best_mentor is not None:
            add_edge(best_mentor, student, mentor_student_edges, update_same_layer=False)
            mentor_connection_count[best_mentor] += 1
            student_connected[student] = True
    
    # ===== 第二部分：同层内部重连（受最大连边数限制） =====
    def can_connect_same(node_a, node_b):
        if extra_edge_counts_same[node_a] >= max_extra_edges or extra_edge_counts_same[node_b] >= max_extra_edges:
            return False
        if edge_exists(node_a, node_b):
            return False
        return ratio_check(node_a, node_b)
    
    mentor_layers = layers[:3]
    for layer in mentor_layers:
        layer_nodes = list(layer)
        for i in range(len(layer_nodes)):
            for j in range(i + 1, len(layer_nodes)):
                node_i = layer_nodes[i]
                node_j = layer_nodes[j]
                if can_connect_same(node_i, node_j):
                    add_edge(node_i, node_j, intra_layer_edges, update_same_layer=True)
    
    student_layers = layers[3:5]
    for layer in student_layers:
        layer_nodes = list(layer)
        for i in range(len(layer_nodes)):
            for j in range(i + 1, len(layer_nodes)):
                node_i = layer_nodes[i]
                node_j = layer_nodes[j]
                if can_connect_same(node_i, node_j):
                    add_edge(node_i, node_j, intra_layer_edges, update_same_layer=True)
    
    # 添加所有新边到网络
    all_new_edges = mentor_student_edges + intra_layer_edges
    for edge in all_new_edges:
        G.add_edge(edge[0], edge[1])
    
    cross_layer_edges = sum(
        1 for u, v in mentor_student_edges
        if (layer_index_map[u] < 3 and layer_index_map[v] >= 3) or (layer_index_map[u] >= 3 and layer_index_map[v] < 3)
    )
    intra_layer_edges_count = len(intra_layer_edges)
    
    print(f"导师-学生连边数量: {cross_layer_edges}")
    print(f"同层内部连边数量: {intra_layer_edges_count}")
    print(f"新增总连边数量: {len(all_new_edges)}")
    print(f"网络总边数: {len(G.edges())}")
    
    return G, layers, positions, all_new_edges

def validate_model_params(params):
    """验证模型参数配置的完整性"""
    required_params = ['beta_A', 'beta_C', 'theta_A', 'theta_M', 'theta_C', 
                      'et_i', 'external_stimulus_base', 'gamma_A']
    missing_params = [p for p in required_params if p not in params]
    if missing_params:
        raise ValueError(f"缺少必需的参数: {missing_params}")
    
    # 验证参数范围
    if not (0 <= params['beta_A'] <= 1):
        raise ValueError(f"beta_A 必须在 [0, 1] 范围内，当前值: {params['beta_A']}")
    if not (0 <= params['beta_C'] <= 1):
        raise ValueError(f"beta_C 必须在 [0, 1] 范围内，当前值: {params['beta_C']}")
    if not (0 <= params['theta_A'] <= 1):
        raise ValueError(f"theta_A 必须在 [0, 1] 范围内，当前值: {params['theta_A']}")
    if not (0 <= params['theta_M'] <= 1):
        raise ValueError(f"theta_M 必须在 [0, 1] 范围内，当前值: {params['theta_M']}")
    if not (0 <= params['theta_C'] <= 1):
        raise ValueError(f"theta_C 必须在 [0, 1] 范围内，当前值: {params['theta_C']}")
    if not (0 <= params['et_i'] <= 1):
        raise ValueError(f"et_i 必须在 [0, 1] 范围内，当前值: {params['et_i']}")
    if not (0 <= params['external_stimulus_base'] <= 1):
        raise ValueError(f"external_stimulus_base 必须在 [0, 1] 范围内，当前值: {params['external_stimulus_base']}")
    if not (0 <= params['gamma_A'] <= 1):
        raise ValueError(f"gamma_A 必须在 [0, 1] 范围内，当前值: {params['gamma_A']}")
    
    return True

def generate_output_dir_name(params):
    """根据参数设置生成输出目录名"""
    # 验证参数完整性
    validate_model_params(params)
    
    # 提取关键参数
    beta_A = params.get('beta_A', 0.3)
    beta_C = params.get('beta_C', 0.3)
    theta_A = params.get('theta_A', 0.8)
    theta_M = params.get('theta_M', 0.8)
    theta_C = params.get('theta_C', 0.8)
    et_i = params.get('et_i', 0.9)
    external_stimulus_base = params.get('external_stimulus_base', 0.3)
    gamma_A = params.get('gamma_A', 0.3)
    
    # 生成目录名：参数名_参数值格式
    dir_name = f"betaA{beta_A:.2f}_betaC{beta_C:.2f}_thetaA{theta_A:.2f}_thetaM{theta_M:.2f}_thetaC{theta_C:.2f}_et{et_i:.2f}_I{external_stimulus_base:.2f}_gammaA{gamma_A:.2f}"
    
    # 添加时间戳以确保唯一性
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_name = f"{dir_name}_{timestamp}"
    
    return dir_name

def run_mentor_student_comparison():
    """运行网络对比实验，并生成扩散视图与比较视图"""
    print("=== AMC-DOS-C 数据要素流通网络对比实验 ===")

    network_types = {
        "original": "原版差序格局网络",
        "random_reconnect": "随机重连差序格局网络",
        "intra_layer_reconnect": "同层节点重连差序格局网络",
        "inter_layer_reconnect": "跨层重连差序格局网络",
        "mentor_student": "垂直场内有序网络",
        "intra_layer_mentor": "横向场内有序网络",
        "hybrid_mentor": "混合场内有序网络"
    }

    reconnect_config = RECONNECT_CONFIG
    all_results = {}
    
    # 使用全局参数配置（唯一参数设置位置）
    model_params = MODEL_PARAMS.copy()
    
    # 验证参数完整性
    print("=== 参数配置验证 ===")
    validate_model_params(model_params)
    print("✓ 参数配置完整且有效")
    print(f"  使用的参数配置: {model_params}\n")
    
    # 创建输出目录
    output_dir = generate_output_dir_name(model_params)
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n输出目录已创建: {output_dir}")
    print(f"所有结果将保存到此目录\n")
    
    # 保存参数配置到文件
    params_file = os.path.join(output_dir, 'parameters.txt')
    with open(params_file, 'w', encoding='utf-8') as f:
        f.write("=== AMC-DOS-C 模型参数配置 ===\n\n")
        f.write(f"运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("关键参数设置:\n")
        f.write(f"  beta_A: {model_params['beta_A']}\n")
        f.write(f"  beta_C: {model_params['beta_C']}\n")
        f.write(f"  theta_A: {model_params['theta_A']}\n")
        f.write(f"  theta_M: {model_params['theta_M']}\n")
        f.write(f"  theta_C: {model_params['theta_C']}\n")
        f.write(f"  et_i: {model_params['et_i']}\n")
        f.write(f"  external_stimulus_base: {model_params['external_stimulus_base']}\n")
        f.write(f"  gamma_A: {model_params['gamma_A']}\n")
        f.write(f"\n重连配置:\n")
        f.write(f"  max_extra_edges_per_node: {reconnect_config['max_extra_edges_per_node']}\n")
        f.write(f"  threshold_high: {reconnect_config['threshold_high']}\n")
    print(f"参数配置已保存至: {params_file}\n")

    for network_type, network_name in network_types.items():
        print(f"\n--- 实验 {network_type}: {network_name} ---")
        print(f"1. 构建{network_name}...")

        if network_type == "mentor_student":
            G, layers, positions, _ = create_mentor_student_network(
                threshold_high=reconnect_config["threshold_high"]
            )
        elif network_type == "intra_layer_mentor":
            G, layers, positions, _ = create_intra_layer_mentor_network(
                max_extra_edges=reconnect_config["max_extra_edges_per_node"],
                threshold_high=reconnect_config["threshold_high"]
            )
        elif network_type == "hybrid_mentor":
            G, layers, positions, _ = create_hybrid_mentor_network(
                max_extra_edges=reconnect_config["max_extra_edges_per_node"],
                threshold_high=reconnect_config["threshold_high"]
            )
        else:
            G, layers, positions = create_differential_order_network(network_type)

        print(f"   网络节点数: {len(G.nodes())}")
        print(f"   网络边数: {len(G.edges())}")
        # 计算网络特征
        avg_path_length = nx.average_shortest_path_length(G)
        clustering = nx.average_clustering(G)
        print(f"   平均最短路径: {avg_path_length:.3f}")

        print("2. 初始化AMC-DOS模型...")
        W, layers = initialize_dos_model(G, layers)

        # 使用全局参数配置创建模型（参数在文件顶部 MODEL_PARAMS 中统一配置）
        model = AMCr_DOS_Model(
            N=len(G.nodes()),
            W=W,
            layers=layers,
            beta_A=model_params['beta_A'],
            beta_C=model_params['beta_C'],
            theta_A=model_params['theta_A'],
            theta_M=model_params['theta_M'],
            theta_C=model_params['theta_C'],
            et_i=model_params['et_i'],
            external_stimulus_base=model_params['external_stimulus_base'],
            gamma_A=model_params['gamma_A']
        )

        print("3. 运行仿真...")
        T = 100
        A_hist, M_hist, C_hist, C_data_hist, C_algo_hist, C_comp_hist, S_learned_hist, S_signal_hist = model.run(T)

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
            'T': T,
            'G': G,
            'positions': positions
        }

        print(f"4. {network_name}仿真完成")

    print("\n=== 生成扩散视图 ===")
    plot_network_group_spread(
        all_results,
        group_keys=["original", "random_reconnect", "intra_layer_reconnect", "inter_layer_reconnect"],
        grid_shape=(2, 2),
        figure_name=os.path.join(output_dir, 'AMC-DOS-C-Spread-Base.png'),
        figure_title='对比实验一'
    )

    plot_network_group_spread(
        all_results,
        group_keys=["mentor_student", "intra_layer_mentor", "hybrid_mentor"],
        grid_shape=(1, 3),
        figure_name=os.path.join(output_dir, 'AMC-DOS-C-Spread-Mentor.png'),
        figure_title='对比实验二'
    )

    print("\n=== 生成对比视图 ===")
    comparison_specs = [
        ("实验一效能对比", ["original", "random_reconnect", "intra_layer_reconnect", "inter_layer_reconnect"], 'AMC-DOS-C-Comparison-Base.png'),
        ("实验二效能对比", ["original", "inter_layer_reconnect", "mentor_student", "intra_layer_mentor", "hybrid_mentor"], 'AMC-DOS-C-Comparison-Mentor.png')
    ]

    for title, keys, filename in comparison_specs:
        plot_group_comparison(all_results, keys, figure_name=os.path.join(output_dir, filename), figure_title=title)

    print("\n=== 生成度分布对比图 ===")
    plot_degree_distribution(
        all_results,
        group_keys=["original", "random_reconnect", "intra_layer_reconnect", "inter_layer_reconnect"],
        grid_shape=(2, 2),
        figure_name=os.path.join(output_dir, 'AMC-DOS-C-Degree-Distribution-Base.png'),
        figure_title='对比实验一度分布'
    )
    
    plot_degree_distribution(
        all_results,
        group_keys=["mentor_student", "intra_layer_mentor", "hybrid_mentor"],
        grid_shape=(1, 3),
        figure_name=os.path.join(output_dir, 'AMC-DOS-C-Degree-Distribution-Mentor.png'),
        figure_title='对比实验二度分布'
    )

    analyze_mentor_student_results(all_results, output_dir=output_dir)

    return all_results

def plot_network_group_spread(all_results, group_keys, grid_shape, figure_name, figure_title=None):
    """为指定网络集合绘制扩散视图，每个子图包含发信、学习数量及能力水平。"""
    rows, cols = grid_shape
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.5 * rows))
    axes = np.array(axes).reshape(rows, cols)

    sample_result = all_results[group_keys[0]]
    total_nodes = sum(len(layer) for layer in sample_result['layers'])

    legend_map = {}
    time_cache = {}

    style_signal = dict(color='tab:blue', linestyle='--', marker='o', linewidth=2, markersize=8, label='发信数量')  # 信号节点曲线样式
    style_learned = dict(color='tab:red', linestyle='-.', marker='D', linewidth=2, markersize=8, label='学习数量')  # 学习节点曲线样式
    style_capability = dict(color='tab:purple', linestyle='-', marker='*', linewidth=2, markersize=8, label='能力水平 (%)')  # 能力平均水平

    for idx, key in enumerate(group_keys):
        r, c = divmod(idx, cols)
        ax_left = axes[r, c]
        result = all_results[key]

        signal_counts = np.sum(result['S_signal_hist'], axis=1).flatten()
        learned_counts = np.sum(result['S_learned_hist'], axis=1).flatten()
        avg_capability = np.mean(result['C_hist'], axis=1).flatten()

        capability_percent = avg_capability * 100
        time_steps = time_cache.get(len(signal_counts))
        if time_steps is None:
            time_steps = np.arange(len(signal_counts))
            time_cache[len(signal_counts)] = time_steps

        markers_pos = [t for t in time_steps if t % 10 == 0]

        line_signal = ax_left.plot(time_steps, signal_counts, markevery=markers_pos, **style_signal)[0]
        line_learned = ax_left.plot(time_steps, learned_counts, markevery=markers_pos, **style_learned)[0]
        ax_left.set_ylim(0, total_nodes)
        ax_left.set_xlabel('时间步')
        ax_left.set_ylabel('节点数量')
        ax_left.grid(True, alpha=0.3)

        ax_right = ax_left.twinx()
        capability_line_style = style_capability.copy()
        capability_line_style['markersize'] = 10
        line_capability = ax_right.plot(time_steps, capability_percent, markevery=markers_pos, **capability_line_style)[0]
        ax_right.set_ylim(0, 100)
        ax_right.set_ylabel('比例 (%)')

        ax_left.set_title(result['network_name'], fontsize=12)

        for line in [line_signal, line_learned, line_capability]:
            legend_map.setdefault(line.get_label(), line)

    total_plots = rows * cols
    for idx in range(len(group_keys), total_plots):
        r, c = divmod(idx, cols)
        axes[r, c].set_visible(False)

    if figure_title:
        fig.suptitle(figure_title, fontsize=16)

    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    fig.legend(list(legend_map.values()), list(legend_map.keys()), loc='lower center', bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=10)
    fig.savefig(figure_name, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_group_comparison(all_results, group_keys, figure_name, figure_title):
    """在单独的三联图中对比发信、学习与能力的扩散情况。"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    sample_result = all_results[group_keys[0]]
    total_nodes = sum(len(layer) for layer in sample_result['layers'])

    style_map = {
        'original': {'color': 'tab:blue', 'linestyle': '-', 'marker': 'o'},
        'random_reconnect': {'color': 'tab:orange', 'linestyle': '--', 'marker': 's'},
        'intra_layer_reconnect': {'color': 'tab:green', 'linestyle': '-.', 'marker': '^'},
        'inter_layer_reconnect': {'color': 'tab:red', 'linestyle': ':', 'marker': 'D'},
        'mentor_student': {'color': 'tab:purple', 'linestyle': (0, (3, 1, 1, 1)), 'marker': 'v'},
        'intra_layer_mentor': {'color': 'tab:brown', 'linestyle': (0, (5, 2)), 'marker': 'P'},
        'hybrid_mentor': {'color': 'tab:gray', 'linestyle': (0, (1, 1)), 'marker': '*'}
    }
    fallback_colors = plt.cm.tab10(np.linspace(0, 1, len(group_keys)))

    ax_signal, ax_learned, ax_capability = axes
    ax_signal_right = ax_signal.twinx()
    ax_capability_right = ax_capability.twinx()

    for idx, key in enumerate(group_keys):
        result = all_results[key]
        label = result['network_name']
        time_steps = np.arange(result['S_signal_hist'].shape[0])

        base_style = style_map.get(key, {'color': fallback_colors[idx % len(fallback_colors)], 'linestyle': '-', 'marker': 'o'})
        style = {
            'color': base_style['color'],
            'linestyle': base_style['linestyle'],
            'marker': base_style['marker'],
            'linewidth': 2,
            'markersize': 8,
            'label': label
        }

        signal_counts = np.sum(result['S_signal_hist'], axis=1).flatten()
        learned_counts = np.sum(result['S_learned_hist'], axis=1).flatten()
        avg_capability = np.mean(result['C_hist'], axis=1).flatten()

        signal_percent = signal_counts / total_nodes * 100
        capability_counts = avg_capability * total_nodes
        capability_percent = avg_capability * 100

        markers_pos = [t for t in time_steps if t % 10 == 0]

        ax_signal.plot(time_steps, signal_counts, markevery=markers_pos, **style)
        ax_signal_right.plot(time_steps, signal_percent, color=style['color'], linestyle=':', linewidth=1.5, label='_nolegend_')

        ax_learned.plot(time_steps, learned_counts, markevery=markers_pos, **style)

        capability_style = style.copy()
        capability_style['markersize'] = 10
        ax_capability.plot(time_steps, capability_counts, markevery=markers_pos, **capability_style)
        ax_capability_right.plot(time_steps, capability_percent, color=style['color'], linestyle=':', linewidth=1.5, label='_nolegend_')

    ax_signal.set_title('发信扩散', fontsize=12)
    ax_signal.set_xlabel('时间步')
    ax_signal.set_ylabel('节点数量')
    ax_signal.set_ylim(0, total_nodes)
    ax_signal.grid(True, alpha=0.3)
    ax_signal_right.set_ylabel('比例 (%)')
    ax_signal_right.set_ylim(0, 100)

    ax_learned.set_title('学习扩散', fontsize=12)
    ax_learned.set_xlabel('时间步')
    ax_learned.set_ylabel('节点数量')
    ax_learned.set_ylim(0, total_nodes)
    ax_learned.grid(True, alpha=0.3)

    ax_capability.set_title('能力演化', fontsize=12)
    ax_capability.set_xlabel('时间步')
    ax_capability.set_ylabel('节点数量')
    ax_capability.set_ylim(0, total_nodes)
    ax_capability.grid(True, alpha=0.3)
    ax_capability_right.set_ylabel('比例 (%)')
    ax_capability_right.set_ylim(0, 100)

    if figure_title:
        fig.suptitle(figure_title, fontsize=16)

    handles, labels = ax_signal.get_legend_handles_labels()
    fig.tight_layout(rect=[0, 0.1, 1, 0.95])
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.02), ncol=min(len(handles), 5), fontsize=10)
    fig.savefig(figure_name, dpi=300, bbox_inches='tight')
    plt.close(fig)

def calculate_network_metrics(G):
    """计算网络指标：平均度、网络密度、网络中心势"""
    N = len(G.nodes())
    E = len(G.edges())
    
    # 平均度
    degrees = dict(G.degree())
    avg_degree = sum(degrees.values()) / N if N > 0 else 0.0
    
    # 网络密度（无向图）
    max_edges = N * (N - 1) / 2 if N > 1 else 0
    density = E / max_edges if max_edges > 0 else 0.0
    
    # 网络中心势（度中心势）
    # 度中心势 = (最大度中心性 - 平均度中心性) / (最大可能度中心性 - 平均度中心性)
    degree_centrality = nx.degree_centrality(G)
    if len(degree_centrality) == 0:
        centralization = 0.0
    else:
        max_centrality = max(degree_centrality.values())
        avg_centrality = sum(degree_centrality.values()) / len(degree_centrality)
        # 最大可能度中心性 = 1.0 (当节点连接到所有其他节点时)
        centralization = (max_centrality - avg_centrality) / (1.0 - avg_centrality) if avg_centrality < 1.0 else 0.0
    
    return {
        '平均度': avg_degree,
        '网络密度': density,
        '网络中心势': centralization
    }

def plot_degree_distribution(all_results, group_keys, grid_shape, figure_name, figure_title):
    """绘制度分布对比图"""
    rows, cols = grid_shape
    fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 5*rows))
    if rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)
    
    style_map = {
        'original': {'color': 'tab:blue', 'linestyle': '-', 'marker': 'o'},
        'random_reconnect': {'color': 'tab:orange', 'linestyle': '--', 'marker': 's'},
        'intra_layer_reconnect': {'color': 'tab:green', 'linestyle': '-.', 'marker': '^'},
        'inter_layer_reconnect': {'color': 'tab:red', 'linestyle': ':', 'marker': 'D'},
        'mentor_student': {'color': 'tab:purple', 'linestyle': (0, (3, 1, 1, 1)), 'marker': 'v'},
        'intra_layer_mentor': {'color': 'tab:brown', 'linestyle': (0, (5, 2)), 'marker': 'P'},
        'hybrid_mentor': {'color': 'tab:gray', 'linestyle': (0, (1, 1)), 'marker': '*'}
    }
    
    for idx, key in enumerate(group_keys):
        r, c = divmod(idx, cols)
        ax = axes[r, c]
        result = all_results[key]
        G = result['G']
        network_name = result['network_name']
        
        # 计算度分布
        degrees = [G.degree(n) for n in G.nodes()]
        degree_counts = defaultdict(int)
        for d in degrees:
            degree_counts[d] += 1
        
        # 排序度值
        sorted_degrees = sorted(degree_counts.keys())
        counts = [degree_counts[d] for d in sorted_degrees]
        
        # 绘制度分布
        base_style = style_map.get(key, {'color': 'tab:blue', 'linestyle': '-', 'marker': 'o'})
        ax.bar(sorted_degrees, counts, color=base_style['color'], alpha=0.7, edgecolor='black', linewidth=0.5)
        ax.set_xlabel('度', fontsize=11)
        ax.set_ylabel('节点数量', fontsize=11)
        ax.set_title(network_name, fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')
        
        # 添加统计信息
        avg_degree = sum(degrees) / len(degrees) if len(degrees) > 0 else 0
        max_degree = max(degrees) if len(degrees) > 0 else 0
        min_degree = min(degrees) if len(degrees) > 0 else 0
        ax.text(0.02, 0.98, f'平均度: {avg_degree:.2f}\n最大度: {max_degree}\n最小度: {min_degree}',
                transform=ax.transAxes, fontsize=9, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 隐藏多余的子图
    total_plots = rows * cols
    for idx in range(len(group_keys), total_plots):
        r, c = divmod(idx, cols)
        axes[r, c].set_visible(False)
    
    if figure_title:
        fig.suptitle(figure_title, fontsize=16)
    
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(figure_name, dpi=300, bbox_inches='tight')
    plt.close(fig)

def analyze_mentor_student_results(all_results, output_dir='.'):
    """分析导师-学生重连网络对比结果"""
    print("\n=== 导师-学生重连网络对比分析 ===")
    
    # 创建对比表格
    comparison_data = []
    
    for network_type, result in all_results.items():
        # 计算最终状态
        final_learned = np.sum(result['S_learned_hist'][-1])
        final_signal = np.sum(result['S_signal_hist'][-1])
        total_nodes = len(result['layers'][0]) + len(result['layers'][1]) + len(result['layers'][2]) + len(result['layers'][3]) + len(result['layers'][4])
        
        # 计算网络特征
        avg_path_length = nx.average_shortest_path_length(result['G'])
        clustering = nx.average_clustering(result['G'])
        
        # 计算网络指标
        network_metrics = calculate_network_metrics(result['G'])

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
        final_c_data = np.mean(result['C_data_hist'][-1])
        final_c_algo = np.mean(result['C_algo_hist'][-1])
        final_c_comp = np.mean(result['C_comp_hist'][-1])

        front_layers = result['layers'][:3]
        back_layers = result['layers'][3:]
        front_nodes = [node for layer in front_layers for node in layer]
        back_nodes = [node for layer in back_layers for node in layer]
        layer4_nodes = back_layers[0] if len(back_layers) > 0 else []
        layer5_nodes = back_layers[1] if len(back_layers) > 1 else []
        final_C_flat = result['C_hist'][-1].flatten()
        front_capability = float(np.mean(final_C_flat[front_nodes])) if front_nodes else 0.0
        back_capability = float(np.mean(final_C_flat[back_nodes])) if back_nodes else 0.0
        layer4_capability = float(np.mean(final_C_flat[layer4_nodes])) if layer4_nodes else 0.0
        layer5_capability = float(np.mean(final_C_flat[layer5_nodes])) if layer5_nodes else 0.0

        comparison_data.append({
            '网络类型': result['network_name'],
            '总节点数': total_nodes,
            '总边数': len(result['G'].edges()),
            '平均路径长度': f"{avg_path_length:.3f}",
            '聚类系数': f"{clustering:.3f}",
            '平均度': f"{network_metrics['平均度']:.3f}",
            '网络密度': f"{network_metrics['网络密度']:.3f}",
            '网络中心势': f"{network_metrics['网络中心势']:.3f}",
            '最终学习完毕数': int(final_learned.item()),
            '最终学习完毕率(%)': f"{final_learned.item()/total_nodes*100:.1f}",
            '最终发信数': int(final_signal.item()),
            '最终发信率(%)': f"{final_signal.item()/total_nodes*100:.1f}",
            '达到50%时间': int(time_to_50),
            '最终平均能力': f"{final_capability:.3f}",
            '数据积累能力': f"{final_c_data:.3f}",
            '算法能力': f"{final_c_algo:.3f}",
            '算力支撑': f"{final_c_comp:.3f}",
            '前三层平均能力': f"{front_capability:.3f}",
            '后两层平均能力': f"{back_capability:.3f}",
            '第四层平均能力': f"{layer4_capability:.3f}",
            '第五层平均能力': f"{layer5_capability:.3f}"
        })
    
    # 打印对比表格
    print("\n网络结构对比结果:")
    print("-" * 250)
    print(f"{'网络类型':<20} {'总节点数':<8} {'总边数':<8} {'平均路径':<8} {'聚类系数':<8} {'平均度':<8} {'网络密度':<10} {'网络中心势':<10} {'学习完毕数':<10} {'学习完毕率':<10} {'发信数':<8} {'发信率':<8} {'50%时间':<8} {'平均能力':<8} {'数据积累':<8} {'算法能力':<8} {'算力支撑':<8} {'前三层能力':<10} {'后两层能力':<10} {'第四层能力':<10} {'第五层能力':<10}")
    print("-" * 250)

    for data in comparison_data:
        print(f"{data['网络类型']:<20} {data['总节点数']:<8} {data['总边数']:<8} {data['平均路径长度']:<8} {data['聚类系数']:<8} "
              f"{data['平均度']:<8} {data['网络密度']:<10} {data['网络中心势']:<10} "
              f"{data['最终学习完毕数']:<10} {data['最终学习完毕率(%)']:<10} {data['最终发信数']:<8} {data['最终发信率(%)']:<8} "
              f"{data['达到50%时间']:<8} {data['最终平均能力']:<8} {data['数据积累能力']:<8} {data['算法能力']:<8} {data['算力支撑']:<8} "
              f"{data['前三层平均能力']:<10} {data['后两层平均能力']:<10} {data['第四层平均能力']:<10} {data['第五层平均能力']:<10}")

    print("-" * 250)

    # 导出结果到 CSV
    csv_path = os.path.join(output_dir, 'AMC-DOS-C-Network-Comparison.csv')
    fieldnames = [
        '网络类型', '总节点数', '总边数', '平均路径长度', '聚类系数',
        '平均度', '网络密度', '网络中心势',
        '最终学习完毕数', '最终学习完毕率(%)', '最终发信数', '最终发信率(%)',
        '达到50%时间', '最终平均能力', '数据积累能力', '算法能力', '算力支撑',
        '前三层平均能力', '后两层平均能力', '第四层平均能力', '第五层平均能力'
    ]
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in comparison_data:
            writer.writerow(row)

    print(f"\n网络结构对比结果已导出至 {csv_path}")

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
    print("- 跨层重连网络: 增加跨层连接，可能加速扩散")
    print("- 导师-学生重连网络: 基于能力差的跨层重连，优化学习路径")
    print("- 同层内部导师重连网络: 前三层和第四、五层内部基于能力差的重连，增强同层协作")
    print("- 混合导师重连网络: 结合导师-学生重连和同层内部重连，全面优化网络结构")
    
    # 各网络类型特殊分析
    mentor_student_data = next((data for data in comparison_data if '导师-学生' in data['网络类型'] and '混合' not in data['网络类型']), None)
    intra_layer_data = next((data for data in comparison_data if '同层内部导师' in data['网络类型']), None)
    hybrid_data = next((data for data in comparison_data if '混合导师' in data['网络类型']), None)
    
    if mentor_student_data:
        print(f"\n导师-学生重连网络特殊分析:")
        print(f"- 新增连边数: {int(mentor_student_data['总边数']) - 85}")
        print(f"- 学习效率提升: 通过能力差匹配优化跨层学习路径")
        print(f"- 技术扩散效果: 高能力节点直接指导低能力节点")
    
    if intra_layer_data:
        print(f"\n同层内部导师重连网络特殊分析:")
        print(f"- 新增连边数: {int(intra_layer_data['总边数']) - 85}")
        print(f"- 同层协作增强: 前三层和第四、五层内部形成能力差学习机制")
        print(f"- 层级内部优化: 增强同层节点间的技术交流")
    
    if hybrid_data:
        print(f"\n混合导师重连网络特殊分析:")
        print(f"- 新增连边数: {int(hybrid_data['总边数']) - 85}")
        print(f"- 双重优化机制: 同时优化跨层和同层学习路径")
        print(f"- 网络结构全面优化: 综合导师-学生和同层内部两种重连模式的优势")

if __name__ == "__main__":
    # 运行导师-学生重连网络对比实验
    comparison_results = run_mentor_student_comparison()