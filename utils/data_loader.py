"""
数据加载工具
处理 Twitter15 数据集的加载和预处理
"""

import os
import pickle
import torch
from torch_geometric.data import Data, Dataset
from torch_geometric.utils import to_undirected
import numpy as np


class Twitter15Dataset(Dataset):
    """
    Twitter15 数据集类
    每个样本是一个传播图
    """
    
    def __init__(self, root, data_list=None, transform=None, pre_transform=None):
        """
        Args:
            root: 数据根目录
            data_list: 数据列表，每个元素是 Data 对象
            transform: 数据变换
            pre_transform: 预处理变换
        """
        self.data_list = data_list
        super(Twitter15Dataset, self).__init__(root, transform, pre_transform)
    
    @property
    def raw_file_names(self):
        """原始数据文件名（如果需要）"""
        return []
    
    @property
    def processed_file_names(self):
        """处理后的数据文件名"""
        return []
    
    def download(self):
        """下载数据（如果需要）"""
        pass
    
    def process(self):
        """处理数据"""
        pass
    
    def len(self):
        """返回数据集大小"""
        return len(self.data_list) if self.data_list else 0
    
    def get(self, idx):
        """获取第 idx 个样本"""
        if self.data_list is None:
            raise ValueError("data_list is None")
        return self.data_list[idx]


def load_twitter15_data(data_dir, features_file='twitter15_features.pt', 
                        community_file='community_labels.pt',
                        graph_file='twitter15_graphs.pkl'):
    """
    加载预处理后的 Twitter15 数据
    
    Args:
        data_dir: 数据目录
        features_file: 特征文件名
        community_file: 社区标签文件名
        graph_file: 图结构文件名
        
    Returns:
        dataset: Twitter15Dataset 对象
    """
    # 加载特征
    features_path = os.path.join(data_dir, features_file)
    if os.path.exists(features_path):
        features_dict = torch.load(features_path)
    else:
        raise FileNotFoundError(f"特征文件不存在: {features_path}")
    
    # 加载社区标签
    community_path = os.path.join(data_dir, community_file)
    if os.path.exists(community_path):
        community_dict = torch.load(community_path)
    else:
        raise FileNotFoundError(f"社区标签文件不存在: {community_path}")
    
    # 加载图结构
    graph_path = os.path.join(data_dir, graph_file)
    if os.path.exists(graph_path):
        with open(graph_path, 'rb') as f:
            graphs_data = pickle.load(f)
    else:
        raise FileNotFoundError(f"图结构文件不存在: {graph_path}")
    
    # 构建数据列表
    data_list = []
    for event_id, graph_info in graphs_data.items():
        # 获取节点特征
        node_features = features_dict[event_id]  # [num_nodes, 384]
        
        # 获取边索引
        edge_index = graph_info['edge_index']  # [2, E]
        # 转换为无向图
        edge_index = to_undirected(edge_index)
        
        # 获取标签
        label = graph_info['label']  # 标量
        
        # 获取社区 ID
        community_ids = community_dict[event_id]  # [num_nodes]
        
        # 创建 Data 对象
        data = Data(
            x=node_features,
            edge_index=edge_index,
            y=torch.tensor([label], dtype=torch.long),
            community_ids=community_ids
        )
        data_list.append(data)
    
    # 创建数据集
    dataset = Twitter15Dataset(root=data_dir, data_list=data_list)
    
    return dataset

