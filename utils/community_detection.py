"""
社区检测工具
使用 Louvain 算法进行社区划分
"""

import networkx as nx
import torch
from community import community_louvain


def detect_communities(edge_index, num_nodes):
    """
    使用 Louvain 算法检测图的社区结构
    
    Args:
        edge_index: 边索引 [2, E]，可以是 tensor 或 numpy array
        num_nodes: 节点数量
        
    Returns:
        community_ids: 每个节点的社区 ID [num_nodes]，tensor 类型
        num_communities: 社区总数
    """
    # 转换为 numpy
    if isinstance(edge_index, torch.Tensor):
        edge_index = edge_index.cpu().numpy()
    
    # 构建 networkx 图
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    
    # 添加边（转换为无向图）
    edges = edge_index.T
    for edge in edges:
        G.add_edge(edge[0], edge[1])
    
    # 使用 Louvain 算法进行社区划分
    partition = community_louvain.best_partition(G)
    
    # 将社区 ID 转换为 tensor，并确保从 0 开始连续编号
    community_dict = {}
    unique_communities = sorted(set(partition.values()))
    community_mapping = {old_id: new_id for new_id, old_id in enumerate(unique_communities)}
    
    community_ids = torch.zeros(num_nodes, dtype=torch.long)
    for node_id, old_comm_id in partition.items():
        community_ids[node_id] = community_mapping[old_comm_id]
    
    num_communities = len(unique_communities)
    
    return community_ids, num_communities

