"""
CASS-GNN 模型
融合社区感知机制与图注意力网络的虚假信息检测模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool


class CASS_GNN(nn.Module):
    """
    CASS-GNN：
    - 文本特征 x: [N, in_channels] (384维，来自sentence-transformers)
    - 社区 ID: community_ids: [N]
    - 图结构: edge_index
    - 输出: 图级 logits [batch_size, num_classes]
    
    核心思想：
    1. 使用 Louvain 算法获取社区 ID
    2. 通过 Embedding 将社区 ID 映射为向量
    3. 将文本特征与社区向量拼接，输入 GAT 层
    4. 通过两层 GAT 进行特征传播
    5. 全局平均池化后进行分类
    """

    def __init__(self,
                 in_channels: int,      # 384 (sentence-transformers)
                 hidden_channels: int,  # 如 128
                 num_classes: int,      # Twitter15 为 4
                 num_communities: int   # Louvain 得到的社区总数
                 ):
        super().__init__()

        # 1. 社区 Embedding 层：将社区 ID 映射为 32 维向量
        self.comm_embedding = nn.Embedding(num_communities, 32)

        # 2. 微观通道：两层 GATConv
        # 输入维度: 文本 384 + 社区 32 = 416
        self.conv1 = GATConv(in_channels + 32,
                             hidden_channels,
                             heads=2,
                             dropout=0.5,
                             concat=True)        # 输出 [N, hidden*2]

        self.conv2 = GATConv(hidden_channels * 2,
                             hidden_channels,
                             heads=1,
                             dropout=0.5,
                             concat=False)       # 输出 [N, hidden]

        # 3. 简单"介观"融合：采用一个线性层对微观表示做进一步变换
        self.fusion = nn.Linear(hidden_channels, hidden_channels)

        # 4. 图级分类头
        self.classifier = nn.Linear(hidden_channels, num_classes)

        self.dropout = nn.Dropout(0.5)

    def forward(self, x, edge_index, batch, community_ids):
        """
        前向传播
        
        Args:
            x: 节点特征矩阵 [N, in_channels]
            edge_index: 边索引 [2, E]
            batch: 批次索引 [N]，用于区分不同图
            community_ids: 社区 ID [N]
            
        Returns:
            logits: 图级分类 logits [batch_size, num_classes]
        """
        # A. 社区 Embedding
        comm_emb = self.comm_embedding(community_ids)   # [N, 32]
        x_in = torch.cat([x, comm_emb], dim=1)          # [N, 416]

        # B. 微观 GAT 传播
        x_micro = self.conv1(x_in, edge_index)          # [N, hidden*2]
        x_micro = F.elu(x_micro)
        x_micro = self.dropout(x_micro)

        x_micro = self.conv2(x_micro, edge_index)       # [N, hidden]
        x_micro = F.elu(x_micro)

        # C. "介观"融合（通过线性层进行特征变换）
        x_fused = self.fusion(x_micro)                  # [N, hidden]
        x_fused = F.relu(x_fused)
        x_fused = self.dropout(x_fused)

        # D. 图级读出与分类
        graph_repr = global_mean_pool(x_fused, batch)   # [batch_size, hidden]
        logits = self.classifier(graph_repr)            # [batch_size, num_classes]
        return logits

