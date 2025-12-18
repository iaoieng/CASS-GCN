"""
标准 GAT Baseline 模型
仅使用文本特征，不使用社区信息，用于对比实验
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool


class GAT_Baseline(nn.Module):
    """
    标准 GAT Baseline，仅使用文本特征
    
    架构：
    - 两层 GATConv
    - 全局平均池化
    - 线性分类层
    """

    def __init__(self, in_channels, hidden_channels, num_classes):
        """
        Args:
            in_channels: 输入特征维度 (384，来自sentence-transformers)
            hidden_channels: 隐藏层维度 (如 128)
            num_classes: 分类类别数 (Twitter15 为 4)
        """
        super().__init__()

        # 第一层 GAT：多头注意力
        self.conv1 = GATConv(in_channels,
                             hidden_channels,
                             heads=2,
                             dropout=0.5,
                             concat=True)  # 输出 [N, hidden*2]

        # 第二层 GAT：单头注意力
        self.conv2 = GATConv(hidden_channels * 2,
                             hidden_channels,
                             heads=1,
                             dropout=0.5,
                             concat=False)  # 输出 [N, hidden]

        # 分类头
        self.classifier = nn.Linear(hidden_channels, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x, edge_index, batch):
        """
        前向传播
        
        Args:
            x: 节点特征矩阵 [N, in_channels]
            edge_index: 边索引 [2, E]
            batch: 批次索引 [N]，用于区分不同图
            
        Returns:
            logits: 图级分类 logits [batch_size, num_classes]
        """
        # 第一层 GAT
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = self.dropout(x)

        # 第二层 GAT
        x = self.conv2(x, edge_index)
        x = F.elu(x)

        # 图级读出与分类
        graph_repr = global_mean_pool(x, batch)
        logits = self.classifier(graph_repr)
        return logits

