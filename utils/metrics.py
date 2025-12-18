"""
评价指标计算函数
包含 Accuracy 和 Macro-F1 的计算
"""

import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def calculate_accuracy(y_true, y_pred):
    """
    计算分类准确率
    
    Args:
        y_true: 真实标签，可以是 tensor 或 numpy array
        y_pred: 预测标签，可以是 tensor 或 numpy array
        
    Returns:
        accuracy: 准确率 (0-1之间的浮点数)
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    
    return accuracy_score(y_true, y_pred)


def calculate_macro_f1(y_true, y_pred):
    """
    计算 Macro-F1 分数
    对每个类别分别计算 F1，然后取平均
    
    Args:
        y_true: 真实标签，可以是 tensor 或 numpy array
        y_pred: 预测标签，可以是 tensor 或 numpy array
        
    Returns:
        macro_f1: Macro-F1 分数 (0-1之间的浮点数)
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    
    return f1_score(y_true, y_pred, average='macro')

