"""
模型训练脚本

支持：
- CASS-GNN
- GAT Baseline
- 5折交叉验证
- 早停机制
"""

# -*- coding: utf-8 -*-
import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
from sklearn.model_selection import KFold
import numpy as np
from tqdm import tqdm

# 设置输出编码为 UTF-8（Windows 兼容）
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import CASS_GNN, GAT_Baseline
from utils.data_loader import load_twitter15_data
from utils.metrics import calculate_accuracy, calculate_macro_f1


def train_epoch(model, train_loader, optimizer, criterion, device, use_community=True):
    """
    训练一个 epoch
    
    Args:
        model: 模型
        train_loader: 训练数据加载器
        optimizer: 优化器
        criterion: 损失函数
        device: 设备
        use_community: 是否使用社区信息（CASS-GNN vs GAT）
        
    Returns:
        avg_loss: 平均损失
    """
    model.train()
    total_loss = 0
    num_batches = 0
    
    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        
        if use_community:
            # CASS-GNN: 需要 community_ids
            logits = model(batch.x, batch.edge_index, batch.batch, batch.community_ids)
        else:
            # GAT Baseline: 不需要 community_ids
            logits = model(batch.x, batch.edge_index, batch.batch)
        
        loss = criterion(logits, batch.y)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches if num_batches > 0 else 0.0


def evaluate(model, data_loader, device, use_community=True):
    """
    评估模型
    
    Args:
        model: 模型
        data_loader: 数据加载器
        device: 设备
        use_community: 是否使用社区信息
        
    Returns:
        accuracy: 准确率
        macro_f1: Macro-F1 分数
        avg_loss: 平均损失
    """
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0
    num_batches = 0
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for batch in data_loader:
            batch = batch.to(device)
            
            if use_community:
                logits = model(batch.x, batch.edge_index, batch.batch, batch.community_ids)
            else:
                logits = model(batch.x, batch.edge_index, batch.batch)
            
            loss = criterion(logits, batch.y)
            total_loss += loss.item()
            num_batches += 1
            
            preds = logits.argmax(dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(batch.y.cpu())
    
    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    
    accuracy = calculate_accuracy(all_labels, all_preds)
    macro_f1 = calculate_macro_f1(all_labels, all_preds)
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    
    return accuracy, macro_f1, avg_loss


def train_model(model, train_loader, val_loader, device, args, use_community=True):
    """
    训练模型（带早停）
    
    Args:
        model: 模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        device: 设备
        args: 参数
        use_community: 是否使用社区信息
        
    Returns:
        best_model: 最佳模型
        best_val_acc: 最佳验证准确率
        history: 训练历史
    """
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    
    best_val_acc = 0.0
    best_model = None
    patience_counter = 0
    history = {'train_loss': [], 'val_acc': [], 'val_f1': []}
    
    for epoch in range(args.epochs):
        # 训练
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, use_community)
        
        # 验证
        val_acc, val_f1, val_loss = evaluate(model, val_loader, device, use_community)
        
        history['train_loss'].append(train_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        
        # 早停检查
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"早停于 epoch {epoch+1}")
                break
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{args.epochs} - Train Loss: {train_loss:.4f}, "
                  f"Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
    
    # 加载最佳模型
    if best_model is not None:
        model.load_state_dict(best_model)
    
    return model, best_val_acc, history


def cross_validation(dataset, args, model_name='CASS-GNN'):
    """
    5折交叉验证
    
    Args:
        dataset: 数据集
        args: 参数
        model_name: 模型名称
        
    Returns:
        results: 结果字典
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 获取所有数据
    data_list = dataset.data_list
    
    # 5折交叉验证
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_results = []
    
    for fold, (train_idx, test_idx) in enumerate(kfold.split(data_list)):
        print(f"\n{'='*50}")
        print(f"Fold {fold+1}/5")
        print(f"{'='*50}")
        
        # 划分训练集和测试集
        train_data = [data_list[i] for i in train_idx]
        test_data = [data_list[i] for i in test_idx]
        
        # 从训练集中划分验证集（10%）
        val_size = int(len(train_data) * 0.1)
        val_data = train_data[:val_size]
        train_data = train_data[val_size:]
        
        # 创建数据加载器
        train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)
        
        # 确定模型参数
        use_community = (model_name == 'CASS-GNN')
        
        # 计算社区数量（仅 CASS-GNN 需要）
        if use_community:
            all_community_ids = []
            for data in train_data + val_data + test_data:
                all_community_ids.extend(data.community_ids.tolist())
            num_communities = max(all_community_ids) + 1
        else:
            num_communities = 0
        
        # 创建模型
        if model_name == 'CASS-GNN':
            model = CASS_GNN(
                in_channels=384,
                hidden_channels=args.hidden_channels,
                num_classes=4,
                num_communities=num_communities
            ).to(device)
        else:
            model = GAT_Baseline(
                in_channels=384,
                hidden_channels=args.hidden_channels,
                num_classes=4
            ).to(device)
        
        # 训练
        best_model, best_val_acc, history = train_model(
            model, train_loader, val_loader, device, args, use_community
        )
        
        # 测试
        test_acc, test_f1, test_loss = evaluate(best_model, test_loader, device, use_community)
        
        print(f"Fold {fold+1} 结果:")
        print(f"  测试准确率: {test_acc:.4f}")
        print(f"  测试 Macro-F1: {test_f1:.4f}")
        
        fold_results.append({
            'test_acc': test_acc,
            'test_f1': test_f1,
            'test_loss': test_loss,
            'best_val_acc': best_val_acc
        })
    
    # 计算平均结果
    avg_acc = np.mean([r['test_acc'] for r in fold_results])
    avg_f1 = np.mean([r['test_f1'] for r in fold_results])
    std_acc = np.std([r['test_acc'] for r in fold_results])
    std_f1 = np.std([r['test_f1'] for r in fold_results])
    
    results = {
        'fold_results': fold_results,
        'avg_acc': avg_acc,
        'avg_f1': avg_f1,
        'std_acc': std_acc,
        'std_f1': std_f1
    }
    
    print(f"\n{'='*50}")
    print(f"{model_name} 5折交叉验证结果:")
    print(f"{'='*50}")
    print(f"平均准确率: {avg_acc:.4f} +/- {std_acc:.4f}")
    print(f"平均 Macro-F1: {avg_f1:.4f} +/- {std_f1:.4f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='训练虚假信息检测模型')
    parser.add_argument('--model', type=str, default='CASS-GNN', choices=['CASS-GNN', 'GAT'],
                        help='模型类型')
    parser.add_argument('--data_dir', type=str, default='data/processed',
                        help='处理后的数据目录')
    parser.add_argument('--hidden_channels', type=int, default=128,
                        help='隐藏层维度')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='批大小')
    parser.add_argument('--lr', type=float, default=0.005,
                        help='学习率')
    parser.add_argument('--weight_decay', type=float, default=5e-4,
                        help='权重衰减')
    parser.add_argument('--epochs', type=int, default=100,
                        help='最大训练轮数')
    parser.add_argument('--patience', type=int, default=10,
                        help='早停耐心值')
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                        help='模型保存目录')
    
    args = parser.parse_args()
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 加载数据
    print("加载数据...")
    dataset = load_twitter15_data(args.data_dir)
    print(f"数据集大小: {len(dataset)}")
    
    # 交叉验证
    results = cross_validation(dataset, args, model_name=args.model)
    
    # 保存结果
    import json
    results_file = os.path.join(args.save_dir, f'{args.model}_results.json')
    # 转换 numpy 类型为 Python 原生类型
    results_save = {
        'avg_acc': float(results['avg_acc']),
        'avg_f1': float(results['avg_f1']),
        'std_acc': float(results['std_acc']),
        'std_f1': float(results['std_f1']),
        'fold_results': [
            {
                'test_acc': float(r['test_acc']),
                'test_f1': float(r['test_f1']),
                'test_loss': float(r['test_loss']),
                'best_val_acc': float(r['best_val_acc'])
            }
            for r in results['fold_results']
        ]
    }
    with open(results_file, 'w') as f:
        json.dump(results_save, f, indent=2)
    print(f"\n结果已保存到: {results_file}")


if __name__ == '__main__':
    main()

