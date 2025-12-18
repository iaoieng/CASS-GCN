"""
Twitter15 数据预处理脚本

步骤：
1. 文本清洗与语义特征提取（使用 sentence-transformers）
2. 传播图构建
3. Louvain 社区划分
4. 保存处理后的数据
"""

# -*- coding: utf-8 -*-
import os
import sys
import re
import pickle
import torch
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
import networkx as nx

# 设置输出编码为 UTF-8（Windows 兼容）
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.community_detection import detect_communities


def clean_text(text):
    """
    清洗推文文本
    
    Args:
        text: 原始推文文本
        
    Returns:
        cleaned_text: 清洗后的文本
    """
    if not isinstance(text, str):
        text = str(text)
    
    # 去除 URL
    text = re.sub(r'http\S+|www\.\S+', '[URL]', text)
    
    # 去除 @用户名
    text = re.sub(r'@\w+', '[USER]', text)
    
    # 去除多余空格
    text = re.sub(r'\s+', ' ', text)
    
    # 去除首尾空格
    text = text.strip()
    
    return text if text else "[EMPTY]"


def load_twitter15_raw_data(data_dir):
    """
    加载 Twitter15 原始数据（新格式）
    
    数据格式：
    - twitter15.train/dev/test: 每行格式为 tweet_id \t tweet_text \t label
    - twitter15_graph.txt: 图结构文件（可选）
    
    Args:
        data_dir: 原始数据目录
        
    Returns:
        events_data: 字典，key 为 tweet_id（作为 event_id），value 为事件信息
    """
    events_data = {}
    
    # 标签映射：non-rumor=0, false=1, true=2, unverified=3
    # 对应论文中的：NR=0, FR=1, TR=2, UR=3
    label_map = {'non-rumor': 0, 'false': 1, 'true': 2, 'unverified': 3}
    
    # 读取训练、验证、测试文件
    print("[INFO] 加载包含推文文本的数据集")
    split_counts = {'train': 0, 'dev': 0, 'test': 0}
    
    for split in ['train', 'dev', 'test']:
        file_path = os.path.join(data_dir, f'twitter15.{split}')
        if not os.path.exists(file_path):
            print(f"警告：文件不存在 {file_path}")
            continue
        
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split('\t')
                if len(parts) >= 3:
                    tweet_id = parts[0].strip()
                    tweet_text = parts[1].strip()
                    label_str = parts[2].strip()
                    
                    label_id = label_map.get(label_str, 0)
                    
                    if tweet_id not in events_data:
                        events_data[tweet_id] = {
                            'source_tweet_id': tweet_id,
                            'label': label_id,
                            'tweets': {tweet_id: tweet_text},  # 包含真实推文文本
                            'edges': []  # 传播边
                        }
                        split_counts[split] += 1
    
    print(f"数据统计: 训练集 {split_counts['train']} 条, "
          f"验证集 {split_counts['dev']} 条, "
          f"测试集 {split_counts['test']} 条, "
          f"总计 {len(events_data)} 条")
    
    return events_data


def extract_features(events_data, model_name='all-MiniLM-L6-v2', batch_size=32):
    """
    使用 sentence-transformers 提取文本特征
    
    Args:
        events_data: 事件数据字典
        model_name: 模型名称
        batch_size: 批处理大小
        
    Returns:
        features_dict: 字典，key 为 event_id，value 为特征矩阵 [num_nodes, 384]
    """
    print(f"加载 sentence-transformers 模型: {model_name}")
    model = SentenceTransformer(model_name)
    
    features_dict = {}
    
    for event_id, event_info in tqdm(events_data.items(), desc="提取特征"):
        # 收集所有推文文本
        tweets = list(event_info['tweets'].values())
        cleaned_tweets = [clean_text(tweet) for tweet in tweets]
        
        # 批量编码
        features = model.encode(cleaned_tweets, batch_size=batch_size, show_progress_bar=False)
        features = torch.tensor(features, dtype=torch.float32)
        
        features_dict[event_id] = features
    
    return features_dict


def build_graphs(events_data):
    """
    构建传播图
    
    Args:
        events_data: 事件数据字典
        
    Returns:
        graphs_dict: 字典，key 为 event_id，value 为图信息
    """
    graphs_dict = {}
    
    for event_id, event_info in tqdm(events_data.items(), desc="构建图"):
        # 创建节点 ID 到索引的映射
        tweet_ids = list(event_info['tweets'].keys())
        node_id_to_idx = {tweet_id: idx for idx, tweet_id in enumerate(tweet_ids)}
        
        # 构建边索引
        edges = []
        for parent_id, child_id in event_info['edges']:
            if parent_id in node_id_to_idx and child_id in node_id_to_idx:
                parent_idx = node_id_to_idx[parent_id]
                child_idx = node_id_to_idx[child_id]
                edges.append([parent_idx, child_idx])
        
        if len(edges) == 0:
            # 如果没有边，创建一个自环（至少保证图连通）
            edges = [[0, 0]]
        
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        
        graphs_dict[event_id] = {
            'edge_index': edge_index,
            'label': event_info['label'],
            'num_nodes': len(tweet_ids)
        }
    
    return graphs_dict


def detect_all_communities(graphs_dict):
    """
    对所有图进行社区检测
    
    Args:
        graphs_dict: 图信息字典
        
    Returns:
        community_dict: 字典，key 为 event_id，value 为社区 ID 张量
    """
    community_dict = {}
    
    for event_id, graph_info in tqdm(graphs_dict.items(), desc="社区检测"):
        edge_index = graph_info['edge_index']
        num_nodes = graph_info['num_nodes']
        
        community_ids, _ = detect_communities(edge_index, num_nodes)
        community_dict[event_id] = community_ids
    
    return community_dict


def main():
    """主函数"""
    # 路径设置
    raw_data_dir = 'data/raw/twitter15'  # Twitter15 数据在 twitter15 子目录下
    processed_data_dir = 'data/processed'
    
    # 创建输出目录
    os.makedirs(processed_data_dir, exist_ok=True)
    
    print("=" * 50)
    print("Twitter15 数据预处理")
    print("=" * 50)
    
    # 步骤 1: 加载原始数据
    print("\n[步骤 1] 加载原始数据...")
    events_data = load_twitter15_raw_data(raw_data_dir)
    if len(events_data) == 0:
        print("错误：未找到数据文件。请确保 Twitter15 数据已放置在 data/raw/twitter15/ 目录下")
        print("\n数据格式要求：")
        print("  - data/raw/twitter15/twitter15.train: 训练集（格式：tweet_id \\t tweet_text \\t label）")
        print("  - data/raw/twitter15/twitter15.dev: 验证集（格式：tweet_id \\t tweet_text \\t label）")
        print("  - data/raw/twitter15/twitter15.test: 测试集（格式：tweet_id \\t tweet_text \\t label）")
        return
    print(f"加载了 {len(events_data)} 个事件")
    
    # 步骤 2: 提取文本特征
    print("\n[步骤 2] 提取文本特征（使用 sentence-transformers）...")
    print("[INFO] 使用推文文本内容提取语义特征")
    features_dict = extract_features(events_data)
    features_path = os.path.join(processed_data_dir, 'twitter15_features.pt')
    torch.save(features_dict, features_path)
    print(f"特征已保存到: {features_path}")
    
    # 步骤 3: 构建传播图
    print("\n[步骤 3] 构建传播图...")
    graphs_dict = build_graphs(events_data)
    graphs_path = os.path.join(processed_data_dir, 'twitter15_graphs.pkl')
    with open(graphs_path, 'wb') as f:
        pickle.dump(graphs_dict, f)
    print(f"图结构已保存到: {graphs_path}")
    
    # 步骤 4: 社区检测
    print("\n[步骤 4] Louvain 社区检测...")
    community_dict = detect_all_communities(graphs_dict)
    community_path = os.path.join(processed_data_dir, 'community_labels.pt')
    torch.save(community_dict, community_path)
    print(f"社区标签已保存到: {community_path}")
    
    # 统计信息
    print("\n" + "=" * 50)
    print("预处理完成！")
    print("=" * 50)
    print(f"事件数量: {len(events_data)}")
    print(f"处理后的文件保存在: {processed_data_dir}")
    print("\n数据划分说明:")
    print("  - 预处理时合并了 train/dev/test 所有数据（共1490条）")
    print("  - 训练时将进行5折交叉验证")
    print("  - 每折约298条，最终报告5折的平均性能和标准差")


if __name__ == '__main__':
    main()

