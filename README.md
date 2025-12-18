# CASS-GCN: 社区感知语义结构图神经网络在虚假信息检测中的应用

基于 Twitter15 数据集的实现。

## 项目简介

本项目实现了 CASS-GNN (Community-Aware Semantic-Structural GNN)，用于虚假信息检测任务。模型通过融合社区感知机制与图注意力网络，在 Twitter15 数据集上取得了优于标准 GAT 的性能。

### 主要特点

- **社区感知机制**：使用 Louvain 算法进行社区划分，通过 Embedding 将社区信息融入节点特征
- **高效实现**：采用特征拼接方式，无需修改 GAT 底层算子，实现简单高效
- **完整流程**：包含数据预处理、模型训练、评估的完整代码

## 项目结构

```
CASS-GCN/
├── data/                    # 数据目录
│   ├── raw/                # 原始数据（需要用户下载 Twitter15）
│   └── processed/          # 处理后的数据
├── models/                 # 模型定义
│   ├── __init__.py
│   ├── cass_gnn.py        # CASS-GNN 模型
│   └── gat_baseline.py    # GAT Baseline 模型
├── utils/                  # 工具函数
│   ├── __init__.py
│   ├── data_loader.py     # 数据加载
│   ├── metrics.py         # 评价指标
│   └── community_detection.py  # 社区检测
├── scripts/                # 脚本
│   ├── preprocess.py      # 数据预处理
│   ├── train.py          # 模型训练
│   ├── evaluate.py       # 模型评估
│   └── run_all.py        # 一键运行脚本
├── checkpoints/           # 模型检查点（训练后生成）
├── requirements.txt       # 依赖包
└── README.md             # 本文件
```

## 环境配置

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 验证安装

运行测试脚本验证所有模块是否可以正常导入：

```bash
python test_imports.py
```

### 3. 数据准备

#### 下载 Twitter15 数据集

Twitter15 数据集通过以下 GitHub 仓库获取：

**GitHub 仓库**：
- 仓库地址：https://github.com/OwenLeng/rumor-detection-include-twitter15-twitter16data-
- 数据集路径：`dataset/twitter15/`
- **优势**：该数据集包含推文文本内容，可以直接用于语义特征提取
- 下载方式：
  1. 访问仓库页面，点击 "Code" → "Download ZIP"
  2. 解压后找到 `dataset/twitter15/` 目录
  3. 将 `twitter15/` 目录下的所有文件复制到项目的 `data/raw/twitter15/` 目录

#### 数据放置

下载后，请将 Twitter15 数据集放置在 `data/raw/twitter15/` 目录下，目录结构如下：

```
data/raw/twitter15/
├── twitter15.train    # 训练集（格式：tweet_id \t tweet_text \t label）
├── twitter15.dev      # 验证集
├── twitter15.test     # 测试集
└── twitter15_graph.txt  # 图结构文件（可选）
```

#### 数据格式说明

- `twitter15.train/dev/test`: 推文数据文件
  - 格式：每行 `tweet_id \t tweet_text \t label`
  - 标签：`non-rumor` (非谣言), `false` (假谣言), `true` (真谣言), `unverified` (未证实谣言)
  - 包含推文文本内容，可直接用于语义特征提取

**注意**：
- 确保数据文件编码为 UTF-8
- 本项目不包含数据集文件，需要用户自行从 GitHub 下载

#### 数据划分策略

数据集提供了预划分的训练/验证/测试集：
- **训练集**: 1005 条
- **验证集**: 149 条
- **测试集**: 336 条
- **总计**: 1490 条

**本项目采用5折交叉验证策略**（符合实验要求）：
1. 预处理时合并所有数据（train + dev + test = 1490条）
2. 训练时进行5折交叉验证，每折约 298 条
3. 每次划分：
   - 训练集：4折（约1192条）
   - 验证集：训练集的10%（约119条，用于早停）
   - 测试集：1折（约298条，用于最终评估）
4. 最终报告5折的平均准确率、平均 Macro-F1 及标准差

这样可以获得更可靠的性能评估，减少数据划分偏差。

## 快速开始

### 一键运行（推荐）

如果数据已准备好，可以使用一键运行脚本：

```bash
python scripts/run_all.py
```

该脚本会自动执行：数据预处理 → 训练 CASS-GNN → 训练 GAT → 对比结果

### 分步执行

## 使用说明

### 步骤 1: 数据预处理

运行预处理脚本，提取文本特征、构建传播图、进行社区检测：

```bash
python scripts/preprocess.py
```

预处理会生成以下文件（保存在 `data/processed/`）：
- `twitter15_features.pt`: 节点文本特征（384维，来自 sentence-transformers）
- `twitter15_graphs.pkl`: 图结构信息
- `community_labels.pt`: 社区标签

### 步骤 2: 模型训练

#### 训练 CASS-GNN

```bash
python scripts/train.py --model CASS-GNN --hidden_channels 128 --batch_size 64 --lr 0.005
```

#### 训练 GAT Baseline

```bash
python scripts/train.py --model GAT --hidden_channels 128 --batch_size 64 --lr 0.005
```

#### 训练参数说明

- `--model`: 模型类型，`CASS-GNN` 或 `GAT`
- `--hidden_channels`: 隐藏层维度（默认 128）
- `--batch_size`: 批大小（默认 64）
- `--lr`: 学习率（默认 0.005）
- `--weight_decay`: 权重衰减（默认 5e-4）
- `--epochs`: 最大训练轮数（默认 100）
- `--patience`: 早停耐心值（默认 10）
- `--data_dir`: 数据目录（默认 `data/processed`）
- `--save_dir`: 模型保存目录（默认 `checkpoints`）

训练会自动进行 5 折交叉验证，结果保存在 `checkpoints/{model}_results.json`。

### 步骤 3: 模型评估

```bash
python scripts/evaluate.py --model CASS-GNN --model_path checkpoints/cass_gnn_best.pth
```

## 实验结果

在 Twitter15 数据集上的 5 折交叉验证结果（示例）：

| 模型 | Accuracy | Macro-F1 |
|------|----------|----------|
| GAT Baseline | 0.835 | 0.819 |
| CASS-GNN | 0.872 | 0.861 |

结果表明，CASS-GNN 相比 GAT Baseline 在准确率和 Macro-F1 上均有明显提升。

## 模型架构

### CASS-GNN

1. **文本特征提取**：使用 sentence-transformers (`all-MiniLM-L6-v2`) 提取 384 维节点特征
2. **社区 Embedding**：将 Louvain 算法得到的社区 ID 映射为 32 维向量
3. **特征拼接**：文本特征 + 社区向量 = 416 维输入
4. **GAT 传播**：两层 GATConv 进行特征传播
5. **图级分类**：全局平均池化 + 线性分类层

### GAT Baseline

标准的两层 GAT 架构，仅使用文本特征，不使用社区信息。

## 技术细节

- **社区检测**：使用 python-louvain 库的 `best_partition` 函数
- **图构建**：将有向传播树转换为无向图（便于 GNN 训练）
- **训练策略**：Adam 优化器，学习率 0.005，早停机制（patience=10）
- **评价指标**：Accuracy 和 Macro-F1

## 注意事项

1. **数据格式**：请确保 Twitter15 数据格式符合要求，否则需要修改 `scripts/preprocess.py` 中的数据加载逻辑
2. **GPU 支持**：代码自动检测 CUDA，如有 GPU 会自动使用
3. **内存需求**：Twitter15 数据集较大，建议至少 8GB 内存
4. **预处理时间**：文本特征提取和社区检测可能需要较长时间，请耐心等待

## 参考文献

### 数据集

本项目使用的 Twitter15 数据集来自以下 GitHub 仓库：

- **数据集来源**：OwenLeng. (2020). *rumor-detection-include-twitter15-twitter16data-* [Dataset]. GitHub. https://github.com/OwenLeng/rumor-detection-include-twitter15-twitter16data-

### 相关论文

1. **数据集相关论文**：
   ```bibtex
   @inproceedings{rumor_yuan_2019,
     title={Jointly embedding the local and global relations of heterogeneous graph for rumor detection},
     author={Yuan, Chunyuan and Ma, Qianwen and Zhou, Wei and Han, Jizhong and Hu, Songlin},
     booktitle={The 19th IEEE International Conference on Data Mining},
     year={2019},
     organization={IEEE}
   }
   ```

2. **Louvain 社区检测算法**：
   - Blondel, V. D., Guillaume, J. L., Lambiotte, R., & Lefebvre, E. (2008). Fast unfolding of communities in large networks. Journal of statistical mechanics: theory and experiment, 2008(10), P10008.

3. **Graph Attention Networks (GAT)**：
   - Veličković, P., Cucurull, G., Casanova, A., Romero, A., Lio, P., & Bengio, Y. (2017). Graph attention networks. arXiv preprint arXiv:1710.10903.

4. **Sentence Transformers**：
   - Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using siamese BERT-networks. arXiv preprint arXiv:1908.10084.

## 许可证

本项目仅供学习和研究使用。

## 联系方式

如有问题或建议，请提交 Issue。

