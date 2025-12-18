"""
一键运行脚本
按顺序执行：预处理 -> 训练 CASS-GNN -> 训练 GAT -> 对比结果
"""

# -*- coding: utf-8 -*-
import os
import sys
import subprocess

# 设置输出编码为 UTF-8（Windows 兼容）
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run_command(cmd, description):
    """运行命令并显示进度"""
    print("\n" + "="*60)
    print(f"{description}")
    print("="*60)
    print(f"执行命令: {cmd}")
    print()
    
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"\n错误：{description} 执行失败")
        sys.exit(1)
    
    print(f"\n[完成] {description} 完成")


def main():
    """主函数"""
    print("="*60)
    print("CASS-GCN 完整实验流程")
    print("="*60)
    
    # 检查数据是否存在
    if not os.path.exists('data/raw/twitter15'):
        print("\n警告：data/raw/twitter15/ 目录不存在")
        print("请确保 Twitter15 数据已放置在 data/raw/twitter15/ 目录下")
        response = input("\n是否继续？(y/n): ")
        if response.lower() != 'y':
            sys.exit(0)
    
    # 步骤 1: 数据预处理
    if not os.path.exists('data/processed/twitter15_features.pt'):
        run_command(
            "python scripts/preprocess.py",
            "步骤 1: 数据预处理"
        )
    else:
        print("\n检测到已处理的数据，跳过预处理步骤")
        response = input("是否重新预处理？(y/n): ")
        if response.lower() == 'y':
            run_command(
                "python scripts/preprocess.py",
                "步骤 1: 数据预处理"
            )
    
    # 步骤 2: 训练 CASS-GNN
    print("\n" + "="*60)
    print("开始训练模型")
    print("="*60)
    
    run_command(
        "python scripts/train.py --model CASS-GNN --hidden_channels 128 --batch_size 64 --lr 0.005",
        "步骤 2: 训练 CASS-GNN"
    )
    
    # 步骤 3: 训练 GAT Baseline
    run_command(
        "python scripts/train.py --model GAT --hidden_channels 128 --batch_size 64 --lr 0.005",
        "步骤 3: 训练 GAT Baseline"
    )
    
    # 步骤 4: 显示结果对比
    print("\n" + "="*60)
    print("实验结果对比")
    print("="*60)
    
    import json
    
    cass_results_file = 'checkpoints/CASS-GNN_results.json'
    gat_results_file = 'checkpoints/GAT_results.json'
    
    if os.path.exists(cass_results_file) and os.path.exists(gat_results_file):
        with open(cass_results_file, 'r') as f:
            cass_results = json.load(f)
        with open(gat_results_file, 'r') as f:
            gat_results = json.load(f)
        
        print("\n模型性能对比（5折交叉验证平均结果）：")
        print("-" * 60)
        print(f"{'模型':<25} {'Accuracy':<15} {'Macro-F1':<15}")
        print("-" * 60)
        print(f"{'GAT Baseline':<25} {gat_results['avg_acc']:.4f}+/-{gat_results['std_acc']:.4f}    {gat_results['avg_f1']:.4f}+/-{gat_results['std_f1']:.4f}")
        print(f"{'CASS-GNN':<25} {cass_results['avg_acc']:.4f}+/-{cass_results['std_acc']:.4f}    {cass_results['avg_f1']:.4f}+/-{cass_results['std_f1']:.4f}")
        print("-" * 60)
        
        acc_improvement = cass_results['avg_acc'] - gat_results['avg_acc']
        f1_improvement = cass_results['avg_f1'] - gat_results['avg_f1']
        print(f"\n性能提升：")
        print(f"  Accuracy: +{acc_improvement:.4f} ({acc_improvement/gat_results['avg_acc']*100:.2f}%)")
        print(f"  Macro-F1: +{f1_improvement:.4f} ({f1_improvement/gat_results['avg_f1']*100:.2f}%)")
    else:
        print("\n结果文件未找到，请检查训练是否成功完成")
    
    print("\n" + "="*60)
    print("实验完成！")
    print("="*60)
    print("\n结果文件保存在 checkpoints/ 目录下")


if __name__ == '__main__':
    main()

