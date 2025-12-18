"""
测试脚本：验证所有模块是否可以正常导入
"""

def test_imports():
    """测试所有模块导入"""
    print("测试模块导入...")
    
    try:
        # 测试模型导入
        print("  测试 models 模块...")
        from models import CASS_GNN, GAT_Baseline
        print("    ✓ models 导入成功")
        
        # 测试工具函数导入
        print("  测试 utils 模块...")
        from utils import (
            Twitter15Dataset,
            load_twitter15_data,
            calculate_accuracy,
            calculate_macro_f1,
            detect_communities
        )
        print("    ✓ utils 导入成功")
        
        # 测试 PyTorch Geometric
        print("  测试 PyTorch Geometric...")
        import torch_geometric
        from torch_geometric.nn import GATConv, global_mean_pool
        print("    ✓ PyTorch Geometric 导入成功")
        
        # 测试其他依赖
        print("  测试其他依赖...")
        import sentence_transformers
        import networkx
        from community import community_louvain
        import sklearn
        print("    ✓ 所有依赖导入成功")
        
        print("\n✓ 所有模块导入测试通过！")
        return True
        
    except ImportError as e:
        print(f"\n✗ 导入失败: {e}")
        print("\n请确保已安装所有依赖：")
        print("  pip install -r requirements.txt")
        return False


if __name__ == '__main__':
    test_imports()

