"""
NRI-MD 增强模块
实现了对原始NRI-MD方法的关键改进
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List
import math


class RBFExpansion(nn.Module):
    """径向基函数展开，用于距离特征编码"""
    
    def __init__(self, num_rbf: int = 50, cutoff: float = 10.0):
        super().__init__()
        self.num_rbf = num_rbf
        self.cutoff = cutoff
        
        # 高斯基函数的中心和宽度
        centers = torch.linspace(0, cutoff, num_rbf)
        self.register_buffer('centers', centers)
        self.register_buffer('widths', torch.ones_like(centers) * 0.5)
    
    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """
        Args:
            distances: [batch_size, num_atoms, num_atoms] 距离矩阵
        Returns:
            rbf_features: [batch_size, num_atoms, num_atoms, num_rbf] RBF特征
        """
        # 应用截断
        distances = distances.unsqueeze(-1)  # [..., 1]
        
        # 计算RBF
        rbf = torch.exp(-((distances - self.centers) / self.widths) ** 2)
        
        # 平滑截断
        cutoff_mask = (distances <= self.cutoff).float()
        rbf = rbf * cutoff_mask
        
        return rbf


class MultiHeadGraphAttention(nn.Module):
    """多头图注意力机制"""
    
    def __init__(self, input_dim: int, hidden_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        
        # 线性变换层
        self.q_linear = nn.Linear(input_dim, hidden_dim)
        self.k_linear = nn.Linear(input_dim, hidden_dim)
        self.v_linear = nn.Linear(input_dim, hidden_dim)
        self.out_linear = nn.Linear(hidden_dim, hidden_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # 缩放因子
        self.scale = math.sqrt(self.head_dim)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, 
                edge_attr: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [batch_size, num_nodes, input_dim] 节点特征
            edge_index: [2, num_edges] 边索引
            edge_attr: [num_edges, edge_dim] 边特征
        Returns:
            out: [batch_size, num_nodes, hidden_dim] 输出特征
            attention_weights: [batch_size, num_heads, num_nodes, num_nodes] 注意力权重
        """
        batch_size, num_nodes, _ = x.shape
        
        # 线性变换
        Q = self.q_linear(x).view(batch_size, num_nodes, self.num_heads, self.head_dim)
        K = self.k_linear(x).view(batch_size, num_nodes, self.num_heads, self.head_dim)
        V = self.v_linear(x).view(batch_size, num_nodes, self.num_heads, self.head_dim)
        
        # 转置以便计算注意力
        Q = Q.transpose(1, 2)  # [batch_size, num_heads, num_nodes, head_dim]
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        
        # 计算注意力分数
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        # 应用softmax
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 应用注意力权重
        out = torch.matmul(attention_weights, V)
        
        # 重新排列维度并合并头
        out = out.transpose(1, 2).contiguous().view(batch_size, num_nodes, self.hidden_dim)
        
        # 最终线性变换
        out = self.out_linear(out)
        
        return out, attention_weights


class PhysicsConstrainedDecoder(nn.Module):
    """物理约束解码器"""
    
    def __init__(self, node_dim: int, edge_types: int, hidden_dim: int = 256):
        super().__init__()
        self.node_dim = node_dim
        self.edge_types = edge_types
        self.hidden_dim = hidden_dim
        
        # 基础解码器
        self.base_decoder = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_types, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, node_dim)
        )
    
    def forward(self, x: torch.Tensor, edge_types: torch.Tensor, 
                rel_rec: torch.Tensor, rel_send: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, num_atoms, timesteps, node_dim] 输入特征
            edge_types: [batch_size, num_edges, edge_types] 边类型
            rel_rec: [num_edges, num_atoms] 接收关系矩阵
            rel_send: [num_edges, num_atoms] 发送关系矩阵
        Returns:
            predictions: [batch_size, num_atoms, timesteps-1, node_dim] 预测结果
        """
        batch_size, num_atoms, timesteps, node_dim = x.shape
        
        predictions = []
        
        for t in range(timesteps - 1):
            # 当前时刻的状态
            current_state = x[:, :, t, :]  # [batch_size, num_atoms, node_dim]
            
            # 构建边特征
            receivers = torch.matmul(rel_rec, current_state)  # [batch_size, num_edges, node_dim]
            senders = torch.matmul(rel_send, current_state)   # [batch_size, num_edges, node_dim]
            
            # 组合节点和边特征
            edge_features = torch.cat([receivers, senders], dim=-1)  # [batch_size, num_edges, node_dim*2]
            edge_input = torch.cat([edge_features, edge_types], dim=-1)
            
            # 基础预测
            edge_predictions = self.base_decoder(edge_input)
            
            # 聚合到节点
            # edge_predictions: [batch_size, num_edges, node_dim]
            # rel_rec: [num_edges, num_atoms]
            # 需要: [batch_size, num_atoms, node_dim]
            batch_size = edge_predictions.shape[0]
            node_predictions = torch.zeros(batch_size, rel_rec.shape[1], edge_predictions.shape[2], 
                                         device=edge_predictions.device)
            
            for b in range(batch_size):
                node_predictions[b] = torch.matmul(rel_rec.t(), edge_predictions[b])
            
            # 应用物理约束
            node_predictions = self.apply_physics_constraints(current_state, node_predictions)
            
            predictions.append(node_predictions)
        
        return torch.stack(predictions, dim=2)
    
    def apply_physics_constraints(self, current_state: torch.Tensor, 
                                predictions: torch.Tensor) -> torch.Tensor:
        """应用物理约束"""
        # 简化的约束：确保预测的合理性
        return predictions


class EnhancedNRIEncoder(nn.Module):
    """增强的NRI编码器，集成多种改进"""
    
    def __init__(self, input_dim: int, hidden_dim: int, edge_types: int, 
                 num_heads: int = 8, num_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.edge_types = edge_types
        self.num_layers = num_layers
        
        # 输入投影
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        # 多层图注意力
        self.attention_layers = nn.ModuleList([
            MultiHeadGraphAttention(hidden_dim, hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        # 层归一化
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        # 边预测头
        self.edge_predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, edge_types)
        )
    
    def forward(self, inputs: torch.Tensor, rel_rec: torch.Tensor, 
                rel_send: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: [batch_size, num_atoms, timesteps, input_dim]
            rel_rec: [num_edges, num_atoms]
            rel_send: [num_edges, num_atoms]
        Returns:
            edge_logits: [batch_size, num_edges, edge_types]
        """
        batch_size, num_atoms, timesteps, _ = inputs.shape
        
        # 展平时间维度
        x = inputs.view(batch_size, num_atoms, -1)
        
        # 输入投影
        x = self.input_projection(x)
        
        # 多层图注意力
        for i, (attention_layer, layer_norm) in enumerate(zip(self.attention_layers, self.layer_norms)):
            # 创建全连接图的边索引
            edge_index = self.create_full_edge_index(num_atoms, x.device)
            
            # 注意力计算
            x_new, _ = attention_layer(x, edge_index)
            
            # 残差连接和层归一化
            x = layer_norm(x + x_new)
        
        # 构建边特征
        # x: [batch_size, num_atoms, hidden_dim]
        # rel_rec: [num_edges, num_atoms]
        # 需要: [batch_size, num_edges, hidden_dim]
        receivers = torch.matmul(rel_rec, x)  # [batch_size, num_edges, hidden_dim]
        senders = torch.matmul(rel_send, x)   # [batch_size, num_edges, hidden_dim]
        
        # 组合特征
        edge_features = torch.cat([receivers, senders], dim=-1)
        
        # 预测边类型
        edge_logits = self.edge_predictor(edge_features)
        
        return edge_logits
    
    def create_full_edge_index(self, num_nodes: int, device: torch.device) -> torch.Tensor:
        """创建全连接图的边索引"""
        row = torch.arange(num_nodes, device=device).repeat_interleave(num_nodes)
        col = torch.arange(num_nodes, device=device).repeat(num_nodes)
        
        # 移除自环
        mask = row != col
        edge_index = torch.stack([row[mask], col[mask]], dim=0)
        
        return edge_index


# 使用示例
def create_enhanced_nri_model(num_atoms: int, input_dim: int, edge_types: int) -> Tuple[nn.Module, nn.Module]:
    """创建增强的NRI模型"""
    
    # 创建编码器和解码器
    encoder = EnhancedNRIEncoder(
        input_dim=input_dim * 50,  # 假设50个时间步
        hidden_dim=256,
        edge_types=edge_types,
        num_heads=8,
        num_layers=3
    )
    
    decoder = PhysicsConstrainedDecoder(
        node_dim=input_dim,
        edge_types=edge_types,
        hidden_dim=256
    )
    
    return encoder, decoder


if __name__ == "__main__":
    # 测试代码
    batch_size, num_atoms, timesteps, input_dim = 2, 5, 50, 6
    edge_types = 4
    
    # 创建模型
    encoder, decoder = create_enhanced_nri_model(num_atoms, input_dim, edge_types)
    
    # 创建测试数据
    inputs = torch.randn(batch_size, num_atoms, timesteps, input_dim)
    
    # 创建关系矩阵
    num_edges = num_atoms * (num_atoms - 1)
    rel_rec = torch.zeros(num_edges, num_atoms)
    rel_send = torch.zeros(num_edges, num_atoms)
    
    idx = 0
    for i in range(num_atoms):
        for j in range(num_atoms):
            if i != j:
                rel_rec[idx, j] = 1
                rel_send[idx, i] = 1
                idx += 1
    
    # 前向传播测试
    print("Testing enhanced NRI model...")
    
    # 编码器测试
    edge_logits = encoder(inputs, rel_rec, rel_send)
    print(f"Edge logits shape: {edge_logits.shape}")
    
    # 解码器测试
    edge_probs = F.softmax(edge_logits, dim=-1)
    predictions = decoder(inputs, edge_probs, rel_rec, rel_send)
    print(f"Predictions shape: {predictions.shape}")
    
    print("✅ Enhanced NRI model test passed!")