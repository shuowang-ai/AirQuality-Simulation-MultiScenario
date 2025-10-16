"""
Integrated Graph Neural Network (IGNN) for Air Quality Prediction

This module implements the IGNN model for predicting PM2.5 and O3 concentrations
in urban agglomerations using meteorological and emission data.

Author: Gangfeng Zhang, Shuo Wang, et al.
Paper: "A deep learning approach predicts O3 increase and PM2.5 declines under 
        high emission scenario across the Northern China urban agglomeration"
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import dense_to_sparse, get_laplacian, to_dense_adj
from typing import Tuple, Optional, Dict, Any
import numpy as np


class ChannelAttentionLayer(nn.Module):
    """
    Channel Attention Layer for feature enhancement.
    
    This layer applies channel-wise attention to enhance important features
    and suppress less relevant ones in the input tensor.
    
    Args:
        channel (int): Number of input channels
        reduction (int): Reduction ratio for the attention mechanism
    """
    
    def __init__(self, channel: int, reduction: int = 9):
        super(ChannelAttentionLayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the channel attention layer.
        
        Args:
            x: Input tensor of shape (batch_size, channels, height, width)
            
        Returns:
            Attention-weighted input tensor
        """
        y = self.avg_pool(x)
        y = self.conv_du(y)
        return x * y


class TemporalConvolutionBlock(nn.Module):
    """
    Temporal Convolution Block for time-series feature extraction.
    
    This block applies temporal convolutions to capture temporal dependencies
    in the air quality data.
    
    Args:
        in_channels (int): Number of input features
        out_channels (int): Number of output features
        kernel_size (int): Size of the temporal convolution kernel
    """
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super(TemporalConvolutionBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, (1, kernel_size))
        self.conv2 = nn.Conv2d(in_channels, out_channels, (1, kernel_size))
        self.conv3 = nn.Conv2d(in_channels, out_channels, (1, kernel_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the temporal convolution block.
        
        Args:
            x: Input tensor of shape (batch_size, num_nodes, num_timesteps, num_features)
            
        Returns:
            Output tensor of shape (batch_size, num_nodes, num_timesteps_out, num_features_out)
        """
        # Convert to NCHW format for convolution operations
        x = x.permute(0, 3, 1, 2)
        temp = self.conv1(x) + torch.sigmoid(self.conv2(x))
        out = F.relu(temp + self.conv3(x))
        # Convert back to NHWC format
        out = out.permute(0, 2, 3, 1)
        return out


class SpatialTemporalGCNBlock(nn.Module):
    """
    Spatial-Temporal Graph Convolutional Network Block.
    
    This block combines temporal convolution, graph convolution, and another
    temporal convolution to capture both spatial and temporal dependencies.
    
    Args:
        in_channels (int): Number of input features
        spatial_channels (int): Number of spatial convolution output channels
        out_channels (int): Number of output features
        num_nodes (int): Number of nodes in the graph
    """
    
    def __init__(self, in_channels: int, spatial_channels: int, 
                 out_channels: int, num_nodes: int):
        super(SpatialTemporalGCNBlock, self).__init__()
        
        self.temporal1 = TemporalConvolutionBlock(
            in_channels=in_channels, out_channels=out_channels
        )
        
        theta_in = out_channels
        self.Theta1 = nn.Parameter(torch.FloatTensor(theta_in, spatial_channels))
        
        self.temporal2 = TemporalConvolutionBlock(
            in_channels=spatial_channels, out_channels=out_channels
        )
        self.batch_norm = nn.BatchNorm2d(num_nodes)
        
        self.reset_parameters()

    def reset_parameters(self):
        """Initialize parameters using Xavier uniform initialization."""
        stdv = 1. / math.sqrt(self.Theta1.shape[1])
        self.Theta1.data.uniform_(-stdv, stdv)

    def forward(self, x: torch.Tensor, adjacency_matrix: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the spatial-temporal GCN block.
        
        Args:
            x: Input tensor of shape (batch_size, num_nodes, num_timesteps, num_features)
            adjacency_matrix: Normalized adjacency matrix
            
        Returns:
            Output tensor of shape (batch_size, num_nodes, num_timesteps_out, num_features)
        """
        t = self.temporal1(x)
        lfs = torch.einsum("ij,jklm->kilm", [adjacency_matrix, t.permute(1, 0, 2, 3)])
        t2 = F.relu(torch.matmul(lfs, self.Theta1))
        t3 = self.temporal2(t2)
        return self.batch_norm(t3)


class TemporalAttentionLayer(nn.Module):
    """
    Temporal Attention Layer for capturing temporal dependencies.
    
    This layer computes attention weights across different time steps
    to focus on the most relevant temporal information.
    
    Args:
        device: Computing device (CPU or GPU)
        in_channels (int): Number of input channels
        num_vertices (int): Number of vertices (nodes) in the graph
        num_timesteps (int): Number of time steps
    """
    
    def __init__(self, device: torch.device, in_channels: int, 
                 num_vertices: int, num_timesteps: int):
        super(TemporalAttentionLayer, self).__init__()
        self.U1 = nn.Parameter(torch.FloatTensor(num_vertices).to(device))
        self.U2 = nn.Parameter(torch.FloatTensor(in_channels, num_vertices).to(device))
        self.U3 = nn.Parameter(torch.FloatTensor(in_channels).to(device))
        self.be = nn.Parameter(torch.FloatTensor(1, num_timesteps, num_timesteps).to(device))
        self.Ve = nn.Parameter(torch.FloatTensor(num_timesteps, num_timesteps).to(device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the temporal attention layer.
        
        Args:
            x: Input tensor of shape (batch_size, num_vertices, num_features, num_timesteps)
            
        Returns:
            Attention weights of shape (batch_size, num_timesteps, num_timesteps)
        """
        _, num_vertices, num_features, num_timesteps = x.shape

        lhs = torch.matmul(torch.matmul(x.permute(0, 3, 2, 1), self.U1), self.U2)
        rhs = torch.matmul(self.U3, x)
        product = torch.matmul(lhs, rhs)
        
        E = torch.matmul(self.Ve, torch.sigmoid(product + self.be))
        E_normalized = F.softmax(E, dim=1)
        
        return E_normalized


class SpatialAttentionLayer(nn.Module):
    """
    Spatial Attention Layer for capturing spatial dependencies.
    
    This layer computes attention weights across different spatial locations
    to focus on the most relevant spatial information.
    
    Args:
        device: Computing device (CPU or GPU)
        in_channels (int): Number of input channels
        num_vertices (int): Number of vertices (nodes) in the graph
        num_timesteps (int): Number of time steps
    """
    
    def __init__(self, device: torch.device, in_channels: int, 
                 num_vertices: int, num_timesteps: int):
        super(SpatialAttentionLayer, self).__init__()
        self.W1 = nn.Parameter(torch.FloatTensor(num_timesteps).to(device))
        self.W2 = nn.Parameter(torch.FloatTensor(in_channels, num_timesteps).to(device))
        self.W3 = nn.Parameter(torch.FloatTensor(in_channels).to(device))
        self.bs = nn.Parameter(torch.FloatTensor(1, num_vertices, num_vertices).to(device))
        self.Vs = nn.Parameter(torch.FloatTensor(num_vertices, num_vertices).to(device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the spatial attention layer.
        
        Args:
            x: Input tensor of shape (batch_size, num_vertices, num_features, num_timesteps)
            
        Returns:
            Attention weights of shape (batch_size, num_vertices, num_vertices)
        """
        lhs = torch.matmul(torch.matmul(x, self.W1), self.W2)
        rhs = torch.matmul(self.W3, x).transpose(-1, -2)
        product = torch.matmul(lhs, rhs)
        
        S = torch.matmul(self.Vs, torch.sigmoid(product + self.bs))
        S_normalized = F.softmax(S, dim=1)
        
        return S_normalized


def chebyshev_polynomial_torch(laplacian_matrix: torch.Tensor, 
                              K: int, device: torch.device) -> list:
    """
    Compute Chebyshev polynomials of the Laplacian matrix.
    
    Args:
        laplacian_matrix: Normalized Laplacian matrix
        K: Order of Chebyshev polynomials
        device: Computing device
        
    Returns:
        List of Chebyshev polynomial matrices
    """
    N = laplacian_matrix.shape[0]
    laplacian_matrix = laplacian_matrix.to(device)
    cheb_polynomials = [torch.eye(N).to(device), laplacian_matrix.clone()]

    for i in range(2, K):
        cheb_polynomials.append(
            2 * laplacian_matrix * cheb_polynomials[i - 1] - cheb_polynomials[i - 2]
        )

    return cheb_polynomials


class ChebyshevGraphConvolution(nn.Module):
    """
    K-order Chebyshev Graph Convolution with optional spatial attention.
    
    This module implements graph convolution using Chebyshev polynomials
    to capture spatial dependencies in the graph structure.
    
    Args:
        K (int): Order of Chebyshev polynomials
        graph: Adjacency matrix of the graph
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        device: Computing device
    """
    
    def __init__(self, K: int, graph: torch.Tensor, in_channels: int, 
                 out_channels: int, device: torch.device):
        super(ChebyshevGraphConvolution, self).__init__()
        self.K = K
        self.graph = graph
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.device = device
        self.Theta = nn.ParameterList([
            nn.Parameter(torch.FloatTensor(in_channels, out_channels).to(device)) 
            for _ in range(K)
        ])

    def forward(self, x: torch.Tensor, 
                spatial_attention: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass of the Chebyshev graph convolution.
        
        Args:
            x: Input tensor of shape (batch_size, num_nodes, num_features, num_timesteps)
            spatial_attention: Optional spatial attention weights
            
        Returns:
            Output tensor of shape (batch_size, num_nodes, num_features_out, num_timesteps)
        """
        edge_idx, edge_attr = dense_to_sparse(self.graph)
        edge_idx_l, edge_attr_l = get_laplacian(edge_idx, edge_attr)
        
        L_tilde = to_dense_adj(edge_idx_l, edge_attr=edge_attr_l)[0].to(self.device)
        cheb_polynomials = chebyshev_polynomial_torch(L_tilde, self.K, self.device)

        batch_size, num_vertices, in_channels, num_timesteps = x.shape
        outputs = []

        for time_step in range(num_timesteps):
            graph_signal = x[:, :, :, time_step]  # (batch_size, num_nodes, num_features)
            output = torch.zeros(batch_size, num_vertices, self.out_channels).to(self.device)

            for k in range(self.K):
                T_k = cheb_polynomials[k]  # (num_nodes, num_nodes)
                
                if spatial_attention is not None:
                    T_k_with_attention = T_k.mul(spatial_attention)
                else:
                    T_k_with_attention = T_k
                
                theta_k = self.Theta[k]  # (in_channels, out_channels)
                rhs = T_k_with_attention.permute(0, 2, 1).matmul(graph_signal)
                output = output + rhs.matmul(theta_k)

            outputs.append(output.unsqueeze(-1))

        return F.relu(torch.cat(outputs, dim=-1))


class IGNNBlock(nn.Module):
    """
    Integrated Graph Neural Network Block.
    
    This is the core building block of the IGNN model, combining channel attention,
    graph convolution, temporal convolution, and residual connections.
    
    Args:
        device: Computing device
        in_channels (int): Number of input channels
        K (int): Order of Chebyshev polynomials
        nb_chev_filter (int): Number of Chebyshev convolution filters
        nb_time_filter (int): Number of temporal convolution filters
        time_strides (int): Stride for temporal convolution
        graph: Adjacency matrix
        num_vertices (int): Number of vertices in the graph
        num_timesteps (int): Number of time steps
    """
    
    def __init__(self, device: torch.device, in_channels: int, K: int,
                 nb_chev_filter: int, nb_time_filter: int, time_strides: int,
                 graph: torch.Tensor, num_vertices: int, num_timesteps: int):
        super(IGNNBlock, self).__init__()
        
        self.channel_attention = ChannelAttentionLayer(in_channels, reduction=9)
        self.cheb_conv = ChebyshevGraphConvolution(
            K, graph, in_channels, nb_chev_filter, device
        )
        self.time_conv = nn.Conv2d(
            nb_chev_filter, nb_time_filter, 
            kernel_size=(1, 3), stride=(1, time_strides), padding=(0, 1)
        )
        self.residual_conv = nn.Conv2d(
            in_channels, nb_time_filter, 
            kernel_size=(1, 1), stride=(1, time_strides)
        )
        self.layer_norm = nn.LayerNorm(nb_time_filter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the IGNN block.
        
        Args:
            x: Input tensor of shape (batch_size, num_nodes, num_features, num_timesteps)
            
        Returns:
            Output tensor of shape (batch_size, num_nodes, num_time_filter, num_timesteps)
        """
        batch_size, num_vertices, num_features, num_timesteps = x.shape

        # Apply channel attention
        x_ca = self.channel_attention(x.permute(0, 2, 1, 3))
        x_ca = x_ca.permute(0, 2, 1, 3) + x

        # Apply graph convolution
        spatial_gcn = self.cheb_conv(x_ca)

        # Apply temporal convolution
        time_conv_output = self.time_conv(spatial_gcn.permute(0, 2, 1, 3))

        # Apply residual connection
        x_residual = self.residual_conv(x.permute(0, 2, 1, 3))

        # Combine and apply layer normalization
        x_residual = self.layer_norm(
            F.relu(x_residual + time_conv_output).permute(0, 3, 2, 1)
        ).permute(0, 2, 3, 1)

        return x_residual


class IGNN(nn.Module):
    """
    Integrated Graph Neural Network (IGNN) for Air Quality Prediction.
    
    This is the main model class that combines multiple IGNN blocks to predict
    PM2.5 and O3 concentrations based on meteorological and emission data.
    
    Args:
        graph: Adjacency matrix of the monitoring stations network
        in_dim (int): Number of input features (meteorological + emission variables)
        enc_len (int): Length of the input sequence
        out_dim (int): Number of output features (PM2.5 and O3)
        dec_len (int): Length of the prediction sequence
        node_num (int): Number of monitoring stations (nodes)
        device: Computing device
        config (dict): Optional configuration dictionary
    """
    
    def __init__(self, graph: torch.Tensor, in_dim: int, enc_len: int, 
                 out_dim: int, dec_len: int, node_num: int, device: torch.device,
                 config: Optional[Dict[str, Any]] = None):
        super(IGNN, self).__init__()
        
        # Default configuration
        default_config = {
            'K': 3,  # Order of Chebyshev polynomials
            'nb_block': 2,  # Number of IGNN blocks
            'nb_chev_filter': 64,  # Number of Chebyshev filters
            'nb_time_filter': 64,  # Number of temporal filters
            'time_strides': 1,  # Temporal convolution stride
        }
        
        if config is not None:
            default_config.update(config)
        
        self.out_dim = out_dim
        self.dec_len = dec_len
        self.node_num = node_num
        self.graph = graph
        self.config = default_config

        # Create IGNN blocks
        self.blocks = nn.ModuleList([
            IGNNBlock(
                device=device,
                in_channels=in_dim,
                K=default_config['K'],
                nb_chev_filter=default_config['nb_chev_filter'],
                nb_time_filter=default_config['nb_time_filter'],
                time_strides=default_config['time_strides'],
                graph=self.graph,
                num_vertices=self.node_num,
                num_timesteps=enc_len
            )
        ])

        # Add additional blocks
        self.blocks.extend([
            IGNNBlock(
                device=device,
                in_channels=default_config['nb_time_filter'],
                K=default_config['K'],
                nb_chev_filter=default_config['nb_chev_filter'],
                nb_time_filter=default_config['nb_time_filter'],
                time_strides=1,
                graph=self.graph,
                num_vertices=self.node_num,
                num_timesteps=enc_len // default_config['time_strides']
            ) for _ in range(default_config['nb_block'] - 1)
        ])

        # Final output layer
        self.final_conv = nn.Conv2d(
            int(enc_len / default_config['time_strides']), 
            dec_len * out_dim, 
            kernel_size=(1, default_config['nb_time_filter'])
        )

    def forward(self, model_input: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass of the IGNN model.
        
        Args:
            model_input: Tuple containing:
                - X: Meteorological and emission data
                - A_sym: Symmetric adjacency matrix
                - A_wind: Wind-based adjacency matrix
                
        Returns:
            Predicted air quality concentrations of shape (batch_size, dec_len, node_num, out_dim)
        """
        X, A_sym, A_wind = model_input

        # Process wind-based adjacency matrix
        A_wind = torch.topk(A_wind, k=5, dim=1).values.mean(dim=1)

        # Permute input to (batch_size, num_nodes, num_features, num_timesteps)
        x = X.permute((0, 2, 3, 1))

        # Pass through IGNN blocks
        for block in self.blocks:
            x = block(x)

        # Generate final output
        output = self.final_conv(x.permute(0, 3, 1, 2))[:, :, :, -1].permute(0, 2, 1)
        
        # Reshape to final output format
        output = torch.reshape(
            output, 
            shape=[output.size(0), self.node_num, self.dec_len, self.out_dim]
        )
        output = output.permute((0, 2, 1, 3))

        return output

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model information and statistics.
        
        Returns:
            Dictionary containing model information
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'model_size_mb': total_params * 4 / (1024 * 1024),  # Assuming float32
            'configuration': self.config,
            'input_dimensions': {
                'in_dim': self.config.get('in_dim', 'Not specified'),
                'enc_len': self.config.get('enc_len', 'Not specified'),
                'out_dim': self.out_dim,
                'dec_len': self.dec_len,
                'node_num': self.node_num
            }
        }


def create_ignn_model(graph: torch.Tensor, in_dim: int, enc_len: int, 
                     out_dim: int, dec_len: int, node_num: int, 
                     device: torch.device, **kwargs) -> IGNN:
    """
    Factory function to create an IGNN model with specified parameters.
    
    Args:
        graph: Adjacency matrix of the monitoring stations network
        in_dim: Number of input features
        enc_len: Length of input sequence
        out_dim: Number of output features
        dec_len: Length of prediction sequence
        node_num: Number of monitoring stations
        device: Computing device
        **kwargs: Additional configuration parameters
        
    Returns:
        Initialized IGNN model
    """
    return IGNN(
        graph=graph,
        in_dim=in_dim,
        enc_len=enc_len,
        out_dim=out_dim,
        dec_len=dec_len,
        node_num=node_num,
        device=device,
        config=kwargs
    )


# Example usage and model configuration
if __name__ == "__main__":
    # Example configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Example parameters (adjust based on your data)
    node_num = 28  # Number of monitoring stations
    in_dim = 12    # Number of input features (meteorological + emission)
    enc_len = 24   # Input sequence length (3-hourly data for 3 days)
    out_dim = 2    # Output features (PM2.5 and O3)
    dec_len = 8    # Prediction sequence length (3-hourly data for 1 day)
    
    # Create a dummy adjacency matrix (replace with your actual graph)
    graph = torch.randn(node_num, node_num).to(device)
    
    # Create model
    model = create_ignn_model(
        graph=graph,
        in_dim=in_dim,
        enc_len=enc_len,
        out_dim=out_dim,
        dec_len=dec_len,
        node_num=node_num,
        device=device
    )
    
    # Print model information
    model_info = model.get_model_info()
    print("IGNN Model Information:")
    for key, value in model_info.items():
        print(f"  {key}: {value}")
    
    # Example forward pass
    batch_size = 32
    X = torch.randn(batch_size, enc_len, node_num, in_dim).to(device)
    A_sym = torch.randn(batch_size, node_num, node_num).to(device)
    A_wind = torch.randn(batch_size, node_num, node_num).to(device)
    
    with torch.no_grad():
        output = model((X, A_sym, A_wind))
        print(f"\nOutput shape: {output.shape}")
        print(f"Expected shape: ({batch_size}, {dec_len}, {node_num}, {out_dim})")
