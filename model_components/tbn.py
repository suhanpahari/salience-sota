"""
Temporal Bottleneck module (tbn.py)
Transformer across frame tokens for temporal reasoning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for temporal dimension"""
    def __init__(self, d_model: int, max_len: int = 10):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, N, D] where T is temporal dimension
        """
        B, T, N, D = x.shape
        # Add positional encoding to temporal dimension
        pos_enc = self.pe[:, :T, :].unsqueeze(2)  # [1, T, 1, D]
        return x + pos_enc


class MultiHeadAttention(nn.Module):
    """Multi-Head Self-Attention"""
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model) 
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size = query.size(0)
        
        # Linear transformations
        Q = self.w_q(query)  # [B, seq_len, d_model]
        K = self.w_k(key)
        V = self.w_v(value)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)  # [B, num_heads, seq_len, d_k]
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
        
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)
        
        context = torch.matmul(attention_probs, V)  # [B, num_heads, seq_len, d_k]
        
        # Concatenate heads
        context = context.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model)
        
        output = self.w_o(context)
        return output


class CrossFrameAttention(nn.Module):
    """Cross-frame attention for temporal reasoning"""
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [B*T, N, D] token features
            context: [B*T, N, D] context from other frames
        """
        # Self-attention within frame
        residual = x
        x = self.norm1(x)
        x = self.self_attn(x, x, x)
        x = residual + x
        
        # Cross-attention across frames if context provided
        if context is not None:
            residual = x
            x = self.norm2(x)
            x = self.cross_attn(x, context, context)
            x = residual + x
        
        # Feed-forward
        residual = x
        x = self.norm3(x)
        x = self.ffn(x)
        x = residual + x
        
        return x


class TemporalTransformerLayer(nn.Module):
    """Single layer of temporal transformer"""
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        
        # Temporal self-attention (across time dimension)
        self.temporal_attn = MultiHeadAttention(d_model, num_heads, dropout)
        
        # Spatial self-attention (within each frame)
        self.spatial_attn = MultiHeadAttention(d_model, num_heads, dropout)
        
        # Cross-attention between spatial and temporal features
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)
        
        # Feed-forward networks
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, N, D] where B=batch, T=time, N=spatial tokens, D=features
        """
        B, T, N, D = x.shape
        
        # 1. Temporal attention: attend across time for each spatial token
        residual = x
        x_norm = self.norm1(x)
        
        # Reshape for temporal attention: [B*N, T, D]
        x_temporal = x_norm.transpose(1, 2).reshape(B * N, T, D)
        x_temporal = self.temporal_attn(x_temporal, x_temporal, x_temporal)
        x_temporal = x_temporal.reshape(B, N, T, D).transpose(1, 2)  # Back to [B, T, N, D]
        
        x = residual + x_temporal
        
        # 2. Spatial attention: attend across spatial tokens for each time step  
        residual = x
        x_norm = self.norm2(x)
        
        # Reshape for spatial attention: [B*T, N, D]
        x_spatial = x_norm.reshape(B * T, N, D)
        x_spatial = self.spatial_attn(x_spatial, x_spatial, x_spatial)
        x_spatial = x_spatial.reshape(B, T, N, D)
        
        x = residual + x_spatial
        
        # 3. Cross-attention between temporal and spatial features
        residual = x
        x_norm = self.norm3(x)
        
        # Use temporal features as query, spatial as key/value
        x_cross = x_norm.reshape(B * T, N, D)
        x_cross = self.cross_attn(x_cross, x_cross, x_cross)
        x_cross = x_cross.reshape(B, T, N, D)
        
        x = residual + x_cross
        
        # 4. Feed-forward
        residual = x
        x = self.norm4(x)
        x = x.reshape(B * T * N, D)
        x = self.ffn(x)
        x = x.reshape(B, T, N, D)
        x = residual + x
        
        return x


class SpatialTokenizer(nn.Module):
    """Convert spatial features to tokens"""
    def __init__(self, in_channels: int, token_dim: int, pool_size: int = 2):
        super().__init__()
        self.pool_size = pool_size
        self.token_dim = token_dim
        self.in_channels = in_channels
        
        # Adaptive pooling to create fixed number of tokens
        self.pool = nn.AdaptiveAvgPool2d(pool_size)
        
        # Project to token dimension - fix the input dimension calculation
        self.proj = nn.Linear(in_channels, token_dim)
        
        # Learnable position embeddings for spatial tokens
        self.pos_embed = nn.Parameter(torch.randn(1, pool_size * pool_size, token_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W] spatial features
        Returns:
            tokens: [B, N, D] where N = pool_size^2
        """
        B, C, H, W = x.shape
        
        # Pool to fixed size
        x_pooled = self.pool(x)  # [B, C, pool_size, pool_size]
        
        # Flatten spatial dimensions and transpose to get [B, N, C]
        x_tokens = x_pooled.flatten(2).transpose(1, 2)  # [B, pool_size^2, C]
        
        # Project to token dimension
        tokens = self.proj(x_tokens)  # [B, N, D]
        
        # Add position embeddings
        tokens = tokens + self.pos_embed
        
        return tokens


class TemporalBottleneck(nn.Module):
    """
    Temporal bottleneck that processes frame features with transformer
    Focuses on F3 and F4 features (lower resolution, higher semantic content)
    """
    def __init__(self, 
                 feature_dims: List[int] = [256, 256, 256, 256],
                 token_dim: int = 1536,
                 num_layers: int = 12,
                 num_heads: int = 16,
                 dropout: float = 0.1,
                 pool_size: int = 8):
        super().__init__()
        
        self.feature_dims = feature_dims
        self.token_dim = token_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.pool_size = pool_size
        
        # Spatial tokenizers for F3 and F4 (focus on high-level features)
        self.tokenizer_f3 = SpatialTokenizer(feature_dims[2], token_dim, pool_size)
        self.tokenizer_f4 = SpatialTokenizer(feature_dims[3], token_dim, pool_size//2)  # Smaller for F4
        
        # Positional encoding for temporal dimension
        self.temporal_pos_enc = PositionalEncoding(token_dim, max_len=10)
        
        # Stack of transformer layers
        self.transformer_layers = nn.ModuleList([
            TemporalTransformerLayer(token_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        # Output projections back to spatial features
        self.proj_f3 = nn.Linear(token_dim, feature_dims[2])
        self.proj_f4 = nn.Linear(token_dim, feature_dims[3])
        
        # Feature enhancement layers
        self.enhance_f3 = nn.Sequential(
            nn.Conv2d(feature_dims[2] * 2, feature_dims[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(feature_dims[2]),
            nn.GELU()
        )
        
        self.enhance_f4 = nn.Sequential(
            nn.Conv2d(feature_dims[3] * 2, feature_dims[3], kernel_size=3, padding=1),
            nn.BatchNorm2d(feature_dims[3]),
            nn.GELU()
        )

    def forward(self, frame_features: List[List[torch.Tensor]]) -> List[List[torch.Tensor]]:
        """
        Forward pass through temporal bottleneck
        
        Args:
            frame_features: List of T frames, each containing [F1, F2, F3, F4] features
                           Shape: T x [B,C,H,W] for each feature level
        
        Returns:
            enhanced_features: Same structure as input but with temporal enhancement
        """
        T = len(frame_features)
        B = frame_features[0][0].shape[0]
        
        # Extract F3 and F4 features from all frames
        f3_frames = [frame_features[t][2] for t in range(T)]  # List of [B, C, H, W]
        f4_frames = [frame_features[t][3] for t in range(T)]  # List of [B, C, H, W]
        
        # Convert to tokens for each frame
        f3_tokens = []
        f4_tokens = []
        
        for t in range(T):
            f3_tok = self.tokenizer_f3(f3_frames[t])  # [B, N3, D]
            f4_tok = self.tokenizer_f4(f4_frames[t])  # [B, N4, D]
            f3_tokens.append(f3_tok)
            f4_tokens.append(f4_tok)
        
        # Stack along temporal dimension
        f3_tokens = torch.stack(f3_tokens, dim=1)  # [B, T, N3, D]
        f4_tokens = torch.stack(f4_tokens, dim=1)  # [B, T, N4, D]
        
        # Combine F3 and F4 tokens
        combined_tokens = torch.cat([f3_tokens, f4_tokens], dim=2)  # [B, T, N3+N4, D]
        
        # Add temporal positional encoding
        combined_tokens = self.temporal_pos_enc(combined_tokens)
        
        # Apply transformer layers
        for layer in self.transformer_layers:
            combined_tokens = layer(combined_tokens)
        
        # Split back to F3 and F4 tokens
        N3 = f3_tokens.shape[2]
        N4 = f4_tokens.shape[2]
        
        enhanced_f3_tokens = combined_tokens[:, :, :N3, :]  # [B, T, N3, D]
        enhanced_f4_tokens = combined_tokens[:, :, N3:, :]  # [B, T, N4, D]
        
        # Convert back to spatial features
        enhanced_f3_frames = []
        enhanced_f4_frames = []
        
        for t in range(T):
            # Project tokens back to feature dimensions
            f3_feat = self.proj_f3(enhanced_f3_tokens[:, t, :, :])  # [B, N3, C]
            f4_feat = self.proj_f4(enhanced_f4_tokens[:, t, :, :])  # [B, N4, C]
            
            # Reshape back to spatial format
            f3_spatial = self._tokens_to_spatial(f3_feat, f3_frames[t].shape, self.pool_size)
            f4_spatial = self._tokens_to_spatial(f4_feat, f4_frames[t].shape, self.pool_size//2)
            
            enhanced_f3_frames.append(f3_spatial)
            enhanced_f4_frames.append(f4_spatial)
        
        # Enhance features by combining with original
        final_features = []
        for t in range(T):
            # Concatenate original and enhanced features, then reduce
            enhanced_f3 = self.enhance_f3(
                torch.cat([f3_frames[t], enhanced_f3_frames[t]], dim=1)
            )
            enhanced_f4 = self.enhance_f4(
                torch.cat([f4_frames[t], enhanced_f4_frames[t]], dim=1)
            )
            
            # Keep F1, F2 unchanged, enhance F3, F4
            frame_feats = [
                frame_features[t][0],  # F1 unchanged
                frame_features[t][1],  # F2 unchanged  
                enhanced_f3,           # F3 enhanced
                enhanced_f4            # F4 enhanced
            ]
            final_features.append(frame_feats)
        
        return final_features

    def _tokens_to_spatial(self, tokens: torch.Tensor, target_shape: tuple, pool_size: int) -> torch.Tensor:
        """
        Convert tokens back to spatial feature maps
        
        Args:
            tokens: [B, N, C] token features
            target_shape: (B, C, H, W) target spatial shape
            pool_size: Size used for tokenization
            
        Returns:
            spatial_feat: [B, C, H, W] spatial features
        """
        B, N, C = tokens.shape
        target_B, target_C, target_H, target_W = target_shape
        
        # Reshape tokens to spatial grid
        tokens_spatial = tokens.view(B, pool_size, pool_size, C)  # [B, pool_H, pool_W, C]
        tokens_spatial = tokens_spatial.permute(0, 3, 1, 2)  # [B, C, pool_H, pool_W]
        
        # Upsample to target resolution
        spatial_feat = F.interpolate(
            tokens_spatial, 
            size=(target_H, target_W), 
            mode='bilinear', 
            align_corners=False
        )
        
        return spatial_feat

    def get_attention_maps(self) -> List[torch.Tensor]:
        """Return attention maps for visualization (optional)"""
        attention_maps = []
        for layer in self.transformer_layers:
            # Would need to modify transformer layers to return attention weights
            pass
        return attention_maps


# Simplified version for memory-constrained scenarios
class LightweightTemporalBottleneck(nn.Module):
    """
    Lightweight version using 3D convolutions instead of full transformer
    More memory efficient but potentially less expressive
    """
    def __init__(self, 
                 feature_dims: List[int] = [256, 256, 256, 256],
                 hidden_dim: int = 512):
        super().__init__()
        
        self.feature_dims = feature_dims
        
        # 3D convolutions for temporal modeling on F3 and F4
        self.temporal_conv_f3 = nn.Sequential(
            nn.Conv3d(feature_dims[2], hidden_dim, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(hidden_dim),
            nn.GELU(),
            nn.Conv3d(hidden_dim, feature_dims[2], kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(feature_dims[2])
        )
        
        self.temporal_conv_f4 = nn.Sequential(
            nn.Conv3d(feature_dims[3], hidden_dim, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(hidden_dim), 
            nn.GELU(),
            nn.Conv3d(hidden_dim, feature_dims[3], kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(feature_dims[3])
        )

    def forward(self, frame_features: List[List[torch.Tensor]]) -> List[List[torch.Tensor]]:
        """
        Args:
            frame_features: List of T frames, each containing [F1, F2, F3, F4]
        Returns:
            enhanced_features: Same structure with temporal enhancement
        """
        T = len(frame_features)
        B = frame_features[0][0].shape[0]
        
        # Stack F3 and F4 features along temporal dimension
        f3_stack = torch.stack([frame_features[t][2] for t in range(T)], dim=2)  # [B, C, T, H, W]
        f4_stack = torch.stack([frame_features[t][3] for t in range(T)], dim=2)  # [B, C, T, H, W]
        
        # Apply 3D convolutions
        enhanced_f3_stack = self.temporal_conv_f3(f3_stack) + f3_stack  # Residual connection
        enhanced_f4_stack = self.temporal_conv_f4(f4_stack) + f4_stack  # Residual connection
        
        # Split back to individual frames
        enhanced_features = []
        for t in range(T):
            frame_feats = [
                frame_features[t][0],                    # F1 unchanged
                frame_features[t][1],                    # F2 unchanged
                enhanced_f3_stack[:, :, t, :, :],        # F3 enhanced
                enhanced_f4_stack[:, :, t, :, :]         # F4 enhanced
            ]
            enhanced_features.append(frame_feats)
        
        return enhanced_features


# Example usage and testing
if __name__ == "__main__":
    # Test parameters
    B, T = 2, 5  # Batch size, Temporal length
    H, W = 48, 48  # Feature map size for F3
    H4, W4 = 24, 24  # Feature map size for F4
    
    # Create temporal bottleneck
    tbn = TemporalBottleneck(
        feature_dims=[256, 256, 256, 256],
        token_dim=512,  # Smaller for testing
        num_layers=4,   # Fewer layers for testing
        num_heads=8,
        pool_size=4
    )
    
    # Create dummy frame features
    frame_features = []
    for t in range(T):
        frame_feat = [
            torch.randn(B, 256, H*4, W*4),    # F1: 1/4 resolution
            torch.randn(B, 256, H*2, W*2),    # F2: 1/8 resolution  
            torch.randn(B, 256, H, W),        # F3: 1/16 resolution
            torch.randn(B, 256, H4, W4)       # F4: 1/32 resolution
        ]
        frame_features.append(frame_feat)
    
    print("Input shapes:")
    for t in range(T):
        print(f"Frame {t}:")
        for i, feat in enumerate(frame_features[t]):
            print(f"  F{i+1}: {feat.shape}")
    
    # Forward pass
    enhanced_features = tbn(frame_features)
    
    print("\nOutput shapes:")
    for t in range(T):
        print(f"Frame {t}:")
        for i, feat in enumerate(enhanced_features[t]):
            print(f"  F{i+1}: {feat.shape}")
    
    # Test lightweight version
    print("\nTesting lightweight version...")
    tbn_lite = LightweightTemporalBottleneck()
    enhanced_lite = tbn_lite(frame_features)
    
    print("Lightweight output shapes:")
    for t in range(T):
        print(f"Frame {t}:")
        for i, feat in enumerate(enhanced_lite[t]):
            print(f"  F{i+1}: {feat.shape}")
    
    print(f"\nTemporal Bottleneck parameters: {sum(p.numel() for p in tbn.parameters()) / 1e6:.1f}M")
    print(f"Lightweight TBN parameters: {sum(p.numel() for p in tbn_lite.parameters()) / 1e6:.1f}M")