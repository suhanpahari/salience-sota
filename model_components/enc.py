"""
Encoder module (enc.py)
Multi-scale CNN backbone for feature extraction
Supports ConvNeXt-XL and SwinV2-Huge style architectures
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import math


class LayerNorm2d(nn.Module):
    """2D Layer Normalization for ConvNeXt"""
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class ConvNeXtBlock(nn.Module):
    """ConvNeXt Block with depthwise conv, layer norm, and MLP"""
    def __init__(self, dim: int, drop_path: float = 0.0, mlp_ratio: float = 4.0):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm2d(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.pwconv1 = nn.Linear(dim, mlp_hidden_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(mlp_hidden_dim, dim)
        self.drop_path = nn.Identity() if drop_path <= 0. else nn.Dropout(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        x = input + self.drop_path(x)
        return x


class ConvNeXtStage(nn.Module):
    """ConvNeXt Stage with multiple blocks"""
    def __init__(self, in_channels: int, out_channels: int, depth: int, 
                 drop_path_rates: List[float], downsample: bool = True):
        super().__init__()
        
        layers = []
        if downsample and in_channels != out_channels:
            layers.append(LayerNorm2d(in_channels))
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2))
        
        for i in range(depth):
            layers.append(ConvNeXtBlock(out_channels, drop_path_rates[i]))
        
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class WindowAttention(nn.Module):
    """Window-based Multi-Head Self Attention for Swin"""
    def __init__(self, dim: int, window_size: Tuple[int, int], num_heads: int, 
                 qkv_bias: bool = True):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        attn = attn.softmax(dim=-1)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        return x


class SwinTransformerBlock(nn.Module):
    """Swin Transformer Block"""
    def __init__(self, dim: int, num_heads: int, window_size: int = 7, 
                 mlp_ratio: float = 4.0, drop_path: float = 0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.mlp_ratio = mlp_ratio

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, (window_size, window_size), num_heads)
        
        self.drop_path = nn.Identity() if drop_path <= 0. else nn.Dropout(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[2], x.shape[3]
        B, C, H, W = x.shape
        
        # Reshape for attention
        x = x.flatten(2).transpose(1, 2)  # B, HW, C
        
        # Window partition (simplified - in practice would need proper windowing)
        shortcut = x
        x = self.norm1(x)
        x = self.attn(x)
        x = shortcut + self.drop_path(x)
        
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        
        # Reshape back
        x = x.transpose(1, 2).view(B, C, H, W)
        return x


class Encoder(nn.Module):
    """
    Multi-scale CNN encoder (ConvNeXt-XL or SwinV2-Huge style)
    Outputs hierarchical features at 4 scales: 1/4, 1/8, 1/16, 1/32
    """
    
    def __init__(self, 
                 backbone: str = 'convnext_xl',
                 in_channels: int = 3,
                 pretrained: bool = True,
                 drop_path_rate: float = 0.2):
        super().__init__()
        
        self.backbone = backbone
        self.in_channels = in_channels
        
        if backbone == 'convnext_xl':
            self._build_convnext_xl(drop_path_rate)
        elif backbone == 'swin_huge':
            self._build_swin_huge(drop_path_rate)
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
            
        # Feature projection layers for consistent output dims
        self.proj_layers = nn.ModuleList([
            nn.Conv2d(self.stage_dims[i], 256, kernel_size=1) 
            for i in range(4)
        ])
        
        if pretrained:
            self._load_pretrained_weights()

    def _build_convnext_xl(self, drop_path_rate: float):
        """Build ConvNeXt-XL architecture"""
        # ConvNeXt-XL configuration: depths=[3, 3, 27, 3], dims=[256, 512, 1024, 2048]
        depths = [3, 3, 27, 3]
        dims = [256, 512, 1024, 2048]
        self.stage_dims = dims
        
        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, dims[0], kernel_size=4, stride=4),
            LayerNorm2d(dims[0])
        )
        
        # Build stages
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        
        self.stages = nn.ModuleList()
        cur_dp_idx = 0
        
        for i in range(4):
            stage_dp_rates = dp_rates[cur_dp_idx:cur_dp_idx + depths[i]]
            cur_dp_idx += depths[i]
            
            if i == 0:
                stage = ConvNeXtStage(dims[0], dims[0], depths[i], stage_dp_rates, downsample=False)
            else:
                stage = ConvNeXtStage(dims[i-1], dims[i], depths[i], stage_dp_rates, downsample=True)
            
            self.stages.append(stage)

    def _build_swin_huge(self, drop_path_rate: float):
        """Build Swin-V2-Huge architecture"""
        # Swin-Huge configuration: depths=[2, 2, 18, 2], dims=[352, 704, 1408, 2816]
        depths = [2, 2, 18, 2]  
        dims = [352, 704, 1408, 2816]
        self.stage_dims = dims
        num_heads = [11, 22, 44, 88]
        
        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, dims[0], kernel_size=4, stride=4),
            nn.LayerNorm(dims[0])
        )
        
        # Build stages  
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        
        self.stages = nn.ModuleList()
        cur_dp_idx = 0
        
        for i in range(4):
            stage_blocks = []
            
            # Downsample layer (except first stage)
            if i > 0:
                stage_blocks.append(
                    nn.Sequential(
                        nn.LayerNorm(dims[i-1]),
                        nn.Linear(dims[i-1], 2 * dims[i]),
                        nn.Unflatten(1, (2, dims[i])),
                        nn.AvgPool1d(kernel_size=2)  # Simplified downsampling
                    )
                )
            
            # Swin blocks
            for j in range(depths[i]):
                stage_blocks.append(
                    SwinTransformerBlock(
                        dim=dims[i],
                        num_heads=num_heads[i],
                        window_size=7,
                        drop_path=dp_rates[cur_dp_idx + j]
                    )
                )
            
            cur_dp_idx += depths[i]
            self.stages.append(nn.Sequential(*stage_blocks))

    def _load_pretrained_weights(self):
        """Load pretrained weights (ImageNet-21k)"""
        # In practice, would load from torchvision or timm
        # For now, just initialize with proper scaling
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, LayerNorm2d, nn.LayerNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Forward pass
        Args:
            x: Input tensor [B, C, H, W]
        Returns:
            List of 4 feature maps at different scales [F1, F2, F3, F4]
            Resolutions: [H/4, H/8, H/16, H/32] x [W/4, W/8, W/16, W/32]
        """
        features = []
        
        # Stem
        x = self.stem(x)
        
        # Progressive downsampling through stages
        for i, stage in enumerate(self.stages):
            x = stage(x)
            
            # Apply projection for consistent channel dimensions
            feat = self.proj_layers[i](x)
            features.append(feat)
        
        return features

    def get_feature_dims(self) -> List[int]:
        """Return feature dimensions for each scale"""
        return [256] * 4  # All projected to 256 channels


# Example usage and testing
if __name__ == "__main__":
    # Test ConvNeXt encoder
    encoder_convnext = Encoder(backbone='convnext_xl', pretrained=False)
    
    # Test input
    x = torch.randn(2, 3, 384, 384)  # Batch=2, RGB, 384x384
    features = encoder_convnext(x)
    
    print("ConvNeXt-XL Encoder Output Shapes:")
    for i, feat in enumerate(features):
        scale = 4 * (2 ** i)
        print(f"F{i+1} (1/{scale}): {feat.shape}")
    
    # Test Swin encoder
    try:
        encoder_swin = Encoder(backbone='swin_huge', pretrained=False)
        features_swin = encoder_swin(x)
        
        print("\nSwin-Huge Encoder Output Shapes:")
        for i, feat in enumerate(features_swin):
            scale = 4 * (2 ** i)
            print(f"F{i+1} (1/{scale}): {feat.shape}")
    except Exception as e:
        print(f"Swin encoder test failed: {e}")
    
    print(f"\nEncoder parameters: {sum(p.numel() for p in encoder_convnext.parameters()) / 1e6:.1f}M")