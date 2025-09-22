"""
Feature Pyramid Network module (fpn.py)
Multi-scale feature fusion with temporal enhancement
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class ConvBlock(nn.Module):
    """Basic convolution block with normalization and activation"""
    def __init__(self, in_channels: int, out_channels: int, 
                 kernel_size: int = 3, stride: int = 1, padding: int = 1,
                 use_bn: bool = True, activation: str = 'gelu'):
        super().__init__()
        
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)]
        
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
            
        if activation == 'gelu':
            layers.append(nn.GELU())
        elif activation == 'relu':
            layers.append(nn.ReLU(inplace=True))
        elif activation == 'leaky_relu':
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LateralConnection(nn.Module):
    """Lateral connection for FPN - reduces channels and adds skip connection"""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class FeatureFusion(nn.Module):
    """Feature fusion module with attention mechanism"""
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.channels = channels
        
        # Channel attention
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.channel_attn = nn.Sequential(
            nn.Conv2d(channels * 2, channels // reduction, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels // reduction, channels * 2, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Spatial attention
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
        
        # Output projection
        self.proj = ConvBlock(channels * 2, channels, kernel_size=1, padding=0)

    def forward(self, high_res: torch.Tensor, low_res: torch.Tensor) -> torch.Tensor:
        """
        Fuse high resolution and upsampled low resolution features
        
        Args:
            high_res: Higher resolution features [B, C, H, W]
            low_res: Lower resolution features [B, C, H/2, W/2] (will be upsampled)
        """
        # Upsample low resolution features
        H, W = high_res.shape[2], high_res.shape[3]
        low_res_up = F.interpolate(low_res, size=(H, W), mode='bilinear', align_corners=False)
        
        # Concatenate features
        concat_feat = torch.cat([high_res, low_res_up], dim=1)  # [B, 2C, H, W]
        
        # Channel attention
        ca_weight = self.channel_attn(self.global_pool(concat_feat))
        concat_feat = concat_feat * ca_weight
        
        # Spatial attention
        avg_pool = torch.mean(concat_feat, dim=1, keepdim=True)
        max_pool = torch.max(concat_feat, dim=1, keepdim=True)[0]
        spatial_input = torch.cat([avg_pool, max_pool], dim=1)
        sa_weight = self.spatial_attn(spatial_input)
        concat_feat = concat_feat * sa_weight
        
        # Final projection
        output = self.proj(concat_feat)
        return output


class PyramidPoolingModule(nn.Module):
    """Pyramid Pooling Module for multi-scale context"""
    def __init__(self, in_channels: int, out_channels: int, 
                 pool_scales: List[int] = [1, 2, 3, 6]):
        super().__init__()
        self.pool_scales = pool_scales
        
        
        self.pools = nn.ModuleList()
        num_groups = 32 # Define the number of groups for GroupNorm
        for scale in pool_scales:
            pooled_channels = out_channels // len(pool_scales)
            # Ensure num_groups is not greater than the number of channels
            current_num_groups = min(num_groups, pooled_channels)

            self.pools.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(scale),
                nn.Conv2d(in_channels, pooled_channels, kernel_size=1),
                # Replace BatchNorm2d with GroupNorm
                nn.GroupNorm(num_groups=current_num_groups, num_channels=pooled_channels),
                nn.GELU()
            ))
        
        # Final projection
        total_channels = in_channels + out_channels
        self.final_conv = ConvBlock(total_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features [B, C, H, W]
        Returns:
            Multi-scale pooled features [B, out_channels, H, W]
        """
        H, W = x.shape[2], x.shape[3]
        pool_features = []
        
        for pool in self.pools:
            pooled = pool(x)
            # Upsample back to original size
            pooled = F.interpolate(pooled, size=(H, W), mode='bilinear', align_corners=False)
            pool_features.append(pooled)
        
        # Concatenate original features with pooled features
        concat_feat = torch.cat([x] + pool_features, dim=1)
        output = self.final_conv(concat_feat)
        
        return output


class TemporalFeatureFusion(nn.Module):
    """Fuse features from temporal bottleneck with encoder features"""
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        
        # Alignment layers for temporal features
        self.align_conv = ConvBlock(channels, channels, kernel_size=3)
        
        # Gated fusion mechanism
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.Sigmoid()
        )
        
        # Output refinement
        self.refine = ConvBlock(channels, channels, kernel_size=3)

    def forward(self, encoder_feat: torch.Tensor, 
                temporal_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            encoder_feat: Features from encoder [B, C, H, W]
            temporal_feat: Features from temporal bottleneck [B, C, H, W]
        Returns:
            Fused features [B, C, H, W]
        """
        # Align temporal features
        temporal_aligned = self.align_conv(temporal_feat)
        
        # Compute gating weights
        concat_feat = torch.cat([encoder_feat, temporal_aligned], dim=1)
        gate_weight = self.gate(concat_feat)
        
        # Gated fusion
        fused_feat = gate_weight * encoder_feat + (1 - gate_weight) * temporal_aligned
        
        # Refine output
        output = self.refine(fused_feat)
        return output


class FeaturePyramidNetwork(nn.Module):
    """
    Feature Pyramid Network for multi-scale feature fusion
    Integrates encoder features with temporal bottleneck outputs
    """
    def __init__(self, 
                 in_channels: List[int] = [256, 256, 256, 256],
                 out_channels: int = 256,
                 use_temporal: bool = True,
                 use_ppm: bool = True):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_temporal = use_temporal
        self.use_ppm = use_ppm
        self.num_scales = len(in_channels)
        
        # Lateral connections to reduce channel dimensions
        self.lateral_convs = nn.ModuleList()
        for i, in_ch in enumerate(in_channels):
            self.lateral_convs.append(
                LateralConnection(in_ch, out_channels)
            )
        
        # Temporal fusion modules (if using temporal bottleneck)
        if self.use_temporal:
            self.temporal_fusion = nn.ModuleList()
            for i in range(self.num_scales):
                self.temporal_fusion.append(
                    TemporalFeatureFusion(out_channels)
                )
        
        # Feature fusion modules for FPN
        self.feature_fusion = nn.ModuleList()
        for i in range(self.num_scales - 1):
            self.feature_fusion.append(
                FeatureFusion(out_channels)
            )
        
        # Pyramid Pooling Module for the deepest features
        if self.use_ppm:
            self.ppm = PyramidPoolingModule(out_channels, out_channels)
        
        # Output refinement convolutions
        self.output_convs = nn.ModuleList()
        for i in range(self.num_scales):
            self.output_convs.append(
                nn.Sequential(
                    ConvBlock(out_channels, out_channels, kernel_size=3),
                    ConvBlock(out_channels, out_channels, kernel_size=3)
                )
            )
        
        # Additional context enhancement
        self.context_enhance = nn.ModuleList()
        for i in range(self.num_scales):
            self.context_enhance.append(
                nn.Sequential(
                    nn.Conv2d(out_channels, out_channels // 4, kernel_size=1),
                    nn.BatchNorm2d(out_channels // 4),
                    nn.GELU(),
                    nn.Conv2d(out_channels // 4, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.Sigmoid()
                )
            )

    def forward(self, 
                encoder_features: List[torch.Tensor],
                temporal_features: Optional[List[torch.Tensor]] = None) -> List[torch.Tensor]:
        """
        Forward pass through Feature Pyramid Network
        
        Args:
            encoder_features: List of encoder features [F1, F2, F3, F4]
                            Each has shape [B, C_i, H_i, W_i]
            temporal_features: Optional temporal bottleneck features
                             Same structure as encoder_features
        
        Returns:
            List of fused multi-scale features [HF1, HF2, HF3, HF4]
            All have consistent channel dimensions = out_channels
        """
        assert len(encoder_features) == self.num_scales
        
        # Step 1: Apply lateral connections to normalize channel dimensions
        lateral_features = []
        for i, (encoder_feat, lateral_conv) in enumerate(zip(encoder_features, self.lateral_convs)):
            lateral_feat = lateral_conv(encoder_feat)
            lateral_features.append(lateral_feat)
        
        # Step 2: Fuse with temporal features if available
        if self.use_temporal and temporal_features is not None:
            fused_features = []
            for i, (lateral_feat, temporal_feat, temp_fusion) in enumerate(
                zip(lateral_features, temporal_features, self.temporal_fusion)):
                fused_feat = temp_fusion(lateral_feat, temporal_feat)
                fused_features.append(fused_feat)
        else:
            fused_features = lateral_features
        
        # Step 3: Apply Pyramid Pooling Module to deepest features
        if self.use_ppm:
            fused_features[-1] = self.ppm(fused_features[-1])
        
        # Step 4: Top-down pathway with feature fusion
        enhanced_features = [None] * self.num_scales
        enhanced_features[-1] = fused_features[-1]  # Start with deepest features
        
        # Propagate from deep to shallow
        for i in range(self.num_scales - 2, -1, -1):
            # Fuse current level with upsampled deeper level
            enhanced_features[i] = self.feature_fusion[i](
                fused_features[i],          # High resolution current level
                enhanced_features[i + 1]    # Low resolution deeper level
            )
        
        # Step 5: Apply output refinement
        output_features = []
        for i, (feat, output_conv) in enumerate(zip(enhanced_features, self.output_convs)):
            refined_feat = output_conv(feat)
            
            # Context enhancement with attention
            context_weight = self.context_enhance[i](refined_feat)
            enhanced_feat = refined_feat * context_weight + refined_feat
            
            output_features.append(enhanced_feat)
        
        return output_features

    def get_output_channels(self) -> int:
        """Return the number of output channels"""
        return self.out_channels

    def get_feature_scales(self) -> List[int]:
        """Return the scale factors for each feature level"""
        return [4, 8, 16, 32]  # Standard FPN scales


# Lightweight version for memory-constrained scenarios
class LightweightFPN(nn.Module):
    """Simplified FPN with fewer parameters"""
    def __init__(self, 
                 in_channels: List[int] = [256, 256, 256, 256],
                 out_channels: int = 256):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Simple 1x1 convolutions for lateral connections
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_ch, out_channels, kernel_size=1)
            for in_ch in in_channels
        ])
        
        # Simple 3x3 convolutions for output refinement
        self.output_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            for _ in range(len(in_channels))
        ])

    def forward(self, encoder_features: List[torch.Tensor],
                temporal_features: Optional[List[torch.Tensor]] = None) -> List[torch.Tensor]:
        """Simplified forward pass"""
        
        # Apply lateral connections
        features = []
        for i, (feat, lateral_conv) in enumerate(zip(encoder_features, self.lateral_convs)):
            features.append(lateral_conv(feat))
        
        # Simple top-down fusion
        for i in range(len(features) - 2, -1, -1):
            H, W = features[i].shape[2], features[i].shape[3]
            upsampled = F.interpolate(features[i + 1], size=(H, W), 
                                    mode='bilinear', align_corners=False)
            features[i] = features[i] + upsampled
        
        # Apply output convolutions
        output_features = []
        for feat, output_conv in zip(features, self.output_convs):
            output_features.append(output_conv(feat))
        
        return output_features


# Example usage and testing
if __name__ == "__main__":
    # Test parameters
    B = 2
    in_channels = [256, 256, 256, 256]
    
    # Create dummy encoder features at different scales
    encoder_features = [
        torch.randn(B, 256, 96, 96),   # F1: 1/4 resolution
        torch.randn(B, 256, 48, 48),   # F2: 1/8 resolution
        torch.randn(B, 256, 24, 24),   # F3: 1/16 resolution
        torch.randn(B, 256, 12, 12),   # F4: 1/32 resolution
    ]
    
    # Create dummy temporal features (same structure)
    temporal_features = [
        torch.randn(B, 256, 96, 96),
        torch.randn(B, 256, 48, 48),
        torch.randn(B, 256, 24, 24),
        torch.randn(B, 256, 12, 12),
    ]
    
    print("Input feature shapes:")
    for i, feat in enumerate(encoder_features):
        print(f"Encoder F{i+1}: {feat.shape}")
        print(f"Temporal F{i+1}: {temporal_features[i].shape}")
    
    # Test full FPN
    fpn = FeaturePyramidNetwork(
        in_channels=in_channels,
        out_channels=256,
        use_temporal=True,
        use_ppm=True
    )
    
    output_features = fpn(encoder_features, temporal_features)
    
    print("\nFPN output shapes:")
    for i, feat in enumerate(output_features):
        print(f"HF{i+1}: {feat.shape}")
    
    # Test without temporal features
    output_no_temporal = fpn(encoder_features, None)
    print("\nFPN output (no temporal) shapes:")
    for i, feat in enumerate(output_no_temporal):
        print(f"HF{i+1}: {feat.shape}")
    
    # Test lightweight FPN
    fpn_lite = LightweightFPN(in_channels=in_channels, out_channels=256)
    output_lite = fpn_lite(encoder_features)
    
    print("\nLightweight FPN output shapes:")
    for i, feat in enumerate(output_lite):
        print(f"HF{i+1}: {feat.shape}")