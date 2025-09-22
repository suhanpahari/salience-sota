"""
Decoder module (dec.py)
U-Net style decoder with skip connections for saliency map generation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


class ConvBlock(nn.Module):
    """Basic convolution block with normalization and activation"""
    def __init__(self, in_channels: int, out_channels: int, 
                 kernel_size: int = 3, stride: int = 1, padding: int = 1,
                 use_bn: bool = True, activation: str = 'gelu', dropout: float = 0.0):
        super().__init__()
        
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding))
        
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
            
        if activation == 'gelu':
            layers.append(nn.GELU())
        elif activation == 'relu':
            layers.append(nn.ReLU(inplace=True))
        elif activation == 'leaky_relu':
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        elif activation == 'swish':
            layers.append(nn.SiLU())
            
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DoubleConv(nn.Module):
    """Double convolution block used in U-Net"""
    def __init__(self, in_channels: int, out_channels: int, 
                 mid_channels: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        
        if mid_channels is None:
            mid_channels = out_channels
            
        self.double_conv = nn.Sequential(
            ConvBlock(in_channels, mid_channels, dropout=dropout),
            ConvBlock(mid_channels, out_channels, dropout=dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class UpBlock(nn.Module):
    """Upsampling block with skip connection"""
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int,
                 upsample_mode: str = 'bilinear', dropout: float = 0.0):
        super().__init__()
        
        self.upsample_mode = upsample_mode
        
        if upsample_mode == 'transpose':
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, 
                                       kernel_size=2, stride=2)
            conv_in_channels = in_channels // 2 + skip_channels
        else:
            self.up = None
            conv_in_channels = in_channels + skip_channels
            
        self.conv = DoubleConv(conv_in_channels, out_channels, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor from deeper layer
            skip: Skip connection tensor from encoder
        """
        if self.up is not None:
            x = self.up(x)
        else:
            x = F.interpolate(x, scale_factor=2, mode=self.upsample_mode, align_corners=False)
            
        if skip is not None:
            # Ensure spatial dimensions match
            if x.shape[2:] != skip.shape[2:]:
                skip = F.interpolate(skip, size=x.shape[2:], mode='bilinear', align_corners=False)
            x = torch.cat([skip, x], dim=1)
            
        return self.conv(x)


class AttentionGate(nn.Module):
    """Attention gate for skip connections"""
    def __init__(self, gate_channels: int, skip_channels: int, inter_channels: int):
        super().__init__()
        
        self.W_g = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, kernel_size=1, padding=0, bias=True),
            nn.BatchNorm2d(inter_channels)
        )
        
        self.W_x = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, kernel_size=1, padding=0, bias=True),
            nn.BatchNorm2d(inter_channels)
        )
        
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            gate: Gating signal from deeper layer
            skip: Skip connection from encoder
        """
        # Ensure spatial dimensions match
        if gate.shape[2:] != skip.shape[2:]:
            gate = F.interpolate(gate, size=skip.shape[2:], mode='bilinear', align_corners=False)
            
        g1 = self.W_g(gate)
        x1 = self.W_x(skip)
        
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        
        return skip * psi


class SpatialAttention(nn.Module):
    """Spatial attention module"""
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        return self.sigmoid(out)


class ChannelAttention(nn.Module):
    """Channel attention module"""
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False)
        )
        
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class CBAM(nn.Module):
    """Convolutional Block Attention Module"""
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(in_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


class ASPPModule(nn.Module):
    """Atrous Spatial Pyramid Pooling module"""
    def __init__(self, in_channels: int, out_channels: int, 
                 atrous_rates: List[int] = [1, 6, 12, 18]):
        super().__init__()
        
        modules = []
        
        num_groups = 32 # Define the number of groups for GroupNorm

        # 1x1 conv
        modules.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups, out_channels), # Corrected
            nn.GELU()
        ))
        
        # Atrous convolutions
        for rate in atrous_rates[1:]:
            modules.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                         padding=rate, dilation=rate, bias=False),
                nn.GroupNorm(num_groups, out_channels), # Corrected
                nn.GELU()
            ))
        
        # Global average pooling
        modules.append(nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups, out_channels), # Corrected
            nn.GELU()
        ))
        
        self.convs = nn.ModuleList(modules)
        
        # Final projection
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * len(modules), out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups, out_channels), # Corrected
            nn.GELU(),
            nn.Dropout2d(0.1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[2], x.shape[3]
        
        res = []
        for conv in self.convs:
            feat = conv(x)
            if feat.shape[2:] != (H, W):
                feat = F.interpolate(feat, size=(H, W), mode='bilinear', align_corners=False)
            res.append(feat)
        
        res = torch.cat(res, dim=1)
        return self.project(res)


class DecoderHead(nn.Module):
    """Final decoder head for saliency prediction"""
    def __init__(self, in_channels: int, num_classes: int = 1, 
                 intermediate_channels: int = 64):
        super().__init__()
        
        # Progressive channel reduction
        self.conv1 = ConvBlock(in_channels, intermediate_channels * 2)
        self.conv2 = ConvBlock(intermediate_channels * 2, intermediate_channels)
        
        # Final prediction layer
        self.classifier = nn.Conv2d(intermediate_channels, num_classes, kernel_size=1)
        
        # Optional deep supervision outputs
        self.aux_classifier1 = nn.Conv2d(intermediate_channels * 2, num_classes, kernel_size=1)
        self.aux_classifier2 = nn.Conv2d(intermediate_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor, 
                return_aux: bool = False) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            x: Input features [B, C, H, W]
            return_aux: Whether to return auxiliary outputs for deep supervision
        """
        aux_outputs = []
        
        x = self.conv1(x)
        if return_aux:
            aux_outputs.append(self.aux_classifier1(x))
            
        x = self.conv2(x)
        if return_aux:
            aux_outputs.append(self.aux_classifier2(x))
        
        main_output = self.classifier(x)
        
        return main_output, aux_outputs


class Decoder(nn.Module):
    """
    U-Net style decoder for saliency map generation
    Takes FPN features and progressively upsamples to generate final saliency map
    """
    
    def __init__(self, 
                 feature_channels: List[int] = [256, 256, 256, 256],
                 decoder_channels: List[int] = [256, 128, 64, 32],
                 num_classes: int = 1,
                 upsample_mode: str = 'bilinear',
                 use_attention: bool = True,
                 use_aspp: bool = True,
                 dropout: float = 0.1):
        super().__init__()
        
        self.feature_channels = feature_channels
        self.decoder_channels = decoder_channels
        self.num_classes = num_classes
        self.use_attention = use_attention
        self.use_aspp = use_aspp
        
        # Ensure we have 4 feature levels
        assert len(feature_channels) == 4, "Decoder expects 4 feature levels"
        assert len(decoder_channels) == 4, "Need 4 decoder channel specifications"
        
        # ASPP module for the deepest features (F4)
        if self.use_aspp:
            self.aspp = ASPPModule(feature_channels[3], feature_channels[3])
        
        # Attention gates for skip connections
        if self.use_attention:
            self.attention_gates = nn.ModuleList([
                AttentionGate(feature_channels[3], feature_channels[2], decoder_channels[2]),  # F4->F3
                AttentionGate(decoder_channels[2], feature_channels[1], decoder_channels[1]),  # F3->F2
                AttentionGate(decoder_channels[1], feature_channels[0], decoder_channels[0])   # F2->F1
            ])
        
        # Decoder blocks
        self.up1 = UpBlock(feature_channels[3], feature_channels[2], 
                          decoder_channels[2], upsample_mode, dropout)  # F4 + F3
        self.up2 = UpBlock(decoder_channels[2], feature_channels[1], 
                          decoder_channels[1], upsample_mode, dropout)  # F3 + F2
        self.up3 = UpBlock(decoder_channels[1], feature_channels[0], 
                          decoder_channels[0], upsample_mode, dropout)  # F2 + F1
        
        # Final upsampling to original resolution
        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(decoder_channels[0], decoder_channels[0] // 2, 
                             kernel_size=2, stride=2),
            ConvBlock(decoder_channels[0] // 2, decoder_channels[0] // 2),
            nn.ConvTranspose2d(decoder_channels[0] // 2, decoder_channels[0] // 4, 
                             kernel_size=2, stride=2),
            ConvBlock(decoder_channels[0] // 4, decoder_channels[0] // 4)
        )
        
        # CBAM attention for final features
        if self.use_attention:
            self.final_attention = CBAM(decoder_channels[0] // 4)
        
        # Decoder head for final prediction
        self.decoder_head = DecoderHead(decoder_channels[0] // 4, num_classes)
        
        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize decoder weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, features: List[torch.Tensor], 
                target_size: Optional[Tuple[int, int]] = None,
                return_aux: bool = False) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass through decoder
        
        Args:
            features: List of FPN features [HF1, HF2, HF3, HF4]
                     HF1: 1/4 resolution, HF2: 1/8, HF3: 1/16, HF4: 1/32
            target_size: Optional target size (H, W) for final output
            return_aux: Whether to return auxiliary outputs for deep supervision
            
        Returns:
            saliency_map: Final saliency map [B, num_classes, H, W]
            aux_outputs: List of auxiliary outputs for deep supervision
        """
        assert len(features) == 4, f"Expected 4 features, got {len(features)}"
        
        hf1, hf2, hf3, hf4 = features
        
        # Apply ASPP to deepest features
        if self.use_aspp:
            hf4 = self.aspp(hf4)
        
        # Decoder pathway with skip connections and attention
        # Stage 1: F4 + F3 -> decoder_channels[2]
        if self.use_attention:
            hf3_att = self.attention_gates[0](hf4, hf3)
            x = self.up1(hf4, hf3_att)
        else:
            x = self.up1(hf4, hf3)
        
        # Stage 2: prev + F2 -> decoder_channels[1]  
        if self.use_attention:
            hf2_att = self.attention_gates[1](x, hf2)
            x = self.up2(x, hf2_att)
        else:
            x = self.up2(x, hf2)
        
        # Stage 3: prev + F1 -> decoder_channels[0]
        if self.use_attention:
            hf1_att = self.attention_gates[2](x, hf1)
            x = self.up3(x, hf1_att)
        else:
            x = self.up3(x, hf1)
        
        # Final upsampling to original resolution (1/4 -> 1/1)
        x = self.final_up(x)
        
        # Apply final attention
        if self.use_attention:
            x = self.final_attention(x)
        
        # Generate final prediction
        saliency_logits, aux_outputs = self.decoder_head(x, return_aux)
        
        # Resize to target size if specified
        if target_size is not None:
            saliency_logits = F.interpolate(
                saliency_logits, size=target_size, mode='bilinear', align_corners=False
            )
            if return_aux:
                aux_outputs = [
                    F.interpolate(aux, size=target_size, mode='bilinear', align_corners=False)
                    for aux in aux_outputs
                ]
        
        return saliency_logits, aux_outputs


class LightweightDecoder(nn.Module):
    """Lightweight decoder with fewer parameters"""
    def __init__(self, 
                 feature_channels: List[int] = [256, 256, 256, 256],
                 num_classes: int = 1):
        super().__init__()
        
        # Simple upsampling layers
        self.up1 = nn.ConvTranspose2d(feature_channels[3], 128, kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose2d(128 + feature_channels[2], 64, kernel_size=2, stride=2)
        self.up3 = nn.ConvTranspose2d(64 + feature_channels[1], 32, kernel_size=2, stride=2)
        self.up4 = nn.ConvTranspose2d(32 + feature_channels[0], 16, kernel_size=2, stride=2)
        
        # Final classifier
        self.classifier = nn.Conv2d(16, num_classes, kernel_size=1)

    def forward(self, features: List[torch.Tensor], 
                target_size: Optional[Tuple[int, int]] = None,
                return_aux: bool = False) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Simplified forward pass"""
        
        hf1, hf2, hf3, hf4 = features
        
        # Progressive upsampling with skip connections
        x = self.up1(hf4)  # F4 upsampled
        x = torch.cat([x, hf3], dim=1)  # Concat with F3
        
        x = self.up2(x)
        x = torch.cat([x, hf2], dim=1)  # Concat with F2
        
        x = self.up3(x)
        x = torch.cat([x, hf1], dim=1)  # Concat with F1
        
        x = self.up4(x)  # Final upsampling
        
        saliency_logits = self.classifier(x)
        
        if target_size is not None:
            saliency_logits = F.interpolate(
                saliency_logits, size=target_size, mode='bilinear', align_corners=False
            )
        
        return saliency_logits, []


# Example usage and testing
if __name__ == "__main__":
    # Test parameters
    B = 2
    H, W = 384, 384  # Input image size
    
    # Create dummy FPN features at different scales
    fpn_features = [
        torch.randn(B, 256, H//4, W//4),    # HF1: 1/4 resolution (96x96)
        torch.randn(B, 256, H//8, W//8),    # HF2: 1/8 resolution (48x48)
        torch.randn(B, 256, H//16, W//16),  # HF3: 1/16 resolution (24x24)
        torch.randn(B, 256, H//32, W//32),  # HF4: 1/32 resolution (12x12)
    ]
    
    print("Input FPN feature shapes:")
    for i, feat in enumerate(fpn_features):
        print(f"HF{i+1}: {feat.shape}")
    
    # Test full decoder
    decoder = Decoder(
        feature_channels=[256, 256, 256, 256],
        decoder_channels=[256, 128, 64, 32],
        num_classes=1,
        use_attention=True,
        use_aspp=True
    )
    
    saliency_logits, aux_outputs = decoder(fpn_features, target_size=(H, W), return_aux=True)
    
    print(f"\nDecoder output shape: {saliency_logits.shape}")
    print(f"Auxiliary outputs: {len(aux_outputs)}")
    for i, aux in enumerate(aux_outputs):
        print(f"Aux {i+1}: {aux.shape}")
    
    # Test lightweight decoder
    decoder_lite = LightweightDecoder(
        feature_channels=[256, 256, 256, 256],
        num_classes=1
    )
    
    saliency_lite, _ = decoder_lite(fpn_features, target_size=(H, W))
    print(f"\nLightweight decoder output: {saliency_lite.shape}")
    
    print(f"\nFull decoder parameters: {sum(p.numel() for p in decoder.parameters()) / 1e6:.1f}M")
    print(f"Lightweight decoder parameters: {sum(p.numel() for p in decoder_lite.parameters()) / 1e6:.1f}M")
    
    # Test with sigmoid activation
    saliency_prob = torch.sigmoid(saliency_logits)
    print(f"\nSaliency probability range: [{saliency_prob.min().item():.3f}, {saliency_prob.max().item():.3f}]")