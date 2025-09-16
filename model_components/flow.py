"""
Flow Head module (flow.py)
Learnable optical flow estimation for temporal warping in loss computation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List
import math


class ConvBlock(nn.Module):
    """Basic convolution block with normalization and activation"""
    def __init__(self, in_channels: int, out_channels: int, 
                 kernel_size: int = 3, stride: int = 1, padding: int = 1,
                 use_bn: bool = True, activation: str = 'leaky_relu'):
        super().__init__()
        
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)]
        
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
            
        if activation == 'gelu':
            layers.append(nn.GELU())
        elif activation == 'relu':
            layers.append(nn.ReLU(inplace=True))
        elif activation == 'leaky_relu':
            layers.append(nn.LeakyReLU(0.1, inplace=True))
        elif activation == 'elu':
            layers.append(nn.ELU(inplace=True))
        
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CorrelationLayer(nn.Module):
    """Correlation layer for matching features between frames"""
    def __init__(self, max_displacement: int = 4):
        super().__init__()
        self.max_displacement = max_displacement
        self.search_range = 2 * max_displacement + 1

    def forward(self, feat1: torch.Tensor, feat2: torch.Tensor) -> torch.Tensor:
        """
        Compute correlation between feat1 and feat2
        Args:
            feat1, feat2: [B, C, H, W] feature maps
        Returns:
            correlation: [B, search_range^2, H, W] correlation volume
        """
        B, C, H, W = feat1.shape
        
        # Pad feat2 for searching
        pad = self.max_displacement
        feat2_padded = F.pad(feat2, [pad, pad, pad, pad])
        
        correlation_list = []
        
        # Compute correlation for each displacement
        for dy in range(-self.max_displacement, self.max_displacement + 1):
            for dx in range(-self.max_displacement, self.max_displacement + 1):
                # Extract patch from feat2
                y1, y2 = pad + dy, pad + dy + H
                x1, x2 = pad + dx, pad + dx + W
                feat2_patch = feat2_padded[:, :, y1:y2, x1:x2]
                
                # Compute correlation
                correlation = torch.sum(feat1 * feat2_patch, dim=1, keepdim=True)
                correlation_list.append(correlation)
        
        # Stack all correlations
        correlation = torch.cat(correlation_list, dim=1)  # [B, search_range^2, H, W]
        
        return correlation


class FlowDecoder(nn.Module):
    """Flow decoder that estimates optical flow from correlation volume"""
    def __init__(self, correlation_channels: int, hidden_channels: int = 128):
        super().__init__()
        
        # Initial convolution on correlation
        self.conv1 = ConvBlock(correlation_channels, hidden_channels, kernel_size=3)
        
        # Feature extraction layers
        self.conv2 = ConvBlock(hidden_channels, hidden_channels, kernel_size=3)
        self.conv3 = ConvBlock(hidden_channels, hidden_channels // 2, kernel_size=3)
        
        # Flow prediction layers
        self.flow_conv = nn.Sequential(
            ConvBlock(hidden_channels // 2, 32, kernel_size=3),
            nn.Conv2d(32, 2, kernel_size=3, padding=1)  # 2 channels for (u, v)
        )

    def forward(self, correlation: torch.Tensor) -> torch.Tensor:
        """
        Args:
            correlation: [B, search_range^2, H, W] correlation volume
        Returns:
            flow: [B, 2, H, W] optical flow (u, v)
        """
        x = self.conv1(correlation)
        x = self.conv2(x)
        x = self.conv3(x)
        
        flow = self.flow_conv(x)
        return flow


class PWCNetFlowHead(nn.Module):
    """PWC-Net inspired flow estimation head"""
    def __init__(self, feature_channels: int = 256, 
                 hidden_channels: int = 128,
                 max_displacement: int = 4):
        super().__init__()
        
        self.max_displacement = max_displacement
        
        # Feature extraction for flow estimation
        self.feature_extractor = nn.Sequential(
            ConvBlock(feature_channels, hidden_channels, kernel_size=3),
            ConvBlock(hidden_channels, hidden_channels, kernel_size=3),
            ConvBlock(hidden_channels, hidden_channels // 2, kernel_size=3)
        )
        
        # Correlation layer
        self.correlation = CorrelationLayer(max_displacement)
        
        # Flow decoder
        correlation_channels = (2 * max_displacement + 1) ** 2
        self.flow_decoder = FlowDecoder(correlation_channels, hidden_channels)
        
        # Flow refinement layers
        flow_input_channels = 2 + hidden_channels // 2  # flow + features
        self.flow_refiner = nn.Sequential(
            ConvBlock(flow_input_channels, 64, kernel_size=3),
            ConvBlock(64, 32, kernel_size=3),
            nn.Conv2d(32, 2, kernel_size=3, padding=1)
        )

    def forward(self, feat_prev: torch.Tensor, feat_curr: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat_prev: [B, C, H, W] features from previous frame
            feat_curr: [B, C, H, W] features from current frame
        Returns:
            flow: [B, 2, H, W] optical flow from prev to curr
        """
        # Extract features for flow estimation
        feat_prev_flow = self.feature_extractor(feat_prev)
        feat_curr_flow = self.feature_extractor(feat_curr)
        
        # Compute correlation
        correlation = self.correlation(feat_prev_flow, feat_curr_flow)
        
        # Decode initial flow
        flow_coarse = self.flow_decoder(correlation)
        
        # Refine flow
        flow_input = torch.cat([flow_coarse, feat_curr_flow], dim=1)
        flow_residual = self.flow_refiner(flow_input)
        
        # Final flow
        flow = flow_coarse + flow_residual
        
        return flow


class LiteFlowHead(nn.Module):
    """Lightweight flow estimation using direct regression"""
    def __init__(self, feature_channels: int = 256, hidden_channels: int = 64):
        super().__init__()
        
        # Concatenate features from both frames
        input_channels = feature_channels * 2
        
        self.flow_estimator = nn.Sequential(
            ConvBlock(input_channels, hidden_channels, kernel_size=7, padding=3),
            ConvBlock(hidden_channels, hidden_channels, kernel_size=5, padding=2),
            ConvBlock(hidden_channels, hidden_channels // 2, kernel_size=3, padding=1),
            nn.Conv2d(hidden_channels // 2, 2, kernel_size=3, padding=1)
        )

    def forward(self, feat_prev: torch.Tensor, feat_curr: torch.Tensor) -> torch.Tensor:
        """Simple concatenation-based flow estimation"""
        # Concatenate features
        concat_feat = torch.cat([feat_prev, feat_curr], dim=1)
        
        # Estimate flow
        flow = self.flow_estimator(concat_feat)
        
        return flow


class MultiScaleFlowHead(nn.Module):
    """Multi-scale flow estimation with coarse-to-fine refinement"""
    def __init__(self, feature_channels: List[int] = [256, 256, 256, 256],
                 hidden_channels: int = 128):
        super().__init__()
        
        self.num_scales = len(feature_channels)
        
        # Flow heads for each scale (coarse to fine)
        self.flow_heads = nn.ModuleList()
        for i in range(self.num_scales):
            if i == 0:  # Coarsest scale - direct estimation
                self.flow_heads.append(
                    LiteFlowHead(feature_channels[-(i+1)], hidden_channels // (2**i))
                )
            else:  # Finer scales - with upsampled flow input
                input_ch = feature_channels[-(i+1)] * 2 + 2  # features + upsampled flow
                self.flow_heads.append(nn.Sequential(
                    ConvBlock(input_ch, hidden_channels // (2**i), kernel_size=3),
                    ConvBlock(hidden_channels // (2**i), hidden_channels // (2**(i+1)), kernel_size=3),
                    nn.Conv2d(hidden_channels // (2**(i+1)), 2, kernel_size=3, padding=1)
                ))

    def forward(self, feat_prev_list: List[torch.Tensor], 
                feat_curr_list: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Multi-scale flow estimation from coarse to fine
        Args:
            feat_prev_list: List of previous frame features [F4, F3, F2, F1] (coarse to fine)
            feat_curr_list: List of current frame features [F4, F3, F2, F1] (coarse to fine)
        Returns:
            flows: List of flow estimates at each scale
        """
        flows = []
        
        # Start from coarsest scale
        for i in range(self.num_scales):
            feat_prev = feat_prev_list[i]
            feat_curr = feat_curr_list[i]
            
            if i == 0:
                # Coarsest scale - direct estimation
                flow = self.flow_heads[i](feat_prev, feat_curr)
            else:
                # Finer scales - use upsampled previous flow
                H, W = feat_prev.shape[2], feat_prev.shape[3]
                flow_prev_upsampled = F.interpolate(flows[-1] * 2, size=(H, W), 
                                                   mode='bilinear', align_corners=False)
                
                # Concatenate features with upsampled flow
                flow_input = torch.cat([feat_prev, feat_curr, flow_prev_upsampled], dim=1)
                flow_residual = self.flow_heads[i](flow_input)
                
                # Add residual to upsampled flow
                flow = flow_prev_upsampled + flow_residual
            
            flows.append(flow)
        
        return flows


class FlowWarpLayer(nn.Module):
    """Warp tensor using optical flow"""
    
    def __init__(self):
        super().__init__()
        
    def forward(self, tensor: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """
        Warp tensor using optical flow
        Args:
            tensor: [B, C, H, W] tensor to warp
            flow: [B, 2, H, W] optical flow (u, v)
        Returns:
            warped_tensor: [B, C, H, W] warped tensor
        """
        B, C, H, W = tensor.shape
        
        # Create sampling grid
        grid_y, grid_x = torch.meshgrid(
            torch.arange(0, H, dtype=torch.float32, device=tensor.device),
            torch.arange(0, W, dtype=torch.float32, device=tensor.device),
            indexing='ij'
        )
        grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0)  # [1, 2, H, W]
        grid = grid.repeat(B, 1, 1, 1)  # [B, 2, H, W]
        
        # Add flow to create new sampling locations
        new_grid = grid + flow
        
        # Normalize to [-1, 1] for grid_sample
        new_grid[:, 0, :, :] = 2.0 * new_grid[:, 0, :, :] / (W - 1) - 1.0  # x
        new_grid[:, 1, :, :] = 2.0 * new_grid[:, 1, :, :] / (H - 1) - 1.0  # y
        
        # Permute to [B, H, W, 2] for grid_sample
        new_grid = new_grid.permute(0, 2, 3, 1)
        
        # Warp using bilinear interpolation
        warped_tensor = F.grid_sample(tensor, new_grid, mode='bilinear', 
                                    padding_mode='border', align_corners=True)
        
        return warped_tensor


class FlowHead(nn.Module):
    """
    Main Flow Head module for optical flow estimation
    Used for temporal loss computation via warping
    """
    
    def __init__(self, 
                 feature_channels: int = 256,
                 flow_type: str = 'lite',  # 'lite', 'pwc', 'multiscale'
                 hidden_channels: int = 128,
                 max_displacement: int = 4,
                 multiscale_channels: Optional[List[int]] = None):
        super().__init__()
        
        self.feature_channels = feature_channels
        self.flow_type = flow_type
        
        # Choose flow estimation method
        if flow_type == 'lite':
            self.flow_estimator = LiteFlowHead(feature_channels, hidden_channels)
        elif flow_type == 'pwc':
            self.flow_estimator = PWCNetFlowHead(feature_channels, hidden_channels, max_displacement)
        elif flow_type == 'multiscale':
            assert multiscale_channels is not None, "Need multiscale_channels for multiscale flow"
            self.flow_estimator = MultiScaleFlowHead(multiscale_channels, hidden_channels)
        else:
            raise ValueError(f"Unknown flow_type: {flow_type}")
        
        # Flow warping layer
        self.warp_layer = FlowWarpLayer()

    def forward(self, feat_prev: torch.Tensor, feat_curr: torch.Tensor) -> torch.Tensor:
        """
        Estimate optical flow between consecutive frames
        
        Args:
            feat_prev: Features from previous frame [B, C, H, W]
            feat_curr: Features from current frame [B, C, H, W]
            
        Returns:
            flow: Optical flow from prev to curr [B, 2, H, W]
        """
        if self.flow_type == 'multiscale':
            # For multiscale, input should be lists
            if not isinstance(feat_prev, list):
                feat_prev = [feat_prev]
            if not isinstance(feat_curr, list):
                feat_curr = [feat_curr]
            flows = self.flow_estimator(feat_prev, feat_curr)
            return flows[-1]  # Return finest scale flow
        else:
            return self.flow_estimator(feat_prev, feat_curr)

    def warp_tensor(self, tensor: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """
        Warp tensor using estimated flow
        
        Args:
            tensor: Tensor to warp [B, C, H, W]
            flow: Optical flow [B, 2, H, W]
            
        Returns:
            warped_tensor: Warped tensor [B, C, H, W]
        """
        return self.warp_layer(tensor, flow)

    def compute_flow_loss(self, flow: torch.Tensor, 
                         smoothness_weight: float = 0.1) -> torch.Tensor:
        """
        Compute flow regularization losses
        
        Args:
            flow: Predicted flow [B, 2, H, W]
            smoothness_weight: Weight for smoothness regularization
            
        Returns:
            flow_loss: Flow regularization loss
        """
        # Smoothness loss - encourage smooth flow fields
        flow_u, flow_v = flow[:, 0:1, :, :], flow[:, 1:2, :, :]
        
        # Compute gradients
        u_dx = torch.abs(flow_u[:, :, :, :-1] - flow_u[:, :, :, 1:])
        u_dy = torch.abs(flow_u[:, :, :-1, :] - flow_u[:, :, 1:, :])
        v_dx = torch.abs(flow_v[:, :, :, :-1] - flow_v[:, :, :, 1:])
        v_dy = torch.abs(flow_v[:, :, :-1, :] - flow_v[:, :, 1:, :])
        
        smoothness_loss = (u_dx.mean() + u_dy.mean() + v_dx.mean() + v_dy.mean()) / 4.0
        
        return smoothness_weight * smoothness_loss

    def compute_temporal_consistency_loss(self, 
                                        saliency_prev: torch.Tensor,
                                        saliency_curr: torch.Tensor,
                                        flow: torch.Tensor) -> torch.Tensor:
        """
        Compute temporal consistency loss using flow warping
        
        Args:
            saliency_prev: Previous saliency map [B, 1, H, W]
            saliency_curr: Current saliency map [B, 1, H, W]
            flow: Optical flow prev->curr [B, 2, H, W]
            
        Returns:
            temporal_loss: L1 loss between warped and current saliency
        """
        # Warp previous saliency to current frame
        warped_saliency = self.warp_tensor(saliency_prev, flow)
        
        # Compute L1 loss
        temporal_loss = F.l1_loss(warped_saliency, saliency_curr)
        
        return temporal_loss


class BackwardFlowHead(nn.Module):
    """Bidirectional flow estimation (forward and backward)"""
    
    def __init__(self, feature_channels: int = 256, hidden_channels: int = 128):
        super().__init__()
        
        # Forward flow (prev -> curr)
        self.forward_flow = LiteFlowHead(feature_channels, hidden_channels)
        
        # Backward flow (curr -> prev)
        self.backward_flow = LiteFlowHead(feature_channels, hidden_channels)
        
        # Flow warping
        self.warp_layer = FlowWarpLayer()

    def forward(self, feat_prev: torch.Tensor, feat_curr: torch.Tensor) -> dict:
        """
        Estimate bidirectional optical flow
        
        Returns:
            Dictionary containing:
            - 'forward_flow': Flow from prev to curr [B, 2, H, W]
            - 'backward_flow': Flow from curr to prev [B, 2, H, W]
        """
        forward_flow = self.forward_flow(feat_prev, feat_curr)
        backward_flow = self.backward_flow(feat_curr, feat_prev)
        
        return {
            'forward_flow': forward_flow,
            'backward_flow': backward_flow
        }

    def compute_consistency_loss(self, forward_flow: torch.Tensor, 
                                backward_flow: torch.Tensor) -> torch.Tensor:
        """
        Compute forward-backward consistency loss
        
        Args:
            forward_flow: Flow prev->curr [B, 2, H, W]
            backward_flow: Flow curr->prev [B, 2, H, W]
            
        Returns:
            consistency_loss: Bidirectional consistency loss
        """
        # Warp forward flow using backward flow
        warped_forward = self.warp_layer(forward_flow, backward_flow)
        
        # Warp backward flow using forward flow  
        warped_backward = self.warp_layer(backward_flow, forward_flow)
        
        # Consistency losses
        forward_consistency = F.l1_loss(warped_forward + backward_flow, 
                                       torch.zeros_like(forward_flow))
        backward_consistency = F.l1_loss(warped_backward + forward_flow,
                                        torch.zeros_like(backward_flow))
        
        return (forward_consistency + backward_consistency) / 2.0


class TemporalFlowHead(nn.Module):
    """Flow head that maintains temporal context across multiple frames"""
    
    def __init__(self, feature_channels: int = 256, 
                 hidden_channels: int = 128,
                 temporal_window: int = 3):
        super().__init__()
        
        self.temporal_window = temporal_window
        
        # Flow estimators for different temporal distances
        self.flow_estimators = nn.ModuleDict()
        for i in range(1, temporal_window + 1):
            self.flow_estimators[f'flow_{i}'] = LiteFlowHead(feature_channels, hidden_channels)
        
        # Temporal fusion weights
        self.fusion_weights = nn.Parameter(torch.ones(temporal_window) / temporal_window)
        
        # Flow warping
        self.warp_layer = FlowWarpLayer()

    def forward(self, feature_sequence: List[torch.Tensor]) -> dict:
        """
        Estimate flows between multiple temporal frames
        
        Args:
            feature_sequence: List of T frame features [B, C, H, W]
            
        Returns:
            Dictionary containing flows between different temporal distances
        """
        T = len(feature_sequence)
        flows = {}
        
        # Estimate flows for different temporal distances
        for dist in range(1, min(self.temporal_window + 1, T)):
            flow_list = []
            for t in range(T - dist):
                flow = self.flow_estimators[f'flow_{dist}'](
                    feature_sequence[t], feature_sequence[t + dist]
                )
                flow_list.append(flow)
            
            if flow_list:
                flows[f'flow_{dist}'] = flow_list
        
        return flows

    def compute_multi_temporal_loss(self, saliency_sequence: List[torch.Tensor],
                                   flow_dict: dict) -> torch.Tensor:
        """
        Compute temporal consistency across multiple frame distances
        """
        total_loss = 0.0
        num_losses = 0
        
        for dist_key, flow_list in flow_dict.items():
            dist = int(dist_key.split('_')[1])
            weight = self.fusion_weights[dist - 1]
            
            for i, flow in enumerate(flow_list):
                if i + dist < len(saliency_sequence):
                    warped_saliency = self.warp_layer(saliency_sequence[i], flow)
                    loss = F.l1_loss(warped_saliency, saliency_sequence[i + dist])
                    total_loss += weight * loss
                    num_losses += 1
        
        return total_loss / max(num_losses, 1)


# Example usage and testing
if __name__ == "__main__":
    # Test parameters
    B = 2
    C = 256
    H, W = 48, 48
    
    # Create dummy features
    feat_prev = torch.randn(B, C, H, W)
    feat_curr = torch.randn(B, C, H, W)
    
    print(f"Feature shapes: {feat_prev.shape}")
    
    # Test basic flow head (lite version)
    flow_head_lite = FlowHead(
        feature_channels=C,
        flow_type='lite',
        hidden_channels=64
    )
    
    flow = flow_head_lite(feat_prev, feat_curr)
    print(f"\nLite Flow Head:")
    print(f"Flow shape: {flow.shape}")
    print(f"Flow range: u=[{flow[:, 0].min():.3f}, {flow[:, 0].max():.3f}], v=[{flow[:, 1].min():.3f}, {flow[:, 1].max():.3f}]")
    
    # Test PWC-Net style flow head
    flow_head_pwc = FlowHead(
        feature_channels=C,
        flow_type='pwc',
        hidden_channels=64,
        max_displacement=4
    )
    
    flow_pwc = flow_head_pwc(feat_prev, feat_curr)
    print(f"\nPWC-Net Flow Head:")
    print(f"Flow shape: {flow_pwc.shape}")
    
    # Test multi-scale flow head
    feature_list_prev = [
        torch.randn(B, 256, H//4, W//4),  # F4
        torch.randn(B, 256, H//2, W//2),  # F3
        torch.randn(B, 256, H, W),        # F2
        torch.randn(B, 256, H*2, W*2)     # F1
    ]
    
    feature_list_curr = [
        torch.randn(B, 256, H//4, W//4),
        torch.randn(B, 256, H//2, W//2),
        torch.randn(B, 256, H, W),
        torch.randn(B, 256, H*2, W*2)
    ]
    
    flow_head_multi = FlowHead(
        flow_type='multiscale',
        multiscale_channels=[256, 256, 256, 256],
        hidden_channels=64
    )
    
    flow_multi = flow_head_multi(feature_list_prev, feature_list_curr)
    print(f"\nMulti-scale Flow Head:")
    print(f"Flow shape: {flow_multi.shape}")
    
    # Test flow warping
    saliency_prev = torch.sigmoid(torch.randn(B, 1, H, W))
    saliency_curr = torch.sigmoid(torch.randn(B, 1, H, W))
    
    warped_saliency = flow_head_lite.warp_tensor(saliency_prev, flow)
    print(f"\nFlow warping:")
    print(f"Warped saliency shape: {warped_saliency.shape}")
    
    # Test temporal consistency loss
    temporal_loss = flow_head_lite.compute_temporal_consistency_loss(
        saliency_prev, saliency_curr, flow
    )
    print(f"Temporal consistency loss: {temporal_loss.item():.4f}")
    
    # Test flow smoothness loss
    smoothness_loss = flow_head_lite.compute_flow_loss(flow, smoothness_weight=0.1)
    print(f"Flow smoothness loss: {smoothness_loss.item():.4f}")
    
    # Test bidirectional flow
    bidir_flow_head = BackwardFlowHead(feature_channels=C, hidden_channels=64)
    bidir_flows = bidir_flow_head(feat_prev, feat_curr)
    
    print(f"\nBidirectional Flow:")
    print(f"Forward flow shape: {bidir_flows['forward_flow'].shape}")
    print(f"Backward flow shape: {bidir_flows['backward_flow'].shape}")
    
    consistency_loss = bidir_flow_head.compute_consistency_loss(
        bidir_flows['forward_flow'], bidir_flows['backward_flow']
    )
    print(f"Bidirectional consistency loss: {consistency_loss.item():.4f}")
    
    # Test temporal flow head
    temporal_flow_head = TemporalFlowHead(
        feature_channels=C,
        hidden_channels=32,
        temporal_window=3
    )
    
    feature_sequence = [torch.randn(B, C, H, W) for _ in range(5)]
    temporal_flows = temporal_flow_head(feature_sequence)
    
    print(f"\nTemporal Flow Head:")
    for key, flow_list in temporal_flows.items():
        print(f"{key}: {len(flow_list)} flows, each shape {flow_list[0].shape}")
    
    # Test multi-temporal loss
    saliency_sequence = [torch.sigmoid(torch.randn(B, 1, H, W)) for _ in range(5)]
    multi_temporal_loss = temporal_flow_head.compute_multi_temporal_loss(
        saliency_sequence, temporal_flows
    )
    print(f"Multi-temporal loss: {multi_temporal_loss.item():.4f}")
    
    print(f"\nFlow Head parameters:")
    print(f"Lite: {sum(p.numel() for p in flow_head_lite.parameters()) / 1e6:.2f}M")
    print(f"PWC-Net: {sum(p.numel() for p in flow_head_pwc.parameters()) / 1e6:.2f}M")
    print(f"Multi-scale: {sum(p.numel() for p in flow_head_multi.parameters()) / 1e6:.2f}M")