"""
Refinement Module (refine.py)
Iterative gated refinement for saliency map enhancement
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple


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


class AttentionGate(nn.Module):
    """Attention gate for focusing on important regions"""
    def __init__(self, in_channels: int, hidden_channels: int = 64):
        super().__init__()
        
        self.attention = nn.Sequential(
            ConvBlock(in_channels, hidden_channels, kernel_size=1, padding=0),
            ConvBlock(hidden_channels, hidden_channels // 2, kernel_size=3),
            nn.Conv2d(hidden_channels // 2, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features [B, C, H, W]
        Returns:
            attention_weight: Attention map [B, 1, H, W]
        """
        return self.attention(x)


class SpatialAttention(nn.Module):
    """Spatial attention mechanism"""
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, 
                             padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_pool, max_pool], dim=1)
        attention = self.conv(concat)
        return self.sigmoid(attention)


class ChannelAttention(nn.Module):
    """Channel attention mechanism"""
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
        self.spatial_attention = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


class GatedConvBlock(nn.Module):
    """Gated convolution block with learnable gating mechanism"""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        
        padding = kernel_size // 2
        
        # Feature convolution
        self.feature_conv = ConvBlock(in_channels, out_channels, 
                                    kernel_size, padding=padding)
        
        # Gate convolution
        self.gate_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_conv(x)
        gates = self.gate_conv(x)
        return features * gates


class EdgeAwareConv(nn.Module):
    """Edge-aware convolution for better boundary refinement"""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        
        # Standard convolution
        self.conv = ConvBlock(in_channels, out_channels)
        
        # Edge detection kernels
        self.register_buffer('sobel_x', torch.tensor([
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
        ], dtype=torch.float32).unsqueeze(0))
        
        self.register_buffer('sobel_y', torch.tensor([
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
        ], dtype=torch.float32).unsqueeze(0))
        
        # Edge feature processing
        self.edge_conv = ConvBlock(2, out_channels // 4)
        
        # Feature fusion
        self.fusion = ConvBlock(out_channels + out_channels // 4, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Standard features
        std_features = self.conv(x)
        
        # Edge features (apply to first channel if multi-channel)
        if x.shape[1] > 1:
            edge_input = torch.mean(x, dim=1, keepdim=True)
        else:
            edge_input = x
            
        edge_x = F.conv2d(edge_input, self.sobel_x, padding=1)
        edge_y = F.conv2d(edge_input, self.sobel_y, padding=1)
        edge_features = torch.cat([edge_x, edge_y], dim=1)
        edge_features = self.edge_conv(edge_features)
        
        # Fuse features
        combined = torch.cat([std_features, edge_features], dim=1)
        output = self.fusion(combined)
        
        return output


class RefinementStep(nn.Module):
    """Single refinement step with gated update mechanism"""
    
    def __init__(self, 
                 image_channels: int = 3,
                 saliency_channels: int = 1,
                 uncertainty_channels: int = 1,
                 hidden_channels: int = 64,
                 use_attention: bool = True,
                 use_edge_aware: bool = True):
        super().__init__()
        
        self.use_attention = use_attention
        self.use_edge_aware = use_edge_aware
        
        # Input channels: image + saliency + uncertainty
        input_channels = image_channels + saliency_channels + uncertainty_channels
        
        # Feature encoder
        if use_edge_aware:
            self.encoder = nn.Sequential(
                EdgeAwareConv(input_channels, hidden_channels),
                EdgeAwareConv(hidden_channels, hidden_channels),
            )
        else:
            self.encoder = nn.Sequential(
                ConvBlock(input_channels, hidden_channels),
                ConvBlock(hidden_channels, hidden_channels),
            )
        
        # Attention mechanism
        if use_attention:
            self.attention = CBAM(hidden_channels)
        
        # Gated convolution layers
        self.gated_conv1 = GatedConvBlock(hidden_channels, hidden_channels)
        self.gated_conv2 = GatedConvBlock(hidden_channels, hidden_channels // 2)
        
        # Gate prediction for refinement
        self.gate_predictor = nn.Sequential(
            ConvBlock(input_channels, hidden_channels // 2),
            ConvBlock(hidden_channels // 2, hidden_channels // 4),
            nn.Conv2d(hidden_channels // 4, 1, kernel_size=1),
            nn.Sigmoid()  # Gate values in [0, 1]
        )
        
        # Saliency update predictor
        self.saliency_predictor = nn.Sequential(
            ConvBlock(hidden_channels // 2, hidden_channels // 4),
            nn.Conv2d(hidden_channels // 4, saliency_channels, kernel_size=1)
        )

    def forward(self, 
                image: torch.Tensor,
                saliency_prev: torch.Tensor,
                uncertainty: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Single refinement step
        
        Args:
            image: Original image [B, 3, H, W]
            saliency_prev: Previous saliency map [B, 1, H, W]
            uncertainty: Uncertainty map [B, 1, H, W]
            
        Returns:
            saliency_new: Updated saliency map [B, 1, H, W]
            gate: Update gate [B, 1, H, W]
        """
        # Ensure spatial dimensions match
        H, W = image.shape[2], image.shape[3]
        if saliency_prev.shape[2:] != (H, W):
            saliency_prev = F.interpolate(saliency_prev, size=(H, W), 
                                        mode='bilinear', align_corners=False)
        if uncertainty.shape[2:] != (H, W):
            uncertainty = F.interpolate(uncertainty, size=(H, W), 
                                      mode='bilinear', align_corners=False)
        
        # Concatenate inputs
        concat_input = torch.cat([image, saliency_prev, uncertainty], dim=1)
        
        # Extract features
        features = self.encoder(concat_input)
        
        # Apply attention
        if self.use_attention:
            features = self.attention(features)
        
        # Gated convolutions
        features = self.gated_conv1(features)
        features = self.gated_conv2(features)
        
        # Predict gate and saliency update
        gate = self.gate_predictor(concat_input)
        saliency_update = self.saliency_predictor(features)
        
        # Apply gated update: S_k = (1 - g) * S_{k-1} + g * σ(saliency_update)
        saliency_update = torch.sigmoid(saliency_update)
        saliency_new = (1 - gate) * saliency_prev + gate * saliency_update
        
        return saliency_new, gate


class MultiScaleRefinement(nn.Module):
    """Multi-scale refinement with pyramid processing"""
    
    def __init__(self,
                 image_channels: int = 3,
                 hidden_channels: int = 64,
                 num_scales: int = 3):
        super().__init__()
        
        self.num_scales = num_scales
        
        # Refinement modules for each scale
        self.refiners = nn.ModuleList()
        for i in range(num_scales):
            scale_hidden = hidden_channels // (2 ** i)
            self.refiners.append(
                RefinementStep(
                    image_channels=image_channels,
                    hidden_channels=max(scale_hidden, 16),
                    use_attention=True,
                    use_edge_aware=True
                )
            )
        
        # Scale fusion
        self.fusion_conv = ConvBlock(num_scales, 1)

    def forward(self,
                image: torch.Tensor,
                saliency: torch.Tensor,
                uncertainty: torch.Tensor) -> torch.Tensor:
        """
        Multi-scale refinement
        
        Args:
            image: Original image [B, 3, H, W]
            saliency: Initial saliency [B, 1, H, W]  
            uncertainty: Uncertainty map [B, 1, H, W]
            
        Returns:
            refined_saliency: Multi-scale refined saliency [B, 1, H, W]
        """
        H, W = image.shape[2], image.shape[3]
        scale_outputs = []
        
        # Process at different scales
        for i, refiner in enumerate(self.refiners):
            scale_factor = 1.0 / (2 ** i)
            scale_h, scale_w = int(H * scale_factor), int(W * scale_factor)
            
            # Downsample inputs
            image_scaled = F.interpolate(image, size=(scale_h, scale_w), 
                                       mode='bilinear', align_corners=False)
            saliency_scaled = F.interpolate(saliency, size=(scale_h, scale_w),
                                          mode='bilinear', align_corners=False)
            uncertainty_scaled = F.interpolate(uncertainty, size=(scale_h, scale_w),
                                             mode='bilinear', align_corners=False)
            
            # Refine at this scale
            refined_scaled, _ = refiner(image_scaled, saliency_scaled, uncertainty_scaled)
            
            # Upsample back to original size
            refined_upsampled = F.interpolate(refined_scaled, size=(H, W),
                                            mode='bilinear', align_corners=False)
            scale_outputs.append(refined_upsampled)
        
        # Fuse multi-scale outputs
        multi_scale = torch.cat(scale_outputs, dim=1)
        refined_saliency = self.fusion_conv(multi_scale)
        
        return torch.sigmoid(refined_saliency)


class RefinementModule(nn.Module):
    """
    Iterative gated refinement module
    Applies K refinement steps with gated updates
    """
    
    def __init__(self,
                 num_steps: int = 3,
                 image_channels: int = 3,
                 saliency_channels: int = 1,
                 uncertainty_channels: int = 1,
                 hidden_channels: int = 64,
                 use_shared_weights: bool = False,
                 use_multiscale: bool = False,
                 use_attention: bool = True):
        super().__init__()
        
        self.num_steps = num_steps
        self.use_shared_weights = use_shared_weights
        self.use_multiscale = use_multiscale
        
        if use_multiscale:
            # Multi-scale refinement
            self.refiner = MultiScaleRefinement(
                image_channels=image_channels,
                hidden_channels=hidden_channels
            )
        elif use_shared_weights:
            # Single refinement step shared across iterations
            self.refiner = RefinementStep(
                image_channels=image_channels,
                saliency_channels=saliency_channels,
                uncertainty_channels=uncertainty_channels,
                hidden_channels=hidden_channels,
                use_attention=use_attention
            )
        else:
            # Separate refinement steps for each iteration
            self.refiners = nn.ModuleList([
                RefinementStep(
                    image_channels=image_channels,
                    saliency_channels=saliency_channels,
                    uncertainty_channels=uncertainty_channels,
                    hidden_channels=hidden_channels,
                    use_attention=use_attention
                ) for _ in range(num_steps)
            ])

    def forward(self,
                image: torch.Tensor,
                saliency_initial: torch.Tensor,
                uncertainty: torch.Tensor,
                return_intermediate: bool = False) -> dict:
        """
        Iterative refinement process
        
        Args:
            image: Original image [B, 3, H, W]
            saliency_initial: Initial saliency prediction S_0 [B, 1, H, W]
            uncertainty: Uncertainty map [B, 1, H, W]
            return_intermediate: Whether to return intermediate results
            
        Returns:
            Dictionary containing:
            - 'final_saliency': Final refined saliency S_K [B, 1, H, W]
            - 'intermediate_saliencies': List of intermediate saliencies (if requested)
            - 'gates': List of update gates for each step
            - 'refinement_maps': List of refinement updates
        """
        saliency = saliency_initial
        intermediate_saliencies = [saliency_initial]
        gates = []
        refinement_maps = []
        
        for step in range(self.num_steps):
            if self.use_multiscale:
                # Multi-scale refinement (no gates returned in this case)
                saliency = self.refiner(image, saliency, uncertainty)
                gate = torch.ones_like(saliency)  # Dummy gate
                refinement_map = saliency - intermediate_saliencies[-1]
                
            elif self.use_shared_weights:
                # Shared weights across steps
                saliency, gate = self.refiner(image, saliency, uncertainty)
                refinement_map = saliency - intermediate_saliencies[-1]
                
            else:
                # Separate weights for each step
                saliency, gate = self.refiners[step](image, saliency, uncertainty)
                refinement_map = saliency - intermediate_saliencies[-1]
            
            # Store intermediate results
            if return_intermediate:
                intermediate_saliencies.append(saliency.clone())
            gates.append(gate)
            refinement_maps.append(refinement_map)
        
        results = {
            'final_saliency': saliency,
            'gates': gates,
            'refinement_maps': refinement_maps
        }
        
        if return_intermediate:
            results['intermediate_saliencies'] = intermediate_saliencies
            
        return results

    def compute_refinement_loss(self,
                               refinement_maps: List[torch.Tensor],
                               gates: List[torch.Tensor],
                               target_changes: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        """
        Compute loss on refinement process
        
        Args:
            refinement_maps: List of refinement updates for each step
            gates: List of update gates for each step
            target_changes: Optional target changes for supervision
            
        Returns:
            refinement_loss: Loss encouraging meaningful refinements
        """
        total_loss = 0.0
        
        for step, (refinement, gate) in enumerate(zip(refinement_maps, gates)):
            # Encourage meaningful updates where gate is high
            meaningful_update_loss = -torch.log(gate + 1e-8) * torch.abs(refinement)
            total_loss += meaningful_update_loss.mean()
            
            # Regularize gate to not be too extreme
            gate_entropy = -gate * torch.log(gate + 1e-8) - (1 - gate) * torch.log(1 - gate + 1e-8)
            total_loss += 0.01 * (-gate_entropy.mean())  # Maximize entropy
            
            # If target changes provided, supervise refinements
            if target_changes is not None and step < len(target_changes):
                target_loss = F.mse_loss(refinement, target_changes[step])
                total_loss += target_loss
        
        return total_loss / len(refinement_maps)


class AdaptiveRefinementModule(nn.Module):
    """Adaptive refinement that decides when to stop refining"""
    
    def __init__(self,
                 max_steps: int = 5,
                 image_channels: int = 3,
                 hidden_channels: int = 64,
                 convergence_threshold: float = 0.01):
        super().__init__()
        
        self.max_steps = max_steps
        self.convergence_threshold = convergence_threshold
        
        # Shared refinement step
        self.refiner = RefinementStep(
            image_channels=image_channels,
            hidden_channels=hidden_channels,
            use_attention=True
        )
        
        # Convergence predictor
        self.convergence_predictor = nn.Sequential(
            ConvBlock(image_channels + 2, hidden_channels // 4),  # image + saliency + uncertainty
            ConvBlock(hidden_channels // 4, 16),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self,
                image: torch.Tensor,
                saliency_initial: torch.Tensor,
                uncertainty: torch.Tensor) -> dict:
        """Adaptive refinement with early stopping"""
        
        saliency = saliency_initial
        convergence_scores = []
        steps_taken = 0
        
        for step in range(self.max_steps):
            # Predict convergence
            conv_input = torch.cat([image, saliency, uncertainty], dim=1)
            convergence_score = self.convergence_predictor(conv_input)
            convergence_scores.append(convergence_score)
            
            # Check for convergence
            if step > 0 and convergence_score.mean() > (1 - self.convergence_threshold):
                break
            
            # Apply refinement
            saliency_new, gate = self.refiner(image, saliency, uncertainty)
            
            # Check for minimal change
            change = torch.abs(saliency_new - saliency).mean()
            if change < self.convergence_threshold:
                break
                
            saliency = saliency_new
            steps_taken = step + 1
        
        return {
            'final_saliency': saliency,
            'steps_taken': steps_taken,
            'convergence_scores': convergence_scores
        }


class TemporalRefinementModule(nn.Module):
    """Refinement module with temporal consistency"""
    
    def __init__(self,
                 num_steps: int = 3,
                 image_channels: int = 3,
                 hidden_channels: int = 64,
                 temporal_weight: float = 0.3):
        super().__init__()
        
        self.num_steps = num_steps
        self.temporal_weight = temporal_weight
        
        # Spatial refinement
        self.spatial_refiner = RefinementStep(
            image_channels=image_channels + 1,  # +1 for previous saliency
            hidden_channels=hidden_channels,
            use_attention=True
        )
        
        # Temporal consistency module
        self.temporal_conv = nn.Sequential(
            nn.Conv2d(2, hidden_channels // 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels // 4),
            nn.GELU(),
            nn.Conv2d(hidden_channels // 4, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self,
                image: torch.Tensor,
                saliency_initial: torch.Tensor,
                uncertainty: torch.Tensor,
                saliency_prev: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Temporal-aware refinement
        
        Args:
            image: Current frame [B, 3, H, W]
            saliency_initial: Initial saliency [B, 1, H, W]
            uncertainty: Uncertainty map [B, 1, H, W]
            saliency_prev: Previous frame saliency [B, 1, H, W]
        """
        saliency = saliency_initial
        
        for step in range(self.num_steps):
            if saliency_prev is not None:
                # Include temporal information
                H, W = image.shape[2], image.shape[3]
                if saliency_prev.shape[2:] != (H, W):
                    saliency_prev_resized = F.interpolate(saliency_prev, size=(H, W),
                                                        mode='bilinear', align_corners=False)
                else:
                    saliency_prev_resized = saliency_prev
                
                # Temporal consistency weight
                temporal_input = torch.cat([saliency, saliency_prev_resized], dim=1)
                temporal_weight = self.temporal_conv(temporal_input)
                
                # Weighted combination
                enhanced_image = torch.cat([image, saliency_prev_resized * temporal_weight], dim=1)
                
                saliency, _ = self.spatial_refiner(enhanced_image, saliency, uncertainty)
            else:
                # No temporal information available
                enhanced_image = torch.cat([image, torch.zeros_like(saliency)], dim=1)
                saliency, _ = self.spatial_refiner(enhanced_image, saliency, uncertainty)
        
        return saliency


# Example usage and testing
if __name__ == "__main__":
    # Test parameters
    B, H, W = 2, 96, 96
    
    # Create dummy inputs
    image = torch.randn(B, 3, H, W)
    saliency_initial = torch.sigmoid(torch.randn(B, 1, H, W))
    uncertainty = torch.rand(B, 1, H, W)
    
    print(f"Input shapes:")
    print(f"Image: {image.shape}")
    print(f"Initial saliency: {saliency_initial.shape}")
    print(f"Uncertainty: {uncertainty.shape}")
    
    # Test basic refinement module
    refine_module = RefinementModule(
        num_steps=3,
        hidden_channels=64,
        use_shared_weights=False,
        use_attention=True
    )
    
    results = refine_module(image, saliency_initial, uncertainty, return_intermediate=True)
    
    print(f"\nBasic Refinement Results:")
    print(f"Final saliency shape: {results['final_saliency'].shape}")
    print(f"Number of intermediate results: {len(results['intermediate_saliencies'])}")
    print(f"Number of gates: {len(results['gates'])}")
    print(f"Final saliency range: [{results['final_saliency'].min():.3f}, {results['final_saliency'].max():.3f}]")
    
    # Test refinement loss
    refinement_loss = refine_module.compute_refinement_loss(
        results['refinement_maps'], results['gates']
    )
    print(f"Refinement loss: {refinement_loss.item():.4f}")
    
    # Test multi-scale refinement
    multiscale_refine = RefinementModule(
        num_steps=3,
        use_multiscale=True,
        hidden_channels=64
    )
    
    multiscale_results = multiscale_refine(image, saliency_initial, uncertainty)
    print(f"\nMulti-scale refinement shape: {multiscale_results['final_saliency'].shape}")
    
    # Test adaptive refinement
    adaptive_refine = AdaptiveRefinementModule(
        max_steps=5,
        hidden_channels=32,
        convergence_threshold=0.02
    )
    
    adaptive_results = adaptive_refine(image, saliency_initial, uncertainty)
    print(f"\nAdaptive refinement:")
    print(f"Steps taken: {adaptive_results['steps_taken']}")
    print(f"Final shape: {adaptive_results['final_saliency'].shape}")
    print(f"Convergence scores: {[score.mean().item() for score in adaptive_results['convergence_scores']]}")
    
    # Test temporal refinement
    temporal_refine = TemporalRefinementModule(
        num_steps=3,
        hidden_channels=32
    )
    
    saliency_prev = torch.sigmoid(torch.randn(B, 1, H, W))
    temporal_result = temporal_refine(image, saliency_initial, uncertainty, saliency_prev)
    print(f"\nTemporal refinement shape: {temporal_result.shape}")
    
    # Test single refinement step
    single_step = RefinementStep(
        image_channels=3,
        hidden_channels=32,
        use_attention=True,
        use_edge_aware=True
    )
    
    single_output, single_gate = single_step(image, saliency_initial, uncertainty)
    print(f"\nSingle step refinement:")
    print(f"Output shape: {single_output.shape}")
    print(f"Gate shape: {single_gate.shape}")
    print(f"Gate range: [{single_gate.min():.3f}, {single_gate.max():.3f}]")
    
    print(f"\nParameter counts:")
    print(f"Basic refinement: {sum(p.numel() for p in refine_module.parameters()) / 1e6:.2f}M")
    print(f"Multi-scale refinement: {sum(p.numel() for p in multiscale_refine.parameters()) / 1e6:.2f}M")
    print(f"Adaptive refinement: {sum(p.numel() for p in adaptive_refine.parameters()) / 1e6:.2f}M")
    print(f"Temporal refinement: {sum(p.numel() for p in temporal_refine.parameters()) / 1e6:.2f}M")