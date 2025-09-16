"""
Uncertainty Head module (unc.py)
Predicts pixel-wise uncertainty for gated refinement
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


class ConvBlock(nn.Module):
    """Basic convolution block"""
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


class SpatialAttention(nn.Module):
    """Spatial attention for uncertainty estimation"""
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_pool, max_pool], dim=1)
        attention = self.conv(concat)
        return x * attention


class ChannelAttention(nn.Module):
    """Channel attention for uncertainty estimation"""
    def __init__(self, in_channels: int, reduction: int = 8):
        super().__init__()
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction),
            nn.GELU(),
            nn.Linear(in_channels // reduction, in_channels),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        y = self.global_pool(x).view(B, C)
        y = self.fc(y).view(B, C, 1, 1)
        return x * y


class UncertaintyEstimator(nn.Module):
    """Core uncertainty estimation module"""
    def __init__(self, in_channels: int, hidden_channels: int = 64):
        super().__init__()

        # Feature extraction layers
        self.conv1 = ConvBlock(in_channels, hidden_channels)
        self.conv2 = ConvBlock(hidden_channels, hidden_channels)

        # Attention modules
        self.channel_attn = ChannelAttention(hidden_channels)
        self.spatial_attn = SpatialAttention(hidden_channels)

        # Uncertainty prediction layers
        self.uncertainty_conv = nn.Sequential(
            ConvBlock(hidden_channels, hidden_channels // 2),
            ConvBlock(hidden_channels // 2, hidden_channels // 4),
            nn.Conv2d(hidden_channels // 4, 1, kernel_size=1),
            nn.Sigmoid()  # Output in [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features [B, C, H, W]
        Returns:
            uncertainty: Uncertainty map [B, 1, H, W] in range [0, 1]
        """
        # Extract features
        x = self.conv1(x)
        x = self.conv2(x)

        # Apply attention
        x = self.channel_attn(x)
        x = self.spatial_attn(x)

        # Predict uncertainty
        uncertainty = self.uncertainty_conv(x)

        return uncertainty


class MultiScaleUncertainty(nn.Module):
    """Multi-scale uncertainty estimation"""
    def __init__(self, feature_channels: List[int], hidden_channels: int = 64):
        super().__init__()

        self.feature_channels = feature_channels
        self.num_scales = len(feature_channels)

        # Uncertainty estimators for each scale
        self.estimators = nn.ModuleList([
            UncertaintyEstimator(ch, hidden_channels)
            for ch in feature_channels
        ])

        # Multi-scale fusion
        self.fusion_conv = nn.Sequential(
            ConvBlock(self.num_scales, hidden_channels // 2),
            ConvBlock(hidden_channels // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, features: List[torch.Tensor],
                target_size: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        """
        Args:
            features: List of features at different scales
            target_size: Target output size (H, W)
        Returns:
            uncertainty: Fused uncertainty map [B, 1, H, W]
        """
        if target_size is None:
            target_size = features[0].shape[2:]  # Use first feature's size

        # Estimate uncertainty at each scale
        uncertainties = []
        for feat, estimator in zip(features, self.estimators):
            unc = estimator(feat)
            # Resize to target size
            if unc.shape[2:] != target_size:
                unc = F.interpolate(unc, size=target_size, mode='bilinear', align_corners=False)
            uncertainties.append(unc)

        # Fuse multi-scale uncertainties
        multi_scale = torch.cat(uncertainties, dim=1)  # [B, num_scales, H, W]
        fused_uncertainty = self.fusion_conv(multi_scale)

        return fused_uncertainty


class ErrorPredictionHead(nn.Module):
    """Predict pixel-wise error for uncertainty calibration"""
    def __init__(self, in_channels: int, hidden_channels: int = 32):
        super().__init__()

        self.error_predictor = nn.Sequential(
            ConvBlock(in_channels, hidden_channels),
            ConvBlock(hidden_channels, hidden_channels // 2),
            nn.Conv2d(hidden_channels // 2, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features [B, C, H, W]
        Returns:
            predicted_error: Predicted error map [B, 1, H, W]
        """
        return self.error_predictor(x)


class UncertaintyHead(nn.Module):
    """
    Uncertainty prediction head for pixel-wise gating
    Predicts uncertainty map U ∈ [0,1]^(H×W) for refinement gating
    """

    def __init__(self,
                 input_channels: int = 256,
                 hidden_channels: int = 64,
                 use_multiscale: bool = False,
                 feature_channels: Optional[List[int]] = None,
                 predict_error: bool = False,
                 uncertainty_type: str = 'aleatoric'):
        super().__init__()

        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.use_multiscale = use_multiscale
        self.predict_error = predict_error
        self.uncertainty_type = uncertainty_type  # 'aleatoric', 'epistemic', or 'both'

        if use_multiscale:
            assert feature_channels is not None, "Need feature_channels for multi-scale"
            self.multi_scale_uncertainty = MultiScaleUncertainty(feature_channels, hidden_channels)
        else:
            # Single-scale uncertainty estimation
            self.uncertainty_estimator = UncertaintyEstimator(input_channels, hidden_channels)

        # Optional error prediction for uncertainty calibration
        if predict_error:
            self.error_head = ErrorPredictionHead(input_channels, hidden_channels // 2)

        # Different uncertainty types
        if uncertainty_type == 'both':
            # Predict both aleatoric and epistemic uncertainty
            self.aleatoric_head = UncertaintyEstimator(input_channels, hidden_channels)
            self.epistemic_head = UncertaintyEstimator(input_channels, hidden_channels)

        # Uncertainty calibration layers
        self.calibration = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.GELU(),
            nn.Conv2d(8, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self,
                features: torch.Tensor,
                saliency_map: Optional[torch.Tensor] = None,
                ground_truth: Optional[torch.Tensor] = None,
                return_components: bool = False) -> dict:
        """
        Forward pass through uncertainty head
        
        Args:
            features: Input features [B, C, H, W] or list for multi-scale
            saliency_map: Current saliency prediction [B, 1, H, W] (optional)
            ground_truth: Ground truth for error computation [B, 1, H, W] (optional)
            return_components: Whether to return uncertainty components
            
        Returns:
            Dictionary containing:
            - 'uncertainty': Main uncertainty map [B, 1, H, W]
            - 'predicted_error': Predicted error (if enabled)
            - 'aleatoric': Aleatoric uncertainty (if uncertainty_type='both')
            - 'epistemic': Epistemic uncertainty (if uncertainty_type='both')
        """
        results = {}

        if self.use_multiscale:
            # Multi-scale uncertainty estimation
            assert isinstance(features, list), "Multi-scale mode requires list of features"
            uncertainty = self.multi_scale_uncertainty(features)
        else:
            # Single-scale uncertainty estimation
            if isinstance(features, list):
                features = features[0]  # Use first feature if list provided
            uncertainty = self.uncertainty_estimator(features)

        # Apply calibration
        uncertainty = self.calibration(uncertainty)
        results['uncertainty'] = uncertainty

        # Predict different types of uncertainty
        if self.uncertainty_type == 'both':
            current_features = features if not isinstance(features, list) else features[0]
            aleatoric = self.aleatoric_head(current_features)
            epistemic = self.epistemic_head(current_features)

            aleatoric = self.calibration(aleatoric)
            epistemic = self.calibration(epistemic)

            results['aleatoric'] = aleatoric
            results['epistemic'] = epistemic

            # Combine uncertainties
            total_uncertainty = torch.sqrt(aleatoric**2 + epistemic**2)
            results['uncertainty'] = torch.clamp(total_uncertainty, 0, 1)

        # Predict pixel-wise error
        if self.predict_error:
            current_features = features if not isinstance(features, list) else features[0]
            predicted_error = self.error_head(current_features)
            results['predicted_error'] = predicted_error

        # Compute actual error if ground truth is provided
        if ground_truth is not None and saliency_map is not None:
            actual_error = torch.abs(saliency_map - ground_truth)
            results['actual_error'] = actual_error

        return results

    def compute_uncertainty_loss(self,
                                 uncertainty: torch.Tensor,
                                 predicted_error: Optional[torch.Tensor] = None,
                                 actual_error: Optional[torch.Tensor] = None,
                                 pixel_loss: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute uncertainty-aware loss
        
        Args:
            uncertainty: Predicted uncertainty [B, 1, H, W]
            predicted_error: Predicted error [B, 1, H, W] 
            actual_error: Actual error [B, 1, H, W]
            pixel_loss: Pixel-wise loss [B, 1, H, W]
            
        Returns:
            uncertainty_loss: Uncertainty loss scalar
        """
        loss = 0.0

        # Encourage uncertainty to correlate with error
        if actual_error is not None:
            # L1 loss between uncertainty and actual error
            correlation_loss = F.l1_loss(uncertainty, actual_error)
            loss += correlation_loss

        # Error prediction loss
        if predicted_error is not None and actual_error is not None:
            error_loss = F.l1_loss(predicted_error, actual_error)
            loss += 0.5 * error_loss

        # Uncertainty-weighted pixel loss (if provided)
        if pixel_loss is not None:
            # High uncertainty should correspond to high pixel loss
            weighted_loss = uncertainty * pixel_loss
            # Also add regularization to prevent uncertainty collapse
            uncertainty_reg = -torch.log(uncertainty + 1e-8).mean()
            loss += weighted_loss.mean() + 0.1 * uncertainty_reg

        # Regularization: prevent constant uncertainty
        uncertainty_entropy = -uncertainty * torch.log(uncertainty + 1e-8) - \
                              (1 - uncertainty) * torch.log(1 - uncertainty + 1e-8)
        entropy_reg = -uncertainty_entropy.mean()  # Maximize entropy
        loss += 0.01 * entropy_reg

        return loss


class AdaptiveUncertaintyHead(nn.Module):
    """Adaptive uncertainty head that adjusts based on training progress"""
    def __init__(self,
                 input_channels: int = 256,
                 hidden_channels: int = 64,
                 num_stages: int = 3):
        super().__init__()

        self.num_stages = num_stages
        self.current_stage = 0

        # Different uncertainty estimators for different training stages
        self.stage_estimators = nn.ModuleList([
            UncertaintyEstimator(input_channels, hidden_channels)
            for _ in range(num_stages)
        ])

        # Stage-specific calibration
        self.stage_calibrations = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1, 4, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(4, 1, kernel_size=1),
                nn.Sigmoid()
            ) for _ in range(num_stages)
        ])

    def set_stage(self, stage: int):
        """Set current training stage"""
        self.current_stage = min(stage, self.num_stages - 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Forward with stage-specific processing"""
        uncertainty = self.stage_estimators[self.current_stage](features)
        uncertainty = self.stage_calibrations[self.current_stage](uncertainty)
        return uncertainty


class TemporalUncertaintyHead(nn.Module):
    """Uncertainty head with temporal consistency"""
    def __init__(self,
                 input_channels: int = 256,
                 hidden_channels: int = 64,
                 temporal_kernel: int = 3):
        super().__init__()

        self.temporal_kernel = temporal_kernel

        # Spatial uncertainty estimator
        self.spatial_estimator = UncertaintyEstimator(input_channels, hidden_channels)

        # Temporal consistency module - use 3D conv
        self.temporal_conv = nn.Conv3d(
            in_channels=1,
            out_channels=1,
            kernel_size=(temporal_kernel, 1, 1),
            padding=(temporal_kernel//2, 0, 0)
        )

        # FIX 3: Initialize LSTM layers unconditionally.
        # The `use_lstm` flag will only control the forward pass logic.
        self.temporal_lstm = nn.LSTM(
            input_size=1,
            hidden_size=8,
            batch_first=True
        )
        self.lstm_out = nn.Linear(8, 1)

        # Flag to control which path to take in forward()
        self.use_lstm = False

        # Fusion weights
        self.fusion_weight = nn.Parameter(torch.tensor(0.7))  # Weight for spatial uncertainty

    def forward(self, features: torch.Tensor,
                prev_uncertainties: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        """
        Args:
            features: Current frame features [B, C, H, W]
            prev_uncertainties: List of previous uncertainty maps
        """
        # Compute spatial uncertainty
        spatial_uncertainty = self.spatial_estimator(features)

        if prev_uncertainties is None or len(prev_uncertainties) == 0:
            return spatial_uncertainty

        # Temporal smoothing
        B, _, H, W = spatial_uncertainty.shape

        # Stack temporal uncertainties: [B, C, T, H, W] which is [B, 1, T, H, W]
        # FIX 1: Removed the erroneous .unsqueeze(1) which created a 6D tensor
        temporal_stack = torch.stack(prev_uncertainties + [spatial_uncertainty], dim=2)

        if not self.use_lstm:
            # Apply 3D temporal convolution
            temporal_smooth = self.temporal_conv(temporal_stack)  # Output: [B, 1, T, H, W]
            # Take the last time step (current frame)
            temporal_smooth = temporal_smooth[:, :, -1, :, :]  # [B, 1, H, W]
        else:
            # Use LSTM for temporal modeling
            T = temporal_stack.shape[2]
            # Reshape for LSTM: [B*H*W, T, 1]
            # FIX 2: Removed squeeze(1) which caused a dimension mismatch for permute
            lstm_input = temporal_stack.permute(0, 3, 4, 2, 1).reshape(B*H*W, T, 1)
            lstm_out, _ = self.temporal_lstm(lstm_input)
            # Take last output and project
            temporal_smooth = self.lstm_out(lstm_out[:, -1, :])  # [B*H*W, 1]
            temporal_smooth = temporal_smooth.view(B, H, W, 1).permute(0, 3, 1, 2)  # [B, 1, H, W]

        # Fuse spatial and temporal uncertainties
        fused_uncertainty = self.fusion_weight * spatial_uncertainty + \
                            (1 - self.fusion_weight) * temporal_smooth

        return torch.clamp(fused_uncertainty, 0, 1)


# Example usage and testing
if __name__ == "__main__":
    # Test parameters
    B, C, H, W = 2, 256, 48, 48

    # Create dummy features
    features = torch.randn(B, C, H, W)
    saliency_map = torch.sigmoid(torch.randn(B, 1, H, W))
    ground_truth = torch.randint(0, 2, (B, 1, H, W)).float()

    print(f"Input features shape: {features.shape}")
    print(f"Saliency map shape: {saliency_map.shape}")

    # Test basic uncertainty head
    unc_head = UncertaintyHead(
        input_channels=C,
        hidden_channels=64,
        predict_error=True,
        uncertainty_type='both'
    )

    results = unc_head(features, saliency_map, ground_truth, return_components=True)

    print("\nUncertainty Head Results:")
    for key, value in results.items():
        if isinstance(value, torch.Tensor):
            print(f"{key}: {value.shape}, range=[{value.min():.3f}, {value.max():.3f}]")

    # Test multi-scale uncertainty
    feature_list = [
        torch.randn(B, 256, H*2, W*2),  # Scale 1
        torch.randn(B, 256, H, W),      # Scale 2
        torch.randn(B, 256, H//2, W//2) # Scale 3
    ]

    multi_unc_head = UncertaintyHead(
        use_multiscale=True,
        feature_channels=[256, 256, 256],
        hidden_channels=64
    )

    multi_results = multi_unc_head(feature_list)
    print(f"\nMulti-scale uncertainty shape: {multi_results['uncertainty'].shape}")

    # Test uncertainty loss
    uncertainty = results['uncertainty']
    actual_error = results['actual_error']
    predicted_error = results['predicted_error']

    pixel_loss = F.binary_cross_entropy(saliency_map, ground_truth, reduction='none')

    unc_loss = unc_head.compute_uncertainty_loss(
        uncertainty, predicted_error, actual_error, pixel_loss
    )
    print(f"\nUncertainty loss: {unc_loss.item():.4f}")

    # Test temporal uncertainty head
    temporal_unc_head = TemporalUncertaintyHead(
        input_channels=C,
        hidden_channels=32
    )

    # Simulate previous uncertainties
    prev_uncertainties = [
        torch.rand(B, 1, H, W) * 0.5,
        torch.rand(B, 1, H, W) * 0.6
    ]

    temporal_uncertainty = temporal_unc_head(features, prev_uncertainties)
    print(f"\nTemporal uncertainty shape: {temporal_uncertainty.shape}")
    print(f"Temporal uncertainty range: [{temporal_uncertainty.min():.3f}, {temporal_uncertainty.max():.3f}]")

    # Test LSTM version
    temporal_unc_head_lstm = TemporalUncertaintyHead(
        input_channels=C,
        hidden_channels=32
    )
    temporal_unc_head_lstm.use_lstm = True

    temporal_uncertainty_lstm = temporal_unc_head_lstm(features, prev_uncertainties)
    print(f"LSTM Temporal uncertainty shape: {temporal_uncertainty_lstm.shape}")
    print(f"LSTM Temporal uncertainty range: [{temporal_uncertainty_lstm.min():.3f}, {temporal_uncertainty_lstm.max():.3f}]")

    print(f"\nUncertainty Head parameters: {sum(p.numel() for p in unc_head.parameters()) / 1e6:.2f}M")