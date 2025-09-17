# saliency_model/model_components/model.py

"""
Main Model (model.py)
Assembles all components into the complete video saliency detection model
Supports both pretext (Stage A) and context (Stage B) modes
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict, Tuple, Union
import math

from .enc import Encoder
from .tbn import TemporalBottleneck, LightweightTemporalBottleneck
from .fpn import FeaturePyramidNetwork, LightweightFPN
from .dec import Decoder, LightweightDecoder
from .unc import UncertaintyHead
from .flow import FlowHead, FlowWarpLayer
from .refine import RefinementModule


class VideoSaliencyModel(nn.Module):
    """
    Complete Video Saliency Detection Model
    
    Architecture Flow:
    - Pretext Mode (Stage A): enc → fpn → dec
    - Context Mode (Stage B): enc → tbn → fpn → dec → unc → refine → flow
    """
    
    def __init__(self,
                 # Mode configuration
                 mode: str = 'context',  # 'pretext' or 'context'
                 
                 # Encoder configuration
                 backbone: str = 'convnext_xl',  # 'convnext_xl' or 'swin_huge'
                 encoder_pretrained: bool = True,
                 
                 # Temporal bottleneck configuration
                 use_temporal: bool = True,
                 temporal_type: str = 'transformer',  # 'transformer' or 'lightweight'
                 temporal_layers: int = 12,
                 temporal_heads: int = 16,
                 temporal_dim: int = 1536,
                 
                 # FPN configuration
                 fpn_channels: int = 256,
                 use_fpn_ppm: bool = True,
                 
                 # Decoder configuration
                 decoder_type: str = 'full',  # 'full' or 'lightweight'
                 decoder_channels: List[int] = [256, 128, 64, 32],
                 use_decoder_attention: bool = True,
                 use_decoder_aspp: bool = True,
                 
                 # Uncertainty head configuration
                 use_uncertainty: bool = True,
                 uncertainty_channels: int = 64,
                 uncertainty_type: str = 'aleatoric',  # 'aleatoric', 'epistemic', 'both'
                 
                 # Flow head configuration
                 use_flow: bool = True,
                 flow_type: str = 'lite',  # 'lite', 'pwc', 'multiscale'
                 flow_channels: int = 128,
                 
                 # Refinement configuration
                 use_refinement: bool = True,
                 refinement_steps: int = 3,
                 refinement_channels: int = 64,
                 refinement_type: str = 'basic',  # 'basic', 'multiscale', 'adaptive'
                 
                 # General configuration
                 num_classes: int = 1,
                 input_channels: int = 3,
                 dropout: float = 0.1):
        super().__init__()
        
        self.mode = mode
        self.use_temporal = use_temporal and (mode == 'context')
        self.use_uncertainty = use_uncertainty and (mode == 'context')
        self.use_flow = use_flow and (mode == 'context')
        self.use_refinement = use_refinement and (mode == 'context')
        self.num_classes = num_classes
        
        # Feature dimensions (all components use consistent 256 channels)
        feature_dims = [fpn_channels] * 4
        
        # 1. Encoder (enc) - Always present
        self.encoder = Encoder(
            backbone=backbone,
            in_channels=input_channels,
            pretrained=encoder_pretrained,
            drop_path_rate=dropout
        )
        
        # 2. Temporal Bottleneck (tbn) - Only in context mode
        if self.use_temporal:
            if temporal_type == 'transformer':
                self.temporal_bottleneck = TemporalBottleneck(
                    feature_dims=feature_dims,
                    token_dim=temporal_dim,
                    num_layers=temporal_layers,
                    num_heads=temporal_heads,
                    dropout=dropout
                )
            else:
                self.temporal_bottleneck = LightweightTemporalBottleneck(
                    feature_dims=feature_dims,
                    hidden_dim=temporal_dim // 3
                )
        
        # 3. Feature Pyramid Network (fpn) - Always present
        if decoder_type == 'lightweight':
            self.fpn = LightweightFPN(
                in_channels=feature_dims,
                out_channels=fpn_channels
            )
        else:
            self.fpn = FeaturePyramidNetwork(
                in_channels=feature_dims,
                out_channels=fpn_channels,
                use_temporal=self.use_temporal,
                use_ppm=use_fpn_ppm
            )
        
        # 4. Decoder (dec) - Always present
        if decoder_type == 'lightweight':
            self.decoder = LightweightDecoder(
                feature_channels=feature_dims,
                num_classes=num_classes
            )
        else:
            self.decoder = Decoder(
                feature_channels=feature_dims,
                decoder_channels=decoder_channels,
                num_classes=num_classes,
                use_attention=use_decoder_attention,
                use_aspp=use_decoder_aspp,
                dropout=dropout
            )
        
        # 5. Uncertainty Head (unc) - Only in context mode
        if self.use_uncertainty:
            self.uncertainty_head = UncertaintyHead(
                input_channels=fpn_channels,
                hidden_channels=uncertainty_channels,
                uncertainty_type=uncertainty_type,
                predict_error=True
            )
        
        # 6. Flow Head (flow) - Only in context mode
        if self.use_flow:
            self.flow_head = FlowHead(
                feature_channels=fpn_channels,
                flow_type=flow_type,
                hidden_channels=flow_channels,
                multiscale_channels=feature_dims if flow_type == 'multiscale' else None
            )
        
        # 7. Refinement Module (refine) - Only in context mode
        if self.use_refinement:
            self.refinement_module = RefinementModule(
                num_steps=refinement_steps,
                image_channels=input_channels,
                hidden_channels=refinement_channels,
                use_shared_weights=(refinement_type == 'basic'),
                use_multiscale=(refinement_type == 'multiscale'),
                use_attention=True
            )
        
        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize model weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, 
                inputs: Union[torch.Tensor, List[torch.Tensor]],
                target_size: Optional[Tuple[int, int]] = None,
                return_intermediate: bool = False,
                **kwargs) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model
        
        Args:
            inputs: 
                - Pretext mode: Single image [B, 3, H, W]
                - Context mode: List of T frame images or clip [B, T, 3, H, W]
            target_size: Optional target output size (H, W)
            return_intermediate: Whether to return intermediate outputs
            
        Returns:
            Dictionary containing model outputs:
            - 'saliency': Final saliency map [B, 1, H, W]
            - 'uncertainty': Uncertainty map (if enabled)
            - 'flow': Optical flow (if enabled)
            - 'intermediate_saliencies': Intermediate refinement results (if requested)
            - 'auxiliary_outputs': Auxiliary decoder outputs for deep supervision
        """
        
        if self.mode == 'pretext':
            return self._forward_pretext(inputs, target_size, return_intermediate)
        else:
            return self._forward_context(inputs, target_size, return_intermediate, **kwargs)

    def _forward_pretext(self, 
                        image: torch.Tensor,
                        target_size: Optional[Tuple[int, int]],
                        return_intermediate: bool) -> Dict[str, torch.Tensor]:
        """
        Forward pass for pretext mode (Stage A)
        Flow: enc → fpn → dec
        """
        # 1. Encoder
        encoder_features = self.encoder(image)  # [F1, F2, F3, F4]
        
        # 2. FPN (without temporal features)
        fpn_features = self.fpn(encoder_features, temporal_features=None)
        
        # 3. Decoder
        saliency_logits, aux_outputs = self.decoder(
            fpn_features, target_size, return_aux=return_intermediate
        )
        
        # Prepare outputs
        results = {
            'saliency': torch.sigmoid(saliency_logits),
            'saliency_logits': saliency_logits
        }
        
        if return_intermediate and aux_outputs:
            results['auxiliary_outputs'] = [torch.sigmoid(aux) for aux in aux_outputs]
            
        return results

    def _forward_context(self,
                        inputs: Union[torch.Tensor, List[torch.Tensor]],
                        target_size: Optional[Tuple[int, int]],
                        return_intermediate: bool,
                        **kwargs) -> Dict[str, torch.Tensor]:
        """
        Forward pass for context mode (Stage B)
        Flow: enc → tbn → fpn → dec → unc → refine → flow
        """
        # Handle input format
        if isinstance(inputs, torch.Tensor):
            if inputs.dim() == 5:  # [B, T, 3, H, W]
                frame_list = [inputs[:, t] for t in range(inputs.shape[1])]
            else:  # Single frame [B, 3, H, W]
                frame_list = [inputs]
        else:  # List of frames
            frame_list = inputs
        
        if target_size is None and frame_list:
            target_size = frame_list[0].shape[2:]

        current_frame_idx = len(frame_list) // 2  # Use middle frame as current
        current_frame = frame_list[current_frame_idx]
        
        # 1. Encoder - extract features for all frames
        frame_features = []
        for frame in frame_list:
            encoder_feats = self.encoder(frame)  # [F1, F2, F3, F4]
            frame_features.append(encoder_feats)
        
        # 2. Temporal Bottleneck - enhance features with temporal context
        if self.use_temporal and len(frame_features) > 1:
            enhanced_features = self.temporal_bottleneck(frame_features)
            current_features = enhanced_features[current_frame_idx]
        else:
            current_features = frame_features[current_frame_idx]
        
        # 3. FPN - fuse multi-scale features
        if self.use_temporal and len(frame_features) > 1:
            # Use temporal features if available
            fpn_features = self.fpn(
                frame_features[current_frame_idx], 
                temporal_features=current_features
            )
        else:
            fpn_features = self.fpn(current_features, temporal_features=None)
        
        # 4. Decoder - generate initial saliency
        saliency_logits, aux_outputs = self.decoder(
            fpn_features, target_size, return_aux=return_intermediate
        )
        saliency_initial = torch.sigmoid(saliency_logits)
        
        # 5. Uncertainty Head - predict pixel-wise uncertainty
        uncertainty_results = {}
        if self.use_uncertainty:
            uncertainty_results = self.uncertainty_head(
                fpn_features[0],  # Use highest resolution FPN features
                saliency_map=saliency_initial,
                return_components=return_intermediate
            )
            uncertainty = uncertainty_results['uncertainty']

            # --- FIX: Upsample uncertainty map to match saliency map resolution ---
            if uncertainty.shape[2:] != saliency_initial.shape[2:]:
                uncertainty = F.interpolate(
                    uncertainty,
                    size=saliency_initial.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )
                # Update the dictionary with the upsampled tensor
                uncertainty_results['uncertainty'] = uncertainty
            # --- END FIX ---
        else:
            # If not using uncertainty head, create a dummy placeholder
            uncertainty = torch.ones_like(saliency_initial) * 0.5
        
        # 6. Refinement - iterative saliency enhancement
        refinement_results = {}
        if self.use_refinement:
            refinement_results = self.refinement_module(
                image=current_frame,
                saliency_initial=saliency_initial,
                uncertainty=uncertainty,
                return_intermediate=return_intermediate
            )
            final_saliency = refinement_results['final_saliency']
        else:
            final_saliency = saliency_initial
        
        # 7. Flow Head - estimate optical flow for temporal loss
        flow_results = {}
        if self.use_flow and len(frame_list) > 1:
            if current_frame_idx > 0:
                # Flow from previous to current frame
                prev_features = frame_features[current_frame_idx - 1]
                curr_features = frame_features[current_frame_idx]
                
                # Use F3 features (1/16 scale) for flow, as they are a good balance
                # of semantics and resolution.
                flow = self.flow_head(prev_features[2], curr_features[2])
                flow_results['flow'] = flow
                
        # Prepare final results
        results = {
            'saliency': final_saliency,
            'saliency_logits': saliency_logits,
            'saliency_initial': saliency_initial
        }
        
        # Add uncertainty results
        if uncertainty_results:
            results.update(uncertainty_results)
        
        # Add flow results
        if flow_results:
            results.update(flow_results)
        
        # Add refinement results
        if refinement_results:
            results['refinement_gates'] = refinement_results.get('gates', [])
            results['refinement_maps'] = refinement_results.get('refinement_maps', [])
            if return_intermediate:
                results['intermediate_saliencies'] = refinement_results.get('intermediate_saliencies', [])
        
        # Add auxiliary outputs
        if return_intermediate and aux_outputs:
            results['auxiliary_outputs'] = [torch.sigmoid(aux) for aux in aux_outputs]
        
        return results

    def load_pretrained_encoder(self, checkpoint_path: str, strict: bool = True):
        """Load pretrained encoder weights from pretext stage"""
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # Handle both full model and state_dict checkpoints
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint

        # Extract encoder weights
        encoder_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith('encoder.'):
                new_key = key.replace('encoder.', '', 1)
                encoder_state_dict[new_key] = value
        
        if not encoder_state_dict:
            print("[Warning] No 'encoder.' prefixed keys found in the checkpoint. Pretrained weights may not be loaded.")
            return

        # Load into encoder
        missing, unexpected = self.encoder.load_state_dict(encoder_state_dict, strict=False)
        
        print(f"Loaded pretrained encoder weights from {checkpoint_path}")
        if missing:
            print(f"[Info] Missing encoder keys: {missing}")
        if unexpected:
            print(f"[Info] Unexpected encoder keys: {unexpected}")