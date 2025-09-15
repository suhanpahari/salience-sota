# saliency_project/model.py

import torch
import torch.nn as nn
import torch.nn.functional as F

from vit import ViTEncoder
from mamba import MambaEncoder

class DecoderBlock(nn.Module):
    """Lightweight CNN decoder block."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        return x

class SaliencyModel(nn.Module):
    def __init__(self, backbone_name='vit'):
        super().__init__()
        
        if backbone_name == 'vit':
            self.encoder = ViTEncoder()
            # Example channel sizes from placeholder encoder
            skip_channels = [128, 256, 512] 
        elif backbone_name == 'mamba':
            self.encoder = MambaEncoder()
            skip_channels = [128, 256, 512]
        elif backbone_name == 'hybrid':
            # TODO: Implement your hybrid ViT + Mamba stack here
            # self.encoder = HybridEncoder()
            # skip_channels = [...] 
            raise NotImplementedError("Hybrid backbone not yet implemented.")
        else:
            raise ValueError(f"Unknown backbone: {backbone_name}")

        # Decoder setup
        # The number of decoder blocks depends on the number of skip connections
        self.upconv2 = nn.ConvTranspose2d(skip_channels[2], skip_channels[1], kernel_size=2, stride=2)
        self.dec2 = DecoderBlock(skip_channels[1] * 2, skip_channels[1])

        self.upconv1 = nn.ConvTranspose2d(skip_channels[1], skip_channels[0], kernel_size=2, stride=2)
        self.dec1 = DecoderBlock(skip_channels[0] * 2, skip_channels[0])

        # Final upsampling to original size
        self.final_up = nn.ConvTranspose2d(skip_channels[0], 64, kernel_size=4, stride=4)
        self.final_conv = nn.Conv2d(64, 1, kernel_size=1) # 1x1 conv for final map


    def forward(self, x):
        # Encoder pass
        skip_features = self.encoder(x)
        s2, s3, s4 = skip_features[0], skip_features[1], skip_features[2]

        # Decoder pass
        d2 = self.upconv2(s4)
        d2 = torch.cat([d2, s3], dim=1) # Skip connection
        d2 = self.dec2(d2)

        d1 = self.upconv1(d2)
        d1 = torch.cat([d1, s2], dim=1) # Skip connection
        d1 = self.dec1(d1)
        
        out = self.final_up(d1)
        out = self.final_conv(out)
        
        return out