import torch
import torch.nn as nn
from model.base.backbone import Bottleneck

class Upsample(nn.Module):
    def __init__(self, size=None, scale_factor=None, mode='nearest'):
        super().__init__()
        self.upsample = nn.Upsample(size=size, scale_factor=scale_factor, mode=mode)

    def forward(self, x):
        return self.upsample(x)

class Neck(nn.Module):
    """
    Reference: resources/yolov8.jpg
    """
    def __init__(self, w, r, n, backbone_type="resnet"):
        super().__init__()
        self.kernelSize = 3
        self.stride = 2
        self.backbone_type = backbone_type

        if backbone_type == "swin":
            # Swin-T的基础通道数
            base_channels = int(96 * w)  # 96 for w=1.0
            c1 = base_channels      # stage 1: 96 for w=1.0
            c2 = base_channels * 2  # stage 2: 192 for w=1.0
            c3 = base_channels * 4  # stage 3: 384 for w=1.0
        else:
            # Original ResNet channel numbers
            c1 = int(256 * w)     # feat1 channels
            c2 = int(512 * w)     # feat2 channels
            c3 = int(512 * w * r) # feat3 channels

        # For Y: upsample feat3 (20x20) to 40x40 and merge with feat2 (40x40)
        self.upsample1 = Upsample(scale_factor=2, mode='nearest')
        self.conv_y = nn.Conv2d(c3 + c2, c2, kernel_size=1)
        
        # Y layers: 2 CSP blocks
        self.y_layers = nn.Sequential(
            Bottleneck(c2, c2, kernel_size=self.kernelSize),
            Bottleneck(c2, c2, kernel_size=self.kernelSize)
        )

        # For X: upsample Y (40x40) to 80x80 and merge with feat1 (80x80)
        self.upsample2 = Upsample(scale_factor=2, mode='nearest')
        self.conv_x = nn.Conv2d(c2 + c1, c1, kernel_size=1)
        
        # X layers: 2 CSP blocks
        self.x_layers = nn.Sequential(
            Bottleneck(c1, c1, kernel_size=self.kernelSize),
            Bottleneck(c1, c1, kernel_size=self.kernelSize)
        )

        # For C: downsample X (80x80) to 40x40
        self.conv_c = nn.Conv2d(c1, c2, kernel_size=self.kernelSize, stride=self.stride, padding=1)
        
        # C layers: 2 CSP blocks
        self.c_layers = nn.Sequential(
            Bottleneck(c2, c2, kernel_size=self.kernelSize),
            Bottleneck(c2, c2, kernel_size=self.kernelSize)
        )
        #raise NotImplementedError("Neck::__init__")

    def forward(self, feat1, feat2, feat3):
        """
        Input shape (for Swin Transformer, w=1.0):
            feat1: (B, 96, 80, 80)    # stage 1 output
            feat2: (B, 192, 40, 40)   # stage 2 output
            feat3: (B, 384, 20, 20)   # stage 3 output
        Output shape (for Swin Transformer, w=1.0):
            C: (B, 192, 40, 40)
            X: (B, 96, 80, 80)
            Y: (B, 192, 40, 40)
            Z: (B, 384, 20, 20)
        """
        # Process Y: upsample feat3 and combine with feat2
        up_feat3 = self.upsample1(feat3)  # (B, 384, 40, 40)
        concat_y = torch.cat([up_feat3, feat2], dim=1)  # (B, 576, 40, 40)
        y = self.conv_y(concat_y)  # (B, 192, 40, 40)
        y = self.y_layers(y)

        # Process X: upsample Y and combine with feat1
        up_y = self.upsample2(y)  # (B, 192, 80, 80)
        concat_x = torch.cat([up_y, feat1], dim=1)  # (B, 288, 80, 80)
        x = self.conv_x(concat_x)  # (B, 96, 80, 80)
        x = self.x_layers(x)

        # Process C: downsample X to match feat2's scale
        c = self.conv_c(x)  # (B, 192, 40, 40)
        c = self.c_layers(c)

        # Z is directly taken from feat3
        z = feat3  # (B, 384, 20, 20)

        return c, x, y, z
        #raise NotImplementedError("Neck::forward")
