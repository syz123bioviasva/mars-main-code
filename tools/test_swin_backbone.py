import os
import sys
import torch
import torch.nn as nn

# 添加项目根目录到系统路径
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
sys.path.append(root_dir)

from model.base.swin_backbone import SwinBackbone
from model.base.neck import Neck
from model.base.backbone import Backbone
from config.mconfig import ModelConfig
from misc.log import log

def test_resnet_backbone():
    """测试ResNet backbone与neck的兼容性"""
    # 初始化配置
    model_config = ModelConfig()
    model_config.backbone_type = "resnet"  # 使用ResNet
    model_config.phase = "nano"  # nano模式
    model_config.inputShape = (640, 640)
    
    # 计算w, r, n参数 (nano模式的参数)
    w = 0.25  # nano模式下的参数
    r = 2
    n = 1
    
    # 创建ResNet backbone
    log.inf("Creating ResNet backbone...")
    backbone = Backbone(w, r, n)
    
    # 创建neck用于验证特征图是否兼容
    log.inf("Creating neck for compatibility test...")
    neck = Neck(w, r, n, backbone_type="resnet")  # 指定使用resnet backbone
    
    # 创建测试输入
    log.inf("Creating test input...")
    x = torch.randn(1, 3, 640, 640)
    
    # 运行前向传播
    log.inf("Running forward pass...")
    try:
        features = backbone(x)
        
        # 打印每个特征图的形状
        log.inf("\nFeature maps shapes:")
        for i, feat in enumerate(features):
            log.inf(f"Feature {i}: {feat.shape}")
        
        # 测试与neck的兼容性
        log.inf("\nTesting neck compatibility...")
        try:
            neck_output = neck(features[1], features[2], features[3])
            log.inf("Neck forward pass successful!")
            log.inf("Neck output shapes:")
            for i, feat in enumerate(neck_output):
                log.inf(f"Neck output {i}: {feat.shape}")
            
            log.inf("\nAll tests passed successfully!")
            
        except Exception as e:
            log.red(f"Error during neck forward pass: {str(e)}")
            raise e
        
    except Exception as e:
        log.red(f"Error during testing: {str(e)}")
        raise e

def test_swin_backbone():
    # 初始化配置
    model_config = ModelConfig()
    model_config.backbone_type = "swin"
    model_config.phase = "nano"  # nano模式
    model_config.inputShape = (640, 640)
    
    # 计算w, r, n参数 (nano模式的参数)
    w = 0.25  # nano模式下的参数
    r = 2
    n = 1
    
    # 创建Swin backbone
    log.inf("Creating Swin Transformer backbone...")
    backbone = SwinBackbone(w, r, n)
    
    # 创建neck用于验证特征图是否兼容
    log.inf("Creating neck for compatibility test...")
    neck = Neck(w, r, n, backbone_type="swin")  # 指定使用swin backbone
    
    # 创建测试输入
    log.inf("Creating test input...")
    x = torch.randn(1, 3, 640, 640)
    
    # 运行前向传播
    log.inf("Running forward pass...")
    try:
        features = backbone(x)
        
        # 打印每个特征图的形状
        log.inf("\nFeature maps shapes:")
        for i, feat in enumerate(features):
            log.inf(f"Feature {i}: {feat.shape}")
            
        # 验证特征图数量
        assert len(features) == 4, "Expected 4 feature maps"
        
        # 验证通道数
        base_channels = int(16 * w)  # 基础通道数，与YOLOv5保持一致
        expected_channels = [
            base_channels,     # C2: 4 channels for w=0.25
            base_channels * 2, # C3: 8 channels for w=0.25
            base_channels * 4, # C4: 16 channels for w=0.25
            base_channels * 8  # C5: 32 channels for w=0.25
        ]
        
        log.inf("\nChecking channel dimensions:")
        for i, (feat, exp_ch) in enumerate(zip(features, expected_channels)):
            actual_ch = feat.shape[1]
            log.inf(f"Feature {i}: Expected {exp_ch} channels, got {actual_ch}")
            assert feat.shape[1] == exp_ch, f"Wrong number of channels in feature {i}"
        
        # 验证特征图尺寸
        expected_sizes = [
            (80, 80),    # H/8, W/8
            (40, 40),    # H/16, W/16
            (20, 20),    # H/32, W/32
            (10, 10)     # H/64, W/64
        ]
        
        log.inf("\nChecking spatial dimensions:")
        for i, (feat, (h, w)) in enumerate(zip(features, expected_sizes)):
            log.inf(f"Feature {i}: Expected size {(h, w)}, got {feat.shape[-2:]}")
            assert feat.shape[-2:] == (h, w), f"Wrong spatial dimensions in feature {i}"
        
        # 测试与neck的兼容性
        log.inf("\nTesting neck compatibility...")
        try:
            # 使用正确的特征图组合：feat1, feat2, feat3
            neck_output = neck(features[0], features[1], features[2])  # 修改这里，使用前三个特征图
            log.inf("Neck forward pass successful!")
            log.inf("Neck output shapes:")
            for i, feat in enumerate(neck_output):
                log.inf(f"Neck output {i}: {feat.shape}")
        except Exception as e:
            log.red(f"Error during neck forward pass: {str(e)}")
            raise e
        
        log.inf("\nAll tests passed successfully!")
        
    except Exception as e:
        log.red(f"Error during testing: {str(e)}")
        raise e

if __name__ == "__main__":
    log.inf("\n=== Testing Swin Transformer backbone ===")
    test_swin_backbone()
    log.inf("\n=== Testing ResNet backbone ===")
    test_resnet_backbone() 