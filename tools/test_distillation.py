import os
import sys
import torch
import torch.nn as nn

# 添加项目根目录到系统路径
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
sys.path.append(root_dir)

from model.base.swin_backbone import SwinBackbone
from model.base.backbone import Backbone
from model.base.neck import Neck
from config.mconfig import ModelConfig
from misc.log import log

def test_distillation_mode():
    """测试蒸馏模式下的backbone和neck"""
    # 初始化配置
    model_config = ModelConfig()
    model_config.phase = "nano"  # nano模式
    model_config.inputShape = (640, 640)
    
    # 计算w, r, n参数 (nano模式的参数)
    w = 0.25  # nano模式下的参数
    r = 2
    n = 1
    
    # 创建教师网络 (ResNet)
    log.inf("Creating teacher network (ResNet)...")
    teacher_backbone = Backbone(w, r, n)
    teacher_neck = Neck(w, r, n, backbone_type="resnet")
    
    # 创建学生网络 (Swin-T)
    log.inf("Creating student network (Swin-T)...")
    student_backbone = SwinBackbone(w, r, n)
    student_neck = Neck(w, r, n, backbone_type="swin")
    
    # 创建测试输入
    log.inf("Creating test input...")
    x = torch.randn(1, 3, 640, 640)
    
    # 测试教师网络
    log.inf("\n=== Testing teacher network (ResNet) ===")
    try:
        teacher_features = teacher_backbone(x)
        
        log.inf("Teacher backbone feature maps:")
        for i, feat in enumerate(teacher_features):
            log.inf(f"Feature {i}: {feat.shape}")
        
        teacher_outputs = teacher_neck(teacher_features[1], teacher_features[2], teacher_features[3])
        
        log.inf("\nTeacher neck outputs:")
        for i, out in enumerate(teacher_outputs):
            log.inf(f"Output {i}: {out.shape}")
            
    except Exception as e:
        log.red(f"Error in teacher network: {str(e)}")
        raise e
    
    # 测试学生网络
    log.inf("\n=== Testing student network (Swin-T) ===")
    try:
        student_features = student_backbone(x)
        
        log.inf("Student backbone feature maps:")
        for i, feat in enumerate(student_features):
            log.inf(f"Feature {i}: {feat.shape}")
        
        student_outputs = student_neck(student_features[0], student_features[1], student_features[2])
        
        log.inf("\nStudent neck outputs:")
        for i, out in enumerate(student_outputs):
            log.inf(f"Output {i}: {out.shape}")
            
    except Exception as e:
        log.red(f"Error in student network: {str(e)}")
        raise e
    
    # 验证教师和学生网络的输出是否兼容（用于计算蒸馏损失）
    log.inf("\n=== Checking compatibility for distillation ===")
    try:
        for i, (t_out, s_out) in enumerate(zip(teacher_outputs, student_outputs)):
            if t_out.shape != s_out.shape:
                log.yellow(f"Warning: Output {i} shapes don't match!")
                log.yellow(f"Teacher: {t_out.shape}, Student: {s_out.shape}")
            else:
                log.inf(f"Output {i} shapes match: {t_out.shape}")
    except Exception as e:
        log.red(f"Error during compatibility check: {str(e)}")
        raise e
    
    log.inf("\nAll tests completed!")

if __name__ == "__main__":
    test_distillation_mode() 