import os
import sys
import torch
from datetime import datetime

# 添加项目根目录到系统路径
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
sys.path.append(root_dir)

from model.base.yolomodel import YoloModel
from config.mconfig import ModelConfig

def log_print(message, log_file):
    """同时打印到控制台和日志文件"""
    print(message)
    log_file.write(message + "\n")
    log_file.flush()

def test_weight_loading():
    # 创建日志文件
    log_path = os.path.join(root_dir, "weight_loading_test.log")
    with open(log_path, "w", encoding="utf-8") as log_file:
        # 写入测试开始时间
        log_print(f"\n=== Weight Loading Test Started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n", log_file)
        
        # 初始化模型配置
        log_print("Initializing model config...", log_file)
        model_config = ModelConfig()
        model_config.root = root_dir  # 设置根目录
        
        # 设置必要的配置参数
        model_config.nc = 20  # 类别数量
        model_config.phase = "nano"  # 模型大小
        model_config.modelName = "base"  # 使用基础模型而不是蒸馏模型
        model_config.regMax = 16  # 回归最大值
        model_config.inputShape = (640, 640)  # 输入尺寸
        
        # 记录配置信息
        log_print("\nModel Configuration:", log_file)
        log_print(f"- Root: {model_config.root}", log_file)
        log_print(f"- Number of classes: {model_config.nc}", log_file)
        log_print(f"- Phase: {model_config.phase}", log_file)
        log_print(f"- Model name: {model_config.modelName}", log_file)
        log_print(f"- Reg max: {model_config.regMax}", log_file)
        log_print(f"- Input shape: {model_config.inputShape}", log_file)
        
        # 初始化基础模型
        log_print("\nInitializing model...", log_file)
        model = YoloModel(model_config)
        
        # 加载映射后的权重文件
        weights_path = "weight_mapping/mapped_weights.pth"
        if not os.path.exists(weights_path):
            error_msg = f"Weights file not found: {weights_path}"
            log_print(f"\nERROR: {error_msg}", log_file)
            raise FileNotFoundError(error_msg)
        
        log_print(f"\nLoading weights from: {weights_path}", log_file)
        state_dict = torch.load(weights_path)
        
        # 打印权重文件中的参数名称和形状
        log_print("\nParameters in weight file:", log_file)
        for name, param in state_dict.items():
            log_print(f"{name}: {param.shape}", log_file)
        
        log_print(f"\nTotal parameters in weight file: {len(state_dict)}", log_file)
        
        # 打印模型中的参数名称和形状
        log_print("\nParameters in model:", log_file)
        model_state = model.state_dict()
        for name, param in model_state.items():
            log_print(f"{name}: {param.shape}", log_file)
        
        log_print(f"\nTotal parameters in model: {len(model_state)}", log_file)
        
        # 尝试加载权重
        try:
            log_print("\nTrying to load weights into model...", log_file)
            # 使用strict=False允许跳过不匹配的参数
            incompatible_keys = model.load_state_dict(state_dict, strict=False)
            
            if incompatible_keys.missing_keys:
                log_print("\nMissing keys in weight file:", log_file)
                for key in incompatible_keys.missing_keys:
                    log_print(f"- {key}", log_file)
            
            if incompatible_keys.unexpected_keys:
                log_print("\nUnexpected keys in weight file:", log_file)
                for key in incompatible_keys.unexpected_keys:
                    log_print(f"- {key}", log_file)
            
            if not incompatible_keys.missing_keys and not incompatible_keys.unexpected_keys:
                log_print("\nAll weights loaded successfully!", log_file)
            
        except Exception as e:
            log_print(f"\nError loading weights: {str(e)}", log_file)
        
        # 写入测试结束时间
        log_print(f"\n=== Weight Loading Test Completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n", log_file)
        log_print(f"Log file has been saved to: {log_path}", log_file)

if __name__ == "__main__":
    test_weight_loading() 