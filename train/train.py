from model.base.yolomodel import YoloModel
from config.mconfig import ModelConfig

def train():
    # Initialize model and other components
    mcfg = ModelConfig()
    model = YoloModel(mcfg)
    
    # Load YOLOv8 weights if specified
    if hasattr(mcfg, 'pretrained_weights') and mcfg.pretrained_weights:
        model.loadYolov8Weights(mcfg.pretrained_weights)
    
    # Continue with rest of training setup 

def loadYolov8Weights(self, weights_path):
    from ultralytics import YOLO
    yolo_model = YOLO(weights_path)
    state_dict = yolo_model.model.state_dict()
    
    # 打印权重匹配情况
    missing_keys, unexpected_keys = self.load_state_dict(state_dict, strict=False)
    if len(missing_keys) > 0:
        log.yellow(f"Skipped layers: {missing_keys}")
    if len(unexpected_keys) > 0:
        log.yellow(f"Unexpected keys: {unexpected_keys}")

if __name__ == "__main__":
    train() 