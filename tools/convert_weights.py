import torch
from ultralytics import YOLO
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.mconfig import MarsConfig
from factory.modelfactory import MarsModelFactory

def convert_weights():
    # 1. Load official YOLOv8 model
    yolo_model = YOLO('yolov8n.pt')
    yolo_state_dict = yolo_model.model.state_dict()
    
    # 2. Create our model
    mcfg = MarsConfig()
    our_model = MarsModelFactory.loadNewModel(mcfg)
    
    # 3. Load and adapt weights
    our_model.loadYolov8Weights('yolov8n.pt')
    
    # 4. Save adapted weights
    save_path = "marsdata/converted_weights.pth"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Save the entire model state
    torch.save({
        'model_state_dict': our_model.state_dict(),
        'config': mcfg.__dict__
    }, save_path)
    
    print(f"Converted weights saved to {save_path}")

if __name__ == "__main__":
    convert_weights() 