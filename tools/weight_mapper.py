import os
import sys
import torch
import re
from collections import defaultdict
from tabulate import tabulate

def load_yolov8_weights(weights_path):
    """Load YOLOv8 weights"""
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Weights file not found: {weights_path}")
    
    print(f"Loading YOLOv8 weights from: {weights_path}")
    state_dict = torch.load(weights_path)
    
    if isinstance(state_dict, dict) and 'model' in state_dict:
        if hasattr(state_dict['model'], 'state_dict'):
            state_dict = state_dict['model'].state_dict()
        else:
            state_dict = state_dict['model']
    return state_dict

def create_parameter_mapping():
    """Create mapping rules between YOLOv8 and custom model parameters"""
    # Basic mapping rules for backbone
    mapping_rules = {
        # Stem mapping
        r'model.0': 'backbone.stem',
        
        # Stage1 mapping (model.1 -> backbone.stage1)
        r'model.1': 'backbone.stage1.0',
        r'model.2': 'backbone.stage1.1',
        
        # Stage2 mapping
        r'model.3': 'backbone.stage2.0',
        r'model.4': 'backbone.stage2.1',
        
        # Stage3 mapping
        r'model.5': 'backbone.stage3.0',
        r'model.6': 'backbone.stage3.1',
        
        # Stage4 mapping
        r'model.7': 'backbone.stage4.0',
        r'model.8': 'backbone.stage4.1',
        
        # Neck mapping
        r'model.9': 'neck.conv_y',
        r'model.10': 'neck.y_layers.0',
        r'model.11': 'neck.y_layers.1',
        
        r'model.12': 'neck.conv_x',
        r'model.13': 'neck.x_layers.0',
        r'model.14': 'neck.x_layers.1',
        
        r'model.15': 'neck.conv_c',
        r'model.16': 'neck.c_layers.0',
        r'model.17': 'neck.c_layers.1',
        
        # Head mapping
        r'model.22.cv2': 'head.bboxHead',
        r'model.22.cv3': 'head.classifyHead',
    }
    
    # Layer type mapping
    layer_type_mapping = {
        'conv': 'conv',
        'bn': 'bn',
        'weight': 'weight',
        'bias': 'bias',
        'running_mean': 'running_mean',
        'running_var': 'running_var',
    }
    
    return mapping_rules, layer_type_mapping

def map_parameter_name(yolo_name, mapping_rules):
    """Map YOLOv8 parameter name to custom model parameter name"""
    # Try to match the base module name
    custom_name = yolo_name
    for yolo_pattern, custom_pattern in mapping_rules.items():
        if re.match(yolo_pattern, yolo_name):
            custom_name = re.sub(f"^{yolo_pattern}", custom_pattern, yolo_name)
            break
    
    return custom_name

def create_state_dict_mapping(yolo_state_dict, mapping_rules, layer_type_mapping):
    """Create mapping between YOLOv8 and custom model state dicts"""
    mapped_state_dict = {}
    unmapped_params = []
    
    for yolo_name, param in yolo_state_dict.items():
        try:
            custom_name = map_parameter_name(yolo_name, mapping_rules)
            if custom_name != yolo_name:  # If mapping was successful
                mapped_state_dict[custom_name] = param
            else:
                unmapped_params.append(yolo_name)
        except Exception as e:
            print(f"Error mapping parameter {yolo_name}: {str(e)}")
            unmapped_params.append(yolo_name)
    
    return mapped_state_dict, unmapped_params

def save_mapping_analysis(mapped_dict, unmapped_params, output_file):
    """Save mapping analysis to file"""
    with open(output_file, 'w', encoding='utf-8') as f:
        # Write mapped parameters
        f.write("="*20 + " Mapped Parameters " + "="*20 + "\n")
        rows = [[name, param.shape] 
                for name, param in mapped_dict.items()]
        f.write(tabulate(rows, headers=['Parameter Name', 'Shape'],
                        tablefmt='grid'))
        
        # Write unmapped parameters
        f.write("\n\n" + "="*20 + " Unmapped Parameters " + "="*20 + "\n")
        for param in unmapped_params:
            f.write(f"{param}\n")

def main():
    # Paths
    weights_path = "E://item//marsmain//mars-main//marsdata//yolov8n.pt"
    output_dir = "weight_mapping"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Load YOLOv8 weights
    yolo_state_dict = load_yolov8_weights(weights_path)
    
    # Create mapping rules
    mapping_rules, layer_type_mapping = create_parameter_mapping()
    
    # Create state dict mapping
    mapped_state_dict, unmapped_params = create_state_dict_mapping(
        yolo_state_dict, mapping_rules, layer_type_mapping)
    
    # Save mapping analysis
    output_file = os.path.join(output_dir, "parameter_mapping.txt")
    save_mapping_analysis(mapped_state_dict, unmapped_params, output_file)
    
    # Save mapped weights
    mapped_weights_path = os.path.join(output_dir, "mapped_weights.pth")
    torch.save(mapped_state_dict, mapped_weights_path)
    
    print(f"\nMapping analysis saved to: {output_file}")
    print(f"Mapped weights saved to: {mapped_weights_path}")
    print(f"\nTotal parameters: {len(yolo_state_dict)}")
    print(f"Mapped parameters: {len(mapped_state_dict)}")
    print(f"Unmapped parameters: {len(unmapped_params)}")

if __name__ == "__main__":
    main() 