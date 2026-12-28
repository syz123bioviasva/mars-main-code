import os
import sys
import torch
import datetime
from collections import defaultdict
from tabulate import tabulate

def load_yolov8_model(weights_path):
    """Load YOLOv8 model from weights file"""
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Weights file not found: {weights_path}")
    
    print(f"Loading weights from: {weights_path}")
    state_dict = torch.load(weights_path)
    
    if isinstance(state_dict, dict) and 'model' in state_dict:
        print("Found 'model' key in state dict, using model.state_dict()")
        if hasattr(state_dict['model'], 'state_dict'):
            state_dict = state_dict['model'].state_dict()
        else:
            state_dict = state_dict['model']
    return state_dict

class Yolov8Analyzer:
    def __init__(self, state_dict, output_file):
        self.state_dict = state_dict
        self.output_file = output_file
        self.module_params = defaultdict(list)
        self._analyze_modules()
        
    def _analyze_modules(self):
        """Pre-analyze and categorize parameters by module"""
        for name, param in self.state_dict.items():
            # Split parameter name into parts
            parts = name.split('.')
            module_name = parts[0]  # First part is usually the module name
            self.module_params[module_name].append((name, param.shape))
    
    def write_section(self, title, content):
        """Write a section to the output file"""
        with open(self.output_file, 'a', encoding='utf-8') as f:
            f.write("\n" + "="*20 + f" {title} " + "="*20 + "\n")
            f.write(content + "\n")
    
    def analyze_parameters(self):
        """Analyze all parameters in the model"""
        rows = []
        total_params = 0
        for name, param in self.state_dict.items():
            num_params = param.numel()
            total_params += num_params
            rows.append([name, str(param.shape), num_params])
        
        # Add total parameters row
        rows.append(["TOTAL", "", total_params])
        
        table = tabulate(rows, headers=['Parameter Name', 'Shape', 'Number of Elements'],
                        tablefmt='grid')
        self.write_section("Complete Parameter List", table)
        
    def analyze_modules(self):
        """Analyze parameters grouped by module"""
        content = []
        for module_name, params in self.module_params.items():
            content.append(f"\n{module_name.upper()} Module:")
            rows = []
            module_total = 0
            for param_name, shape in params:
                # Calculate number of parameters
                num_params = torch.Size(shape).numel()
                module_total += num_params
                # Remove module prefix for cleaner display
                clean_name = '.'.join(param_name.split('.')[1:])
                rows.append([clean_name, str(shape), num_params])
            
            # Add module total
            rows.append(["MODULE TOTAL", "", module_total])
            
            content.append(tabulate(rows, 
                                 headers=['Parameter Name', 'Shape', 'Parameters'],
                                 tablefmt='grid'))
        
        self.write_section("Parameters By Module", "\n".join(content))
    
    def analyze_layer_types(self):
        """Analyze different types of layers present in the model"""
        layer_types = defaultdict(list)
        
        for name, param in self.state_dict.items():
            # Try to identify layer type from parameter name
            if 'conv' in name:
                layer_type = 'Convolution'
            elif 'bn' in name:
                layer_type = 'Batch Normalization'
            elif 'dfl' in name:
                layer_type = 'Distribution Focal Loss'
            else:
                layer_type = 'Other'
            
            layer_types[layer_type].append((name, param.shape))
        
        content = []
        for layer_type, params in layer_types.items():
            content.append(f"\n{layer_type} Layers:")
            rows = []
            for name, shape in params:
                rows.append([name, str(shape)])
            content.append(tabulate(rows, headers=['Parameter Name', 'Shape'],
                                 tablefmt='grid'))
        
        self.write_section("Layer Types Analysis", "\n".join(content))
    
    def analyze_patterns(self):
        """Analyze common parameter patterns"""
        content = []
        patterns = {
            'Convolution Weights': 'conv.*weight',
            'Convolution Bias': 'conv.*bias',
            'Batch Norm Weights': 'bn.*weight',
            'Batch Norm Bias': 'bn.*bias',
            'Batch Norm Running Mean': 'bn.*running_mean',
            'Batch Norm Running Var': 'bn.*running_var',
            'DFL Parameters': 'dfl.*'
        }
        
        for name, pattern in patterns.items():
            matching = [param_name for param_name in self.state_dict.keys() 
                       if pattern in param_name]
            if matching:
                content.append(f"\n{name}:")
                content.append(f"Pattern: {pattern}")
                content.append("Matching parameters:")
                for param in matching[:5]:  # Show first 5 matches
                    shape = self.state_dict[param].shape
                    content.append(f"  - {param} {shape}")
                if len(matching) > 5:
                    content.append(f"  ... and {len(matching)-5} more")
        
        self.write_section("Parameter Patterns", "\n".join(content))

def main():
    # Define paths
    weights_path = "E://item//marsmain//mars-main//marsdata//yolov8n.pt"
    
    # Create output directory
    output_dir = "yolov8_analysis"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Create output file with timestamp
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"yolov8_structure_{timestamp}.txt")
    
    try:
        # Load model state dict
        state_dict = load_yolov8_model(weights_path)
        
        # Create analyzer
        analyzer = Yolov8Analyzer(state_dict, output_file)
        
        # Run analysis
        print("Analyzing YOLOv8 model structure...")
        analyzer.analyze_parameters()
        analyzer.analyze_modules()
        analyzer.analyze_layer_types()
        analyzer.analyze_patterns()
        
        print(f"\nAnalysis complete! Results have been saved to: {output_file}")
        
    except Exception as e:
        print(f"Error analyzing model: {str(e)}")
        raise

if __name__ == "__main__":
    main() 