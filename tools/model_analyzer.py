import os
import sys
import torch
import datetime
from collections import defaultdict
from tabulate import tabulate

# Add parent directory to path to import project modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.base.yolomodel import YoloModel
from config.mconfig import ModelConfig

class ModelAnalyzer:
    def __init__(self, model, output_file):
        self.model = model
        self.output_file = output_file
        self.param_info = defaultdict(list)
        self.module_params = defaultdict(list)
        
    def write_section(self, title, content):
        """Helper method to write a section to file"""
        with open(self.output_file, 'a', encoding='utf-8') as f:
            f.write("\n" + "="*20 + f" {title} " + "="*20 + "\n")
            f.write(content + "\n")
        
    def analyze_parameters(self):
        """Analyze all parameters in the model"""
        rows = []
        for name, param in self.model.named_parameters():
            module_name = name.split('.')[0]
            self.module_params[module_name].append((name, param.shape))
            rows.append([name, str(param.shape), param.numel()])
        
        table = tabulate(rows, headers=['Parameter Name', 'Shape', 'Number of Elements'], 
                        tablefmt='grid')
        self.write_section("Complete Parameter List", table)
                      
    def analyze_modules(self):
        """Analyze parameters by module"""
        content = []
        for module_name, params in self.module_params.items():
            content.append(f"\n{module_name.upper()} Module:")
            rows = []
            for param_name, shape in params:
                # Remove module prefix for cleaner display
                clean_name = '.'.join(param_name.split('.')[1:])
                rows.append([clean_name, str(shape)])
            content.append(tabulate(rows, headers=['Parameter Name', 'Shape'], 
                                 tablefmt='grid'))
        
        self.write_section("Parameters By Module", "\n".join(content))
                         
    def analyze_structure(self):
        """Analyze model structure with detailed layer information"""
        def get_layer_info(module, prefix=''):
            rows = []
            for name, layer in module.named_children():
                layer_type = layer.__class__.__name__
                num_params = sum(p.numel() for p in layer.parameters())
                rows.append([f"{prefix}{name}", layer_type, num_params])
                # Recursively analyze child layers
                rows.extend(get_layer_info(layer, prefix=f"{prefix}{name}."))
            return rows
            
        rows = get_layer_info(self.model)
        table = tabulate(rows, headers=['Layer Name', 'Type', 'Parameters'], 
                        tablefmt='grid')
        self.write_section("Detailed Model Structure", table)
                      
    def analyze_patterns(self):
        """Analyze common parameter patterns"""
        content = []
        
        # Common parameter patterns
        patterns = {
            'Backbone Conv Weights': 'backbone.*conv.*weight',
            'Backbone BN Weights': 'backbone.*bn.*weight',
            'Neck Conv Weights': 'neck.*conv.*weight',
            'Head Conv Weights': 'head.*conv.*weight',
        }
        
        for name, pattern in patterns.items():
            content.append(f"\n{name}:")
            content.append(f"Pattern: {pattern}")
            # Find matching parameters
            matching = [param_name for param_name, _ in self.model.named_parameters() 
                       if pattern in param_name]
            if matching:
                content.append("Matching parameters:")
                for param in matching[:3]:  # Show first 3 matches
                    content.append(f"  - {param}")
                if len(matching) > 3:
                    content.append(f"  ... and {len(matching)-3} more")
        
        self.write_section("Common Parameter Patterns", "\n".join(content))

def main():
    # Create output directory if it doesn't exist
    output_dir = "model_analysis"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Create output file with timestamp
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"model_structure_{timestamp}.txt")
    
    # Create model configuration with default values
    mcfg = ModelConfig()
    mcfg.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mcfg.phase = "nano"  # Using nano as default
    mcfg.nc = 20  # Number of classes
    mcfg.regMax = 16  # Default regression max value
    mcfg.inputShape = (640, 640)  # Default input shape
    
    # Create model
    model = YoloModel(mcfg)
    
    # Create analyzer
    analyzer = ModelAnalyzer(model, output_file)
    
    # Write basic model info
    total_params = sum(p.numel() for p in model.parameters())
    analyzer.write_section("Model Summary", f"Total Parameters: {total_params:,}")
    
    # Run analysis
    analyzer.analyze_parameters()
    analyzer.analyze_modules()
    analyzer.analyze_structure()
    analyzer.analyze_patterns()
    
    print(f"\nAnalysis complete! Results have been saved to: {output_file}")

if __name__ == "__main__":
    main() 