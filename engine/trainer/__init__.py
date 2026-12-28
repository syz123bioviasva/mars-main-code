from .base import MarsBaseTrainer
from .distill_trainer import MarsDistillTrainer

def getTrainer(mcfg):
    if hasattr(mcfg, 'modelName') and mcfg.modelName == "distillation":
        return MarsDistillTrainer(mcfg)
    # Default to MarsBaseTrainer if not specified or if modelName is different
    return MarsBaseTrainer(mcfg)
