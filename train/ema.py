import torch
import copy
from misc.log import log

class ModelEMA:
    def __init__(self, model, decay=0.9999):
        """
        Args:
            model: 要进行EMA的模型
            decay: EMA衰减率，默认0.9999
        """
        self.ema = copy.deepcopy(model)
        self.ema.eval()
        self.decay = decay
        self.ema_state = copy.deepcopy(model.state_dict())
        self.updates = 0

        # 将EMA模型参数设置为不需要梯度
        for p in self.ema.parameters():
            p.requires_grad_(False)

    def update(self, model):
        """更新EMA模型参数"""
        self.updates += 1
        d = self.decay

        with torch.no_grad():
            msd = model.state_dict()
            for k, v in self.ema_state.items():
                if v.dtype.is_floating_point:  # 只对浮点类型参数进行EMA
                    v *= d
                    v += (1.0 - d) * msd[k].detach()

        self.ema.load_state_dict(self.ema_state)

    def update_attr(self, model):
        """更新EMA模型的属性"""
        for k in model.__dict__.keys():
            if not k.startswith('_'):
                setattr(self.ema, k, getattr(model, k)) 