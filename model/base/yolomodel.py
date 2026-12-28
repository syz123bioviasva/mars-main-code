import os
import torch
import torch.nn as nn
from misc.log import log
from misc.bbox import makeAnchors
from model.base.backbone import Backbone
from model.base.swin_backbone import SwinBackbone
from model.base.neck import Neck
from model.base.head import DetectHead


class YoloModelPhaseSetup(object):
    @staticmethod
    def getModelWRN(phase):
        """
        Reference: resources/yolov8.jpg
        @return (w, r, n), note that n = 3 x d
        """
        if phase == "nano":
            return (0.25, 2, 1)
        if phase == "small":
            return (0.5, 2, 1)
        if phase == "medium":
            return (0.75, 1.5, 2)
        if phase == "large":
            return (1, 1, 3)
        if phase == "extended":
            return (1.25, 1, 3)
        raise ValueError("Invalid model phase: {}".format(phase))


class YoloModel(nn.Module):
    def __init__(self, mcfg):
        super(YoloModel, self).__init__()
        self.mcfg = mcfg
        self.inferenceMode = False
        
        # 添加层级步长属性
        self.layerStrides = [8, 16, 32]  # YOLO的三个检测层的步长
        
        # 获取模型宽度，如果没有设置则使用默认值
        w = getattr(mcfg, 'w', 0.25)
        r = 2
        n = 1
        
        # Create backbone
        if hasattr(mcfg, 'backbone_type') and mcfg.backbone_type == "swin":
            from model.base.swin_backbone import SwinBackbone
            self.backbone = SwinBackbone(w=w, r=r, n=n)
            log.inf(f"Using Swin Transformer as backbone with width={w}")
        else:
            from model.base.backbone import Backbone
            self.backbone = Backbone(w=w, r=r, n=n)
            log.inf(f"Using ResNet as backbone with width={w}")
            
        # Create neck
        from model.base.neck import Neck
        self.neck = Neck(w=w, r=r, n=n, backbone_type=getattr(mcfg, 'backbone_type', 'resnet'))
        
        # Create head
        from model.base.head import DetectHead
        self.head = DetectHead(
            w=w,
            r=r,
            nc=self.mcfg.nc,  # 使用配置中的类别数
            regMax=self.mcfg.regMax,  # 使用配置中的regMax值
            backbone_type=getattr(mcfg, 'backbone_type', 'resnet')  # 传入backbone类型
        )
        
        # 计算投影向量
        self.proj = torch.arange(self.mcfg.regMax, dtype=torch.float).to(self.mcfg.device)
        self.scaleTensor = torch.tensor(self.mcfg.inputShape, device=self.mcfg.device, dtype=torch.float)[[1, 0, 1, 0]]
        
        # 计算锚点和步长
        grid_sizes = [(self.mcfg.inputShape[0] // stride, self.mcfg.inputShape[1] // stride) for stride in self.layerStrides]
        self.anchorPoints, self.anchorStrides = makeAnchors(
            grid_sizes,
            self.layerStrides,
            grid_cell_offset=0.5
        )
        
        # 将锚点和步长移到正确的设备上
        self.anchorPoints = self.anchorPoints.to(self.mcfg.device)
        self.anchorStrides = self.anchorStrides.to(self.mcfg.device)

    def getTrainLoss(self):
        from train.loss import DetectionLoss
        return DetectionLoss(self.mcfg, self)

    def setInferenceMode(self, flag):
        self.inferenceMode = flag
        if self.inferenceMode:
            self.eval()
        else:
            self.train()
        return self

    def freezeBackbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        log.grey("Backbone of Yolo model has been freezed.")

    def unfreezeBackbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = True
        log.grey("Backbone of Yolo model has been unfreezed.")

    def forward(self, x):
        if self.inferenceMode:
            with torch.no_grad():
                return self.forwardInternal(x)
        return self.forwardInternal(x)

    def forwardInternal(self, x):
        """
        Input shape: (B, 3, 640, 640)
        Output shape:
            xo: (B, nc + regMax * 4, 80, 80)
            yo: (B, nc + regMax * 4, 40, 40)
            zo: (B, nc + regMax * 4, 20, 20)
        """
        if hasattr(self.mcfg, 'backbone_type') and self.mcfg.backbone_type == "swin":
            # Swin backbone returns 3 feature maps directly
            feat1, feat2, feat3 = self.backbone.forward(x)
        else:
            # ResNet backbone returns 4 feature maps
            _, feat1, feat2, feat3 = self.backbone.forward(x)
            
        _, X, Y, Z = self.neck.forward(feat1, feat2, feat3)
        xo, yo, zo = self.head.forward(X, Y, Z)
        return xo, yo, zo

    def save(self, modelFile, verbose=False):
        torch.save(self.state_dict(), modelFile)
        if verbose:
            log.inf("Yolo model state saved at {}".format(modelFile))

    def load(self, modelFile):
        modelState = torch.load(modelFile, weights_only=True)
        self.load_state_dict(modelState)
        return self

    def loadPretrained(self, modelFile):
        log.info(f"Load pretrained yolov5 model from {modelFile}")
        modelState = torch.load(modelFile, weights_only=True)
        self.load_state_dict(modelState, strict=False)
