import torch
from misc.log import log
from overrides import override # this could be removed since Python 3.12
from model.base.yolomodel import YoloModel
from model.distillation.teachermodel import YoloTeacherModel
import os


class YoloStudentModel(YoloModel):
    def initTeacherModel(self):
        if self.mcfg.teacherModelFile is None:
            raise ValueError("Teacher model file not set")

        # 创建教师模型配置
        teacher_mcfg = self.mcfg.__class__()
        for key, value in vars(self.mcfg).items():
            setattr(teacher_mcfg, key, value)
        
        # 教师模型也使用Swin backbone，但是使用完整大小 (w=1.0)
        teacher_mcfg.backbone_type = "swin"
        teacher_mcfg.modelName = "base"  # 确保使用基础模型
        teacher_mcfg.w = 1.0  # 使用完整大小的backbone
        
        # 创建教师模型
        from model.base.yolomodel import YoloModel
        self.teacher = YoloModel(teacher_mcfg)
        
        # 获取教师模型文件的绝对路径
        absolute_teacher_model_file = os.path.join(self.mcfg.root, self.mcfg.teacherModelFile)
        if not os.path.exists(absolute_teacher_model_file):
            raise ValueError("Teacher model file not exists: {}".format(absolute_teacher_model_file))
            
        # 加载教师模型权重
        self.teacher.load(absolute_teacher_model_file)
        self.teacher.setInferenceMode(True)  # 设置为推理模式
        
        return self.teacher

    def __init__(self, mcfg):
        super().__init__(mcfg)
        self.teacherModel = self.initTeacherModel()

    def getTrainLoss(self):
        from train.distilloss import DistillationDetectionLoss
        return DistillationDetectionLoss(self.mcfg, self)

    @override
    def forward(self, x):
        if self.inferenceMode:
            with torch.no_grad():
                # Student forward pass for inference
                s_backbone_feat_tuple = self.backbone.forward(x) # (feat1, feat2, feat3)
                s_neck_feat_tuple = self.neck.forward(*s_backbone_feat_tuple) # (C, X, Y, Z)
                s_response_maps_tuple = self.head.forward(s_neck_feat_tuple[1], s_neck_feat_tuple[2], s_neck_feat_tuple[3]) # (xo, yo, zo)
                return s_response_maps_tuple # Return only student's detection head outputs

        # Training mode
        # Student forward pass
        s_backbone_feat_tuple = self.backbone.forward(x) # (feat1, feat2, feat3)
        s_neck_feat_tuple = self.neck.forward(*s_backbone_feat_tuple) # (C, X, Y, Z)
        s_response_maps_tuple = self.head.forward(s_neck_feat_tuple[1], s_neck_feat_tuple[2], s_neck_feat_tuple[3]) # (s_xo, s_yo, s_zo)

        # Teacher forward pass
        with torch.no_grad(): # Ensure teacher is not trained and no gradients flow
            # Get teacher's feature maps directly from backbone and neck
            t_backbone_feat_tuple = self.teacherModel.backbone.forward(x)
            t_neck_feat_tuple = self.teacherModel.neck.forward(*t_backbone_feat_tuple)
            # Get teacher's response maps
            t_response_maps_tuple = self.teacherModel.head.forward(t_neck_feat_tuple[1], t_neck_feat_tuple[2], t_neck_feat_tuple[3])

        # Package student outputs for DistillationDetectionLoss
        student_predictions = (s_response_maps_tuple, list(s_neck_feat_tuple))

        # Package teacher outputs for DistillationDetectionLoss
        teacher_predictions = (t_response_maps_tuple, list(t_neck_feat_tuple))
        
        return student_predictions, teacher_predictions

    @override
    def load(self, modelFile):
        if modelFile is None:
            raise ValueError("Model file not set")
            
        absolute_model_file_path = os.path.join(self.mcfg.root, modelFile) if not os.path.isabs(modelFile) else modelFile
        
        if not os.path.exists(absolute_model_file_path):
            log.yellow("Student model file not exists, will train from scratch")
            return self
            
        state_dict = torch.load(absolute_model_file_path, weights_only=True)
        missingKeys, unexpectedKeys = self.load_state_dict(state_dict, strict=False)
        
        if len(missingKeys) > 0:
            log.yellow("Missing keys when loading student model:")
            for k in missingKeys:
                log.yellow(f"  {k}")
        
        return self
