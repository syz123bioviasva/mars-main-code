import os
from config import mconfig

# 将函数定义为模块级别的属性
mcfg = lambda tags: _create_config(tags)

def _create_config(tags):
    mcfg = mconfig.ModelConfig()

    mcfg.phase = "nano" # DO NOT MODIFY
    mcfg.trainSplitName = "train" # DO NOT MODIFY
    mcfg.validationSplitName = "validation" # DO NOT MODIFY
    mcfg.testSplitName = "test" # DO NOT MODIFY

    # data setup
    # Paths are now relative to 'marsdata' and use Linux separators.
    # Adding 'cvdata/' prefix as per user clarification
    mcfg.imageDir = "cvdata/mar20/images"
    mcfg.annotationDir = "cvdata/mar20/annotations"
    mcfg.classList = ["A{}".format(x) for x in range(1, 21)] # DO NOT MODIFY
    mcfg.subsetMap = { # DO NOT MODIFY
        "train": "cvdata/mar20/splits/v5/train.txt",
        "validation": "cvdata/mar20/splits/v5/validation.txt",
        "test": "cvdata/mar20/splits/v5/test.txt",
        "small": "cvdata/mar20/splits/v5/small.txt",
    }

    if "full" in tags:
        mcfg.modelName = "base"
        mcfg.maxEpoch = 200  # 增加到200轮
        mcfg.backboneFreezeEpochs = [x for x in range(0, 100)]  # 前100轮冻结backbone
        mcfg.lossWeights = (8.0, 1.5, 1.5)  # 保持当前最佳loss权重
        mcfg.baseLearningRate = 5e-3  # 保持当前学习率

    if "teacher" in tags:
        mcfg.modelName = "base"
        mcfg.backbone_type = "swin"  # 教师模型使用Swin-T作为backbone
        mcfg.w = 1.0  # 使用完整大小的Swin-T
        mcfg.maxEpoch = 600 # Modified for quick experiment
        mcfg.backboneFreezeEpochs = [x for x in range(0, 100)]
        mcfg.trainSelectedClasses = ["A{}".format(x) for x in range(1, 11)] # DO NOT MODIFY
        mcfg.checkpointModelFile = None  # 确保不使用 full 的权重
        mcfg.nobuf = True  # 确保不使用缓存的权重

    if "distillation" in tags:
        mcfg.modelName = "distillation"
        # 使用教师模型的权重文件（使用相对路径）
        mcfg.teacherModelFile = "c1.nano.teacher/__cache__/best_weights.pth"
        mcfg.checkpointModelFile = "c1.nano.teacher/__cache__/best_weights.pth"
        # 学生模型使用小型Swin-T作为backbone
        mcfg.backbone_type = "swin"
        mcfg.w = 1.0  # 使用完整大小的Swin-T，与教师模型保持一致
        
        # 蒸馏模型配置
        mcfg.distilLossWeights = (1.0, 0.8, 0.15)  # 增加特征蒸馏和响应蒸馏的权重
        mcfg.cwdTemperature = 3.5  # 提高温度参数，使软标签分布更平滑
        mcfg.maxEpoch = 800  # 增加训练轮数到800轮
        mcfg.backboneFreezeEpochs = [x for x in range(0, 25)]
        mcfg.epochValidation = False # DO NOT MODIFY
        mcfg.trainSplitName = "small" # DO NOT MODIFY
        mcfg.teacherClassIndexes = [x for x in range(0, 10)] # DO NOT MODIFY

    return mcfg