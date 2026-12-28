import os
import torch


class ModelConfig(object):
    def __init__(self):
        self.trainer = "base"
        self.nobuf = True  # 强制不使用缓存的检查点

        self.user = None
        self.seed = 859
        self.cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.cuda else "cpu")

        # EMA setup
        self.useEMA = True  # 是否使用EMA
        self.emaDecay = 0.9999  # EMA衰减率

        # data setup
        self.imageDir = None
        self.annotationDir = None
        self.classList = None
        self.subsetMap = {}
        self.dcore = 10
        self.suffix = ".jpg"

        # model setup
        self.modelName = "base" # distillation
        self.phase = "nano"
        self.inputShape = (640, 640)
        self.regMax = 16

        # distillation model setup
        self.teacherModelFile = None
        self.distilLossWeights = None
        self.teacherClassIndexes = None
        self.cwdTemperature = 1.0 # Default temperature for Channel-wise Distillation

        # train setup
        self.talTopk = 10
        self.lossWeights = (7.5, 0.5, 1.5) # box, cls, dfl
        self.startEpoch = 0
        self.maxEpoch = 600
        self.backboneFreezeEpochs = []
        self.distilEpochs = []
        self.batchSize = 32
        self.optimizerType = "SGD"
        self.optimizerMomentum = 0.937
        self.optimizerWeightDecay = 5e-4
        self.schedulerType = "COS"
        self.baseLearningRate = 1e-2
        self.minLearningRate = self.baseLearningRate * 1e-2
        self.epochValidation = True
        self.trainSelectedClasses = None
        self.distilSelectedClasses = None
        self.checkpointModelFile = None

        # eval setup
        self.testSelectedClasses = None
        self.minIou = 0.5
        self.paintImages = False

        # dataset splits
        self.trainSplitName = "train"
        self.validationSplitName = "validation"
        self.testSplitName = "test"
        self.distilSplitName = "c10new"

        # enriched by factory
        self.mode = None
        self.root = None
        self.cfgname = None
        self.nc = None

        # backbone 类型选择
        self.backbone_type = "resnet"  # 可选: "resnet" 或 "swin"

    def enrichTags(self, tags):
        for tag in tags:
            tokens = tag.split("@")
            if tokens[0] == "cuda":
                    self.device = torch.device("cuda:{}".format(tokens[1]))
            elif tokens[0] == "batch":
                    self.batchSize = int(tokens[1])
            elif tokens[0] == "phase":
                    self.phase = int(tokens[1])
        return self

    def finalize(self, tags):
        self.enrichTags(tags)

        if self.root is None:
            raise ValueError("Root not set")
        if self.mode is None:
            raise ValueError("Mode not set")
        if self.cfgname is None:
            raise ValueError("Cfgname not set")
        if self.phase is None:
            raise ValueError("Phase not set")
        if self.inputShape[0] == 0 or self.inputShape[0] % 32 != 0 or self.inputShape[1] == 0 or self.inputShape[1] % 32 != 0:
            raise ValueError("Invalid input shape, must be positive mutiples of 32: inputShape={}".format(self.inputShape))

        self.cacheDir()
        self.downloadDir()
        self.evalDir()

        if self.imageDir is None:
            raise ValueError("Image directory not set")
        if self.annotationDir is None:
            raise ValueError("Annotation directory not set")
        if self.classList is None:
            raise ValueError("Class list not set")

        if isinstance(self.classList, str):
            actual_classlist_path = os.path.join(self.root, self.classList) # <--- 确保这里使用了 os.path.join(self.root, ...)
            with open(actual_classlist_path) as f:
                self.classList = [x.strip() for x in f.readlines()]
                self.classList = [x for x in self.classList if len(x) > 0]
        if len(self.classList) == 0:
            raise ValueError("Empty class list")
        self.nc = len(self.classList)

        new_subset_map = {}
        for split_name, path_or_list_data in self.subsetMap.items():
            if isinstance(path_or_list_data, str): # It's a path string
                actual_path = os.path.join(self.root, path_or_list_data)
                processed_lines = []
                try:
                    with open(actual_path) as f:
                        for line in f:
                            stripped_line = line.strip()
                            if stripped_line: # Ensure line is not empty after stripping
                                base_name, ext = os.path.splitext(stripped_line)
                                # Common image extensions, add more if needed
                                if ext.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                                    processed_lines.append(base_name)
                                else: # If no recognized extension, assume it's a base name already
                                    processed_lines.append(stripped_line) 
                    new_subset_map[split_name] = processed_lines
                except Exception as e:
                    print(f"Error processing subset file {actual_path}: {e}") # Or use log.red
                    new_subset_map[split_name] = [] # Or handle error as appropriate
            else: # It's already a list of items (hopefully base names)
                new_subset_map[split_name] = path_or_list_data
        self.subsetMap = new_subset_map

        return self

    def cacheDir(self):
        dirpath = os.path.join(self.root, self.cfgname, "__cache__")
        if not os.path.exists(dirpath):
            os.makedirs(dirpath)
        return dirpath

    def downloadDir(self):
        dirpath = os.path.join(self.root, self.cfgname, "__download__")
        if not os.path.exists(dirpath):
            os.makedirs(dirpath)
        return dirpath

    def evalDir(self):
        dirpath = os.path.join(self.root, self.cfgname, "eval")
        if not os.path.exists(dirpath):
            os.makedirs(dirpath)
        return dirpath

    def modelSavePath(self):
        if self.epochValidation:
            return self.epochBestWeightsPath()
        else:
            return self.epochCachePath()

    def epochBestWeightsPath(self):
        return os.path.join(self.cacheDir(), "best_weights.pth")

    def epochCachePath(self):
        return os.path.join(self.cacheDir(), "last_epoch_weights.pth")

    def epochInfoPath(self):
        return os.path.join(self.cacheDir(), "info.txt")
