import torch
from misc.bbox import bboxDecode, nonMaxSuppression


class DetectionPredictor(object):
    def __init__(self, mcfg, model):
        self.mcfg = mcfg
        self.model = model
        self.model.setInferenceMode(True)

    def predictRaw(self, images):
        with torch.no_grad():
            preds = self.model(images)

        batchSize = preds[0].shape[0]
        no = self.mcfg.nc + self.mcfg.regMax * 4

        predBoxDistribution, predClassScores = torch.cat([xi.view(batchSize, no, -1) for xi in preds], 2).split((self.mcfg.regMax * 4, self.mcfg.nc), 1)
        predBoxDistribution = predBoxDistribution.permute(0, 2, 1).contiguous() # (batchSize, 8400, regMax * 4)
        predClassScores = predClassScores.sigmoid().permute(0, 2, 1).contiguous() # (batchSize, 8400, nc)

        # generate predicted bboxes
        predBboxes = bboxDecode(self.model.anchorPoints, predBoxDistribution, self.model.proj) # (batchSize, 8400, 4)
        predBboxes = predBboxes * self.model.anchorStrides

        # DEBUG: Print max class score before NMS
        if predClassScores.numel() > 0:
            print(f"DEBUG: Max predClassScore before NMS: {torch.max(predClassScores)}")
        else:
            print(f"DEBUG: predClassScores is empty before NMS")
        print(f"DEBUG: scoreThres for NMS: {0.01}") # Explicitly print threshold used

        results = nonMaxSuppression(
            predClassScores=predClassScores,
            predBboxes=predBboxes,
            scoreThres=0.01,
            iouThres=0.4,
            maxDetect=50,
        )

        return results
