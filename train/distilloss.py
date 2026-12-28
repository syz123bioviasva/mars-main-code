import torch
from overrides import override # this could be removed since Python 3.12
from train.loss import DetectionLoss # Import DetectionLoss
# We will define or import CWDLoss and ResponseLoss later
import torch.nn as nn
import torch.nn.functional as F # Added for F.mse_loss if used directly, or nn.MSELoss

# TODO: Implement CWDLoss and ResponseLoss
def cwdLoss_TEMP(s_feats, t_feats, mcfg):
    return torch.tensor(0.0, device=s_feats[0].device)

class CWDLoss(nn.Module):
    """
    Channel-wise Distillation Loss - Core KL Divergence part.
    Compares the spatial probability distribution within each channel 
    between student and teacher feature maps.
    """
    def __init__(self, mcfg):
        super().__init__()
        self.mcfg = mcfg
        # Temperature for softening the distributions. Default to 1.0 if not specified.
        self.tau = getattr(mcfg, 'cwdTemperature', 1.0) 
        # KLDivLoss expects log-probabilities as input and probabilities as target.
        self.kl_div_loss = nn.KLDivLoss(reduction='batchmean')
        # Channel adaptation layers for each scale
        self.channel_adapters = {}
        
    def get_adapter_key(self, C_s, C_t, H, W):
        """Get a unique key for the adapter based on input/output dimensions."""
        return f"{C_s}_{C_t}_{H}_{W}"
        
    def adapt_channels(self, s_feat, t_feat):
        """Adapt student feature channels to match teacher's."""
        B, C_s, H, W = s_feat.shape
        B, C_t, H_t, W_t = t_feat.shape
        
        if H != H_t or W != W_t:
            raise ValueError(f"Spatial dimensions mismatch: Student ({H},{W}) vs Teacher ({H_t},{W_t})")
            
        # If channels already match, return as is
        if C_s == C_t:
            return s_feat
            
        # Get adapter key
        key = self.get_adapter_key(C_s, C_t, H, W)
            
        # Create adapter if not exists for this scale
        if key not in self.channel_adapters:
            adapter = nn.Conv2d(C_s, C_t, kernel_size=1, bias=False)
            # Initialize with identity-like mapping
            with torch.no_grad():
                if C_t > C_s:
                    # Expanding channels: repeat student channels
                    repeat_factor = C_t // C_s
                    remainder = C_t % C_s
                    weight = torch.zeros(C_t, C_s, 1, 1)
                    for i in range(C_s):
                        weight[i*repeat_factor:(i+1)*repeat_factor, i, 0, 0] = 1.0 / repeat_factor
                    if remainder > 0:
                        weight[-remainder:, -1, 0, 0] = 1.0 / remainder
                else:
                    # Reducing channels: average groups of teacher channels
                    group_size = C_s // C_t
                    remainder = C_s % C_t
                    weight = torch.zeros(C_t, C_s, 1, 1)
                    for i in range(C_t):
                        weight[i, i*group_size:(i+1)*group_size, 0, 0] = 1.0 / group_size
                    if remainder > 0:
                        weight[-1, -remainder:, 0, 0] = 1.0 / remainder
                adapter.weight.data.copy_(weight)
            adapter = adapter.to(s_feat.device)
            self.channel_adapters[key] = adapter
        
        # Apply channel adaptation
        return self.channel_adapters[key](s_feat)

    def forward(self, s_feature_maps, t_feature_maps):
        """
        Args:
            s_feature_maps (tuple): Tuple of student's feature maps (e.g., (s_C, s_X, s_Y, s_Z)).
            t_feature_maps (tuple): Tuple of teacher's feature maps (e.g., (t_C, t_X, t_Y, t_Z)).
        Returns:
            Tensor: The computed Channel-wise Distillation Loss.
        """
        if len(s_feature_maps) > 0:
            device = s_feature_maps[0].device
        elif len(t_feature_maps) > 0:
            device = t_feature_maps[0].device
        else:
            device = self.mcfg.device
        
        total_loss = torch.tensor(0.0, device=device)
        num_scales = len(s_feature_maps)

        if num_scales == 0:
            return total_loss

        if num_scales != len(t_feature_maps):
            raise ValueError(f"CWDLoss: Student ({num_scales}) and Teacher ({len(t_feature_maps)}) feature maps count mismatch.")

        for i in range(num_scales):
            s_feat = s_feature_maps[i]
            t_feat = t_feature_maps[i].detach()

            # Adapt student channels to match teacher
            s_feat = self.adapt_channels(s_feat, t_feat)
            
            B, C, H, W = s_feat.shape
            if C == 0:
                continue
            
            # Flatten spatial dimensions: (B, C, H*W)
            s_feat_flat = s_feat.view(B, C, H * W)
            t_feat_flat = t_feat.view(B, C, H * W)

            # Apply temperature scaling and compute log-softmax for student, softmax for teacher
            s_log_softmax = F.log_softmax(s_feat_flat / self.tau, dim=2)
            t_softmax = F.softmax(t_feat_flat / self.tau, dim=2)
            
            scale_loss = self.kl_div_loss(s_log_softmax, t_softmax)
            total_loss += scale_loss
            
        return total_loss / num_scales if num_scales > 0 else torch.tensor(0.0, device=device)

class ResponseLoss(nn.Module):
    def __init__(self, mcfg):
        super().__init__()
        self.mcfg = mcfg
        self.loss_func = nn.MSELoss(reduction='mean') # Using L2 loss

    def forward(self, s_response_maps, t_response_maps):
        """
        Calculates the response distillation loss using MSE between student and teacher detection heads.
        Args:
            s_response_maps (tuple): Tuple of student's response maps (e.g., (s_xo, s_yo, s_zo)).
            t_response_maps (tuple): Tuple of teacher's response maps (e.g., (t_xo, t_yo, t_zo)).
        Returns:
            Tensor: The computed response distillation loss.
        """
        total_loss = torch.tensor(0.0, device=s_response_maps[0].device if len(s_response_maps) > 0 else self.mcfg.device)
        
        num_scales = len(s_response_maps)
        if num_scales == 0:
            return total_loss # No response maps to compare

        if num_scales != len(t_response_maps):
            raise ValueError(f"Student ({num_scales}) and Teacher ({len(t_response_maps)}) response maps count mismatch.")

        for i in range(num_scales):
            s_map = s_response_maps[i]
            t_map = t_response_maps[i].detach() # Detach teacher's output

            if s_map.shape != t_map.shape:
                # This might indicate an architectural mismatch not suitable for this direct distillation.
                # Or an error in how YoloStudentModel.forward packages these maps.
                raise ValueError(f"Shape mismatch at scale {i}: Student {s_map.shape}, Teacher {t_map.shape}")
            
            scale_loss = self.loss_func(s_map, t_map)
            total_loss += scale_loss
            
        return total_loss / num_scales if num_scales > 0 else torch.tensor(0.0, device=total_loss.device)

class DistillationDetectionLoss(nn.Module):
    def __init__(self, mcfg, model):
        super().__init__()
        self.mcfg = mcfg
        self.model = model # Store the student model instance
        self.histMode = False

        # 1. Student's own task loss
        # The DetectionLoss class needs the model instance itself for anchors, strides etc.
        self.detectionLoss = DetectionLoss(mcfg, model)

        # 2. Feature Distillation Loss (Placeholder for now)
        # self.cwdLoss = CWDLoss(self.mcfg.device) 

        # 3. Response Distillation Loss (Placeholder for now)
        # self.respLoss = ResponseLoss(self.mcfg.device, self.mcfg.nc, self.mcfg.teacherClassIndexes)
        
        # For now, let's define dummy loss components if they are not available
        # to prevent AttributeError if the __call__ method tries to use them.
        # We will replace these with actual implementations later.
        self.cwdLoss = CWDLoss(self.mcfg) # Instantiate the new CWDLoss
        self.respLoss = ResponseLoss(self.mcfg)
        self.last_loss_components = torch.zeros(3, device=self.mcfg.device)

    @override
    def __call__(self, preds_tuple, targets):
        """
        Args:
            preds_tuple (tuple): A tuple containing (student_predictions, teacher_predictions).
                                 student_predictions: (student_response_maps, student_feature_maps)
                                 teacher_predictions: (teacher_response_maps, teacher_feature_maps)
                                 Each *_response_maps is a tuple of tensors from different detection heads.
                                 Each *_feature_maps is a tuple of tensors from different feature levels.
            targets (Tensor): Ground truth labels for the images.
        Returns:
            total_loss (Tensor): The combined distillation loss.
        """
        s_preds, t_preds = preds_tuple
        s_response_maps, s_feature_maps = s_preds
        t_response_maps, t_feature_maps = t_preds

        loss_values = torch.zeros(3, device=self.mcfg.device)

        # 1. Student's own task loss
        loss_task = self.detectionLoss(s_response_maps, targets)
        loss_values[0] = loss_task * self.mcfg.distilLossWeights[0]

        # 2. Feature Distillation Loss (e.g., CWDLoss)
        # Ensure s_feature_maps and t_feature_maps are in the correct format for cwdLoss
        loss_feat_distill = self.cwdLoss(s_feature_maps, t_feature_maps) # No mcfg needed for forward
        loss_values[1] = loss_feat_distill * self.mcfg.distilLossWeights[1]

        # 3. Response Distillation Loss (e.g., on detection heads' outputs)
        loss_resp_distill = self.respLoss(s_response_maps, t_response_maps)
        loss_values[2] = loss_resp_distill * self.mcfg.distilLossWeights[2]

        total_loss = loss_values.sum()
        self.last_loss_components = loss_values.detach() # Store for logging
        return total_loss
