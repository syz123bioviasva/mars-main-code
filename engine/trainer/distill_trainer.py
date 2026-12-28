import os
import torch
from tqdm import tqdm
import numpy as np
from .base import MarsBaseTrainer
from misc.log import log # Assuming log is available in misc.log

class MarsDistillTrainer(MarsBaseTrainer):
    def __init__(self, mcfg):
        super().__init__(mcfg)
        # Initialize accumulators for individual loss components for the current epoch
        self.current_epoch_task_loss = 0.0
        self.current_epoch_feat_distill_loss = 0.0
        self.current_epoch_resp_distill_loss = 0.0

    def fitOneEpoch(self, model, loss_criterion, dataLoader, optimizer, epoch):
        # Reset accumulators at the beginning of each epoch
        self.current_epoch_task_loss = 0.0
        self.current_epoch_feat_distill_loss = 0.0
        self.current_epoch_resp_distill_loss = 0.0
        
        total_train_loss_epoch = 0.0  # Accumulates the total distillation loss for the epoch
        
        model.train() # Set model to training mode
        
        numBatches = len(dataLoader)
        if numBatches == 0:
            log.warning(f"Epoch {epoch + 1}/{self.mcfg.maxEpoch}: DataLoader is empty. Skipping training for this epoch.")
            return 0.0

        progressBar = tqdm(total=numBatches, desc=f"Epoch {epoch + 1}/{self.mcfg.maxEpoch}", postfix=dict, mininterval=0.3, ascii=False, ncols=150)

        for batchIndex, batch_data in enumerate(dataLoader):
            images, labels = batch_data # Assuming batch_data is (images, labels)
            images = images.to(self.mcfg.device)
            labels = labels.to(self.mcfg.device)
            
            optimizer.zero_grad()

            # model(images) should return (student_predictions, teacher_predictions)
            # student_predictions = (s_response_maps, s_feature_maps)
            # teacher_predictions = (t_response_maps, t_feature_maps)
            combined_preds = model(images) 
            
            # loss_criterion is an instance of DistillationDetectionLoss
            # It expects combined_preds and labels, and returns the total_loss
            # It also stores individual weighted components in self.last_loss_components
            stepTotalLoss = loss_criterion(combined_preds, labels) 
            
            stepTotalLoss.backward()
            # Optional: Gradient clipping (make max_norm configurable if used)
            # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=self.mcfg.gradClipNorm or 10.0) 
            optimizer.step()

            total_train_loss_epoch += stepTotalLoss.item()
            
            # Accumulate individual unweighted losses if available for logging
            # last_loss_components from DistillationDetectionLoss stores WEIGHTED components
            # To get unweighted, we would need DistillationDetectionLoss to also store them,
            # or re-calculate/estimate here. For now, let's log the weighted ones.
            if hasattr(loss_criterion, 'last_loss_components'):
                components = loss_criterion.last_loss_components # These are already weighted
                self.current_epoch_task_loss += components[0].item()
                self.current_epoch_feat_distill_loss += components[1].item()
                self.current_epoch_resp_distill_loss += components[2].item()

                postfix_dict = {
                    'TotalL': f"{total_train_loss_epoch / (batchIndex + 1):.4f}",
                    'TaskL': f"{self.current_epoch_task_loss / (batchIndex + 1):.4f}",
                    'FeatL': f"{self.current_epoch_feat_distill_loss / (batchIndex + 1):.4f}",
                    'RespL': f"{self.current_epoch_resp_distill_loss / (batchIndex + 1):.4f}",
                    # 'LR': f"{optimizer.param_groups[0]['lr']:.1e}", # Example for logging LR
                    'freeze': self.backboneFreezed # Typo in base class, should be backboneFrozen
                }
            else: # Fallback if loss components are not available
                postfix_dict = {
                    'TotalL': f"{total_train_loss_epoch / (batchIndex + 1):.4f}",
                    # 'LR': f"{optimizer.param_groups[0]['lr']:.1e}",
                    'freeze': self.backboneFreezed
                }
            progressBar.set_postfix(postfix_dict)
            progressBar.update(1)

        progressBar.close()
        
        if numBatches > 0:
            avg_total_loss = total_train_loss_epoch / numBatches
            self.avg_epoch_task_loss = self.current_epoch_task_loss / numBatches
            self.avg_epoch_feat_distill_loss = self.current_epoch_feat_distill_loss / numBatches
            self.avg_epoch_resp_distill_loss = self.current_epoch_resp_distill_loss / numBatches
        else: # Should not happen if we check numBatches at start, but as a safe guard
            avg_total_loss = 0.0
            self.avg_epoch_task_loss = 0.0
            self.avg_epoch_feat_distill_loss = 0.0
            self.avg_epoch_resp_distill_loss = 0.0

        return avg_total_loss # Return average total loss for the epoch

    def epochSave(self, epoch, model, trainLoss, validationLoss):
        # Call the parent's epochSave to handle standard model saving (last.pth, best.pth based on validationLoss)
        super().epochSave(epoch, model, trainLoss, validationLoss)
        
        # Log detailed distillation losses for the epoch to a CSV file
        # These are average losses for the epoch, calculated at the end of fitOneEpoch
        
        # Ensure cacheRoot exists
        if not os.path.exists(self.mcfg.cacheRoot):
            try:
                os.makedirs(self.mcfg.cacheRoot, exist_ok=True)
            except OSError as e:
                log.error(f"Could not create cache directory {self.mcfg.cacheRoot}: {e}")
                return # Stop if we can't create cache dir

        log_file_path = os.path.join(self.mcfg.cacheRoot, "distillation_epoch_losses.csv")
        
        try:
            # Write header if file doesn't exist or is empty
            header_needed = not os.path.exists(log_file_path) or os.path.getsize(log_file_path) == 0
            
            with open(log_file_path, "a") as f:
                if header_needed:
                    f.write("epoch,total_train_loss,avg_task_loss,avg_feat_distill_loss,avg_resp_distill_loss,validation_loss\n")
                
                # Retrieve average losses stored from fitOneEpoch
                avg_task = getattr(self, 'avg_epoch_task_loss', np.nan)
                avg_feat = getattr(self, 'avg_epoch_feat_distill_loss', np.nan)
                avg_resp = getattr(self, 'avg_epoch_resp_distill_loss', np.nan)

                f.write(f"{epoch + 1},{trainLoss:.6f},{avg_task:.6f},{avg_feat:.6f},{avg_resp:.6f},{validationLoss:.6f}\n")
        except IOError as e:
            log.error(f"Failed to write to distillation loss log file {log_file_path}: {e}") 