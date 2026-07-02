import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, gamma=2, alpha=None, reduction='mean', task_type='binary', num_classes=None):
        """
        Unified Focal Loss class for binary, multi-class, and multi-label classification tasks.
        :param gamma: Focusing parameter, controls the strength of the modulating factor (1 - p_t)^gamma
        :param alpha: Balancing factor, can be a scalar or a tensor for class-wise weights. If None, no class balancing is used.
        :param reduction: Specifies the reduction method: 'none' | 'mean' | 'sum'
        :param task_type: Specifies the type of task: 'binary', 'multi-class', or 'multi-label'
        :param num_classes: Number of classes (only required for multi-class classification)
        """
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.task_type = task_type
        self.num_classes = num_classes

        # Handle alpha for class balancing in multi-class tasks
        if task_type == 'multi-class' and alpha is not None and isinstance(alpha, (list, torch.Tensor)):
            assert num_classes is not None, "num_classes must be specified for multi-class classification"
            if isinstance(alpha, list):
                self.alpha = torch.Tensor(alpha)
            else:
                self.alpha = alpha

    def forward(self, inputs, targets):
        """
        Forward pass to compute the Focal Loss based on the specified task type.
        :param inputs: Predictions (logits) from the model.
                       Shape:
                         - binary/multi-label: (batch_size, num_classes)
                         - multi-class: (batch_size, num_classes)
        :param targets: Ground truth labels.
                        Shape:
                         - binary: (batch_size,)
                         - multi-label: (batch_size, num_classes)
                         - multi-class: (batch_size,)
        """
        if self.task_type == 'binary':
            return self.binary_focal_loss(inputs, targets)
        elif self.task_type == 'multi-class':
            return self.multi_class_focal_loss(inputs, targets)
        elif self.task_type == 'multi-label':
            return self.multi_label_focal_loss(inputs, targets)
        else:
            raise ValueError(
                f"Unsupported task_type '{self.task_type}'. Use 'binary', 'multi-class', or 'multi-label'.")

    def binary_focal_loss(self, inputs, targets):
        """ Focal loss for binary classification. """
        probs = torch.sigmoid(inputs)
        targets = targets.float()

        # Compute binary cross entropy
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')

        # Compute focal weight
        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma

        # Apply alpha if provided
        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            bce_loss = alpha_t * bce_loss

        # Apply focal loss weighting
        loss = focal_weight * bce_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss

    def multi_class_focal_loss(self, inputs, targets):
        """ Focal loss for multi-class classification. """
        if self.alpha is not None:
            alpha = self.alpha.to(inputs.device)

        # Convert logits to probabilities with softmax
        probs = F.softmax(inputs, dim=1)

        # One-hot encode the targets
        targets_one_hot = F.one_hot(targets, num_classes=self.num_classes).float()

        # Compute cross-entropy for each class
        ce_loss = -targets_one_hot * torch.log(probs)

        # Compute focal weight
        p_t = torch.sum(probs * targets_one_hot, dim=1)  # p_t for each sample
        focal_weight = (1 - p_t) ** self.gamma

        # Apply alpha if provided (per-class weighting)
        if self.alpha is not None:
            alpha_t = alpha.gather(0, targets)
            ce_loss = alpha_t.unsqueeze(1) * ce_loss

        # Apply focal loss weight
        loss = focal_weight.unsqueeze(1) * ce_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss

    def multi_label_focal_loss(self, inputs, targets):
        """ Focal loss for multi-label classification. """
        probs = torch.sigmoid(inputs)

        # Compute binary cross entropy
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')

        # Compute focal weight
        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma

        # Apply alpha if provided
        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            bce_loss = alpha_t * bce_loss

        # Apply focal loss weight
        loss = focal_weight * bce_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss

def iou_loss_ltrb(preds, targets, eps=1e-6):
    """
    preds, targets: [N, 4]
    Mỗi dòng là [l, t, r, b]
    """
    pred_l, pred_t, pred_r, pred_b = preds.unbind(dim=-1)
    target_l, target_t, target_r, target_b = targets.unbind(dim=-1)

    intersect_w = torch.min(pred_l, target_l) + torch.min(pred_r, target_r)
    intersect_h = torch.min(pred_t, target_t) + torch.min(pred_b, target_b)

    intersect_area = intersect_w.clamp(min=0) * intersect_h.clamp(min=0)

    pred_area = (pred_l + pred_r).clamp(min=0) * (pred_t + pred_b).clamp(min=0)
    target_area = (target_l + target_r).clamp(min=0) * (target_t + target_b).clamp(min=0)

    union_area = pred_area + target_area - intersect_area
    iou = intersect_area / union_area.clamp(min=eps)

    loss = -torch.log(iou.clamp(min=eps))

    return loss.sum()

class DetectionLoss(nn.Module):
    def __init__(
        self,
        lambda_box: float = 1.0
    ):
        super().__init__()

        self.lambda_box = lambda_box

        self.focal_loss = FocalLoss(
            gamma=2.0,
            alpha=0.25,
            reduction='sum'
        )

    def forward(self, preds, targets):
        assert isinstance(preds, list), "preds must be a list"
        assert isinstance(targets, list), "targets must be a list"
        assert len(preds) == len(targets), (
            f"Number of prediction levels ({len(preds)}) does not match target levels ({len(targets)})"
        )
        assert len(preds) > 0, "preds must contain at least one level"

        device = preds[0].device

        total_obj_loss = torch.tensor(0.0, device=device)
        total_box_loss = torch.tensor(0.0, device=device)

        total_num_pos = 0.0

        for i in range(len(preds)):
            pred = preds[i]

            # Output format: [obj, l, t, r, b]
            obj_logit = pred[:, 0:1, :, :]       # [B, 1, H, W]
            box_raw = pred[:, 1:5, :, :]         # [B, 4, H, W]

            obj_target = targets[i]["obj"].float().to(device)
            box_target = targets[i]["box"].float().to(device)

            assert obj_target.shape == obj_logit.shape, (
                f"level {i} obj_target shape {obj_target.shape} "
                f"does not match obj_logit shape {obj_logit.shape}"
            )

            assert box_target.shape == box_raw.shape, (
                f"level {i} box_target shape {box_target.shape} "
                f"does not match box_raw shape {box_raw.shape}"
            )

            # 1. Objectness / classification loss
            obj_loss = self.focal_loss(obj_logit, obj_target)
            total_obj_loss = total_obj_loss + obj_loss

            # 2. Positive locations
            positive_mask = (obj_target == 1).squeeze(1)       # [B, H, W]
            num_pos = positive_mask.sum().item()
            total_num_pos += num_pos

            # 3. Box loss
            if num_pos > 0:
                # Raw regression -> positive l, t, r, b
                box_pred = torch.exp(
                    box_raw.clamp(min=-8.0, max=8.0)
                )                                             # [B, 4, H, W]

                box_pred_perm = box_pred.permute(0, 2, 3, 1)  # [B, H, W, 4]
                box_target_perm = box_target.permute(0, 2, 3, 1)

                box_pred_pos = box_pred_perm[positive_mask]          # [N, 4]
                box_target_pos = box_target_perm[positive_mask]      # [N, 4]

                box_loss = iou_loss_ltrb(
                    box_pred_pos,
                    box_target_pos
                )
                total_box_loss = total_box_loss + box_loss

        normalizer = max(total_num_pos, 1.0)

        final_obj_loss = total_obj_loss / normalizer
        final_box_loss = total_box_loss / normalizer

        total_loss = (
            final_obj_loss
            + self.lambda_box * final_box_loss
        )

        loss_dict = {
            "total_loss": total_loss.detach(),
            "obj_loss": final_obj_loss.detach(),
            "box_loss": final_box_loss.detach(),
            "num_pos": torch.tensor(total_num_pos, device=device)
        }

        return total_loss, loss_dict