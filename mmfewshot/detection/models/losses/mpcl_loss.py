import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models.builder import LOSSES

@LOSSES.register_module()
class MPCLLoss(nn.Module):

    def __init__(self,
                 temperature=0.2,
                 loss_weight=1.0,
                 num_novel_classes=4,
                 num_prototypes_per_class=None
                 ):
        super().__init__()
        self.temperature = temperature
        self.loss_weight = loss_weight
        self.num_novel_classes = num_novel_classes
        self.K = num_prototypes_per_class

        self.novel_ids = [0, 1, 2, 22]

    def forward(self,
                feats,
                labels,
                prototypes,
                num_prototypes=None,
                reduction_override=None,
                **kwargs):

        device = feats.device
        N, C = feats.shape

        if num_prototypes is not None:
            self.K = num_prototypes
        assert self.K is not None, "num_prototypes 必须从 bbox_head 传入 MPCLLoss"

        novel_ids_tensor = torch.tensor(self.novel_ids, device=device)
        novel_mask = torch.isin(labels, novel_ids_tensor)

        if novel_mask.sum() == 0:

            return feats.new_tensor(0.0)

        feats = feats[novel_mask]
        labels = labels[novel_mask]

        mapping = {0: 0, 1: 1, 2: 2, 22: 3}
        mapped_labels = torch.tensor([mapping[int(l.item())] for l in labels],
                                     device=device)

        num_novel = self.num_novel_classes
        expected_total = num_novel * self.K

        assert prototypes.size(0) == expected_total, \
            f"Prototypes 大小不匹配：需要 {expected_total}，但得到 {prototypes.size(0)}"

        prototypes = prototypes.view(num_novel, self.K, C)

        sim = torch.einsum("nc,ckd->nck",
                           feats,
                           prototypes.permute(2, 0, 1))

        sim = sim / self.temperature

        class_sim = sim[torch.arange(sim.size(0)), mapped_labels]
        weights = F.softmax(class_sim, dim=1)

        logits = sim.view(sim.size(0), -1)
        pos_sim = torch.sum(weights * class_sim, dim=1)
        all_logsumexp = torch.logsumexp(logits, dim=1)

        per_sample_loss = -(pos_sim - all_logsumexp)

        proposal_ious = kwargs.get('proposal_ious', None)
        if proposal_ious is not None:
            ious = proposal_ious[novel_mask]
            iou_weight_alpha = 1.0
            iou_weights = iou_weight_alpha * torch.clamp(ious, 0.0, 1.0).detach()
            per_sample_loss = per_sample_loss * iou_weights

        loss = per_sample_loss.mean()
        proto_reg_weight = 0.01
        proto_reg_loss = torch.mean(torch.norm(prototypes, dim=1) ** 2)

        loss = loss + proto_reg_weight * proto_reg_loss

        return loss * self.loss_weight
