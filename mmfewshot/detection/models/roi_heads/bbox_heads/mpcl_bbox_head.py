import copy
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import force_fp32
from mmdet.models.builder import HEADS, build_loss
from mmdet.models.roi_heads import ConvFCBBoxHead
from torch import Tensor

@HEADS.register_module()
class MPCLBBoxHead(ConvFCBBoxHead):

    def __init__(self,
                 mlp_head_channels: int = 128,
                 with_weight_decay: bool = False,
                 loss_contrast: Dict = dict(
                     type='MPCLLoss',
                     temperature=0.3,
                     loss_weight=0.15),
                 scale: int = 20,
                 learnable_scale: bool = False,
                 eps: float = 1e-5,
                 num_prototypes: int = 4,
                 *args,
                 **kwargs):

        super().__init__(*args, **kwargs)

        self.dump_tsne = False
        self.tsne_save_dir = r'work_dirs/mp_fsce/embedding'

        self._tsne_feats = []
        self._tsne_labels = []

        self.novel_ids = [0, 1, 2, 22]
        self.num_novel_classes = len(self.novel_ids)

        if self.with_cls:
            self.fc_cls = nn.Linear(
                self.cls_last_dim, self.num_classes + 1, bias=False)

        if learnable_scale:
            self.scale = nn.Parameter(torch.ones(1) * scale)
        else:
            self.scale = scale

        self.mlp_head_channels = mlp_head_channels
        self.with_weight_decay = with_weight_decay
        self.eps = eps

        self.num_prototypes_per_class = num_prototypes

        self.contrastive_head = nn.Sequential(
            nn.Linear(self.fc_out_channels, self.fc_out_channels),
            nn.ReLU(inplace=True),
            nn.Linear(self.fc_out_channels, mlp_head_channels)
        )

        self.contrast_loss = build_loss(copy.deepcopy(loss_contrast))

        self.prototypes = None

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:

        if self.num_shared_convs > 0:
            for conv in self.shared_convs:
                x = conv(x)

        if self.num_shared_fcs > 0:
            if self.with_avg_pool:
                x = self.avg_pool(x)
            x = x.flatten(1)
            for fc in self.shared_fcs:
                x = self.relu(fc(x))

        x_cls = x
        x_reg = x
        x_contra = x

        for conv in self.cls_convs:
            x_cls = conv(x_cls)
        if x_cls.dim() > 2:
            if self.with_avg_pool:
                x_cls = self.avg_pool(x_cls)
            x_cls = x_cls.flatten(1)
        for fc in self.cls_fcs:
            x_cls = self.relu(fc(x_cls))

        for conv in self.reg_convs:
            x_reg = conv(x_reg)
        if x_reg.dim() > 2:
            if self.with_avg_pool:
                x_reg = self.avg_pool(x_reg)
            x_reg = x_reg.flatten(1)
        for fc in self.reg_fcs:
            x_reg = self.relu(fc(x_reg))

        bbox_pred = self.fc_reg(x_reg) if self.with_reg else None

        if x_cls.dim() > 2:
            x_cls = x_cls.flatten(1)

        x_norm = torch.norm(x_cls, p=2, dim=1, keepdim=True)
        x_cls_normalized = x_cls / (x_norm + self.eps)

        with torch.no_grad():
            w_norm = torch.norm(self.fc_cls.weight, p=2, dim=1, keepdim=True)
            self.fc_cls.weight.div_(w_norm + self.eps)

        cls_score = self.scale * self.fc_cls(x_cls_normalized)

        contrast_feat = self.contrastive_head(x_contra)
        contrast_feat = F.normalize(contrast_feat, dim=1)
        if self.dump_tsne:
            self._cached_contrast_feat = contrast_feat.detach()

        return cls_score, bbox_pred, contrast_feat

    @force_fp32(apply_to=("contrast_feat",))
    def loss_contrast(self,
                      contrast_feat: Tensor,
                      proposal_ious: Tensor,
                      labels: Tensor,
                      reduction_override: Optional[str] = None):

        if self.prototypes is None:
            feat_dim = contrast_feat.size(-1)
            total = self.num_novel_classes * self.num_prototypes_per_class

            self.prototypes = nn.Parameter(
                torch.randn(total, feat_dim).to(contrast_feat.device)
            )
            nn.init.xavier_normal_(self.prototypes)

        losses = dict()
        losses["loss_contrast"] = self.contrast_loss(
            contrast_feat,
            labels,
            prototypes=self.prototypes,
            num_prototypes=self.num_prototypes_per_class,
            reduction_override=reduction_override,
        )
        return losses

    def collect_tsne_feats(self, contrast_feat, labels):
        if not self.dump_tsne:
            return
        self._tsne_feats.append(contrast_feat.detach().cpu())
        self._tsne_labels.append(labels.detach().cpu())

    def dump_tsne_results(self):
        if len(self._tsne_feats) == 0:
            return
        import os, numpy as np
        os.makedirs(self.tsne_save_dir, exist_ok=True)
        feats = torch.cat(self._tsne_feats, dim=0).numpy()
        labels = torch.cat(self._tsne_labels, dim=0).numpy()
        np.save(os.path.join(self.tsne_save_dir, 'feats.npy'), feats)
        np.save(os.path.join(self.tsne_save_dir, 'labels.npy'), labels)
        self._tsne_feats = []
        self._tsne_labels = []

    def set_dump_tsne(self, flag=True):
        self.dump_tsne = flag
