from typing import Dict, List

import torch
from mmdet.core import bbox2roi, bbox_overlaps
from mmdet.models.builder import HEADS
from mmdet.models.roi_heads import StandardRoIHead
from torch import Tensor

@HEADS.register_module()
class MPCLRoIHead(StandardRoIHead):

    def _bbox_forward(self, x: List[Tensor], rois: Tensor) -> Dict:

        bbox_feats = self.bbox_roi_extractor(
            x[:self.bbox_roi_extractor.num_inputs], rois)

        if self.with_shared_head:
            bbox_feats = self.shared_head(bbox_feats)

        cls_score, bbox_pred, contrast_feat = self.bbox_head(bbox_feats)

        bbox_results = dict(
            cls_score=cls_score,
            bbox_pred=bbox_pred,
            bbox_feats=bbox_feats,
            contrast_feat=contrast_feat
        )
        return bbox_results

    def _bbox_forward_train(self,
                            x: List[Tensor],
                            sampling_results: List[object],
                            gt_bboxes: List[Tensor],
                            gt_labels: List[Tensor],
                            img_metas: List[Dict]) -> Dict:

        rois = bbox2roi([res.bboxes for res in sampling_results])

        bbox_results = self._bbox_forward(x, rois)

        bbox_targets = self.bbox_head.get_targets(
            sampling_results, gt_bboxes, gt_labels, self.train_cfg)

        proposal_ious = []
        for res in sampling_results:
            pos_iou = bbox_overlaps(res.pos_bboxes, res.pos_gt_bboxes, is_aligned=True)
            single_iou = torch.zeros(res.bboxes.size(0)).to(pos_iou.device)
            single_iou[:res.pos_bboxes.size(0)] = pos_iou
            proposal_ious.append(single_iou)

        proposal_ious = torch.cat(proposal_ious, dim=0)

        if hasattr(self.bbox_head, 'collect_tsne_feats'):
            gt_labels_per_roi = bbox_targets[0]
            pos_mask = proposal_ious > 0.5

            if pos_mask.any():
                self.bbox_head.collect_tsne_feats(
                    contrast_feat=bbox_results['contrast_feat'][pos_mask],
                    labels=gt_labels_per_roi[pos_mask]
                )

        loss_bbox = self.bbox_head.loss(
            bbox_results['cls_score'],
            bbox_results['bbox_pred'],
            rois,
            *bbox_targets
        )

        loss_contrast = self.bbox_head.loss_contrast(
            bbox_results['contrast_feat'],
            proposal_ious,
            labels=bbox_targets[0]
        )

        loss_bbox.update(loss_contrast)
        bbox_results.update(loss_bbox=loss_bbox)

        return bbox_results

    def simple_test(self,
                    x,
                    proposal_list,
                    img_metas,
                    rescale=False,
                    **kwargs):

        rois = bbox2roi(proposal_list)
        bbox_results = self._bbox_forward(x, rois)

        if hasattr(self.bbox_head, 'collect_tsne_feats'):
            gt_bboxes = kwargs.get('gt_bboxes', None)
            gt_labels = kwargs.get('gt_labels', None)

            if gt_bboxes is not None and gt_labels is not None:
                if isinstance(gt_bboxes, list):
                    gt_bboxes = torch.cat(gt_bboxes, dim=0).to(rois.device)
                if isinstance(gt_labels, list):
                    gt_labels = torch.cat(gt_labels, dim=0).to(rois.device)

                proposal_boxes = rois[:, 1:5]
                ious = bbox_overlaps(proposal_boxes, gt_bboxes)
                max_ious, _ = ious.max(dim=1)

                self.bbox_head.collect_tsne_feats(
                    bbox_results['contrast_feat'],
                    gt_labels,
                    max_ious
                )

        return super().simple_test(
            x=x,
            proposal_list=proposal_list,
            img_metas=img_metas,
            rescale=rescale,
            **kwargs
        )
