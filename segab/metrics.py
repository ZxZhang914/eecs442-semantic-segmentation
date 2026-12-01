"""Evaluation metrics required by the proposal, Sec. (3):

* mIoU (main metric), per-class IoU, pixel accuracy, full confusion matrix
  (-> "easily confused classes" analysis)
* boundary accuracy
    - trimap mIoU: mIoU restricted to a band of width w around GT boundaries, for several w
      (Kohli et al. 2009; used by DeepLab). Small w => boundary quality, large w => -> mIoU.
    - boundary F-score at pixel tolerance t (class-agnostic semantic boundaries;
      Csurka et al. 2013 / Perazzi et al. 2016 style)
* object-size-split IoU: every GT instance in VOC `SegmentationObject` is bucketed by
  its area fraction (small / medium / large). Per instance:
        TP = |pred==c  ∩  I|
        FP = |pred==c  ∩  box(I) \\ I  ∩  GT ∉ {c, void}|     (spill-over near the object)
        IoU_inst = TP / (|I| + FP),     recall_inst = TP / |I|
  and we report the mean over instances in each bucket.

All GT boundaries are computed after filling VOC's 255 "void" band with the nearest
valid label, so boundaries sit in the middle of the void band.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

IGNORE = 255


# --------------------------------------------------------------------------- helpers
def fill_void(gt: np.ndarray, ignore: int = IGNORE) -> np.ndarray:
    void = gt == ignore
    if not void.any() or void.all():
        return gt
    idx = ndimage.distance_transform_edt(void, return_distances=False, return_indices=True)
    return gt[tuple(idx)]


def boundary_map(lbl: torch.Tensor) -> torch.Tensor:
    """Bool [H,W]: pixel whose label differs from its right or bottom neighbour (and the mirrored pixel)."""
    b = torch.zeros_like(lbl, dtype=torch.bool)
    dx = lbl[:, 1:] != lbl[:, :-1]
    dy = lbl[1:, :] != lbl[:-1, :]
    b[:, 1:] |= dx
    b[:, :-1] |= dx
    b[1:, :] |= dy
    b[:-1, :] |= dy
    return b


def dilate(mask: torch.Tensor, r: int) -> torch.Tensor:
    if r <= 0:
        return mask
    m = mask[None, None].float()
    return F.max_pool2d(m, 2 * r + 1, stride=1, padding=r)[0, 0] > 0


# --------------------------------------------------------------------------- confusion
class ConfusionMatrix:
    def __init__(self, num_classes: int, device="cpu"):
        self.k = num_classes
        self.mat = torch.zeros(num_classes, num_classes, dtype=torch.int64, device=device)

    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        m = gt != IGNORE
        idx = gt[m].long() * self.k + pred[m].long()
        self.mat += torch.bincount(idx, minlength=self.k ** 2).view(self.k, self.k)

    def summary(self, class_names=None) -> dict:
        h = self.mat.double().cpu()
        tp = h.diag()
        gt_sum, pred_sum = h.sum(1), h.sum(0)
        iou = tp / (gt_sum + pred_sum - tp)
        valid = gt_sum > 0
        acc_c = tp / gt_sum
        names = class_names or [str(i) for i in range(self.k)]
        return {
            "mIoU": float(iou[valid].mean()),
            "pixel_acc": float(tp.sum() / h.sum().clamp(min=1)),
            "mean_acc": float(acc_c[valid].mean()),
            "per_class_IoU": {n: (float(v) if valid[i] else None) for i, (n, v) in enumerate(zip(names, iou))},
        }


# --------------------------------------------------------------------------- full evaluator
class SegEvaluator:
    def __init__(self, num_classes, class_names=None, device="cpu",
                 trimap_widths=(2, 4, 8, 16, 32), bf_tolerances=(2, 5),
                 size_thresholds=(0.01, 0.10), box_margin=0.1, full=True):
        self.k, self.names, self.device = num_classes, class_names, device
        self.full = full
        self.cm = ConfusionMatrix(num_classes, device)
        self.trimap = {w: ConfusionMatrix(num_classes, device) for w in trimap_widths}
        self.bf_tol = list(bf_tolerances)
        self.bf_scores = {t: [] for t in self.bf_tol}
        self.size_thr = list(size_thresholds)
        self.box_margin = box_margin
        self.instances = []  # rows for CSV

    def _bucket(self, frac):
        if frac < self.size_thr[0]:
            return "small"
        if frac < self.size_thr[1]:
            return "medium"
        return "large"

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt: torch.Tensor, instance: torch.Tensor | None = None, image_id=""):
        """pred, gt, instance: [H,W] tensors on self.device."""
        self.cm.update(pred, gt)
        if not self.full:
            return
        gt_filled = torch.from_numpy(fill_void(gt.cpu().numpy())).to(gt.device)
        gt_b = boundary_map(gt_filled)
        valid = gt != IGNORE

        for w, cm in self.trimap.items():
            band = dilate(gt_b, w) & valid
            cm.update(pred[band], gt[band])

        pred_b = boundary_map(pred)
        if gt_b.any():
            for t in self.bf_tol:
                p = (pred_b & dilate(gt_b, t)).sum().item() / max(pred_b.sum().item(), 1)
                r = (gt_b & dilate(pred_b, t)).sum().item() / gt_b.sum().item()
                self.bf_scores[t].append(0.0 if p + r == 0 else 2 * p * r / (p + r))

        if instance is not None:
            self._update_instances(pred, gt, instance, image_id)

    def _update_instances(self, pred, gt, inst, image_id):
        H, W = gt.shape
        for iid in torch.unique(inst).tolist():
            if iid in (0, IGNORE):
                continue
            I = inst == iid
            cls_vals = gt[I & (gt != IGNORE)]
            if cls_vals.numel() == 0:
                continue
            c = int(torch.mode(cls_vals).values)
            area = int(I.sum())
            ys, xs = torch.nonzero(I, as_tuple=True)
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
            my = max(3, int(self.box_margin * (y1 - y0 + 1)))
            mx = max(3, int(self.box_margin * (x1 - x0 + 1)))
            box = torch.zeros_like(I)
            box[max(0, y0 - my):min(H, y1 + my + 1), max(0, x0 - mx):min(W, x1 + mx + 1)] = True
            pc = pred == c
            tp = int((pc & I).sum())
            fp = int((pc & box & ~I & (gt != c) & (gt != IGNORE)).sum())
            frac = area / (H * W)
            self.instances.append({
                "image": image_id, "instance": iid, "class": c, "area": area, "area_frac": frac,
                "bucket": self._bucket(frac), "iou": tp / (area + fp), "recall": tp / area,
            })

    def summary(self) -> dict:
        out = self.cm.summary(self.names)
        out["confusion_matrix"] = self.cm.mat.cpu().tolist()
        if not self.full:
            return out
        out["trimap_mIoU"] = {str(w): cm.summary()["mIoU"] for w, cm in self.trimap.items()}
        out["boundary_F"] = {str(t): float(np.mean(v)) if v else None for t, v in self.bf_scores.items()}
        buckets = {}
        for b in ("small", "medium", "large"):
            rows = [r for r in self.instances if r["bucket"] == b]
            buckets[b] = {
                "count": len(rows),
                "mean_iou": float(np.mean([r["iou"] for r in rows])) if rows else None,
                "mean_recall": float(np.mean([r["recall"] for r in rows])) if rows else None,
            }
        out["size_split"] = {"thresholds_area_frac": self.size_thr, **buckets}
        return out
